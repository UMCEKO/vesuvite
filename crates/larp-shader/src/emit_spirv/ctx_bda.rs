use super::*;

impl<'a> LowerCtx<'a> {
    pub(super) fn inline_ud_limit(&self) -> (u32, u32) {
        match self.native.stage {
            HwStage::Cs => (INLINE_USER_DATA_CS, PC_OFF_CS_UD),
            HwStage::Ps => (INLINE_USER_DATA_GFX, PC_OFF_PS_UD),
            _ => (INLINE_USER_DATA_GFX, PC_OFF_STAGE0_UD),
        }
    }

    pub fn user_word(&mut self, index: u32, slot: u8, root: RootType, dword: u32) -> SpvId {
        self.user_reads.entry(index).or_insert(UserData {
            index,
            slot,
            root,
            dword,
        });
        let (limit, pc_base) = self.inline_ud_limit();
        if index < limit && !self.uses_bda_user_data {
            return self.load_pc_u32(self.cur, pc_base / 4 + index);
        }
        self.uses_bda_user_data = true;
        let (addr, size) = self.bda_root_header(ROOT_OFF_USER_DATA);
        let off = self.b.const_u32(index * 4);
        self.load_bda_u32_checked(addr, size, off, true)
    }

    pub fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> SpvId {
        if let Some(&idx) = self
            .user_reads
            .iter()
            .find(|(_, u)| u.root == root && u.slot == slot && u.dword == dword)
            .map(|(i, _)| i)
        {
            return self.user_word(idx, slot, root, dword);
        }
        let base = self
            .native
            .layout
            .iter()
            .map(|rp| u32::from(rp.user_data) + rp.sgprs)
            .max()
            .unwrap_or(0)
            .saturating_sub(self.user_first);
        let next = self
            .user_reads
            .keys()
            .next_back()
            .map_or(base, |&k| (k + 1).max(base));
        self.user_word(next, slot, root, dword)
    }

    pub(super) fn ensure_globals_bda(&mut self) -> SpvId {
        self.uses_globals_table = true;
        if let Some(id) = self.globals_bda {
            return id;
        }
        let id = self.load_pc_u64(self.entry, PC_OFF_GLOBALS_BDA);
        self.globals_bda = Some(id);
        id
    }

    pub(super) fn ensure_root_bda(&mut self) -> SpvId {
        if let Some(id) = self.root_bda {
            return id;
        }
        let off = match self.native.stage {
            HwStage::Ps => PC_OFF_PS_ROOT_BDA,
            _ => PC_OFF_STAGE0_ROOT_BDA,
        };
        let id = self.load_pc_u64(self.entry, off);
        self.root_bda = Some(id);
        id
    }

    pub(super) fn load_bda_desc_at(
        &mut self,
        block: BlockId,
        base_u64: SpvId,
        byte_offset: u32,
    ) -> (SpvId, SpvId) {
        let u64_ty = self.b.ty_u64();
        let u32_ty = self.b.ty_u32();
        let addr_va = if byte_offset == 0 {
            base_u64
        } else {
            let off_c = self.b.const_u64(u64::from(byte_offset));
            self.b
                .emit_res(block, op::I_ADD, u64_ty, &[base_u64, off_c])
        };
        let size_va_off = self.b.const_u64(u64::from(byte_offset + 8));
        let size_va = self
            .b
            .emit_res(block, op::I_ADD, u64_ty, &[base_u64, size_va_off]);
        let ptr_u64 = self.b.ty_psb_ptr(u64_ty, true);
        let ptr_u32 = self.b.ty_psb_ptr(u32_ty, true);
        let p_addr = self
            .b
            .emit_res(block, op::CONVERT_U_TO_PTR, ptr_u64, &[addr_va]);
        let p_size = self
            .b
            .emit_res(block, op::CONVERT_U_TO_PTR, ptr_u32, &[size_va]);
        let addr = self
            .b
            .emit_res(block, op::LOAD, u64_ty, &[p_addr, mem_op::ALIGNED, 8]);
        let size = self
            .b
            .emit_res(block, op::LOAD, u32_ty, &[p_size, mem_op::ALIGNED, 4]);
        (addr, size)
    }

    pub fn bda_global(&mut self, global_byte_offset: u32) -> (SpvId, SpvId) {
        if let Some(&pair) = self.bda_desc_cache.get(&(0, global_byte_offset)) {
            return pair;
        }
        let base = self.ensure_globals_bda();
        let pair = self.load_bda_desc_at(self.entry, base, global_byte_offset);
        self.bda_desc_cache.insert((0, global_byte_offset), pair);
        pair
    }

    pub fn bda_root_header(&mut self, header_byte_offset: u32) -> (SpvId, SpvId) {
        if let Some(&pair) = self.bda_desc_cache.get(&(1, header_byte_offset)) {
            return pair;
        }
        let base = self.ensure_root_bda();
        let pair = self.load_bda_desc_at(self.entry, base, header_byte_offset);
        self.bda_desc_cache.insert((1, header_byte_offset), pair);
        pair
    }

    pub fn bda_root(&mut self, kind: RootDescKind, slot: u8) -> (SpvId, SpvId) {
        let binding = RootBinding { kind, slot };
        let idx = match self.root_bindings.iter().position(|&b| b == binding) {
            Some(i) => i,
            None => {
                self.root_bindings.push(binding);
                match kind {
                    RootDescKind::Cbv if !self.root_cbvs.contains(&slot) => {
                        self.root_cbvs.push(slot);
                    }
                    RootDescKind::Srv if !self.root_srvs.contains(&slot) => {
                        self.root_srvs.push(slot);
                    }
                    RootDescKind::Uav if !self.root_uavs.contains(&slot) => {
                        self.root_uavs.push(slot);
                    }
                    _ => {}
                }
                self.root_bindings.len() - 1
            }
        };
        self.bda_root_header(ROOT_OFF_DESCS + (idx as u32) * BDA_BUFFER_SIZE)
    }

    pub(super) fn load_global_u64_at_entry(&mut self, byte_offset: u32) -> SpvId {
        let base = self.ensure_globals_bda();
        let u64_ty = self.b.ty_u64();
        let off_c = self.b.const_u64(u64::from(byte_offset));
        let va = self
            .b
            .emit_res(self.entry, op::I_ADD, u64_ty, &[base, off_c]);
        let ptr_u64 = self.b.ty_psb_ptr(u64_ty, true);
        let p = self
            .b
            .emit_res(self.entry, op::CONVERT_U_TO_PTR, ptr_u64, &[va]);
        self.b
            .emit_res(self.entry, op::LOAD, u64_ty, &[p, mem_op::ALIGNED, 8])
    }

    pub fn ensure_zero_va(&mut self) -> SpvId {
        if let Some(id) = self.zero_va {
            return id;
        }
        let id = self.load_global_u64_at_entry(GLOBAL_OFF_ZERO_VA);
        self.zero_va = Some(id);
        id
    }

    pub fn ensure_sink_va(&mut self) -> SpvId {
        if let Some(id) = self.sink_va {
            return id;
        }
        let id = self.load_global_u64_at_entry(GLOBAL_OFF_SINK_VA);
        self.sink_va = Some(id);
        id
    }

    pub fn load_bda_u32_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        read_only: bool,
    ) -> SpvId {
        let zero_va = self.ensure_zero_va();
        self.b
            .call_bda_load_u32(self.cur, addr, size_bytes, byte_off, zero_va, read_only)
    }

    pub fn store_bda_u32_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val: SpvId,
    ) {
        let sink_va = self.ensure_sink_va();
        self.b
            .call_bda_store_u32(self.cur, addr, size_bytes, byte_off, val, sink_va);
    }

    pub fn load_bda_vec_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        read_only: bool,
        count: u32,
    ) -> SpvId {
        let zero_va = self.ensure_zero_va();
        self.b.call_bda_load_vec(
            self.cur, addr, size_bytes, byte_off, zero_va, read_only, count,
        )
    }

    pub fn store_bda_vec_checked(
        &mut self,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val_vec: SpvId,
        count: u32,
    ) {
        let sink_va = self.ensure_sink_va();
        self.b.call_bda_store_vec(
            self.cur, addr, size_bytes, byte_off, val_vec, sink_va, count,
        );
    }

    pub fn set0_var(
        &mut self,
        binding: u32,
        elem_ty: SpvId,
        storage_class: u32,
        non_writable: bool,
    ) -> SpvId {
        let key = (binding, elem_ty, non_writable);
        if let Some(&id) = self.set0_vars.get(&key) {
            return id;
        }
        self.b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        let arr_ty = self.b.ty(TypeKey::RuntimeArray {
            elem: elem_ty,
            stride: None,
        });
        let ptr_ty = self.b.ty_ptr(storage_class, arr_ty);
        let var = self.b.add_global_var(ptr_ty, storage_class);
        self.b.decorate(var, dec::DESCRIPTOR_SET, &[SET_BINDLESS]);
        self.b.decorate(var, dec::BINDING, &[binding]);
        if non_writable {
            self.b.decorate(var, dec::NON_WRITABLE, &[]);
        }
        self.set0_vars.insert(key, var);
        var
    }

    pub fn static_sampler_var(&mut self, index: u32) -> SpvId {
        if let Some(&id) = self.static_sampler_vars.get(&index) {
            return id;
        }
        let samp_ty = self.b.ty(TypeKey::Sampler);
        let ptr_ty = self.b.ty_ptr(storage::UNIFORM_CONSTANT, samp_ty);
        let var = self.b.add_global_var(ptr_ty, storage::UNIFORM_CONSTANT);
        let set = if self.native.stage == HwStage::Ps {
            SET_SAMPLERS_PS
        } else {
            SET_SAMPLERS_STAGE0
        };
        self.b.decorate(var, dec::DESCRIPTOR_SET, &[set]);
        self.b.decorate(var, dec::BINDING, &[index]);
        self.static_sampler_vars.insert(index, var);
        var
    }

    pub fn add_sampler(&mut self, words: [u32; 4], is_cmp: bool) -> u32 {
        let idx = match self.samplers.iter().position(|&w| w == words) {
            Some(i) => i as u32,
            None => {
                self.samplers.push(words);
                (self.samplers.len() - 1) as u32
            }
        };
        if is_cmp && idx < 64 {
            self.cmp_samplers |= 1u64 << idx;
        }
        idx
    }

    pub fn lds_var(&mut self) -> SpvId {
        if let Some(id) = self.lds_var_id {
            return id;
        }
        let len = self.lds_dwords.max(1);
        let u32_ty = self.b.ty_u32();
        let arr_ty = self.b.ty(TypeKey::Array(u32_ty, len));
        let ptr_ty = self.b.ty_ptr(storage::WORKGROUP, arr_ty);
        let var = self.b.add_global_var(ptr_ty, storage::WORKGROUP);
        self.lds_var_id = Some(var);
        var
    }

    pub fn group_barrier(&mut self, block: BlockId, include_uav: bool) {
        self.group_barrier_scoped(block, include_uav, false);
    }

    pub fn group_barrier_scoped(
        &mut self,
        block: BlockId,
        include_uav: bool,
        device_scope: bool,
    ) {
        let exec_scope = self.b.const_u32(scope::WORKGROUP);
        let mem_scope = self.b.const_u32(if device_scope {
            scope::DEVICE
        } else {
            scope::WORKGROUP
        });
        let mut sem = mem_sem::ACQUIRE_RELEASE | mem_sem::WORKGROUP_MEMORY;
        if include_uav || device_scope {
            sem |= mem_sem::UNIFORM_MEMORY | mem_sem::IMAGE_MEMORY;
        }
        let sem_id = self.b.const_u32(sem);
        self.b
            .emit(block, op::CONTROL_BARRIER, &[exec_scope, mem_scope, sem_id]);
    }

    pub fn flat_group(&self) -> bool {
        match (self.threads, self.wave_size, self.mesh_info) {
            (Some(t), Some(wave), None) => {
                wave != 0 && t[0] % wave != 0 && t.iter().product::<u32>() % wave == 0
            }
            _ => false,
        }
    }

    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let t = self.threads?;
        Some(if self.flat_group() {
            [t.iter().product(), 1, 1]
        } else {
            t
        })
    }

    pub fn inline_const(&mut self, c: u8) -> Option<SpvId> {
        let bits = crate::resource::inline(c)?;
        Some(self.b.const_u32(bits))
    }
}
