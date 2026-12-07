use super::*;

impl SpvBuilder {
    pub(super) fn bda_fn_control() -> u32 {
        static CTRL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CTRL.get_or_init(|| match std::env::var_os("LARP_SPIRV_BDA_INLINE").as_deref() {
            Some(v) if v == "0" => 2,
            _ => 0,
        })
    }

    pub fn call_bda_load_u32(
        &mut self,
        block: BlockId,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        zero_va: SpvId,
        read_only: bool,
    ) -> SpvId {
        let u32_ty = self.ty_u32();
        let slot = if read_only {
            self.fn_bda_load_ro_u32
        } else {
            self.fn_bda_load_rw_u32
        };
        let fn_id = if let Some(id) = slot {
            id
        } else {
            let u64_ty = self.ty_u64();
            let bool_ty = self.ty_bool();
            let ptr_u32 = self.ty_psb_ptr(u32_ty, true);
            let fn_ty = self.ty(TypeKey::Function {
                ret: u32_ty,
                params: vec![u64_ty, u32_ty, u32_ty, u64_ty],
            });
            let c4 = self.const_u32(4);
            let c_align = self.const_u32(!3u32);
            let c0_64 = self.const_u64(0);
            let fid = self.alloc_id();
            let p_addr = self.alloc_id();
            let p_size = self.alloc_id();
            let p_off = self.alloc_id();
            let p_zero = self.alloc_id();
            let l_entry = self.alloc_id();
            let aligned_off = self.alloc_id();
            let end_off = self.alloc_id();
            let no_wrap = self.alloc_id();
            let in_sz = self.alloc_id();
            let non_null = self.alloc_id();
            let ok0 = self.alloc_id();
            let ok = self.alloc_id();
            let off64 = self.alloc_id();
            let addr_off = self.alloc_id();
            let va = self.alloc_id();
            let ptr = self.alloc_id();
            let loaded = self.alloc_id();
            let w = &mut self.helper_funcs;
            push_inst(w, op::FUNCTION, &[u32_ty, fid, Self::bda_fn_control(), fn_ty]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u64_ty, p_addr]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u32_ty, p_size]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u32_ty, p_off]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u64_ty, p_zero]);
            push_inst(w, op::LABEL, &[l_entry]);
            push_inst(w, op::BITWISE_AND, &[u32_ty, aligned_off, p_off, c_align]);
            push_inst(w, op::I_ADD, &[u32_ty, end_off, aligned_off, c4]);
            push_inst(w, op::U_GREATER_THAN_EQUAL, &[bool_ty, no_wrap, end_off, aligned_off]);
            push_inst(w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_sz, end_off, p_size]);
            push_inst(w, op::I_NOT_EQUAL, &[bool_ty, non_null, p_addr, c0_64]);
            push_inst(w, op::LOGICAL_AND, &[bool_ty, ok0, no_wrap, in_sz]);
            push_inst(w, op::LOGICAL_AND, &[bool_ty, ok, ok0, non_null]);
            push_inst(w, op::U_CONVERT, &[u64_ty, off64, aligned_off]);
            push_inst(w, op::I_ADD, &[u64_ty, addr_off, p_addr, off64]);
            push_inst(w, op::SELECT, &[u64_ty, va, ok, addr_off, p_zero]);
            push_inst(w, op::CONVERT_U_TO_PTR, &[ptr_u32, ptr, va]);
            push_inst(w, op::LOAD, &[u32_ty, loaded, ptr, mem_op::ALIGNED, 4]);
            push_inst(w, op::RETURN_VALUE, &[loaded]);
            push_inst(w, op::FUNCTION_END, &[]);
            if read_only {
                self.fn_bda_load_ro_u32 = Some(fid);
            } else {
                self.fn_bda_load_rw_u32 = Some(fid);
            }
            fid
        };
        self.emit_res(
            block,
            op::FUNCTION_CALL,
            u32_ty,
            &[fn_id, addr, size_bytes, byte_off, zero_va],
        )
    }

    pub fn call_bda_store_u32(
        &mut self,
        block: BlockId,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val: SpvId,
        sink_va: SpvId,
    ) {
        let void_ty = self.ty_void();
        let fn_id = if let Some(id) = self.fn_bda_store_u32 {
            id
        } else {
            let u32_ty = self.ty_u32();
            let u64_ty = self.ty_u64();
            let bool_ty = self.ty_bool();
            let ptr_u32 = self.ty_psb_ptr(u32_ty, true);
            let fn_ty = self.ty(TypeKey::Function {
                ret: void_ty,
                params: vec![u64_ty, u32_ty, u32_ty, u32_ty, u64_ty],
            });
            let c4 = self.const_u32(4);
            let c_align = self.const_u32(!3u32);
            let c0_64 = self.const_u64(0);
            let fid = self.alloc_id();
            let p_addr = self.alloc_id();
            let p_size = self.alloc_id();
            let p_off = self.alloc_id();
            let p_val = self.alloc_id();
            let p_sink = self.alloc_id();
            let l_entry = self.alloc_id();
            let aligned_off = self.alloc_id();
            let end_off = self.alloc_id();
            let no_wrap = self.alloc_id();
            let in_sz = self.alloc_id();
            let non_null = self.alloc_id();
            let ok0 = self.alloc_id();
            let ok = self.alloc_id();
            let off64 = self.alloc_id();
            let addr_off = self.alloc_id();
            let va = self.alloc_id();
            let ptr = self.alloc_id();
            let w = &mut self.helper_funcs;
            push_inst(w, op::FUNCTION, &[void_ty, fid, Self::bda_fn_control(), fn_ty]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u64_ty, p_addr]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u32_ty, p_size]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u32_ty, p_off]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u32_ty, p_val]);
            push_inst(w, op::FUNCTION_PARAMETER, &[u64_ty, p_sink]);
            push_inst(w, op::LABEL, &[l_entry]);
            push_inst(w, op::BITWISE_AND, &[u32_ty, aligned_off, p_off, c_align]);
            push_inst(w, op::I_ADD, &[u32_ty, end_off, aligned_off, c4]);
            push_inst(w, op::U_GREATER_THAN_EQUAL, &[bool_ty, no_wrap, end_off, aligned_off]);
            push_inst(w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_sz, end_off, p_size]);
            push_inst(w, op::I_NOT_EQUAL, &[bool_ty, non_null, p_addr, c0_64]);
            push_inst(w, op::LOGICAL_AND, &[bool_ty, ok0, no_wrap, in_sz]);
            push_inst(w, op::LOGICAL_AND, &[bool_ty, ok, ok0, non_null]);
            push_inst(w, op::U_CONVERT, &[u64_ty, off64, aligned_off]);
            push_inst(w, op::I_ADD, &[u64_ty, addr_off, p_addr, off64]);
            push_inst(w, op::SELECT, &[u64_ty, va, ok, addr_off, p_sink]);
            push_inst(w, op::CONVERT_U_TO_PTR, &[ptr_u32, ptr, va]);
            push_inst(w, op::STORE, &[ptr, p_val, mem_op::ALIGNED, 4]);
            push_inst(w, op::RETURN, &[]);
            push_inst(w, op::FUNCTION_END, &[]);
            self.fn_bda_store_u32 = Some(fid);
            fid
        };
        let _ = self.emit_res(
            block,
            op::FUNCTION_CALL,
            void_ty,
            &[fn_id, addr, size_bytes, byte_off, val, sink_va],
        );
    }

    pub(in crate::emit_spirv) fn is_bda_ro_load_fn(&self, fid: SpvId) -> bool {
        self.fn_bda_load_ro_u32 == Some(fid) || self.fn_bda_load_ro_vec.contains(&Some(fid))
    }

    pub(in crate::emit_spirv) fn is_bda_store_fn(&self, fid: SpvId) -> bool {
        self.fn_bda_store_u32 == Some(fid) || self.fn_bda_store_vec.contains(&Some(fid))
    }
}
