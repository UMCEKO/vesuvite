use super::*;

impl BlockData {
    pub(super) fn new() -> Self {
        Self {
            phis: Vec::new(),
            insts: Vec::new(),
            merge: None,
            term: None,
            succs: Vec::new(),
        }
    }
}

impl SpvBuilder {
    pub fn new(exec_model: u32) -> Self {
        let mut b = Self::new_inner(
            exec_model,
            ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64,
            MEM_MODEL_VULKAN,
        );
        b.require_cap(cap::SHADER);
        b.require_cap(cap::VULKAN_MEMORY_MODEL);
        b.require_cap(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
        b.require_cap(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        b
    }

    pub fn new_logical(exec_model: u32) -> Self {
        let mut b = Self::new_inner(exec_model, ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450);
        b.require_cap(cap::SHADER);
        b
    }

    pub(super) fn new_inner(exec_model: u32, addr_model: u32, mem_model: u32) -> Self {
        Self {
            next_id: 2,
            exec_model,
            addr_model,
            mem_model,
            main_id: 1,
            caps: BTreeSet::new(),
            cap_flags: SpirvCapabilities::default(),
            exts: BTreeSet::new(),
            glsl_ext_id: None,
            exec_modes: Vec::new(),
            interfaces: Vec::new(),
            names: Vec::new(),
            annotations: Vec::new(),
            globals: Vec::new(),
            helper_funcs: Vec::new(),
            fn_bda_load_ro_u32: None,
            fn_bda_load_rw_u32: None,
            fn_bda_store_u32: None,
            fn_bda_load_ro_vec: [None; 3],
            fn_bda_load_rw_vec: [None; 3],
            fn_bda_store_vec: [None; 3],
            local_vars: Vec::new(),
            types: HashMap::new(),
            consts: HashMap::new(),
            u32_consts: HashMap::new(),
            undefs: HashMap::new(),
            blocks: HashMap::new(),
            defs: HashMap::new(),
        }
    }

    pub fn alloc_id(&mut self) -> SpvId {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn require_cap(&mut self, cap_id: u32) {
        if self.caps.insert(cap_id) {
            self.cap_flags.record_cap(cap_id);
            match cap_id {
                cap::RAY_QUERY_KHR => self.require_ext("SPV_KHR_ray_query"),
                cap::MESH_SHADING_EXT => self.require_ext("SPV_EXT_mesh_shader"),
                cap::FRAGMENT_BARYCENTRIC_KHR => {
                    self.require_ext("SPV_KHR_fragment_shader_barycentric")
                }
                cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT => {
                    self.require_ext("SPV_EXT_fragment_shader_interlock")
                }
                cap::STENCIL_EXPORT_EXT => self.require_ext("SPV_EXT_shader_stencil_export"),
                cap::INT64_IMAGE_EXT => self.require_ext("SPV_EXT_shader_image_int64"),
                _ => {}
            }
        }
    }

    pub fn require_ext(&mut self, ext: &'static str) {
        self.exts.insert(ext);
    }

    pub fn glsl_ext(&mut self) -> SpvId {
        if let Some(id) = self.glsl_ext_id {
            return id;
        }
        let id = self.alloc_id();
        self.glsl_ext_id = Some(id);
        id
    }

    pub fn add_exec_mode(&mut self, mode: u32, operands: &[u32]) {
        let entry = (mode, operands.to_vec());
        if !self.exec_modes.contains(&entry) {
            self.exec_modes.push(entry);
        }
    }

    pub fn set_exec_mode(&mut self, mode: u32, operands: &[u32]) {
        match self.exec_modes.iter_mut().find(|(m, _)| *m == mode) {
            Some(entry) => entry.1 = operands.to_vec(),
            None => self.exec_modes.push((mode, operands.to_vec())),
        }
    }

    pub fn exec_mode_operands(&self, mode: u32) -> Option<&[u32]> {
        self.exec_modes
            .iter()
            .find(|(m, _)| *m == mode)
            .map(|(_, operands)| operands.as_slice())
    }

    pub fn u32_const_value(&self, id: SpvId) -> Option<u32> {
        self.u32_consts.get(&id).copied()
    }

    pub fn is_bda_load_fn(&self, id: SpvId) -> bool {
        self.fn_bda_load_ro_u32 == Some(id)
            || self.fn_bda_load_rw_u32 == Some(id)
            || self.fn_bda_load_ro_vec.contains(&Some(id))
            || self.fn_bda_load_rw_vec.contains(&Some(id))
    }

    pub fn block_def_ty(&self, id: SpvId) -> Option<SpvId> {
        self.defs.get(&id).map(|&(_, ty)| ty)
    }

    pub fn set_def(&mut self, id: SpvId, blk: BlockId, ty: SpvId) {
        self.defs.insert(id, (blk, ty));
    }

    pub fn interfaces(&self) -> &[SpvId] {
        &self.interfaces
    }

    pub fn add_interface(&mut self, var_id: SpvId) {
        if !self.interfaces.contains(&var_id) {
            self.interfaces.push(var_id);
        }
    }

    pub fn decorate(&mut self, target: SpvId, dec_id: u32, operands: &[u32]) {
        push_inst_with_prefix(
            &mut self.annotations,
            op::DECORATE,
            &[target, dec_id],
            operands,
        );
    }

    pub fn member_decorate(
        &mut self,
        struct_ty: SpvId,
        member: u32,
        dec_id: u32,
        operands: &[u32],
    ) {
        push_inst_with_prefix(
            &mut self.annotations,
            op::MEMBER_DECORATE,
            &[struct_ty, member, dec_id],
            operands,
        );
    }

    pub fn name(&mut self, target: SpvId, name: &str) {
        let encoded = encode_str(name);
        push_inst_with_prefix(&mut self.names, op::NAME, &[target], &encoded);
    }
}
