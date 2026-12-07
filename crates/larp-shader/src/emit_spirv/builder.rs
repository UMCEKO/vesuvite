use std::collections::{BTreeSet, HashMap};

use super::types::{
    ADDR_MODEL_LOGICAL, ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, BlockId, MEM_MODEL_GLSL450,
    MEM_MODEL_VULKAN, SPIRV_GENERATOR_MAGIC, SPIRV_MAGIC, SPIRV_VERSION_1_6, ScalarTy,
    SpirvCapabilities, SpvId, TypeKey, cap, dec, dim, img_fmt, loop_ctrl, mem_op, op, sel_ctrl,
    storage,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    U32(u32),
    I32(i32),
    U64(u64),
    F32(u32),
    F64(u64),
    Composite(SpvId, Vec<SpvId>),
}

pub(super) struct PhiNode {
    pub(super) id: SpvId,
    pub(super) res_ty: SpvId,
    pub(super) incoming: Vec<(SpvId, BlockId)>,
}

pub(super) struct BlockData {
    pub(super) phis: Vec<PhiNode>,
    pub(super) insts: Vec<u32>,
    pub(super) merge: Option<Vec<u32>>,
    pub(super) term: Option<Vec<u32>>,
    pub(super) succs: Vec<BlockId>,
}

impl BlockData {
    fn new() -> Self {
        Self {
            phis: Vec::new(),
            insts: Vec::new(),
            merge: None,
            term: None,
            succs: Vec::new(),
        }
    }
}

pub struct SpvBuilder {
    pub(super) next_id: SpvId,
    exec_model: u32,
    addr_model: u32,
    mem_model: u32,
    main_id: SpvId,
    caps: BTreeSet<u32>,
    cap_flags: SpirvCapabilities,
    exts: BTreeSet<&'static str>,
    pub(super) glsl_ext_id: Option<SpvId>,
    exec_modes: Vec<(u32, Vec<u32>)>,
    interfaces: Vec<SpvId>,
    pub(super) names: Vec<u32>,
    pub(super) annotations: Vec<u32>,
    pub(super) globals: Vec<u32>,
    pub(super) helper_funcs: Vec<u32>,
    pub(super) fn_bda_load_ro_u32: Option<SpvId>,
    pub(super) fn_bda_load_rw_u32: Option<SpvId>,
    pub(super) fn_bda_store_u32: Option<SpvId>,
    pub(super) fn_bda_load_ro_vec: [Option<SpvId>; 3],
    pub(super) fn_bda_load_rw_vec: [Option<SpvId>; 3],
    pub(super) fn_bda_store_vec: [Option<SpvId>; 3],
    pub(super) local_vars: Vec<u32>,
    types: HashMap<TypeKey, SpvId>,
    consts: HashMap<ConstKey, SpvId>,
    u32_consts: HashMap<SpvId, u32>,
    undefs: HashMap<SpvId, SpvId>,
    pub(super) blocks: HashMap<BlockId, BlockData>,
    defs: HashMap<SpvId, (BlockId, SpvId)>,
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

    fn new_inner(exec_model: u32, addr_model: u32, mem_model: u32) -> Self {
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

    pub fn ty(&mut self, key: TypeKey) -> SpvId {
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = match &key {
            TypeKey::Scalar(s) => {
                let id = self.alloc_id();
                match s {
                    ScalarTy::Void => push_inst(&mut self.globals, op::TYPE_VOID, &[id]),
                    ScalarTy::Bool => push_inst(&mut self.globals, op::TYPE_BOOL, &[id]),
                    ScalarTy::I8 => {
                        self.require_cap(cap::INT8);
                        push_inst(&mut self.globals, op::TYPE_INT, &[id, 8, 1]);
                    }
                    ScalarTy::U8 => {
                        self.require_cap(cap::INT8);
                        push_inst(&mut self.globals, op::TYPE_INT, &[id, 8, 0]);
                    }
                    ScalarTy::I16 => {
                        self.require_cap(cap::INT16);
                        push_inst(&mut self.globals, op::TYPE_INT, &[id, 16, 1]);
                    }
                    ScalarTy::U16 => {
                        self.require_cap(cap::INT16);
                        push_inst(&mut self.globals, op::TYPE_INT, &[id, 16, 0]);
                    }
                    ScalarTy::I32 => push_inst(&mut self.globals, op::TYPE_INT, &[id, 32, 1]),
                    ScalarTy::U32 => push_inst(&mut self.globals, op::TYPE_INT, &[id, 32, 0]),
                    ScalarTy::I64 => {
                        self.require_cap(cap::INT64);
                        push_inst(&mut self.globals, op::TYPE_INT, &[id, 64, 1]);
                    }
                    ScalarTy::U64 => {
                        self.require_cap(cap::INT64);
                        push_inst(&mut self.globals, op::TYPE_INT, &[id, 64, 0]);
                    }
                    ScalarTy::F16 => {
                        self.require_cap(cap::FLOAT16);
                        push_inst(&mut self.globals, op::TYPE_FLOAT, &[id, 16]);
                    }
                    ScalarTy::F32 => push_inst(&mut self.globals, op::TYPE_FLOAT, &[id, 32]),
                    ScalarTy::F64 => {
                        self.require_cap(cap::FLOAT64);
                        push_inst(&mut self.globals, op::TYPE_FLOAT, &[id, 64]);
                    }
                }
                id
            }
            TypeKey::Vec(s, n) => {
                let elem = self.ty(TypeKey::Scalar(*s));
                let id = self.alloc_id();
                push_inst(
                    &mut self.globals,
                    op::TYPE_VECTOR,
                    &[id, elem, u32::from(*n)],
                );
                id
            }
            TypeKey::Array(elem, len) => {
                let len_id = self.const_u32(*len);
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_ARRAY, &[id, *elem, len_id]);
                id
            }
            TypeKey::ArrayStrided(elem, len, stride) => {
                let len_id = self.const_u32(*len);
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_ARRAY, &[id, *elem, len_id]);
                self.decorate(id, dec::ARRAY_STRIDE, &[*stride]);
                id
            }
            TypeKey::RuntimeArray { elem, stride } => {
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_RUNTIME_ARRAY, &[id, *elem]);
                if let Some(s) = *stride {
                    self.decorate(id, dec::ARRAY_STRIDE, &[s]);
                }
                id
            }
            TypeKey::Struct {
                fields,
                block,
                offsets,
            } => {
                let id = self.alloc_id();
                push_inst_with_prefix(&mut self.globals, op::TYPE_STRUCT, &[id], fields);
                if *block {
                    self.decorate(id, dec::BLOCK, &[]);
                }
                for (i, &off) in offsets.iter().enumerate() {
                    self.member_decorate(id, i as u32, dec::OFFSET, &[off]);
                }
                id
            }
            TypeKey::Pointer {
                storage: st,
                pointee,
                aliased: _,
            } => {
                if *st == storage::PHYSICAL_STORAGE_BUFFER {
                    self.require_cap(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
                }
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_POINTER, &[id, *st, *pointee]);
                id
            }
            TypeKey::Function { ret, params } => {
                let id = self.alloc_id();
                push_inst_with_prefix(&mut self.globals, op::TYPE_FUNCTION, &[id, *ret], params);
                id
            }
            TypeKey::Image(k) => {
                let sampled_ty = self.ty(TypeKey::Scalar(k.sampled_ty));
                match k.dim {
                    dim::DIM_1D if k.sampled == 1 => self.require_cap(cap::SAMPLED_1D),
                    dim::DIM_1D if k.sampled == 2 => self.require_cap(cap::IMAGE_1D),
                    dim::CUBE if k.arrayed && k.sampled == 1 => {
                        self.require_cap(cap::SAMPLED_CUBE_ARRAY)
                    }
                    dim::CUBE if k.arrayed && k.sampled == 2 => {
                        self.require_cap(cap::IMAGE_CUBE_ARRAY)
                    }
                    dim::BUFFER if k.sampled == 1 => self.require_cap(cap::SAMPLED_BUFFER),
                    dim::BUFFER if k.sampled == 2 => self.require_cap(cap::IMAGE_BUFFER),
                    _ => {}
                }
                if k.ms && k.arrayed {
                    self.require_cap(cap::IMAGE_MS_ARRAY);
                }
                if k.ms && k.sampled == 2 {
                    self.require_cap(cap::STORAGE_IMAGE_MULTISAMPLE);
                }
                if k.sampled == 2 && matches!(k.format, img_fmt::R64UI | img_fmt::R64I) {
                    self.require_cap(cap::INT64_IMAGE_EXT);
                }
                let id = self.alloc_id();
                push_inst(
                    &mut self.globals,
                    op::TYPE_IMAGE,
                    &[
                        id,
                        sampled_ty,
                        k.dim,
                        k.depth,
                        u32::from(k.arrayed),
                        u32::from(k.ms),
                        k.sampled,
                        k.format,
                    ],
                );
                id
            }
            TypeKey::Sampler => {
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_SAMPLER, &[id]);
                id
            }
            TypeKey::SampledImage(img_ty) => {
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_SAMPLED_IMAGE, &[id, *img_ty]);
                id
            }
            TypeKey::AccelerationStructure => {
                self.require_cap(cap::RAY_QUERY_KHR);
                let id = self.alloc_id();
                push_inst(
                    &mut self.globals,
                    op::TYPE_ACCELERATION_STRUCTURE_KHR,
                    &[id],
                );
                id
            }
            TypeKey::RayQuery => {
                self.require_cap(cap::RAY_QUERY_KHR);
                let id = self.alloc_id();
                push_inst(&mut self.globals, op::TYPE_RAY_QUERY_KHR, &[id]);
                id
            }
        };
        self.types.insert(key, id);
        id
    }

    pub fn ty_void(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::Void))
    }

    pub fn ty_bool(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::Bool))
    }

    pub fn ty_u32(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::U32))
    }

    pub fn ty_i32(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::I32))
    }

    pub fn ty_u64(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::U64))
    }

    pub fn ty_f32(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::F32))
    }

    pub fn ty_f64(&mut self) -> SpvId {
        self.ty(TypeKey::Scalar(ScalarTy::F64))
    }

    pub fn ty_vec(&mut self, s: ScalarTy, n: u8) -> SpvId {
        self.ty(TypeKey::Vec(s, n))
    }

    pub fn ty_ptr(&mut self, storage_class: u32, pointee: SpvId) -> SpvId {
        self.ty(TypeKey::Pointer {
            storage: storage_class,
            pointee,
            aliased: false,
        })
    }

    pub fn ty_psb_ptr(&mut self, pointee: SpvId, aliased: bool) -> SpvId {
        self.ty(TypeKey::Pointer {
            storage: storage::PHYSICAL_STORAGE_BUFFER,
            pointee,
            aliased,
        })
    }

    pub fn const_bool(&mut self, v: bool) -> SpvId {
        let key = ConstKey::Bool(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_bool();
        let id = self.alloc_id();
        let opc = if v {
            op::CONSTANT_TRUE
        } else {
            op::CONSTANT_FALSE
        };
        push_inst(&mut self.globals, opc, &[ty, id]);
        self.consts.insert(key, id);
        id
    }

    pub fn const_u32(&mut self, v: u32) -> SpvId {
        let key = ConstKey::U32(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_u32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::CONSTANT, &[ty, id, v]);
        self.consts.insert(key, id);
        self.u32_consts.insert(id, v);
        id
    }

    pub fn const_i32(&mut self, v: i32) -> SpvId {
        let key = ConstKey::I32(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_i32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::CONSTANT, &[ty, id, v as u32]);
        self.consts.insert(key, id);
        self.u32_consts.insert(id, v as u32);
        id
    }

    pub fn const_u64(&mut self, v: u64) -> SpvId {
        let key = ConstKey::U64(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_u64();
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::CONSTANT,
            &[ty, id, v as u32, (v >> 32) as u32],
        );
        self.consts.insert(key, id);
        id
    }

    pub fn const_f32(&mut self, bits: u32) -> SpvId {
        let key = ConstKey::F32(bits);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_f32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::CONSTANT, &[ty, id, bits]);
        self.consts.insert(key, id);
        id
    }

    pub fn const_f64(&mut self, bits: u64) -> SpvId {
        let key = ConstKey::F64(bits);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_f64();
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.consts.insert(key, id);
        id
    }

    pub fn const_u32_value(&self, id: SpvId) -> Option<u32> {
        self.u32_consts.get(&id).copied()
    }

    pub fn const_composite(&mut self, ty: SpvId, elems: &[SpvId]) -> SpvId {
        let key = ConstKey::Composite(ty, elems.to_vec());
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst_with_prefix(&mut self.globals, op::CONSTANT_COMPOSITE, &[ty, id], elems);
        self.consts.insert(key, id);
        id
    }

    pub fn undef(&mut self, ty: SpvId) -> SpvId {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::UNDEF, &[ty, id]);
        self.undefs.insert(ty, id);
        id
    }

    pub fn add_global_var(&mut self, ptr_ty: SpvId, storage_class: u32) -> SpvId {
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::VARIABLE,
            &[ptr_ty, id, storage_class],
        );
        self.add_interface(id);
        id
    }

    pub(super) fn add_private_var_init(&mut self, ptr_ty: SpvId, init: SpvId) -> SpvId {
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::VARIABLE,
            &[ptr_ty, id, storage::PRIVATE, init],
        );
        self.add_interface(id);
        id
    }

    pub fn add_local_var(&mut self, ptr_ty: SpvId) -> SpvId {
        let id = self.alloc_id();
        push_inst(
            &mut self.local_vars,
            op::VARIABLE,
            &[ptr_ty, id, storage::FUNCTION],
        );
        id
    }

    pub fn new_block(&mut self) -> BlockId {
        let id = self.alloc_id();
        self.blocks.insert(id, BlockData::new());
        id
    }

    pub fn emit(&mut self, block: BlockId, opcode: u16, words: &[u32]) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        push_inst(&mut b.insts, opcode, words);
    }

    pub fn emit_res(&mut self, block: BlockId, opcode: u16, res_ty: SpvId, args: &[u32]) -> SpvId {
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        push_inst_with_prefix(&mut b.insts, opcode, &[res_ty, id], args);
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn emit_res_front(
        &mut self,
        block: BlockId,
        opcode: u16,
        res_ty: SpvId,
        args: &[u32],
    ) -> SpvId {
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut inst = Vec::with_capacity(3 + args.len());
        push_inst_with_prefix(&mut inst, opcode, &[res_ty, id], args);
        b.insts.splice(0..0, inst);
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn emit_glsl(
        &mut self,
        block: BlockId,
        ext_op: u32,
        res_ty: SpvId,
        args: &[SpvId],
    ) -> SpvId {
        let ext = self.glsl_ext();
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        push_inst_with_prefix(&mut b.insts, op::EXT_INST, &[res_ty, id, ext, ext_op], args);
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn emit_phi(&mut self, block: BlockId, res_ty: SpvId) -> SpvId {
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        b.phis.push(PhiNode {
            id,
            res_ty,
            incoming: Vec::new(),
        });
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn set_phi_operands(
        &mut self,
        block: BlockId,
        phi_id: SpvId,
        incoming: &[(SpvId, BlockId)],
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let phi = b
            .phis
            .iter_mut()
            .find(|p| p.id == phi_id)
            .expect("unknown SPIR-V phi");
        phi.incoming.clear();
        phi.incoming.extend_from_slice(incoming);
    }

    pub fn terminate_branch(&mut self, block: BlockId, target: BlockId) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut w = Vec::with_capacity(2);
        push_inst(&mut w, op::BRANCH, &[target]);
        b.term = Some(w);
        b.succs.clear();
        b.succs.push(target);
    }

    pub fn terminate_cond_branch(&mut self, block: BlockId, cond: SpvId, t: BlockId, f: BlockId) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut w = Vec::with_capacity(4);
        push_inst(&mut w, op::BRANCH_CONDITIONAL, &[cond, t, f]);
        b.term = Some(w);
        b.succs.clear();
        b.succs.push(t);
        if f != t {
            b.succs.push(f);
        }
    }

    pub fn terminate_selection(
        &mut self,
        block: BlockId,
        cond: SpvId,
        t: BlockId,
        f: BlockId,
        merge: BlockId,
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut m = Vec::with_capacity(3);
        push_inst(&mut m, op::SELECTION_MERGE, &[merge, sel_ctrl::NONE]);
        b.merge = Some(m);
        let mut w = Vec::with_capacity(4);
        push_inst(&mut w, op::BRANCH_CONDITIONAL, &[cond, t, f]);
        b.term = Some(w);
        b.succs.clear();
        b.succs.push(t);
        if f != t {
            b.succs.push(f);
        }
    }

    pub fn terminate_loop_branch(
        &mut self,
        block: BlockId,
        merge: BlockId,
        cont: BlockId,
        cond: Option<(SpvId, BlockId, BlockId)>,
        target: Option<BlockId>,
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut m = Vec::with_capacity(4);
        push_inst(&mut m, op::LOOP_MERGE, &[merge, cont, loop_ctrl::NONE]);
        b.merge = Some(m);
        b.succs.clear();
        if let Some((c, t, f)) = cond {
            let mut w = Vec::with_capacity(4);
            push_inst(&mut w, op::BRANCH_CONDITIONAL, &[c, t, f]);
            b.term = Some(w);
            b.succs.push(t);
            if f != t {
                b.succs.push(f);
            }
        } else if let Some(t) = target {
            let mut w = Vec::with_capacity(2);
            push_inst(&mut w, op::BRANCH, &[t]);
            b.term = Some(w);
            b.succs.push(t);
        }
    }

    pub fn terminate_switch(
        &mut self,
        block: BlockId,
        selector: SpvId,
        default: BlockId,
        targets: &[(u32, BlockId)],
        merge: BlockId,
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut m = Vec::with_capacity(3);
        push_inst(&mut m, op::SELECTION_MERGE, &[merge, sel_ctrl::NONE]);
        b.merge = Some(m);
        let mut ops = Vec::with_capacity(2 + targets.len() * 2);
        ops.push(selector);
        ops.push(default);
        b.succs.clear();
        b.succs.push(default);
        for &(val, lbl) in targets {
            ops.push(val);
            ops.push(lbl);
            if !b.succs.contains(&lbl) {
                b.succs.push(lbl);
            }
        }
        let mut w = Vec::with_capacity(1 + ops.len());
        push_inst(&mut w, op::SWITCH, &ops);
        b.term = Some(w);
    }

    pub fn terminate_return(&mut self, block: BlockId) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut w = Vec::with_capacity(1);
        push_inst(&mut w, op::RETURN, &[]);
        b.term = Some(w);
        b.succs.clear();
    }

    pub fn block_is_terminated(&self, block: BlockId) -> bool {
        self.blocks.get(&block).is_some_and(|b| b.term.is_some())
    }

    pub fn block_successors(&self, block: BlockId) -> &[BlockId] {
        self.blocks.get(&block).map_or(&[], |b| b.succs.as_slice())
    }

    pub fn block_merge_targets(&self, block: BlockId) -> Option<(BlockId, Option<BlockId>)> {
        let m = self.blocks.get(&block)?.merge.as_ref()?;
        let opc = (m[0] & 0xFFFF) as u16;
        match opc {
            op::SELECTION_MERGE if m.len() >= 2 => Some((m[1], None)),
            op::LOOP_MERGE if m.len() >= 3 => Some((m[1], Some(m[2]))),
            _ => None,
        }
    }

    pub fn demote_non_dominated_ssa(&mut self, block_order: &[BlockId]) {
        let m = block_order.len();
        if m == 0 {
            return;
        }
        let mut pos: HashMap<BlockId, usize> = HashMap::with_capacity(m);
        for (i, &blk) in block_order.iter().enumerate() {
            pos.insert(blk, i);
        }
        let mut preds = vec![Vec::new(); m];
        for (i, &blk) in block_order.iter().enumerate() {
            if let Some(b) = self.blocks.get(&blk) {
                for &s in &b.succs {
                    if let Some(&si) = pos.get(&s) {
                        preds[si].push(i);
                    }
                }
            }
        }
        let mut idom = vec![None; m];
        idom[0] = Some(0);
        let mut changed = true;
        while changed {
            changed = false;
            for u in 1..m {
                let mut new_idom = None;
                for &p in &preds[u] {
                    if idom[p].is_none() {
                        continue;
                    }
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(mut cur) => {
                            let mut a = p;
                            while a != cur {
                                while a > cur {
                                    a = idom[a].expect("idom");
                                }
                                while cur > a {
                                    cur = idom[cur].expect("idom");
                                }
                            }
                            a
                        }
                    });
                }
                if new_idom.is_some() && idom[u] != new_idom {
                    idom[u] = new_idom;
                    changed = true;
                }
            }
        }
        let dom = |a: usize, mut b: usize| -> bool {
            if a == b {
                return true;
            }
            while let Some(p) = idom[b] {
                if p == a {
                    return true;
                }
                if p == b {
                    break;
                }
                b = p;
            }
            false
        };

        let mut need_spill: Vec<(SpvId, SpvId)> = Vec::new();
        let mut spill_seen: HashMap<SpvId, bool> = HashMap::new();
        let mut has_dead_def_use = false;
        let mut check_use = |op_id: SpvId, use_idx: usize| {
            if let Some(&(def_blk, ty)) = self.defs.get(&op_id) {
                match pos.get(&def_blk) {
                    Some(&def_idx) => {
                        if !dom(def_idx, use_idx) && spill_seen.insert(op_id, true).is_none() {
                            need_spill.push((op_id, ty));
                        }
                    }
                    None => has_dead_def_use = true,
                }
            }
        };

        for (u, &blk) in block_order.iter().enumerate() {
            let Some(b) = self.blocks.get(&blk) else {
                continue;
            };
            for phi in &b.phis {
                for &(val, pred_blk) in &phi.incoming {
                    if let Some(&pi) = pos.get(&pred_blk) {
                        check_use(val, pi);
                    }
                }
            }
            let mut off = 0;
            while off < b.insts.len() {
                let w0 = b.insts[off];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || off + len > b.insts.len() {
                    break;
                }
                for_each_id_operand(opc, len, |k| check_use(b.insts[off + k], u));
                off += len;
            }
            if let Some(term) = &b.term
                && !term.is_empty()
            {
                let opc = (term[0] & 0xFFFF) as u16;
                if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE)
                    && term.len() > 1
                {
                    check_use(term[1], u);
                }
            }
        }

        if need_spill.is_empty() && !has_dead_def_use {
            return;
        }

        let mut var_for: HashMap<SpvId, (SpvId, SpvId)> = HashMap::with_capacity(need_spill.len());
        for (val, ty) in need_spill {
            let ptr_ty = self.ty_ptr(storage::FUNCTION, ty);
            let var = self.add_local_var(ptr_ty);
            var_for.insert(val, (var, ty));
        }

        let mut dead_undefs: HashMap<SpvId, SpvId> = HashMap::new();
        let mut get_undef = |this: &mut Self, ty: SpvId| -> SpvId {
            *dead_undefs.entry(ty).or_insert_with(|| this.undef(ty))
        };

        for &blk in block_order {
            let Some(b) = self.blocks.get_mut(&blk) else {
                continue;
            };
            let mut phi_stores = Vec::new();
            for phi in &b.phis {
                if let Some(&(var, _)) = var_for.get(&phi.id) {
                    push_inst(&mut phi_stores, op::STORE, &[var, phi.id]);
                }
            }
            let mut new_insts = Vec::with_capacity(phi_stores.len() + b.insts.len());
            new_insts.extend_from_slice(&phi_stores);
            let mut off = 0;
            while off < b.insts.len() {
                let w0 = b.insts[off];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || off + len > b.insts.len() {
                    break;
                }
                new_insts.extend_from_slice(&b.insts[off..off + len]);
                if !is_void_op(opc) && len >= 3 {
                    let res_id = b.insts[off + 2];
                    if let Some(&(var, _)) = var_for.get(&res_id)
                        && self.defs.get(&res_id).is_some_and(|&(db, _)| db == blk)
                    {
                        push_inst(&mut new_insts, op::STORE, &[var, res_id]);
                    }
                }
                off += len;
            }
            b.insts = new_insts;
        }

        let mut pred_end_loads: HashMap<BlockId, Vec<u32>> = HashMap::new();
        for (u, &blk) in block_order.iter().enumerate() {
            let mut loaded: HashMap<SpvId, SpvId> = HashMap::new();
            let mut loads: Vec<u32> = Vec::new();

            let mut insts = std::mem::take(&mut self.blocks.get_mut(&blk).expect("blk").insts);
            let mut off = 0;
            while off < insts.len() {
                let w0 = insts[off];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || off + len > insts.len() {
                    break;
                }
                for_each_id_operand(opc, len, |k| {
                    let op_id = insts[off + k];
                    if let Some(&(def_blk, ty)) = self.defs.get(&op_id) {
                        match pos.get(&def_blk) {
                            Some(&def_idx) if !dom(def_idx, u) => {
                                if let Some(&(var, vty)) = var_for.get(&op_id) {
                                    let lid = *loaded.entry(op_id).or_insert_with(|| {
                                        let id = self.alloc_id();
                                        push_inst(&mut loads, op::LOAD, &[vty, id, var]);
                                        id
                                    });
                                    insts[off + k] = lid;
                                }
                            }
                            None => insts[off + k] = get_undef(self, ty),
                            _ => {}
                        }
                    }
                });
                off += len;
            }

            let mut term = self.blocks.get_mut(&blk).expect("blk").term.take();
            if let Some(ref mut t) = term
                && !t.is_empty()
            {
                let opc = (t[0] & 0xFFFF) as u16;
                if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE)
                    && t.len() > 1
                {
                    let op_id = t[1];
                    if let Some(&(def_blk, ty)) = self.defs.get(&op_id) {
                        match pos.get(&def_blk) {
                            Some(&def_idx) if !dom(def_idx, u) => {
                                if let Some(&(var, vty)) = var_for.get(&op_id) {
                                    let lid = *loaded.entry(op_id).or_insert_with(|| {
                                        let id = self.alloc_id();
                                        push_inst(&mut loads, op::LOAD, &[vty, id, var]);
                                        id
                                    });
                                    t[1] = lid;
                                }
                            }
                            None => t[1] = get_undef(self, ty),
                            _ => {}
                        }
                    }
                }
            }

            let mut phis = std::mem::take(&mut self.blocks.get_mut(&blk).expect("blk").phis);
            for phi in &mut phis {
                for (val, pred_blk) in &mut phi.incoming {
                    let Some(&pi) = pos.get(pred_blk) else {
                        continue;
                    };
                    if let Some(&(def_blk, ty)) = self.defs.get(val) {
                        match pos.get(&def_blk) {
                            Some(&def_idx) if !dom(def_idx, pi) => {
                                if let Some(&(var, vty)) = var_for.get(val) {
                                    let lid = self.alloc_id();
                                    push_inst(
                                        pred_end_loads.entry(*pred_blk).or_default(),
                                        op::LOAD,
                                        &[vty, lid, var],
                                    );
                                    *val = lid;
                                }
                            }
                            None => *val = get_undef(self, ty),
                            _ => {}
                        }
                    }
                }
            }

            let b = self.blocks.get_mut(&blk).expect("blk");
            if !loads.is_empty() {
                loads.extend_from_slice(&insts);
                b.insts = loads;
            } else {
                b.insts = insts;
            }
            b.term = term;
            b.phis = phis;
        }

        for (pred_blk, extra) in pred_end_loads {
            if let Some(b) = self.blocks.get_mut(&pred_blk) {
                b.insts.extend_from_slice(&extra);
            }
        }
    }

    fn bda_fn_control() -> u32 {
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

    pub(super) fn is_bda_ro_load_fn(&self, fid: SpvId) -> bool {
        self.fn_bda_load_ro_u32 == Some(fid) || self.fn_bda_load_ro_vec.contains(&Some(fid))
    }

    pub(super) fn is_bda_store_fn(&self, fid: SpvId) -> bool {
        self.fn_bda_store_u32 == Some(fid) || self.fn_bda_store_vec.contains(&Some(fid))
    }

    pub fn call_bda_load_vec(
        &mut self,
        block: BlockId,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        zero_va: SpvId,
        read_only: bool,
        count: u32,
    ) -> SpvId {
        debug_assert!(matches!(count, 2..=4));
        let idx = (count - 2) as usize;
        let vec_ty = self.ty_vec(ScalarTy::U32, count as u8);
        let slot = if read_only {
            self.fn_bda_load_ro_vec[idx]
        } else {
            self.fn_bda_load_rw_vec[idx]
        };
        let fn_id = if let Some(id) = slot {
            id
        } else {
            let u32_ty = self.ty_u32();
            let u64_ty = self.ty_u64();
            let bool_ty = self.ty_bool();
            let ptr_u32 = self.ty_psb_ptr(u32_ty, true);
            let ptr_vec = if count != 3 {
                Some(self.ty_psb_ptr(vec_ty, true))
            } else {
                None
            };
            let fn_ty = self.ty(TypeKey::Function {
                ret: vec_ty,
                params: vec![u64_ty, u32_ty, u32_ty, u64_ty],
            });
            let c_align = self.const_u32(!3u32);
            let c_bytes = self.const_u32(4 * count);
            let c4 = self.const_u32(4);
            let c_offs: [SpvId; 4] = [
                self.const_u32(0),
                c4,
                self.const_u32(8),
                self.const_u32(12),
            ];
            let c4_64 = self.const_u64(4);
            let c8_64 = self.const_u64(8);
            let c0_64 = self.const_u64(0);
            let fid = self.alloc_id();
            let p_addr = self.alloc_id();
            let p_size = self.alloc_id();
            let p_off = self.alloc_id();
            let p_zero = self.alloc_id();
            let l_entry = self.alloc_id();
            let l_fast = self.alloc_id();
            let l_slow = self.alloc_id();
            let l_merge = self.alloc_id();
            let aligned_off = self.alloc_id();
            let end_all = self.alloc_id();
            let no_wrap = self.alloc_id();
            let in_sz_all = self.alloc_id();
            let non_null = self.alloc_id();
            let ok0 = self.alloc_id();
            let all_ok = self.alloc_id();
            let mut w = Vec::new();
            push_inst(&mut w, op::FUNCTION, &[vec_ty, fid, Self::bda_fn_control(), fn_ty]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_addr]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_size]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_off]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_zero]);
            push_inst(&mut w, op::LABEL, &[l_entry]);
            push_inst(&mut w, op::BITWISE_AND, &[u32_ty, aligned_off, p_off, c_align]);
            push_inst(&mut w, op::I_ADD, &[u32_ty, end_all, aligned_off, c_bytes]);
            push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, no_wrap, end_all, aligned_off]);
            push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_sz_all, end_all, p_size]);
            push_inst(&mut w, op::I_NOT_EQUAL, &[bool_ty, non_null, p_addr, c0_64]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok0, no_wrap, in_sz_all]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, all_ok, ok0, non_null]);
            push_inst(&mut w, op::SELECTION_MERGE, &[l_merge, sel_ctrl::NONE]);
            push_inst(&mut w, op::BRANCH_CONDITIONAL, &[all_ok, l_fast, l_slow]);
            push_inst(&mut w, op::LABEL, &[l_fast]);
            let off64_fast = self.alloc_id();
            let va_fast = self.alloc_id();
            push_inst(&mut w, op::U_CONVERT, &[u64_ty, off64_fast, aligned_off]);
            push_inst(&mut w, op::I_ADD, &[u64_ty, va_fast, p_addr, off64_fast]);
            let vec_fast = if let Some(pv_ty) = ptr_vec {
                let ptr_v = self.alloc_id();
                let loaded_v = self.alloc_id();
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[pv_ty, ptr_v, va_fast]);
                push_inst(&mut w, op::LOAD, &[vec_ty, loaded_v, ptr_v, mem_op::ALIGNED, 4]);
                loaded_v
            } else {
                let p0 = self.alloc_id();
                let v0 = self.alloc_id();
                let va1 = self.alloc_id();
                let p1 = self.alloc_id();
                let v1 = self.alloc_id();
                let va2 = self.alloc_id();
                let p2 = self.alloc_id();
                let v2 = self.alloc_id();
                let cons = self.alloc_id();
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p0, va_fast]);
                push_inst(&mut w, op::LOAD, &[u32_ty, v0, p0, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va1, va_fast, c4_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p1, va1]);
                push_inst(&mut w, op::LOAD, &[u32_ty, v1, p1, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va2, va_fast, c8_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p2, va2]);
                push_inst(&mut w, op::LOAD, &[u32_ty, v2, p2, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::COMPOSITE_CONSTRUCT, &[vec_ty, cons, v0, v1, v2]);
                cons
            };
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_slow]);
            let mut slow_vals = Vec::with_capacity(count as usize);
            for k in 0..count as usize {
                let (off_k, ok_k) = if k == 0 {
                    let end_k = self.alloc_id();
                    let nw_k = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, aligned_off, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw_k, end_k, aligned_off]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw_k, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_a, non_null]);
                    (aligned_off, ok_f)
                } else {
                    let off_k = self.alloc_id();
                    let nw1 = self.alloc_id();
                    let end_k = self.alloc_id();
                    let nw2 = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_b = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, off_k, aligned_off, c_offs[k]]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw1, off_k, aligned_off]);
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, off_k, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw2, end_k, off_k]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw1, nw2]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_b, ok_a, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_b, non_null]);
                    (off_k, ok_f)
                };
                let off_k64 = self.alloc_id();
                let addr_k = self.alloc_id();
                let va_k = self.alloc_id();
                let ptr_k = self.alloc_id();
                let val_k = self.alloc_id();
                push_inst(&mut w, op::U_CONVERT, &[u64_ty, off_k64, off_k]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, addr_k, p_addr, off_k64]);
                push_inst(&mut w, op::SELECT, &[u64_ty, va_k, ok_k, addr_k, p_zero]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, ptr_k, va_k]);
                push_inst(&mut w, op::LOAD, &[u32_ty, val_k, ptr_k, mem_op::ALIGNED, 4]);
                slow_vals.push(val_k);
            }
            let vec_slow = self.alloc_id();
            push_inst_with_prefix(
                &mut w,
                op::COMPOSITE_CONSTRUCT,
                &[vec_ty, vec_slow],
                &slow_vals,
            );
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_merge]);
            let res_id = self.alloc_id();
            push_inst(&mut w, op::PHI, &[vec_ty, res_id, vec_fast, l_fast, vec_slow, l_slow]);
            push_inst(&mut w, op::RETURN_VALUE, &[res_id]);
            push_inst(&mut w, op::FUNCTION_END, &[]);
            self.helper_funcs.extend_from_slice(&w);
            if read_only {
                self.fn_bda_load_ro_vec[idx] = Some(fid);
            } else {
                self.fn_bda_load_rw_vec[idx] = Some(fid);
            }
            fid
        };
        self.emit_res(
            block,
            op::FUNCTION_CALL,
            vec_ty,
            &[fn_id, addr, size_bytes, byte_off, zero_va],
        )
    }

    pub fn call_bda_store_vec(
        &mut self,
        block: BlockId,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val_vec: SpvId,
        sink_va: SpvId,
        count: u32,
    ) {
        debug_assert!(matches!(count, 2..=4));
        let idx = (count - 2) as usize;
        let void_ty = self.ty_void();
        let fn_id = if let Some(id) = self.fn_bda_store_vec[idx] {
            id
        } else {
            let u32_ty = self.ty_u32();
            let u64_ty = self.ty_u64();
            let bool_ty = self.ty_bool();
            let vec_ty = self.ty_vec(ScalarTy::U32, count as u8);
            let ptr_u32 = self.ty_psb_ptr(u32_ty, true);
            let ptr_vec = if count != 3 {
                Some(self.ty_psb_ptr(vec_ty, true))
            } else {
                None
            };
            let fn_ty = self.ty(TypeKey::Function {
                ret: void_ty,
                params: vec![u64_ty, u32_ty, u32_ty, vec_ty, u64_ty],
            });
            let c_align = self.const_u32(!3u32);
            let c_bytes = self.const_u32(4 * count);
            let c4 = self.const_u32(4);
            let c_offs: [SpvId; 4] = [
                self.const_u32(0),
                c4,
                self.const_u32(8),
                self.const_u32(12),
            ];
            let c4_64 = self.const_u64(4);
            let c8_64 = self.const_u64(8);
            let c0_64 = self.const_u64(0);
            let fid = self.alloc_id();
            let p_addr = self.alloc_id();
            let p_size = self.alloc_id();
            let p_off = self.alloc_id();
            let p_val = self.alloc_id();
            let p_sink = self.alloc_id();
            let l_entry = self.alloc_id();
            let l_fast = self.alloc_id();
            let l_slow = self.alloc_id();
            let l_merge = self.alloc_id();
            let aligned_off = self.alloc_id();
            let end_all = self.alloc_id();
            let no_wrap = self.alloc_id();
            let in_sz_all = self.alloc_id();
            let non_null = self.alloc_id();
            let ok0 = self.alloc_id();
            let all_ok = self.alloc_id();
            let mut w = Vec::new();
            push_inst(&mut w, op::FUNCTION, &[void_ty, fid, Self::bda_fn_control(), fn_ty]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_addr]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_size]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_off]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[vec_ty, p_val]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_sink]);
            push_inst(&mut w, op::LABEL, &[l_entry]);
            push_inst(&mut w, op::BITWISE_AND, &[u32_ty, aligned_off, p_off, c_align]);
            push_inst(&mut w, op::I_ADD, &[u32_ty, end_all, aligned_off, c_bytes]);
            push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, no_wrap, end_all, aligned_off]);
            push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_sz_all, end_all, p_size]);
            push_inst(&mut w, op::I_NOT_EQUAL, &[bool_ty, non_null, p_addr, c0_64]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok0, no_wrap, in_sz_all]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, all_ok, ok0, non_null]);
            push_inst(&mut w, op::SELECTION_MERGE, &[l_merge, sel_ctrl::NONE]);
            push_inst(&mut w, op::BRANCH_CONDITIONAL, &[all_ok, l_fast, l_slow]);
            push_inst(&mut w, op::LABEL, &[l_fast]);
            let off64_fast = self.alloc_id();
            let va_fast = self.alloc_id();
            push_inst(&mut w, op::U_CONVERT, &[u64_ty, off64_fast, aligned_off]);
            push_inst(&mut w, op::I_ADD, &[u64_ty, va_fast, p_addr, off64_fast]);
            if let Some(pv_ty) = ptr_vec {
                let ptr_v = self.alloc_id();
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[pv_ty, ptr_v, va_fast]);
                push_inst(&mut w, op::STORE, &[ptr_v, p_val, mem_op::ALIGNED, 4]);
            } else {
                let e0 = self.alloc_id();
                let e1 = self.alloc_id();
                let e2 = self.alloc_id();
                let p0 = self.alloc_id();
                let va1 = self.alloc_id();
                let p1 = self.alloc_id();
                let va2 = self.alloc_id();
                let p2 = self.alloc_id();
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, e0, p_val, 0]);
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, e1, p_val, 1]);
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, e2, p_val, 2]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p0, va_fast]);
                push_inst(&mut w, op::STORE, &[p0, e0, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va1, va_fast, c4_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p1, va1]);
                push_inst(&mut w, op::STORE, &[p1, e1, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va2, va_fast, c8_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p2, va2]);
                push_inst(&mut w, op::STORE, &[p2, e2, mem_op::ALIGNED, 4]);
            }
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_slow]);
            for k in 0..count as usize {
                let (off_k, ok_k) = if k == 0 {
                    let end_k = self.alloc_id();
                    let nw_k = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, aligned_off, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw_k, end_k, aligned_off]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw_k, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_a, non_null]);
                    (aligned_off, ok_f)
                } else {
                    let off_k = self.alloc_id();
                    let nw1 = self.alloc_id();
                    let end_k = self.alloc_id();
                    let nw2 = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_b = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, off_k, aligned_off, c_offs[k]]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw1, off_k, aligned_off]);
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, off_k, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw2, end_k, off_k]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw1, nw2]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_b, ok_a, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_b, non_null]);
                    (off_k, ok_f)
                };
                let off_k64 = self.alloc_id();
                let addr_k = self.alloc_id();
                let va_k = self.alloc_id();
                let ptr_k = self.alloc_id();
                let elem_k = self.alloc_id();
                push_inst(&mut w, op::U_CONVERT, &[u64_ty, off_k64, off_k]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, addr_k, p_addr, off_k64]);
                push_inst(&mut w, op::SELECT, &[u64_ty, va_k, ok_k, addr_k, p_sink]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, ptr_k, va_k]);
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, elem_k, p_val, k as u32]);
                push_inst(&mut w, op::STORE, &[ptr_k, elem_k, mem_op::ALIGNED, 4]);
            }
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_merge]);
            push_inst(&mut w, op::RETURN, &[]);
            push_inst(&mut w, op::FUNCTION_END, &[]);
            self.helper_funcs.extend_from_slice(&w);
            self.fn_bda_store_vec[idx] = Some(fid);
            fid
        };
        let _ = self.emit_res(
            block,
            op::FUNCTION_CALL,
            void_ty,
            &[fn_id, addr, size_bytes, byte_off, val_vec, sink_va],
        );
    }

    pub fn finish(mut self, block_order: &[BlockId]) -> (Vec<u32>, SpirvCapabilities) {
        let block_order = super::opt::optimize(&mut self, block_order);
        let void_ty = self.ty_void();
        let fn_ty = self.ty(TypeKey::Function {
            ret: void_ty,
            params: Vec::new(),
        });

        let mut out = Vec::with_capacity(
            64 + self.names.len() + self.annotations.len() + self.globals.len() + 256,
        );
        out.extend_from_slice(&[
            SPIRV_MAGIC,
            SPIRV_VERSION_1_6,
            SPIRV_GENERATOR_MAGIC,
            self.next_id,
            0,
        ]);

        for &c in &self.caps {
            push_inst(&mut out, op::CAPABILITY, &[c]);
        }
        for &ext in &self.exts {
            let encoded = encode_str(ext);
            push_inst(&mut out, op::EXTENSION, &encoded);
        }
        if let Some(ext_id) = self.glsl_ext_id {
            let encoded = encode_str("GLSL.std.450");
            push_inst_with_prefix(&mut out, op::EXT_INST_IMPORT, &[ext_id], &encoded);
        }

        push_inst(
            &mut out,
            op::MEMORY_MODEL,
            &[self.addr_model, self.mem_model],
        );

        let entry_name = encode_str("main");
        let mut ep_words = Vec::with_capacity(2 + entry_name.len() + self.interfaces.len());
        ep_words.push(self.exec_model);
        ep_words.push(self.main_id);
        ep_words.extend_from_slice(&entry_name);
        ep_words.extend_from_slice(&self.interfaces);
        push_inst(&mut out, op::ENTRY_POINT, &ep_words);

        for (mode, operands) in &self.exec_modes {
            push_inst_with_prefix(
                &mut out,
                op::EXECUTION_MODE,
                &[self.main_id, *mode],
                operands,
            );
        }

        out.extend_from_slice(&self.names);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.helper_funcs);

        push_inst(&mut out, op::FUNCTION, &[void_ty, self.main_id, 0, fn_ty]);
        for (idx, &blk_id) in block_order.iter().enumerate() {
            let Some(b) = self.blocks.get(&blk_id) else {
                continue;
            };
            push_inst(&mut out, op::LABEL, &[blk_id]);
            if idx == 0 {
                out.extend_from_slice(&self.local_vars);
            }
            for phi in &b.phis {
                let mut operands = Vec::with_capacity(2 + phi.incoming.len() * 2);
                operands.push(phi.res_ty);
                operands.push(phi.id);
                for &(val, pred) in &phi.incoming {
                    operands.push(val);
                    operands.push(pred);
                }
                push_inst(&mut out, op::PHI, &operands);
            }
            out.extend_from_slice(&b.insts);
            if let Some(merge) = &b.merge {
                out.extend_from_slice(merge);
            }
            if let Some(term) = &b.term {
                out.extend_from_slice(term);
            } else {
                push_inst(&mut out, op::UNREACHABLE, &[]);
            }
        }
        push_inst(&mut out, op::FUNCTION_END, &[]);

        (out, self.cap_flags)
    }
}

fn push_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let count = (1 + operands.len()) as u32;
    out.push((count << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

fn push_inst_with_prefix(out: &mut Vec<u32>, opcode: u16, prefix: &[u32], tail: &[u32]) {
    let count = (1 + prefix.len() + tail.len()) as u32;
    out.push((count << 16) | u32::from(opcode));
    out.extend_from_slice(prefix);
    out.extend_from_slice(tail);
}

pub(super) fn encode_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let word_len = (bytes.len() + 1).div_ceil(4);
    let mut words = vec![0u32; word_len];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

pub(super) fn is_void_op(opc: u16) -> bool {
    matches!(
        opc,
        op::STORE
            | op::COPY_MEMORY
            | op::IMAGE_WRITE
            | op::EMIT_VERTEX
            | op::END_PRIMITIVE
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::ATOMIC_STORE
            | op::KILL
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::RAY_QUERY_INITIALIZE_KHR
            | op::RAY_QUERY_TERMINATE_KHR
            | op::RAY_QUERY_GENERATE_INTERSECTION_KHR
            | op::RAY_QUERY_CONFIRM_INTERSECTION_KHR
            | op::SET_MESH_OUTPUTS_EXT
            | op::BEGIN_INVOCATION_INTERLOCK_EXT
            | op::END_INVOCATION_INTERLOCK_EXT
            | op::DEMOTE_TO_HELPER_INVOCATION
    )
}

pub(super) fn for_each_id_operand(opc: u16, len: usize, mut f: impl FnMut(usize)) {
    if is_void_op(opc) {
        match opc {
            op::STORE | op::COPY_MEMORY => {
                if len > 1 {
                    f(1);
                }
                if len > 2 {
                    f(2);
                }
            }
            op::IMAGE_WRITE => {
                for k in 1..len.min(4) {
                    f(k);
                }
                for k in 5..len {
                    f(k);
                }
            }
            op::EMIT_VERTEX
            | op::END_PRIMITIVE
            | op::KILL
            | op::RETURN
            | op::UNREACHABLE
            | op::BEGIN_INVOCATION_INTERLOCK_EXT
            | op::END_INVOCATION_INTERLOCK_EXT
            | op::DEMOTE_TO_HELPER_INVOCATION => {}
            _ => {
                for k in 1..len {
                    f(k);
                }
            }
        }
        return;
    }
    match opc {
        op::EXT_INST => {
            for k in 5..len {
                f(k);
            }
        }
        op::FUNCTION_CALL => {
            for k in 4..len {
                f(k);
            }
        }
        op::LOAD | op::ARRAY_LENGTH | op::COMPOSITE_EXTRACT => {
            if len > 3 {
                f(3);
            }
        }
        op::VECTOR_SHUFFLE | op::COMPOSITE_INSERT => {
            if len > 3 {
                f(3);
            }
            if len > 4 {
                f(4);
            }
        }
        op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
        | op::IMAGE_FETCH
        | op::IMAGE_READ => {
            for k in 3..len.min(5) {
                f(k);
            }
            for k in 6..len {
                f(k);
            }
        }
        op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | op::IMAGE_GATHER
        | op::IMAGE_DREF_GATHER => {
            for k in 3..len.min(6) {
                f(k);
            }
            for k in 7..len {
                f(k);
            }
        }
        op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_LOGICAL_XOR => {
            if len > 3 {
                f(3);
            }
            for k in 5..len {
                f(k);
            }
        }
        _ => {
            for k in 3..len {
                f(k);
            }
        }
    }
}
