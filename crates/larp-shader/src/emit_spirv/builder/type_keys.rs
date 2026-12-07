use super::*;

impl SpvBuilder {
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
}
