use super::*;

pub fn remap_dxc_spirv(raw_spv: &[u32], stage: HwStage) -> Result<Vec<u32>, ShaderError> {
    if raw_spv.len() < 5 || raw_spv[0] != SPIRV_MAGIC || raw_spv[3] == 0 {
        return Err(ShaderError::Malformed("invalid DXC SPIR-V header"));
    }

    let mut module = RemapModule {
        generator: raw_spv[2],
        next_id: raw_spv[3],
        caps: Vec::new(),
        cap_set: HashSet::new(),
        exts: Vec::new(),
        ext_set: HashSet::new(),
        ext_imports: Vec::new(),
        mem_model: RawInst::new(
            op::MEMORY_MODEL,
            vec![ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
        ),
        entry_points: Vec::new(),
        exec_modes: Vec::new(),
        debug: Vec::new(),
        annotations: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        ty_bool: None,
        ty_u32: None,
        ty_i32: None,
        ty_u64: None,
        ty_as: None,
        ptr_cache: HashMap::new(),
        const_u32: HashMap::new(),
        const_i32: HashMap::new(),
        const_u64: HashMap::new(),
    };

    let mut var_set: HashMap<SpvId, u32> = HashMap::new();
    let mut var_binding: HashMap<SpvId, u32> = HashMap::new();
    let mut struct_member_offsets: HashMap<(SpvId, u32), u32> = HashMap::new();
    let mut struct_member_decs: HashMap<(SpvId, u32), Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut type_info: HashMap<SpvId, TypeInfo> = HashMap::new();
    let mut global_vars: HashMap<SpvId, (SpvId, u32)> = HashMap::new();
    let mut const_int_val: HashMap<SpvId, u32> = HashMap::new();

    let mut pos = 5usize;
    let mut in_func = false;
    while pos < raw_spv.len() {
        let header = raw_spv[pos];
        let wc = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if wc == 0 || pos + wc > raw_spv.len() {
            return Err(ShaderError::Malformed("truncated DXC SPIR-V instruction"));
        }
        let ops = raw_spv[pos + 1..pos + wc].to_vec();
        pos += wc;

        if in_func || opcode == op::FUNCTION {
            if opcode == op::FUNCTION {
                in_func = true;
            }
            if opcode == op::FUNCTION_END {
                in_func = false;
            }
            module.functions.push(RawInst::new(opcode, ops));
            continue;
        }

        match opcode {
            op::CAPABILITY => {
                if let Some(&c) = ops.first() {
                    module.ensure_cap(c);
                }
            }
            op::EXTENSION => {
                let name = decode_str(&ops);
                if !is_core_1_6_extension(&name) {
                    module.ensure_ext(&name);
                }
            }
            op::EXT_INST_IMPORT => module.ext_imports.push(RawInst::new(opcode, ops)),
            op::MEMORY_MODEL => {}
            op::ENTRY_POINT => module.entry_points.push(RawInst::new(opcode, ops)),
            op::EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                module.exec_modes.push(RawInst::new(opcode, ops));
            }
            op::STRING
            | op::SOURCE_EXTENSION
            | op::SOURCE
            | op::SOURCE_CONTINUED
            | op::NAME
            | op::MEMBER_NAME
            | OP_MODULE_PROCESSED => module.debug.push(RawInst::new(opcode, ops)),
            op::DECORATE => {
                if ops.len() >= 3 {
                    match ops[1] {
                        dec::DESCRIPTOR_SET => {
                            var_set.insert(ops[0], ops[2]);
                        }
                        dec::BINDING => {
                            var_binding.insert(ops[0], ops[2]);
                        }
                        _ => {}
                    }
                }
                module.annotations.push(RawInst::new(opcode, ops));
            }
            op::MEMBER_DECORATE => {
                if ops.len() >= 3 {
                    if ops[2] == dec::OFFSET && ops.len() >= 4 {
                        struct_member_offsets.insert((ops[0], ops[1]), ops[3]);
                    } else {
                        struct_member_decs
                            .entry((ops[0], ops[1]))
                            .or_default()
                            .push((ops[2], ops[3..].to_vec()));
                    }
                }
                module.annotations.push(RawInst::new(opcode, ops));
            }
            op::DECORATION_GROUP
            | op::GROUP_DECORATE
            | op::GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING => module.annotations.push(RawInst::new(opcode, ops)),
            _ => {
                match opcode {
                    op::TYPE_BOOL if !ops.is_empty() => {
                        module.ty_bool.get_or_insert(ops[0]);
                        type_info.insert(ops[0], TypeInfo::Bool);
                    }
                    op::TYPE_INT if ops.len() >= 3 => {
                        let signed = ops[2] != 0;
                        match (ops[1], signed) {
                            (32, false) => {
                                module.ty_u32.get_or_insert(ops[0]);
                            }
                            (32, true) => {
                                module.ty_i32.get_or_insert(ops[0]);
                            }
                            (64, false) => {
                                module.ty_u64.get_or_insert(ops[0]);
                            }
                            _ => {}
                        }
                        type_info.insert(
                            ops[0],
                            TypeInfo::Int {
                                width: ops[1],
                                signed,
                            },
                        );
                    }
                    op::TYPE_POINTER if ops.len() >= 3 => {
                        module.ptr_cache.entry((ops[1], ops[2])).or_insert(ops[0]);
                        type_info.insert(
                            ops[0],
                            TypeInfo::Pointer {
                                _storage: ops[1],
                                pointee: ops[2],
                            },
                        );
                    }
                    op::TYPE_RUNTIME_ARRAY if ops.len() >= 2 => {
                        type_info.insert(ops[0], TypeInfo::RuntimeArray { elem: ops[1] });
                    }
                    op::TYPE_IMAGE if ops.len() >= 8 => {
                        type_info.insert(
                            ops[0],
                            TypeInfo::Image {
                                dim: ops[2],
                                sampled: ops[6],
                            },
                        );
                    }
                    op::TYPE_SAMPLER if !ops.is_empty() => {
                        type_info.insert(ops[0], TypeInfo::Sampler);
                    }
                    op::TYPE_STRUCT if !ops.is_empty() => {
                        type_info.insert(
                            ops[0],
                            TypeInfo::Struct {
                                fields: ops[1..].to_vec(),
                            },
                        );
                    }
                    op::TYPE_ACCELERATION_STRUCTURE_KHR if !ops.is_empty() => {
                        module.ty_as.get_or_insert(ops[0]);
                        type_info.insert(ops[0], TypeInfo::AccelerationStructure);
                    }
                    op::CONSTANT if ops.len() >= 3 => match type_info.get(&ops[0]) {
                        Some(TypeInfo::Int {
                            width: 32,
                            signed: false,
                        }) => {
                            module.const_u32.entry(ops[2]).or_insert(ops[1]);
                            const_int_val.insert(ops[1], ops[2]);
                        }
                        Some(TypeInfo::Int {
                            width: 32,
                            signed: true,
                        }) => {
                            module.const_i32.entry(ops[2] as i32).or_insert(ops[1]);
                            const_int_val.insert(ops[1], ops[2]);
                        }
                        Some(TypeInfo::Int {
                            width: 64,
                            signed: false,
                        }) if ops.len() >= 4 => {
                            let v = u64::from(ops[2]) | (u64::from(ops[3]) << 32);
                            module.const_u64.entry(v).or_insert(ops[1]);
                        }
                        _ => {}
                    },
                    op::VARIABLE if ops.len() >= 3 => {
                        global_vars.insert(ops[1], (ops[0], ops[2]));
                    }
                    _ => {
                        if let Some(&id) = ops.first()
                            && matches!(opcode, 19..=38 | op::TYPE_RAY_QUERY_KHR)
                        {
                            type_info.insert(id, TypeInfo::Other);
                        }
                    }
                }
                module.globals.push(RawInst::new(opcode, ops));
            }
        }
    }

    module.ensure_cap(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    module.ensure_cap(cap::VULKAN_MEMORY_MODEL);
    module.ensure_cap(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);

    let sampler_set = if stage == HwStage::Ps {
        SET_SAMPLERS_PS
    } else {
        SET_SAMPLERS_STAGE0
    };

    let mut bindless_remap: HashMap<SpvId, u32> = HashMap::new();
    let mut sampler_remap: HashMap<SpvId, (u32, u32)> = HashMap::new();
    let mut user_data_var: Option<SpvId> = None;
    let mut bda_vars: HashMap<SpvId, BdaSource> = HashMap::new();
    let mut rtas_vars: HashMap<SpvId, u32> = HashMap::new();
    let mut existing_tlas_heap: Option<SpvId> = None;

    let mut sorted_vars: Vec<SpvId> = global_vars.keys().copied().collect();
    sorted_vars.sort_unstable();

    for var_id in sorted_vars {
        let (ptr_ty, sc) = global_vars[&var_id];
        let Some(&set) = var_set.get(&var_id) else {
            continue;
        };
        let Some(&binding) = var_binding.get(&var_id) else {
            continue;
        };
        let pointee = match type_info.get(&ptr_ty) {
            Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
            _ => continue,
        };

        if set == 0 && binding == 0 {
            if let Some(TypeInfo::RuntimeArray { elem }) = type_info.get(&pointee) {
                let new_bind = match type_info.get(elem) {
                    Some(TypeInfo::Image { dim: d, sampled }) => match (*d, *sampled) {
                        (d, 1) if d != dim::BUFFER => BIND_SAMPLED_IMAGE,
                        (d, 2) if d != dim::BUFFER => BIND_STORAGE_IMAGE,
                        (dim::BUFFER, 1) => BIND_UNIFORM_TEXEL,
                        (dim::BUFFER, 2) => BIND_STORAGE_TEXEL,
                        _ => BIND_SAMPLED_IMAGE,
                    },
                    Some(TypeInfo::Struct { .. }) => BIND_STORAGE_BUFFER,
                    Some(TypeInfo::Sampler) => BIND_SAMPLER_HEAP,
                    Some(TypeInfo::AccelerationStructure) => {
                        existing_tlas_heap.get_or_insert(var_id);
                        BIND_TLAS
                    }
                    _ => BIND_STORAGE_BUFFER,
                };
                bindless_remap.insert(var_id, new_bind);
            } else if sc == storage::UNIFORM
                && matches!(type_info.get(&pointee), Some(TypeInfo::Struct { .. }))
            {
                user_data_var = Some(var_id);
            }
        } else if set == 0 && binding == 4 {
            bindless_remap.insert(var_id, BIND_SAMPLER_HEAP);
        } else if set == 0 && binding == 100 && sc == storage::UNIFORM {
            user_data_var = Some(var_id);
        } else if set == 0 && (200..264).contains(&binding) {
            sampler_remap.insert(var_id, (sampler_set, binding - 200));
        } else if set == 1 {
            match binding {
                252 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_TABLES));
                }
                253 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_SHIFTS));
                }
                254 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_MEMORY));
                }
                255 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_STRIDES));
                }
                552 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_RT_COUNTS));
                }
                553 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_FAULTS));
                }
                554 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_POOL));
                }
                548..=551 => {
                    let k = binding - 548;
                    bda_vars.insert(var_id, BdaSource::Root(ROOT_OFF_INSTANCES + 16 * k));
                }
                248..=251 => {
                    rtas_vars.insert(var_id, binding - 248);
                }
                _ => {}
            }
        }
    }

    let needs_globals_bda = !bda_vars.is_empty();
    let needs_root_bda =
        !rtas_vars.is_empty() || bda_vars.values().any(|s| matches!(s, BdaSource::Root(_)));
    let needs_pc = user_data_var.is_some() || needs_globals_bda || needs_root_bda;

    let mut removed_vars: HashSet<SpvId> = HashSet::new();
    if let Some(ud) = user_data_var {
        removed_vars.insert(ud);
    }
    for &v in bda_vars.keys() {
        removed_vars.insert(v);
    }
    for &v in rtas_vars.keys() {
        removed_vars.insert(v);
    }

    for ann in &mut module.annotations {
        if ann.opcode == op::DECORATE && ann.operands.len() >= 3 {
            let target = ann.operands[0];
            if let Some(&new_bind) = bindless_remap.get(&target) {
                match ann.operands[1] {
                    dec::DESCRIPTOR_SET => ann.operands[2] = SET_BINDLESS,
                    dec::BINDING => ann.operands[2] = new_bind,
                    _ => {}
                }
            } else if let Some(&(new_set, new_bind)) = sampler_remap.get(&target) {
                match ann.operands[1] {
                    dec::DESCRIPTOR_SET => ann.operands[2] = new_set,
                    dec::BINDING => ann.operands[2] = new_bind,
                    _ => {}
                }
            }
        }
    }

    if !removed_vars.is_empty() {
        module.annotations.retain(|ann| {
            !(ann.opcode == op::DECORATE
                && ann
                    .operands
                    .first()
                    .is_some_and(|id| removed_vars.contains(id)))
        });
        module.debug.retain(|dbg| {
            !(dbg.opcode == op::NAME
                && dbg
                    .operands
                    .first()
                    .is_some_and(|id| removed_vars.contains(id)))
        });
        module.globals.retain(|g| {
            !(g.opcode == op::VARIABLE
                && g.operands
                    .get(1)
                    .is_some_and(|id| removed_vars.contains(id)))
        });
        for ep in &mut module.entry_points {
            if ep.operands.len() >= 3 {
                let name_words = string_word_len(&ep.operands[2..]);
                let iface_start = 2 + name_words;
                let mut kept = ep.operands[..iface_start].to_vec();
                for &id in &ep.operands[iface_start..] {
                    if !removed_vars.contains(&id) {
                        kept.push(id);
                    }
                }
                ep.operands = kept;
            }
        }
    }

    let (ud_member_base, ud_byte_base, root_member_idx) = match stage {
        HwStage::Cs => (2u32, PC_OFF_CS_UD, 1u32),
        HwStage::Ps => (4u32, PC_OFF_PS_UD, 2u32),
        _ => (4u32, PC_OFF_STAGE0_UD, 1u32),
    };

    let pc_var = if needs_pc {
        let u64_ty = module.ensure_ty_u64();
        let mut fields = Vec::new();
        let mut offsets = Vec::new();
        fields.push(u64_ty);
        offsets.push(0u32);
        fields.push(u64_ty);
        offsets.push(8u32);
        if stage != HwStage::Cs {
            fields.push(u64_ty);
            offsets.push(16u32);
            fields.push(u64_ty);
            offsets.push(24u32);
        }

        let mut extra_member_decs: Vec<(u32, u32, Vec<u32>)> = Vec::new();
        if let Some(ud_id) = user_data_var {
            let (ud_ptr_ty, _) = global_vars[&ud_id];
            let orig_cb_ty = match type_info.get(&ud_ptr_ty) {
                Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                _ => {
                    return Err(ShaderError::Malformed(
                        "b0 UserData variable lacks pointer type",
                    ));
                }
            };
            let orig_fields = match type_info.get(&orig_cb_ty) {
                Some(TypeInfo::Struct { fields }) => fields.clone(),
                _ => {
                    return Err(ShaderError::Malformed(
                        "b0 UserData pointee is not a struct",
                    ));
                }
            };
            for (m, &fty) in orig_fields.iter().enumerate() {
                let m_u32 = m as u32;
                let new_m = ud_member_base + m_u32;
                let orig_off = struct_member_offsets
                    .get(&(orig_cb_ty, m_u32))
                    .copied()
                    .unwrap_or(0);
                fields.push(fty);
                offsets.push(ud_byte_base + orig_off);
                if let Some(decs) = struct_member_decs.get(&(orig_cb_ty, m_u32)) {
                    for (d, extra) in decs {
                        extra_member_decs.push((new_m, *d, extra.clone()));
                    }
                }
            }
        }

        let pc_struct_ty = module.alloc_id();
        let mut struct_ops = Vec::with_capacity(1 + fields.len());
        struct_ops.push(pc_struct_ty);
        struct_ops.extend_from_slice(&fields);
        module
            .globals
            .push(RawInst::new(op::TYPE_STRUCT, struct_ops));
        module
            .annotations
            .push(RawInst::new(op::DECORATE, vec![pc_struct_ty, dec::BLOCK]));
        for (i, &off) in offsets.iter().enumerate() {
            module.annotations.push(RawInst::new(
                op::MEMBER_DECORATE,
                vec![pc_struct_ty, i as u32, dec::OFFSET, off],
            ));
        }
        for (m, d, extra) in extra_member_decs {
            let mut mops = vec![pc_struct_ty, m, d];
            mops.extend_from_slice(&extra);
            module
                .annotations
                .push(RawInst::new(op::MEMBER_DECORATE, mops));
        }

        let ptr_pc_struct = module.ensure_ty_ptr(storage::PUSH_CONSTANT, pc_struct_ty);
        let var_id = module.alloc_id();
        module.globals.push(RawInst::new(
            op::VARIABLE,
            vec![ptr_pc_struct, var_id, storage::PUSH_CONSTANT],
        ));
        for ep in &mut module.entry_points {
            ep.operands.push(var_id);
        }
        Some(var_id)
    } else {
        None
    };

    let tlas_heap_var = if !rtas_vars.is_empty() {
        if let Some(existing) = existing_tlas_heap {
            Some(existing)
        } else {
            module.ensure_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
            let as_ty = module.ensure_ty_as();
            let rarr_ty = module.alloc_id();
            module
                .globals
                .push(RawInst::new(op::TYPE_RUNTIME_ARRAY, vec![rarr_ty, as_ty]));
            let ptr_ty = module.ensure_ty_ptr(storage::UNIFORM_CONSTANT, rarr_ty);
            let var_id = module.alloc_id();
            module.globals.push(RawInst::new(
                op::VARIABLE,
                vec![ptr_ty, var_id, storage::UNIFORM_CONSTANT],
            ));
            module.annotations.push(RawInst::new(
                op::DECORATE,
                vec![var_id, dec::DESCRIPTOR_SET, SET_BINDLESS],
            ));
            module.annotations.push(RawInst::new(
                op::DECORATE,
                vec![var_id, dec::BINDING, BIND_TLAS],
            ));
            for ep in &mut module.entry_points {
                ep.operands.push(var_id);
            }
            Some(var_id)
        }
    } else {
        None
    };

    let entry_fn_id = module
        .entry_points
        .first()
        .and_then(|ep| ep.operands.get(1).copied())
        .unwrap_or(0);

    let mut bda_var_list: Vec<(SpvId, BdaSource)> =
        bda_vars.iter().map(|(&k, &v)| (k, v)).collect();
    bda_var_list.sort_by_key(|&(id, _)| id);
    let mut rtas_var_list: Vec<(SpvId, u32)> = rtas_vars.iter().map(|(&k, &v)| (k, v)).collect();
    rtas_var_list.sort_by_key(|&(id, _)| id);

    let mut prelude: Vec<RawInst> = Vec::new();
    let mut bda_loaded: HashMap<SpvId, (SpvId, SpvId)> = HashMap::new();
    let mut rtas_slot_loaded: HashMap<SpvId, SpvId> = HashMap::new();
    let mut sink_va: Option<SpvId> = None;

    if needs_globals_bda || needs_root_bda {
        let pc_id = pc_var.expect("pc_var required for BDA");
        let u64_ty = module.ensure_ty_u64();
        let u32_ty = module.ensure_ty_u32();
        let ptr_pc_u64 = module.ensure_ty_ptr(storage::PUSH_CONSTANT, u64_ty);
        let ptr_psb_u64 = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, u64_ty);
        let ptr_psb_u32 = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, u32_ty);

        let globals_bda_val = if needs_globals_bda {
            let c0 = module.ensure_const_u32(0);
            let p = module.alloc_id();
            prelude.push(RawInst::new(
                op::ACCESS_CHAIN,
                vec![ptr_pc_u64, p, pc_id, c0],
            ));
            let v = module.alloc_id();
            prelude.push(RawInst::new(op::LOAD, vec![u64_ty, v, p]));
            Some(v)
        } else {
            None
        };

        let root_bda_val = if needs_root_bda {
            let cm = module.ensure_const_u32(root_member_idx);
            let p = module.alloc_id();
            prelude.push(RawInst::new(
                op::ACCESS_CHAIN,
                vec![ptr_pc_u64, p, pc_id, cm],
            ));
            let v = module.alloc_id();
            prelude.push(RawInst::new(op::LOAD, vec![u64_ty, v, p]));
            Some(v)
        } else {
            None
        };

        if !bda_var_list.is_empty() {
            let base_bda = globals_bda_val.expect("globals_bda");
            let c_off = module.ensure_const_u64(u64::from(GLOBAL_OFF_SINK_VA));
            let sink_off_addr = module.alloc_id();
            prelude.push(RawInst::new(
                op::I_ADD,
                vec![u64_ty, sink_off_addr, base_bda, c_off],
            ));
            let sink_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u64, sink_ptr, sink_off_addr],
            ));
            let v = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u64_ty, v, sink_ptr, mem_op::ALIGNED, 8],
            ));
            sink_va = Some(v);
        }

        for (var_id, src) in bda_var_list {
            let (base_bda, off) = match src {
                BdaSource::Global(o) => (globals_bda_val.expect("globals_bda"), o),
                BdaSource::Root(o) => (root_bda_val.expect("root_bda"), o),
            };
            let desc_addr = if off == 0 {
                base_bda
            } else {
                let c_off = module.ensure_const_u64(u64::from(off));
                let a = module.alloc_id();
                prelude.push(RawInst::new(op::I_ADD, vec![u64_ty, a, base_bda, c_off]));
                a
            };
            let addr_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u64, addr_ptr, desc_addr],
            ));
            let buf_addr = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u64_ty, buf_addr, addr_ptr, mem_op::ALIGNED, 8],
            ));

            let c8 = module.ensure_const_u64(8);
            let size_addr = module.alloc_id();
            prelude.push(RawInst::new(
                op::I_ADD,
                vec![u64_ty, size_addr, desc_addr, c8],
            ));
            let size_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u32, size_ptr, size_addr],
            ));
            let buf_size = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u32_ty, buf_size, size_ptr, mem_op::ALIGNED, 4],
            ));
            bda_loaded.insert(var_id, (buf_addr, buf_size));
        }

        for (var_id, k) in rtas_var_list {
            let base_bda = root_bda_val.expect("root_bda");
            let off = ROOT_OFF_RTAS_SLOTS + 4 * k;
            let slot_addr = if off == 0 {
                base_bda
            } else {
                let c_off = module.ensure_const_u64(u64::from(off));
                let a = module.alloc_id();
                prelude.push(RawInst::new(op::I_ADD, vec![u64_ty, a, base_bda, c_off]));
                a
            };
            let slot_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u32, slot_ptr, slot_addr],
            ));
            let slot_val = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u32_ty, slot_val, slot_ptr, mem_op::ALIGNED, 4],
            ));
            rtas_slot_loaded.insert(var_id, slot_val);
        }
    }

    let old_funcs = std::mem::take(&mut module.functions);
    let mut new_funcs: Vec<RawInst> = Vec::with_capacity(old_funcs.len() + prelude.len() + 64);
    let mut remapped_ud_ptrs: HashSet<SpvId> = HashSet::new();
    let mut bda_ptrs: HashMap<SpvId, SpvId> = HashMap::new();

    let mut in_entry_fn = false;
    let mut in_entry_block = false;
    let mut prelude_inserted = false;

    for mut inst in old_funcs {
        match inst.opcode {
            op::FUNCTION => {
                in_entry_fn = inst.operands.get(1).copied() == Some(entry_fn_id);
                in_entry_block = false;
                new_funcs.push(inst);
                continue;
            }
            op::FUNCTION_END => {
                in_entry_fn = false;
                in_entry_block = false;
                new_funcs.push(inst);
                continue;
            }
            op::LABEL => {
                if in_entry_fn && !prelude_inserted {
                    in_entry_block = true;
                } else {
                    in_entry_block = false;
                }
                new_funcs.push(inst);
                continue;
            }
            op::VARIABLE if in_entry_block => {
                new_funcs.push(inst);
                continue;
            }
            _ => {
                if in_entry_block && !prelude_inserted {
                    new_funcs.extend(prelude.iter().cloned());
                    prelude_inserted = true;
                    in_entry_block = false;
                }
            }
        }

        if matches!(inst.opcode, op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN)
            && inst.operands.len() >= 4
        {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let base = inst.operands[2];

            if user_data_var == Some(base) {
                let pc_id = pc_var.expect("pc_var");
                let pointee = match type_info.get(&res_ty) {
                    Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                    _ => {
                        return Err(ShaderError::Malformed(
                            "b0 UserData OpAccessChain result is not a pointer",
                        ));
                    }
                };
                let new_ptr_ty = module.ensure_ty_ptr(storage::PUSH_CONSTANT, pointee);
                let orig_member = const_int_val.get(&inst.operands[3]).copied().unwrap_or(0);
                let shifted_member = module.ensure_const_i32((ud_member_base + orig_member) as i32);
                inst.operands[0] = new_ptr_ty;
                inst.operands[2] = pc_id;
                inst.operands[3] = shifted_member;
                remapped_ud_ptrs.insert(res_id);
                new_funcs.push(inst);
                continue;
            }

            if remapped_ud_ptrs.contains(&base) {
                let pointee = match type_info.get(&res_ty) {
                    Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                    _ => {
                        return Err(ShaderError::Malformed(
                            "chained UserData OpAccessChain result is not a pointer",
                        ));
                    }
                };
                let new_ptr_ty = module.ensure_ty_ptr(storage::PUSH_CONSTANT, pointee);
                inst.operands[0] = new_ptr_ty;
                remapped_ud_ptrs.insert(res_id);
                new_funcs.push(inst);
                continue;
            }

            if let Some(&(buf_addr, buf_size)) = bda_loaded.get(&base)
                && inst.operands.len() >= 5
            {
                let elem_idx = inst.operands[4];
                let pointee = match type_info.get(&res_ty) {
                    Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                    _ => module.ensure_ty_u32(),
                };
                let u32_ty = module.ensure_ty_u32();
                let u64_ty = module.ensure_ty_u64();
                let bool_ty = module.ensure_ty_bool();
                let ptr_psb = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, pointee);
                let c2 = module.ensure_const_u32(2);

                let num_elems = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::SHIFT_RIGHT_LOGICAL,
                    vec![u32_ty, num_elems, buf_size, c2],
                ));
                let in_bounds = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::U_LESS_THAN,
                    vec![bool_ty, in_bounds, elem_idx, num_elems],
                ));
                let byte_off = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::SHIFT_LEFT_LOGICAL,
                    vec![u32_ty, byte_off, elem_idx, c2],
                ));
                let off64 = module.alloc_id();
                new_funcs.push(RawInst::new(op::U_CONVERT, vec![u64_ty, off64, byte_off]));
                let elem_addr = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::I_ADD,
                    vec![u64_ty, elem_addr, buf_addr, off64],
                ));
                let sink_addr = sink_va.expect("sink_va");
                let safe_addr = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::SELECT,
                    vec![u64_ty, safe_addr, in_bounds, elem_addr, sink_addr],
                ));
                new_funcs.push(RawInst::new(
                    op::CONVERT_U_TO_PTR,
                    vec![ptr_psb, res_id, safe_addr],
                ));
                bda_ptrs.insert(res_id, in_bounds);
                continue;
            }
        }

        if inst.opcode == op::COPY_OBJECT && inst.operands.len() >= 3 {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let src = inst.operands[2];
            if remapped_ud_ptrs.contains(&src)
                && let Some(TypeInfo::Pointer { pointee, .. }) = type_info.get(&res_ty)
            {
                inst.operands[0] = module.ensure_ty_ptr(storage::PUSH_CONSTANT, *pointee);
                remapped_ud_ptrs.insert(res_id);
            } else if let Some(&in_bounds) = bda_ptrs.get(&src)
                && let Some(TypeInfo::Pointer { pointee, .. }) = type_info.get(&res_ty)
            {
                inst.operands[0] = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, *pointee);
                bda_ptrs.insert(res_id, in_bounds);
            }
        }

        if inst.opcode == op::ARRAY_LENGTH
            && inst.operands.len() >= 4
            && let Some(&(_, buf_size)) = bda_loaded.get(&inst.operands[2])
        {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let c2 = module.ensure_const_u32(2);
            new_funcs.push(RawInst::new(
                op::SHIFT_RIGHT_LOGICAL,
                vec![res_ty, res_id, buf_size, c2],
            ));
            continue;
        }

        if inst.opcode == op::LOAD && inst.operands.len() >= 3 {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let ptr = inst.operands[2];

            if let Some(&tlas_slot) = rtas_slot_loaded.get(&ptr) {
                let heap_var = tlas_heap_var.expect("tlas_heap_var");
                let ptr_as = module.ensure_ty_ptr(storage::UNIFORM_CONSTANT, res_ty);
                let as_ptr = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::ACCESS_CHAIN,
                    vec![ptr_as, as_ptr, heap_var, tlas_slot],
                ));
                inst.operands[2] = as_ptr;
                new_funcs.push(inst);
                continue;
            }

            if let Some(&in_bounds) = bda_ptrs.get(&ptr) {
                ensure_aligned_operand(&mut inst.operands, 3, 4);
                let u32_ty = module.ensure_ty_u32();
                if res_ty == u32_ty {
                    let raw_id = module.alloc_id();
                    inst.operands[1] = raw_id;
                    let c0 = module.ensure_const_u32(0);
                    new_funcs.push(inst);
                    new_funcs.push(RawInst::new(
                        op::SELECT,
                        vec![u32_ty, res_id, in_bounds, raw_id, c0],
                    ));
                    continue;
                }
                new_funcs.push(inst);
                continue;
            }
        }

        if inst.opcode == op::ATOMIC_LOAD
            && inst.operands.len() >= 5
            && let Some(&in_bounds) = bda_ptrs.get(&inst.operands[2])
        {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let u32_ty = module.ensure_ty_u32();
            if res_ty == u32_ty {
                let raw_id = module.alloc_id();
                inst.operands[1] = raw_id;
                let c0 = module.ensure_const_u32(0);
                new_funcs.push(inst);
                new_funcs.push(RawInst::new(
                    op::SELECT,
                    vec![u32_ty, res_id, in_bounds, raw_id, c0],
                ));
                continue;
            }
        }

        if inst.opcode == op::STORE
            && inst.operands.len() >= 2
            && bda_ptrs.contains_key(&inst.operands[0])
        {
            ensure_aligned_operand(&mut inst.operands, 2, 4);
        }

        new_funcs.push(inst);
    }

    module.functions = new_funcs;
    let out = module.serialize();
    if validate_spirv(&out).is_err() {
        return Err(ShaderError::Malformed(
            "remapped DXC SPIR-V failed structural validation",
        ));
    }
    Ok(out)
}
