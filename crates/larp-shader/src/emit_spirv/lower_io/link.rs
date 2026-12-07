use super::*;

pub fn link_stage_io(
    vs_or_ms_spv: &[u32],
    vs_outputs: &[IoSemantic],
    ps_spv: &[u32],
    ps_inputs: &[IoSemantic],
) -> Result<Option<Vec<u32>>, ShaderError> {
    let _ = vs_or_ms_spv;
    if ps_spv.len() < 5 || ps_spv[0] != SPIRV_MAGIC {
        return Err(ShaderError::Malformed("invalid SPIR-V header"));
    }

    let mut patches: HashMap<u32, (u32, u8, bool)> = HashMap::new();
    let mut needs_mesh_ext = false;
    if ps_inputs.is_empty() {
        collect_replaced_ps_patches(vs_outputs, ps_spv, &mut patches, &mut needs_mesh_ext)?;
    } else {
        for ps_in in ps_inputs {
            if ps_in.kind != 0 || ps_in.var_id == 0 {
                continue;
            }
            let Some(vs_out) = vs_outputs.iter().find(|o| {
                o.kind == 0 && o.index == ps_in.index && o.name.eq_ignore_ascii_case(&ps_in.name)
            }) else {
                continue;
            };
            if ps_in.location != vs_out.location
                || ps_in.component != vs_out.component
                || ps_in.per_primitive != vs_out.per_primitive
            {
                if vs_out.per_primitive && !ps_in.per_primitive {
                    needs_mesh_ext = true;
                }
                patches.insert(
                    ps_in.var_id,
                    (vs_out.location, vs_out.component, vs_out.per_primitive),
                );
            }
        }
    }
    if patches.is_empty() {
        return Ok(None);
    }

    let mesh_ext_words = encode_str("SPV_EXT_mesh_shader");
    let mut has_mesh_cap = false;
    let mut has_mesh_ext = false;
    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        if wc == 0 || pc + wc > ps_spv.len() {
            return Err(ShaderError::Malformed("truncated SPIR-V instruction"));
        }
        if opc == op::CAPABILITY && wc >= 2 && ps_spv[pc + 1] == cap::MESH_SHADING_EXT {
            has_mesh_cap = true;
        } else if opc == op::EXTENSION && ps_spv[pc + 1..pc + wc] == mesh_ext_words[..] {
            has_mesh_ext = true;
        }
        pc += wc;
    }

    let mut out = Vec::with_capacity(ps_spv.len() + patches.len() * 8 + 8);
    out.extend_from_slice(&ps_spv[..5]);

    let mut inserted_mesh_cap = !needs_mesh_ext || has_mesh_cap;
    let mut inserted_mesh_ext = !needs_mesh_ext || has_mesh_ext;
    let mut inserted_missing_decs = false;

    let mut loc_seen: HashMap<u32, bool> = HashMap::new();
    let mut comp_seen: HashMap<u32, bool> = HashMap::new();
    let mut prim_seen: HashMap<u32, bool> = HashMap::new();

    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        let inst = &ps_spv[pc..pc + wc];

        if !inserted_mesh_cap && opc != op::CAPABILITY {
            out.push((2u32 << 16) | u32::from(op::CAPABILITY));
            out.push(cap::MESH_SHADING_EXT);
            inserted_mesh_cap = true;
        }
        if !inserted_mesh_ext && opc != op::CAPABILITY && opc != op::EXTENSION {
            let len = (1 + mesh_ext_words.len()) as u32;
            out.push((len << 16) | u32::from(op::EXTENSION));
            out.extend_from_slice(&mesh_ext_words);
            inserted_mesh_ext = true;
        }
        if !inserted_missing_decs && !is_pre_global_opcode(opc) {
            emit_missing_link_decs(&mut out, &patches, &loc_seen, &comp_seen, &prim_seen);
            inserted_missing_decs = true;
        }

        if opc == op::DECORATE
            && wc >= 3
            && let Some(&(new_loc, new_comp, new_prim)) = patches.get(&inst[1])
        {
            match inst[2] {
                dec::LOCATION if wc >= 4 => {
                    out.push(inst[0]);
                    out.push(inst[1]);
                    out.push(dec::LOCATION);
                    out.push(new_loc);
                    out.extend_from_slice(&inst[4..]);
                    loc_seen.insert(inst[1], true);
                    pc += wc;
                    continue;
                }
                dec::COMPONENT if wc >= 4 => {
                    comp_seen.insert(inst[1], true);
                    if new_comp != 0 {
                        out.push(inst[0]);
                        out.push(inst[1]);
                        out.push(dec::COMPONENT);
                        out.push(u32::from(new_comp));
                        out.extend_from_slice(&inst[4..]);
                    }
                    pc += wc;
                    continue;
                }
                dec::PER_PRIMITIVE_EXT => {
                    prim_seen.insert(inst[1], true);
                    if new_prim {
                        out.extend_from_slice(inst);
                    }
                    pc += wc;
                    continue;
                }
                _ => {}
            }
        }

        out.extend_from_slice(inst);
        pc += wc;
    }

    if !inserted_missing_decs {
        emit_missing_link_decs(&mut out, &patches, &loc_seen, &comp_seen, &prim_seen);
    }
    Ok(Some(out))
}

pub(super) fn collect_replaced_ps_patches(
    vs_outputs: &[IoSemantic],
    ps_spv: &[u32],
    patches: &mut HashMap<u32, (u32, u8, bool)>,
    needs_mesh_ext: &mut bool,
) -> Result<(), ShaderError> {
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut input_vars: Vec<u32> = Vec::new();
    let mut locs: HashMap<u32, u32> = HashMap::new();
    let mut comps: HashMap<u32, u8> = HashMap::new();
    let mut prims: HashSet<u32> = HashSet::new();
    let mut builtins: HashSet<u32> = HashSet::new();

    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        if wc == 0 || pc + wc > ps_spv.len() {
            return Err(ShaderError::Malformed("truncated SPIR-V instruction"));
        }
        let inst = &ps_spv[pc..pc + wc];
        match opc {
            op::NAME if wc >= 3 => {
                names.insert(inst[1], decode_spv_str(&inst[2..]));
            }
            op::VARIABLE if wc >= 4 && inst[3] == storage::INPUT => {
                input_vars.push(inst[2]);
            }
            op::DECORATE if wc >= 3 => match inst[2] {
                dec::LOCATION if wc >= 4 => {
                    locs.insert(inst[1], inst[3]);
                }
                dec::COMPONENT if wc >= 4 => {
                    comps.insert(inst[1], inst[3] as u8);
                }
                dec::PER_PRIMITIVE_EXT => {
                    prims.insert(inst[1]);
                }
                dec::BUILTIN => {
                    builtins.insert(inst[1]);
                }
                _ => {}
            },
            _ => {}
        }
        pc += wc;
    }

    for var_id in input_vars {
        if builtins.contains(&var_id) {
            continue;
        }
        let Some(name) = names.get(&var_id) else {
            continue;
        };
        let Some((sem_name, sem_idx)) = parse_dxc_input_semantic(name) else {
            continue;
        };
        let Some(vs_out) = vs_outputs.iter().find(|o| {
            o.kind == 0 && o.index == sem_idx && o.name.eq_ignore_ascii_case(sem_name)
        }) else {
            continue;
        };
        let cur_loc = locs.get(&var_id).copied();
        let cur_comp = comps.get(&var_id).copied().unwrap_or(0);
        let cur_prim = prims.contains(&var_id);
        if cur_loc != Some(vs_out.location)
            || cur_comp != vs_out.component
            || cur_prim != vs_out.per_primitive
        {
            if vs_out.per_primitive && !cur_prim {
                *needs_mesh_ext = true;
            }
            patches.insert(
                var_id,
                (vs_out.location, vs_out.component, vs_out.per_primitive),
            );
        }
    }
    Ok(())
}

pub(super) fn parse_dxc_input_semantic(name: &str) -> Option<(&str, u32)> {
    let rest = name.strip_prefix("in.var.")?;
    let split = rest.rfind(|c: char| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    let (sem_name, idx_str) = rest.split_at(split);
    if sem_name.is_empty() {
        return None;
    }
    let sem_idx = if idx_str.is_empty() {
        0
    } else {
        idx_str.parse::<u32>().ok()?
    };
    Some((sem_name, sem_idx))
}

pub(super) fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn emit_missing_link_decs(
    out: &mut Vec<u32>,
    patches: &HashMap<u32, (u32, u8, bool)>,
    loc_seen: &HashMap<u32, bool>,
    comp_seen: &HashMap<u32, bool>,
    prim_seen: &HashMap<u32, bool>,
) {
    let mut keys: Vec<u32> = patches.keys().copied().collect();
    keys.sort_unstable();
    for var_id in keys {
        let (new_loc, new_comp, new_prim) = patches[&var_id];
        if !loc_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((4u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::LOCATION);
            out.push(new_loc);
        }
        if new_comp != 0 && !comp_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((4u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::COMPONENT);
            out.push(u32::from(new_comp));
        }
        if new_prim && !prim_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((3u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::PER_PRIMITIVE_EXT);
        }
    }
}

pub(super) fn is_pre_global_opcode(opc: u16) -> bool {
    matches!(
        opc,
        op::CAPABILITY
            | op::EXTENSION
            | op::EXT_INST_IMPORT
            | op::MEMORY_MODEL
            | op::ENTRY_POINT
            | op::EXECUTION_MODE
            | op::STRING
            | op::SOURCE_EXTENSION
            | op::SOURCE
            | op::SOURCE_CONTINUED
            | op::NAME
            | op::MEMBER_NAME
            | op::DECORATE
            | op::MEMBER_DECORATE
            | op::DECORATION_GROUP
            | op::GROUP_DECORATE
            | op::GROUP_MEMBER_DECORATE
            | 330
            | 331
            | 332
            | 5632
            | 5633
    )
}

pub(super) fn emit_demote_if(ctx: &mut LowerCtx<'_>, cond: SpvId) {
    ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
    let (then_blk, merge_blk) = ctx.begin_guarded(cond);
    ctx.b.emit(then_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
    ctx.end_guarded(merge_blk);
}
