use super::*;

pub(super) fn is_licm_pure_alu(opc: u16, inst: &[u32], glsl_ext: Option<SpvId>) -> bool {
    match opc {
        op::BITCAST
        | op::COPY_OBJECT
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F
        | op::CONVERT_U_TO_PTR
        | op::CONVERT_PTR_TO_U
        | op::S_NEGATE
        | op::F_NEGATE
        | op::NOT
        | op::LOGICAL_NOT
        | op::I_ADD
        | op::I_SUB
        | op::I_MUL
        | op::F_ADD
        | op::F_SUB
        | op::F_MUL
        | op::SHIFT_LEFT_LOGICAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::BITWISE_AND
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BIT_FIELD_INSERT
        | op::BIT_FIELD_S_EXTRACT
        | op::BIT_FIELD_U_EXTRACT
        | op::BIT_REVERSE
        | op::BIT_COUNT
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::S_GREATER_THAN
        | op::S_GREATER_THAN_EQUAL
        | op::S_LESS_THAN
        | op::S_LESS_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN
        | op::F_ORD_LESS_THAN_EQUAL
        | op::F_ORD_GREATER_THAN
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::F_UNORD_EQUAL
        | op::F_UNORD_NOT_EQUAL
        | op::F_UNORD_LESS_THAN
        | op::F_UNORD_LESS_THAN_EQUAL
        | op::F_UNORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN_EQUAL
        | op::IS_NAN
        | op::IS_INF
        | op::LOGICAL_AND
        | op::LOGICAL_OR
        | op::LOGICAL_EQUAL
        | op::LOGICAL_NOT_EQUAL
        | op::SELECT
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_EXTRACT
        | op::VECTOR_SHUFFLE
        | op::VECTOR_EXTRACT_DYNAMIC
        | op::VECTOR_INSERT_DYNAMIC => true,
        op::EXT_INST => {
            inst.len() >= 5
                && glsl_ext == Some(inst[3])
                && !matches!(inst[4], 35 | 51 | 73 | 74 | 75 | 76 | 77 | 78)
        }
        _ => false,
    }
}

pub(super) fn classify_licm_inst(
    opc: u16,
    inst: &[u32],
    is_guaranteed: bool,
    has_sb_or_psb_write: bool,
    b: &SpvBuilder,
    mem: &GvnMemInfo,
) -> Option<bool> {
    if is_void_op(opc) || inst.len() < 3 {
        return None;
    }
    if matches!(
        opc,
        op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP
    ) {
        return None;
    }
    match opc {
        op::FUNCTION_CALL => (is_guaranteed
            && !has_sb_or_psb_write
            && inst.len() >= 4
            && b.is_bda_ro_load_fn(inst[3]))
        .then_some(true),
        op::LOAD => {
            if inst.len() < 4 || !is_safe_load_mem_ops(inst) {
                return None;
            }
            let id = inst[2] as usize;
            let ptr = inst[3] as usize;
            if id >= mem.has_other_dec.len()
                || mem.has_other_dec[id]
                || ptr >= mem.imm_load_ptr.len()
                || !mem.imm_load_ptr[ptr]
            {
                return None;
            }
            let root = mem.ptr_root.get(ptr).copied().unwrap_or(0) as usize;
            let sc = mem.global_var_sc.get(root).copied().unwrap_or(u32::MAX);
            let non_trapping = matches!(sc, storage::PUSH_CONSTANT | storage::INPUT);
            (is_guaranteed || non_trapping).then_some(true)
        }
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
            (inst.len() >= 4
                && (inst[3] as usize) < mem.imm_ptr.len()
                && mem.imm_ptr[inst[3] as usize])
                .then_some(true)
        }
        _ => is_licm_pure_alu(opc, inst, b.glsl_ext_id).then_some(false),
    }
}

pub(super) fn rewrite_branch_target(term: &mut [u32], old_target: BlockId, new_target: BlockId) {
    if term.is_empty() {
        return;
    }
    let opc = (term[0] & 0xFFFF) as u16;
    match opc {
        op::BRANCH if term.len() >= 2 => {
            if term[1] == old_target {
                term[1] = new_target;
            }
        }
        op::BRANCH_CONDITIONAL if term.len() >= 4 => {
            if term[2] == old_target {
                term[2] = new_target;
            }
            if term[3] == old_target {
                term[3] = new_target;
            }
        }
        op::SWITCH if term.len() >= 3 => {
            if term[2] == old_target {
                term[2] = new_target;
            }
            let mut k = 4;
            while k < term.len() {
                if term[k] == old_target {
                    term[k] = new_target;
                }
                k += 2;
            }
        }
        _ => {}
    }
}

fn is_sb_or_psb_ptr(ptr: SpvId, t: &mut OptTables, mem: &GvnMemInfo) -> bool {
    let ptr = resolve(&mut t.alias, ptr) as usize;
    let root = mem.ptr_root.get(ptr).copied().unwrap_or(0) as usize;
    if root == 0 {
        return true;
    }
    if root < t.is_local_var.len() && t.is_local_var[root] {
        return false;
    }
    let sc = mem.global_var_sc.get(root).copied().unwrap_or(u32::MAX);
    matches!(
        sc,
        storage::STORAGE_BUFFER | storage::PHYSICAL_STORAGE_BUFFER | u32::MAX
    )
}

fn loop_writes_sb_or_psb(
    b: &SpvBuilder,
    dom: &DomTree,
    loop_rpos: &[usize],
    t: &mut OptTables,
    mem: &GvnMemInfo,
) -> bool {
    for &u in loop_rpos {
        let blk_id = dom.rpo[u];
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            let inst = &blk.insts[p..p + len];
            let writes = match opc {
                op::STORE | op::COPY_MEMORY => len < 2 || is_sb_or_psb_ptr(inst[1], t, mem),
                op::IMAGE_WRITE
                | op::CONTROL_BARRIER
                | op::MEMORY_BARRIER
                | op::BEGIN_INVOCATION_INTERLOCK_EXT
                | op::END_INVOCATION_INTERLOCK_EXT
                | op::ATOMIC_LOAD
                | op::ATOMIC_STORE
                | op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR => true,
                op::FUNCTION_CALL => {
                    len < 4
                        || !(b.is_bda_ro_load_fn(inst[3])
                            || b.fn_bda_load_rw_u32 == Some(inst[3])
                            || b.fn_bda_load_rw_vec.contains(&Some(inst[3])))
                }
                _ => false,
            };
            if writes {
                return true;
            }
            p += len;
        }
    }
    false
}

pub(super) fn run_post_gvn_licm(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &mut Vec<BlockId>,
    t: &mut OptTables,
    mem: &GvnMemInfo,
) -> bool {
    let has_loop = active_blocks.iter().any(|blk_id| {
        b.blocks.get(blk_id).is_some_and(|blk| {
            blk.merge.as_ref().is_some_and(|m| {
                m.len() >= 3 && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE
            })
        })
    });
    if !has_loop {
        return false;
    }

    let mut any_hoisted = false;
    for _round in 0..4 {
        let dom = DomTree::build(b, entry);
        if dom.rpo.is_empty() {
            break;
        }
        let mut protected_targets: HashSet<BlockId> = HashSet::new();
        protected_targets.insert(entry);
        for &blk_id in &dom.rpo {
            if let Some(blk) = b.blocks.get(&blk_id)
                && let Some(ref merge) = blk.merge
                && !merge.is_empty()
            {
                let mopc = (merge[0] & 0xFFFF) as u16;
                if mopc == op::SELECTION_MERGE && merge.len() >= 2 {
                    protected_targets.insert(merge[1]);
                } else if mopc == op::LOOP_MERGE && merge.len() >= 3 {
                    protected_targets.insert(merge[1]);
                    protected_targets.insert(merge[2]);
                }
            }
        }

        struct LoopCand {
            h_blk_id: BlockId,
            pre_blk_id: BlockId,
            uncond_pre: bool,
            loop_rpos: Vec<usize>,
            exiting_and_latches: Vec<usize>,
        }

        let mut loops: Vec<LoopCand> = Vec::new();
        for (h_rpo, &h_blk_id) in dom.rpo.iter().enumerate() {
            let is_loop_hdr = b.blocks.get(&h_blk_id).is_some_and(|blk| {
                blk.merge.as_ref().is_some_and(|m| {
                    m.len() >= 3 && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE
                })
            });
            if !is_loop_hdr {
                continue;
            }
            let back_preds: Vec<usize> = dom.preds[h_rpo]
                .iter()
                .copied()
                .filter(|&p| dom.dominates(h_rpo, p))
                .collect();
            if back_preds.is_empty() {
                continue;
            }
            let mut body_set: HashSet<usize> = HashSet::new();
            body_set.insert(h_rpo);
            let mut work = back_preds.clone();
            while let Some(x) = work.pop() {
                if body_set.insert(x) {
                    work.extend(dom.preds[x].iter().copied());
                }
            }
            if !body_set.iter().all(|&x| dom.dominates(h_rpo, x)) {
                continue;
            }
            let outside_preds: Vec<usize> = dom.preds[h_rpo]
                .iter()
                .copied()
                .filter(|p| !body_set.contains(p))
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let pre_rpo = outside_preds[0];
            let pre_blk_id = dom.rpo[pre_rpo];
            let uncond_pre = b
                .blocks
                .get(&pre_blk_id)
                .and_then(|blk| blk.term.as_deref())
                .is_some_and(|term| {
                    term.len() >= 2
                        && (term[0] & 0xFFFF) as u16 == op::BRANCH
                        && term[1] == h_blk_id
                });
            if !uncond_pre && protected_targets.contains(&h_blk_id) {
                continue;
            }
            let mut loop_rpos: Vec<usize> = body_set.iter().copied().collect();
            loop_rpos.sort_unstable();
            let mut exiting_and_latches = back_preds;
            for &u in &loop_rpos {
                let u_blk_id = dom.rpo[u];
                let succs = b
                    .blocks
                    .get(&u_blk_id)
                    .and_then(|blk| blk.term.as_deref())
                    .map(term_succs)
                    .unwrap_or_default();
                let exits_loop = succs.is_empty()
                    || succs
                        .iter()
                        .any(|s| dom.pos.get(s).is_none_or(|si| !body_set.contains(si)));
                if exits_loop && !exiting_and_latches.contains(&u) {
                    exiting_and_latches.push(u);
                }
            }
            loops.push(LoopCand {
                h_blk_id,
                pre_blk_id,
                uncond_pre,
                loop_rpos,
                exiting_and_latches,
            });
        }

        if loops.is_empty() {
            break;
        }
        loops.sort_by_key(|lp| lp.loop_rpos.len());

        let mut created_preheader = false;
        let mut round_hoisted = false;
        for lp in loops {
            struct CandInst {
                blk_id: BlockId,
                id: SpvId,
                is_anchor: bool,
                operands: Vec<SpvId>,
            }
            let has_sb_or_psb_write = loop_writes_sb_or_psb(b, &dom, &lp.loop_rpos, t, mem);
            let mut def_in_loop: HashSet<SpvId> = HashSet::new();
            let mut cands: Vec<CandInst> = Vec::new();
            for &u in &lp.loop_rpos {
                let blk_id = dom.rpo[u];
                let Some(blk) = b.blocks.get(&blk_id) else {
                    continue;
                };
                let is_guaranteed = lp
                    .exiting_and_latches
                    .iter()
                    .all(|&e| dom.dominates(u, e));
                for phi in &blk.phis {
                    def_in_loop.insert(phi.id);
                }
                let mut p = 0usize;
                while p < blk.insts.len() {
                    let len = (blk.insts[p] >> 16) as usize;
                    let opc = (blk.insts[p] & 0xFFFF) as u16;
                    if len == 0 || p + len > blk.insts.len() {
                        break;
                    }
                    let inst = &blk.insts[p..p + len];
                    if !is_void_op(opc) && len >= 3 {
                        let id = inst[2];
                        def_in_loop.insert(id);
                        if let Some(is_anchor) = classify_licm_inst(
                            opc,
                            inst,
                            is_guaranteed,
                            has_sb_or_psb_write,
                            b,
                            mem,
                        )
                        {
                            let mut operands = Vec::new();
                            for_each_id_operand(opc, len, |k| operands.push(inst[k]));
                            cands.push(CandInst {
                                blk_id,
                                id,
                                is_anchor,
                                operands,
                            });
                        }
                    }
                    p += len;
                }
            }

            let mut inv_set: HashSet<SpvId> = HashSet::new();
            loop {
                let mut added = false;
                for c in &cands {
                    if inv_set.contains(&c.id) {
                        continue;
                    }
                    if c.operands
                        .iter()
                        .all(|op_id| !def_in_loop.contains(op_id) || inv_set.contains(op_id))
                    {
                        inv_set.insert(c.id);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }

            let mut cand_by_id: HashMap<SpvId, usize> = HashMap::with_capacity(cands.len());
            for (ci, c) in cands.iter().enumerate() {
                cand_by_id.insert(c.id, ci);
            }
            let mut want: HashSet<SpvId> = HashSet::new();
            let mut work: Vec<SpvId> = Vec::new();
            for c in &cands {
                if c.is_anchor && inv_set.contains(&c.id) && want.insert(c.id) {
                    work.push(c.id);
                }
            }
            if want.is_empty() {
                continue;
            }
            while let Some(v) = work.pop() {
                if let Some(&ci) = cand_by_id.get(&v) {
                    for &op_id in &cands[ci].operands {
                        if inv_set.contains(&op_id) && want.insert(op_id) {
                            work.push(op_id);
                        }
                    }
                }
            }

            let mut touched_blks: HashSet<BlockId> = HashSet::new();
            for &id in &want {
                if let Some(&ci) = cand_by_id.get(&id) {
                    touched_blks.insert(cands[ci].blk_id);
                }
            }
            let mut extracted: HashMap<SpvId, Vec<u32>> = HashMap::with_capacity(want.len());
            for blk_id in touched_blks {
                let Some(blk) = b.blocks.get_mut(&blk_id) else {
                    continue;
                };
                let raw = std::mem::take(&mut blk.insts);
                let mut kept = Vec::with_capacity(raw.len());
                let mut p = 0usize;
                while p < raw.len() {
                    let len = (raw[p] >> 16) as usize;
                    let opc = (raw[p] & 0xFFFF) as u16;
                    if len == 0 || p + len > raw.len() {
                        break;
                    }
                    if !is_void_op(opc) && len >= 3 && want.contains(&raw[p + 2]) {
                        extracted.insert(raw[p + 2], raw[p..p + len].to_vec());
                    } else {
                        kept.extend_from_slice(&raw[p..p + len]);
                    }
                    p += len;
                }
                blk.insts = kept;
            }

            let mut ordered: Vec<u32> = Vec::new();
            let mut remaining: HashSet<SpvId> = want.clone();
            let mut emit_list: Vec<SpvId> = cands
                .iter()
                .filter(|c| want.contains(&c.id))
                .map(|c| c.id)
                .collect();
            while !emit_list.is_empty() {
                let mut next_list = Vec::new();
                let mut progress = false;
                for id in emit_list {
                    let ci = cand_by_id[&id];
                    let ready = cands[ci]
                        .operands
                        .iter()
                        .all(|op_id| !remaining.contains(op_id));
                    if ready {
                        if let Some(words) = extracted.remove(&id) {
                            ordered.extend_from_slice(&words);
                        }
                        remaining.remove(&id);
                        progress = true;
                    } else {
                        next_list.push(id);
                    }
                }
                emit_list = next_list;
                if !progress {
                    break;
                }
            }

            let target_pre = if lp.uncond_pre {
                lp.pre_blk_id
            } else {
                let pre_id = b.new_block();
                t.ensure_len(b.next_id as usize);
                b.terminate_branch(pre_id, lp.h_blk_id);
                if let Some(pblk) = b.blocks.get_mut(&lp.pre_blk_id) {
                    if let Some(ref mut term) = pblk.term {
                        rewrite_branch_target(term, lp.h_blk_id, pre_id);
                    }
                    for s in &mut pblk.succs {
                        if *s == lp.h_blk_id {
                            *s = pre_id;
                        }
                    }
                }
                if let Some(hblk) = b.blocks.get_mut(&lp.h_blk_id) {
                    for phi in &mut hblk.phis {
                        for (_, pred) in &mut phi.incoming {
                            if *pred == lp.pre_blk_id {
                                *pred = pre_id;
                            }
                        }
                    }
                }
                if let Some(pos) = active_blocks.iter().position(|&id| id == lp.h_blk_id) {
                    active_blocks.insert(pos, pre_id);
                } else {
                    active_blocks.push(pre_id);
                }
                created_preheader = true;
                pre_id
            };

            if let Some(pre_blk) = b.blocks.get_mut(&target_pre) {
                pre_blk.insts.extend_from_slice(&ordered);
            }
            round_hoisted = true;
            any_hoisted = true;
            if created_preheader {
                break;
            }
        }
        if !created_preheader || !round_hoisted {
            break;
        }
    }
    any_hoisted
}
