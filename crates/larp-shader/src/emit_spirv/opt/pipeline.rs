use super::*;

pub(in crate::emit_spirv) fn optimize(b: &mut SpvBuilder, block_order: &[BlockId]) -> Vec<BlockId> {
    if !opt_enabled() || block_order.is_empty() {
        return block_order.to_vec();
    }
    optimize_with_ssa(b, block_order, opt_ssa_enabled())
}

pub(super) fn optimize_with_ssa(
    b: &mut SpvBuilder,
    block_order: &[BlockId],
    ssa_enabled: bool,
) -> Vec<BlockId> {
    if block_order.is_empty() {
        return Vec::new();
    }
    let mut t = OptTables::new(b.next_id as usize);

    let mut off = 0usize;
    while off < b.annotations.len() {
        let len = (b.annotations[off] >> 16) as usize;
        if len == 0 || off + len > b.annotations.len() {
            break;
        }
        if len >= 2 {
            let target = b.annotations[off + 1] as usize;
            if target < t.is_decorated.len() {
                t.is_decorated[target] = true;
            }
        }
        off += len;
    }

    off = 0;
    while off < b.globals.len() {
        let w0 = b.globals[off];
        let len = (w0 >> 16) as usize;
        let opc = (w0 & 0xFFFF) as u16;
        if len == 0 || off + len > b.globals.len() {
            break;
        }
        match opc {
            op::TYPE_INT if len >= 4 => {
                let id = b.globals[off + 1] as usize;
                let width = b.globals[off + 2];
                let signed = b.globals[off + 3];
                if id < t.val_ty.len() {
                    if width == 32 && signed == 0 {
                        t.is_u32_ty[id] = true;
                    } else if width == 32 && signed == 1 {
                        t.is_i32_ty[id] = true;
                    } else if width == 64 && signed == 0 {
                        t.is_u64_ty[id] = true;
                    }
                }
            }
            op::CONSTANT_TRUE if len >= 3 => {
                let ty = b.globals[off + 1];
                let id = b.globals[off + 2] as usize;
                if id < t.val_ty.len() {
                    t.val_ty[id] = ty;
                    t.const_bool[id] = Some(true);
                }
            }
            op::CONSTANT_FALSE if len >= 3 => {
                let ty = b.globals[off + 1];
                let id = b.globals[off + 2] as usize;
                if id < t.val_ty.len() {
                    t.val_ty[id] = ty;
                    t.const_bool[id] = Some(false);
                }
            }
            op::CONSTANT if len >= 4 => {
                let ty = b.globals[off + 1];
                let id = b.globals[off + 2] as usize;
                let ty_i = ty as usize;
                if id < t.val_ty.len() {
                    t.val_ty[id] = ty;
                    if ty_i < t.val_ty.len() && (t.is_u32_ty[ty_i] || t.is_i32_ty[ty_i]) && len == 4
                    {
                        t.const_u32[id] = Some(b.globals[off + 3]);
                    } else if ty_i < t.val_ty.len() && t.is_u64_ty[ty_i] && len == 5 {
                        let v = u64::from(b.globals[off + 3]) | (u64::from(b.globals[off + 4]) << 32);
                        t.const_u64[id] = Some(v);
                    }
                }
            }
            op::CONSTANT_COMPOSITE | op::UNDEF | op::VARIABLE if len >= 3 => {
                let ty = b.globals[off + 1];
                let id = b.globals[off + 2] as usize;
                if id < t.val_ty.len() {
                    t.val_ty[id] = ty;
                }
            }
            _ => {}
        }
        off += len;
    }

    off = 0;
    while off < b.local_vars.len() {
        let w0 = b.local_vars[off];
        let len = (w0 >> 16) as usize;
        let opc = (w0 & 0xFFFF) as u16;
        if len == 0 || off + len > b.local_vars.len() {
            break;
        }
        if opc == op::VARIABLE && len >= 4 {
            let ty = b.local_vars[off + 1];
            let id = b.local_vars[off + 2] as usize;
            if id < t.val_ty.len() {
                t.val_ty[id] = ty;
                t.is_local_var[id] = true;
            }
        }
        off += len;
    }

    for &blk_id in block_order {
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        for phi in &blk.phis {
            if (phi.id as usize) < t.val_ty.len() {
                t.val_ty[phi.id as usize] = phi.res_ty;
            }
        }
        let mut p = 0usize;
        while p < blk.insts.len() {
            let w0 = blk.insts[p];
            let len = (w0 >> 16) as usize;
            let opc = (w0 & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if !is_void_op(opc) && len >= 3 {
                let ty = blk.insts[p + 1];
                let id = blk.insts[p + 2] as usize;
                if id < t.val_ty.len() {
                    t.val_ty[id] = ty;
                }
            }
            p += len;
        }
    }

    let mut active_blocks: Vec<BlockId> = block_order.to_vec();
    let entry = active_blocks[0];
    prune_unreachable(b, entry, &mut active_blocks, &mut t);
    merge_structured_blocks(b, entry, &mut active_blocks, &mut t);

    let mut def_construct: HashMap<SpvId, Vec<SpvId>> = HashMap::new();
    let mut last_imm_load_ptr: Vec<bool> = Vec::new();
    let mut ssa_promoted = false;

    for pass in 0..2 {
        let mut changed = false;
        let mut branch_folded = false;

        for &blk_id in &active_blocks {
            let Some(mut blk) = b.blocks.remove(&blk_id) else {
                continue;
            };

            let mut new_phis = Vec::with_capacity(blk.phis.len());
            for mut phi in std::mem::take(&mut blk.phis) {
                let mut same: Option<SpvId> = None;
                let mut trivial = true;
                for (val, _) in &mut phi.incoming {
                    *val = resolve(&mut t.alias, *val);
                    if *val == phi.id {
                        continue;
                    }
                    match same {
                        None => same = Some(*val),
                        Some(prev) if prev == *val => {}
                        Some(_) => trivial = false,
                    }
                }
                if trivial
                    && let Some(v) = same
                    && (phi.id as usize) < t.val_ty.len()
                    && !t.is_decorated[phi.id as usize]
                    && t.val_ty[v as usize] == phi.res_ty
                {
                    t.alias[phi.id as usize] = v;
                    t.removed[phi.id as usize] = true;
                    changed = true;
                } else {
                    new_phis.push(phi);
                }
            }
            blk.phis = new_phis;

            let mut local_val: HashMap<SpvId, SpvId> = HashMap::new();
            let old_insts = std::mem::take(&mut blk.insts);
            let mut kept: Vec<u32> = Vec::with_capacity(old_insts.len());
            let mut p = 0usize;
            while p < old_insts.len() {
                let w0 = old_insts[p];
                let len = (w0 >> 16) as usize;
                let opc = (w0 & 0xFFFF) as u16;
                if len == 0 || p + len > old_insts.len() {
                    break;
                }
                let mut inst = old_insts[p..p + len].to_vec();
                p += len;
                for_each_id_operand(opc, len, |k| {
                    inst[k] = resolve(&mut t.alias, inst[k]);
                });

                if opc == op::STORE && len == 3 {
                    let ptr = inst[1];
                    let val = inst[2];
                    if (ptr as usize) < t.is_local_var.len() && t.is_local_var[ptr as usize] {
                        if local_val.get(&ptr) == Some(&val) {
                            changed = true;
                            continue;
                        }
                        local_val.insert(ptr, val);
                    }
                    kept.extend_from_slice(&inst);
                    continue;
                }

                if is_void_op(opc) || len < 3 {
                    kept.extend_from_slice(&inst);
                    continue;
                }

                let ty = inst[1];
                let id = inst[2];
                let mut repl: Option<SpvId> = None;

                match opc {
                    op::LOAD if len == 4 => {
                        let ptr = inst[3];
                        if (ptr as usize) < t.is_local_var.len() && t.is_local_var[ptr as usize] {
                            if let Some(&v) = local_val.get(&ptr)
                                && (v as usize) < t.val_ty.len()
                                && t.val_ty[v as usize] == ty
                            {
                                repl = Some(v);
                            } else {
                                local_val.insert(ptr, id);
                            }
                        }
                    }
                    op::BITCAST if len == 4 => {
                        let src = inst[3];
                        if (src as usize) < t.val_ty.len() && t.val_ty[src as usize] == ty {
                            repl = Some(src);
                        } else if (src as usize) < t.const_u32.len()
                            && let Some(c) = t.const_u32[src as usize]
                            && let Some(cid) = t.mk_int32(b, ty, c)
                        {
                            repl = Some(cid);
                        } else if (src as usize) < t.def_bitcast.len()
                            && t.def_bitcast[src as usize] != 0
                        {
                            let orig = resolve(&mut t.alias, t.def_bitcast[src as usize]);
                            if (orig as usize) < t.val_ty.len() && t.val_ty[orig as usize] == ty {
                                repl = Some(orig);
                            } else {
                                inst[3] = orig;
                                if (id as usize) < t.def_bitcast.len() {
                                    t.def_bitcast[id as usize] = orig;
                                }
                            }
                        } else if (id as usize) < t.def_bitcast.len() {
                            t.def_bitcast[id as usize] = src;
                        }
                    }
                    op::U_CONVERT if len == 4 => {
                        let src = inst[3] as usize;
                        if src < t.const_u32.len()
                            && let Some(c) = t.const_u32[src]
                            && let Some(cid) = t.mk_u64(b, ty, u64::from(c))
                        {
                            repl = Some(cid);
                        }
                    }
                    op::S_CONVERT if len == 4 => {
                        let src = inst[3] as usize;
                        if src < t.const_u32.len()
                            && let Some(c) = t.const_u32[src]
                            && let Some(cid) = t.mk_u64(b, ty, (c as i32 as i64) as u64)
                        {
                            repl = Some(cid);
                        }
                    }
                    op::NOT if len == 4 => {
                        let src = inst[3] as usize;
                        if src < t.const_u32.len()
                            && let Some(c) = t.const_u32[src]
                        {
                            repl = t.mk_int32(b, ty, !c);
                        } else if src < t.const_u64.len()
                            && let Some(c) = t.const_u64[src]
                        {
                            repl = t.mk_u64(b, ty, !c);
                        }
                    }
                    op::LOGICAL_NOT if len == 4 => {
                        let src = inst[3];
                        if (src as usize) < t.def_not.len() && t.def_not[src as usize] != 0 {
                            repl = Some(resolve(&mut t.alias, t.def_not[src as usize]));
                        } else if (src as usize) < t.const_bool.len()
                            && let Some(bv) = t.const_bool[src as usize]
                        {
                            repl = Some(t.mk_bool(b, !bv));
                        }
                        if repl.is_none() && (id as usize) < t.def_not.len() {
                            t.def_not[id as usize] = src;
                        }
                    }
                    op::SELECT if len == 6 => {
                        let (cond, a, bv) = (inst[3], inst[4], inst[5]);
                        if a == bv {
                            repl = Some(a);
                        } else if (cond as usize) < t.const_bool.len()
                            && let Some(c) = t.const_bool[cond as usize]
                        {
                            repl = Some(if c { a } else { bv });
                        }
                    }
                    op::LOGICAL_AND if len == 5 => {
                        let (a, bv) = (inst[3], inst[4]);
                        let ca = t.const_bool.get(a as usize).copied().flatten();
                        let cb = t.const_bool.get(bv as usize).copied().flatten();
                        if a == bv {
                            repl = Some(a);
                        } else if ca == Some(true) {
                            repl = Some(bv);
                        } else if cb == Some(true) {
                            repl = Some(a);
                        } else if ca == Some(false) || cb == Some(false) {
                            repl = Some(t.mk_bool(b, false));
                        }
                    }
                    op::LOGICAL_OR if len == 5 => {
                        let (a, bv) = (inst[3], inst[4]);
                        let ca = t.const_bool.get(a as usize).copied().flatten();
                        let cb = t.const_bool.get(bv as usize).copied().flatten();
                        if a == bv {
                            repl = Some(a);
                        } else if ca == Some(false) {
                            repl = Some(bv);
                        } else if cb == Some(false) {
                            repl = Some(a);
                        } else if ca == Some(true) || cb == Some(true) {
                            repl = Some(t.mk_bool(b, true));
                        }
                    }
                    op::LOGICAL_EQUAL | op::LOGICAL_NOT_EQUAL if len == 5 => {
                        let ca = t.const_bool.get(inst[3] as usize).copied().flatten();
                        let cb = t.const_bool.get(inst[4] as usize).copied().flatten();
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            let res = if opc == op::LOGICAL_EQUAL {
                                va == vb
                            } else {
                                va != vb
                            };
                            repl = Some(t.mk_bool(b, res));
                        }
                    }
                    op::I_ADD
                    | op::I_SUB
                    | op::I_MUL
                    | op::BITWISE_AND
                    | op::BITWISE_OR
                    | op::BITWISE_XOR
                    | op::SHIFT_LEFT_LOGICAL
                    | op::SHIFT_RIGHT_LOGICAL
                    | op::SHIFT_RIGHT_ARITHMETIC
                        if len == 5 =>
                    {
                        let (a, bv) = (inst[3], inst[4]);
                        let ca32 = t.const_u32.get(a as usize).copied().flatten();
                        let cb32 = t.const_u32.get(bv as usize).copied().flatten();
                        if let (Some(va), Some(vb)) = (ca32, cb32) {
                            let folded = match opc {
                                op::I_ADD => Some(va.wrapping_add(vb)),
                                op::I_SUB => Some(va.wrapping_sub(vb)),
                                op::I_MUL => Some(va.wrapping_mul(vb)),
                                op::BITWISE_AND => Some(va & vb),
                                op::BITWISE_OR => Some(va | vb),
                                op::BITWISE_XOR => Some(va ^ vb),
                                op::SHIFT_LEFT_LOGICAL if vb < 32 => Some(va << vb),
                                op::SHIFT_RIGHT_LOGICAL if vb < 32 => Some(va >> vb),
                                op::SHIFT_RIGHT_ARITHMETIC if vb < 32 => {
                                    Some(((va as i32) >> vb) as u32)
                                }
                                _ => None,
                            };
                            if let Some(fv) = folded {
                                repl = t.mk_int32(b, ty, fv);
                            }
                        } else {
                            let ca64 = t.const_u64.get(a as usize).copied().flatten();
                            let cb64 = t.const_u64.get(bv as usize).copied().flatten();
                            if let (Some(va), Some(vb)) = (ca64, cb64) {
                                let folded = match opc {
                                    op::I_ADD => Some(va.wrapping_add(vb)),
                                    op::I_SUB => Some(va.wrapping_sub(vb)),
                                    op::I_MUL => Some(va.wrapping_mul(vb)),
                                    op::BITWISE_AND => Some(va & vb),
                                    op::BITWISE_OR => Some(va | vb),
                                    op::BITWISE_XOR => Some(va ^ vb),
                                    op::SHIFT_LEFT_LOGICAL if vb < 64 => Some(va << vb),
                                    op::SHIFT_RIGHT_LOGICAL if vb < 64 => Some(va >> vb),
                                    op::SHIFT_RIGHT_ARITHMETIC if vb < 64 => {
                                        Some(((va as i64) >> vb) as u64)
                                    }
                                    _ => None,
                                };
                                if let Some(fv) = folded {
                                    repl = t.mk_u64(b, ty, fv);
                                }
                            } else {
                                match opc {
                                    op::I_ADD | op::BITWISE_OR | op::BITWISE_XOR => {
                                        if ca32 == Some(0) || ca64 == Some(0) {
                                            repl = Some(bv);
                                        } else if cb32 == Some(0) || cb64 == Some(0) {
                                            repl = Some(a);
                                        } else if opc == op::BITWISE_OR && a == bv {
                                            repl = Some(a);
                                        }
                                    }
                                    op::I_SUB
                                    | op::SHIFT_LEFT_LOGICAL
                                    | op::SHIFT_RIGHT_LOGICAL
                                    | op::SHIFT_RIGHT_ARITHMETIC => {
                                        if cb32 == Some(0) || cb64 == Some(0) {
                                            repl = Some(a);
                                        }
                                    }
                                    op::BITWISE_AND => {
                                        if a == bv {
                                            repl = Some(a);
                                        } else if ca32 == Some(u32::MAX) || ca64 == Some(u64::MAX) {
                                            repl = Some(bv);
                                        } else if cb32 == Some(u32::MAX) || cb64 == Some(u64::MAX) {
                                            repl = Some(a);
                                        } else if ca32 == Some(0) || ca64 == Some(0) {
                                            repl = Some(a);
                                        } else if cb32 == Some(0) || cb64 == Some(0) {
                                            repl = Some(bv);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    op::I_EQUAL
                    | op::I_NOT_EQUAL
                    | op::U_GREATER_THAN
                    | op::U_GREATER_THAN_EQUAL
                    | op::U_LESS_THAN
                    | op::U_LESS_THAN_EQUAL
                    | op::S_GREATER_THAN
                    | op::S_GREATER_THAN_EQUAL
                    | op::S_LESS_THAN
                    | op::S_LESS_THAN_EQUAL
                        if len == 5 =>
                    {
                        let (a, bv) = (inst[3] as usize, inst[4] as usize);
                        let ca32 = t.const_u32.get(a).copied().flatten();
                        let cb32 = t.const_u32.get(bv).copied().flatten();
                        if let (Some(va), Some(vb)) = (ca32, cb32) {
                            let res = match opc {
                                op::I_EQUAL => va == vb,
                                op::I_NOT_EQUAL => va != vb,
                                op::U_GREATER_THAN => va > vb,
                                op::U_GREATER_THAN_EQUAL => va >= vb,
                                op::U_LESS_THAN => va < vb,
                                op::U_LESS_THAN_EQUAL => va <= vb,
                                op::S_GREATER_THAN => (va as i32) > (vb as i32),
                                op::S_GREATER_THAN_EQUAL => (va as i32) >= (vb as i32),
                                op::S_LESS_THAN => (va as i32) < (vb as i32),
                                op::S_LESS_THAN_EQUAL => (va as i32) <= (vb as i32),
                                _ => unreachable!(),
                            };
                            repl = Some(t.mk_bool(b, res));
                        } else {
                            let ca64 = t.const_u64.get(a).copied().flatten();
                            let cb64 = t.const_u64.get(bv).copied().flatten();
                            if let (Some(va), Some(vb)) = (ca64, cb64) {
                                let res = match opc {
                                    op::I_EQUAL => va == vb,
                                    op::I_NOT_EQUAL => va != vb,
                                    op::U_GREATER_THAN => va > vb,
                                    op::U_GREATER_THAN_EQUAL => va >= vb,
                                    op::U_LESS_THAN => va < vb,
                                    op::U_LESS_THAN_EQUAL => va <= vb,
                                    op::S_GREATER_THAN => (va as i64) > (vb as i64),
                                    op::S_GREATER_THAN_EQUAL => (va as i64) >= (vb as i64),
                                    op::S_LESS_THAN => (va as i64) < (vb as i64),
                                    op::S_LESS_THAN_EQUAL => (va as i64) <= (vb as i64),
                                    _ => unreachable!(),
                                };
                                repl = Some(t.mk_bool(b, res));
                            }
                        }
                    }
                    op::EXT_INST if len == 7 => {
                        let gop = inst[4];
                        let ca = t.const_u32.get(inst[5] as usize).copied().flatten();
                        let cb = t.const_u32.get(inst[6] as usize).copied().flatten();
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            let folded = match gop {
                                glsl_op::U_MIN => Some(va.min(vb)),
                                glsl_op::U_MAX => Some(va.max(vb)),
                                glsl_op::S_MIN => Some((va as i32).min(vb as i32) as u32),
                                glsl_op::S_MAX => Some((va as i32).max(vb as i32) as u32),
                                _ => None,
                            };
                            if let Some(fv) = folded {
                                repl = t.mk_int32(b, ty, fv);
                            }
                        }
                    }
                    op::COMPOSITE_CONSTRUCT if len >= 4 => {
                        def_construct.insert(id, inst[3..].to_vec());
                    }
                    op::COMPOSITE_EXTRACT if len == 5 => {
                        let agg = inst[3];
                        let idx = inst[4] as usize;
                        if let Some(elems) = def_construct.get(&agg)
                            && let Some(&el) = elems.get(idx)
                        {
                            let r = resolve(&mut t.alias, el);
                            if (r as usize) < t.val_ty.len() && t.val_ty[r as usize] == ty {
                                repl = Some(r);
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(r) = repl
                    && (id as usize) < t.val_ty.len()
                    && !t.is_decorated[id as usize]
                    && t.val_ty[r as usize] == ty
                {
                    t.alias[id as usize] = r;
                    t.removed[id as usize] = true;
                    changed = true;
                } else {
                    kept.extend_from_slice(&inst);
                }
            }

            if !kept.is_empty() {
                let mut offsets = Vec::new();
                let mut q = 0usize;
                while q < kept.len() {
                    let len = (kept[q] >> 16) as usize;
                    if len == 0 || q + len > kept.len() {
                        break;
                    }
                    offsets.push((q, len));
                    q += len;
                }
                let mut overwritten: HashSet<SpvId> = HashSet::new();
                let mut drop_idx = vec![false; offsets.len()];
                let mut any_drop = false;
                for (idx, &(s, len)) in offsets.iter().enumerate().rev() {
                    let opc = (kept[s] & 0xFFFF) as u16;
                    if opc == op::STORE && len == 3 {
                        let ptr = kept[s + 1];
                        if (ptr as usize) < t.is_local_var.len() && t.is_local_var[ptr as usize] {
                            if !overwritten.insert(ptr) {
                                drop_idx[idx] = true;
                                any_drop = true;
                                changed = true;
                            }
                            continue;
                        }
                    }
                    for_each_id_operand(opc, len, |k| {
                        let op_id = kept[s + k];
                        if (op_id as usize) < t.is_local_var.len()
                            && t.is_local_var[op_id as usize]
                        {
                            overwritten.remove(&op_id);
                        }
                    });
                }
                if any_drop {
                    let mut pruned = Vec::with_capacity(kept.len());
                    for (idx, &(s, len)) in offsets.iter().enumerate() {
                        if !drop_idx[idx] {
                            pruned.extend_from_slice(&kept[s..s + len]);
                        }
                    }
                    kept = pruned;
                }
            }

            blk.insts = kept;

            if let Some(ref mut term) = blk.term
                && term.len() > 1
            {
                let opc = (term[0] & 0xFFFF) as u16;
                if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE) {
                    term[1] = resolve(&mut t.alias, term[1]);
                }
                if opc == op::BRANCH_CONDITIONAL
                    && term.len() >= 4
                    && !blk
                        .merge
                        .as_ref()
                        .is_some_and(|m| !m.is_empty() && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE)
                    && let Some(cv) = t.const_bool.get(term[1] as usize).copied().flatten()
                {
                    let dst = if cv { term[2] } else { term[3] };
                    blk.merge = None;
                    *term = vec![(2u32 << 16) | u32::from(op::BRANCH), dst];
                    blk.succs = vec![dst];
                    branch_folded = true;
                    changed = true;
                }
            }

            b.blocks.insert(blk_id, blk);
        }

        if branch_folded {
            prune_unreachable(b, entry, &mut active_blocks, &mut t);
            if merge_structured_blocks(b, entry, &mut active_blocks, &mut t) {
                changed = true;
            }
        }

        let (dom_changed, mem_info) =
            run_domtree_gvn_facts(b, entry, &mut active_blocks, &mut t);
        if dom_changed {
            changed = true;
        }
        if run_post_gvn_licm(b, entry, &mut active_blocks, &mut t, &mem_info) {
            changed = true;
        }
        last_imm_load_ptr = mem_info.imm_load_ptr;

        for &blk_id in &active_blocks {
            if let Some(blk) = b.blocks.get_mut(&blk_id) {
                for phi in &mut blk.phis {
                    for (val, _) in &mut phi.incoming {
                        *val = resolve(&mut t.alias, *val);
                    }
                }
            }
        }

        if ssa_enabled && !ssa_promoted {
            let dom = DomTree::build(b, entry);
            if promote_scalar_locals_ssa(b, &dom, &active_blocks, &mut t) {
                ssa_promoted = true;
                changed = true;
            }
            if eliminate_dead_local_stores(b, &dom, &active_blocks, &mut t) {
                changed = true;
            }
        }

        if !changed || pass == 1 {
            break;
        }
    }

    retype_bitcast_phis_and_selects(b, &active_blocks, &mut t);

    let n_ids = t.val_ty.len();
    let mut use_count: Vec<u32> = vec![0; n_ids];
    let mut local_var_read: Vec<bool> = vec![false; n_ids];

    for &blk_id in &active_blocks {
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        for phi in &blk.phis {
            for &(val, _) in &phi.incoming {
                if (val as usize) < n_ids {
                    use_count[val as usize] = use_count[val as usize].saturating_add(1);
                }
            }
        }
        let mut p = 0usize;
        while p < blk.insts.len() {
            let w0 = blk.insts[p];
            let len = (w0 >> 16) as usize;
            let opc = (w0 & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = blk.insts[p + 1];
                let val = blk.insts[p + 2];
                if (val as usize) < n_ids {
                    use_count[val as usize] = use_count[val as usize].saturating_add(1);
                }
                if (ptr as usize) < n_ids && !t.is_local_var[ptr as usize] {
                    use_count[ptr as usize] = use_count[ptr as usize].saturating_add(1);
                }
            } else {
                for_each_id_operand(opc, len, |k| {
                    let op_id = blk.insts[p + k] as usize;
                    if op_id < n_ids {
                        use_count[op_id] = use_count[op_id].saturating_add(1);
                        if t.is_local_var[op_id] {
                            local_var_read[op_id] = true;
                        }
                    }
                });
            }
            p += len;
        }
        if let Some(ref term) = blk.term
            && term.len() > 1
        {
            let opc = (term[0] & 0xFFFF) as u16;
            if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE) {
                let op_id = term[1] as usize;
                if op_id < n_ids {
                    use_count[op_id] = use_count[op_id].saturating_add(1);
                }
            }
        }
    }

    for _dce_pass in 0..2 {
        let mut any_removed = false;
        for &blk_id in active_blocks.iter().rev() {
            let Some(blk) = b.blocks.get_mut(&blk_id) else {
                continue;
            };
            if !blk.insts.is_empty() {
                let mut offsets = Vec::new();
                let mut p = 0usize;
                while p < blk.insts.len() {
                    let len = (blk.insts[p] >> 16) as usize;
                    if len == 0 || p + len > blk.insts.len() {
                        break;
                    }
                    offsets.push((p, len));
                    p += len;
                }
                let mut drop_idx = vec![false; offsets.len()];
                let mut blk_drop = false;
                for (idx, &(s, len)) in offsets.iter().enumerate().rev() {
                    let opc = (blk.insts[s] & 0xFFFF) as u16;
                    if opc == op::STORE && len == 3 {
                        let ptr = blk.insts[s + 1] as usize;
                        if ptr < n_ids && t.is_local_var[ptr] && !local_var_read[ptr] {
                            drop_idx[idx] = true;
                            blk_drop = true;
                            any_removed = true;
                            let val = blk.insts[s + 2] as usize;
                            if val < n_ids {
                                use_count[val] = use_count[val].saturating_sub(1);
                            }
                        }
                        continue;
                    }
                    if is_void_op(opc) || len < 3 {
                        continue;
                    }
                    let id = blk.insts[s + 2] as usize;
                    let ptr_is_pure_load = opc == op::LOAD
                        && len >= 4
                        && (blk.insts[s + 3] as usize) < n_ids
                        && ((len == 4 && t.is_local_var[blk.insts[s + 3] as usize])
                            || ((blk.insts[s + 3] as usize) < last_imm_load_ptr.len()
                                && last_imm_load_ptr[blk.insts[s + 3] as usize]
                                && is_safe_load_mem_ops(&blk.insts[s..s + len])));
                    let is_bda_load = opc == op::FUNCTION_CALL
                        && len >= 4
                        && (b.fn_bda_load_ro_u32 == Some(blk.insts[s + 3])
                            || b.fn_bda_load_rw_u32 == Some(blk.insts[s + 3])
                            || b.fn_bda_load_ro_vec.contains(&Some(blk.insts[s + 3]))
                            || b.fn_bda_load_rw_vec.contains(&Some(blk.insts[s + 3])));
                    if id < n_ids
                        && use_count[id] == 0
                        && is_pure_op(opc, ptr_is_pure_load, is_bda_load)
                    {
                        drop_idx[idx] = true;
                        blk_drop = true;
                        any_removed = true;
                        t.removed[id] = true;
                        for_each_id_operand(opc, len, |k| {
                            let op_id = blk.insts[s + k] as usize;
                            if op_id < n_ids {
                                use_count[op_id] = use_count[op_id].saturating_sub(1);
                            }
                        });
                    }
                }
                if blk_drop {
                    let mut kept = Vec::with_capacity(blk.insts.len());
                    for (idx, &(s, len)) in offsets.iter().enumerate() {
                        if !drop_idx[idx] {
                            kept.extend_from_slice(&blk.insts[s..s + len]);
                        }
                    }
                    blk.insts = kept;
                }
            }

            if !blk.phis.is_empty() {
                let mut kept_phis = Vec::with_capacity(blk.phis.len());
                for phi in std::mem::take(&mut blk.phis) {
                    if (phi.id as usize) < n_ids && use_count[phi.id as usize] == 0 {
                        t.removed[phi.id as usize] = true;
                        any_removed = true;
                        for &(val, _) in &phi.incoming {
                            if (val as usize) < n_ids {
                                use_count[val as usize] = use_count[val as usize].saturating_sub(1);
                            }
                        }
                    } else {
                        kept_phis.push(phi);
                    }
                }
                blk.phis = kept_phis;
            }
        }
        if !any_removed {
            break;
        }
    }

    if !b.local_vars.is_empty() {
        let mut kept_vars = Vec::with_capacity(b.local_vars.len());
        let mut p = 0usize;
        while p < b.local_vars.len() {
            let len = (b.local_vars[p] >> 16) as usize;
            let opc = (b.local_vars[p] & 0xFFFF) as u16;
            if len == 0 || p + len > b.local_vars.len() {
                break;
            }
            if opc == op::VARIABLE && len >= 4 {
                let id = b.local_vars[p + 2] as usize;
                if id < n_ids && t.is_local_var[id] && !local_var_read[id] {
                    t.removed[id] = true;
                    p += len;
                    continue;
                }
            }
            kept_vars.extend_from_slice(&b.local_vars[p..p + len]);
            p += len;
        }
        b.local_vars = kept_vars;
    }

    strip_dead_meta(&mut b.annotations, &t.removed);
    strip_dead_meta(&mut b.names, &t.removed);
    active_blocks
}

pub(super) fn strip_dead_meta(words: &mut Vec<u32>, removed: &[bool]) {
    if words.is_empty() {
        return;
    }
    let mut kept = Vec::with_capacity(words.len());
    let mut p = 0usize;
    while p < words.len() {
        let len = (words[p] >> 16) as usize;
        if len == 0 || p + len > words.len() {
            break;
        }
        let target = if len >= 2 { words[p + 1] as usize } else { 0 };
        if target < removed.len() && removed[target] {
            p += len;
            continue;
        }
        kept.extend_from_slice(&words[p..p + len]);
        p += len;
    }
    *words = kept;
}
