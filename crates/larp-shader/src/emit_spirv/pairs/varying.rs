// Lane pairs: which values and branches vary per lane (W28 lane P1).

use std::collections::{HashMap, HashSet};

use super::super::builder::SpvBuilder;
use super::super::types::{BlockId, SpvId, builtin, op, storage};
use super::module::{
    decode_words, for_each_operand_id, has_side_effect, is_exit_term, is_subgroup_op,
    is_supported_subgroup_op, is_uniform_subgroup_result, merge_target, term_cond_targets,
};
use super::{
    ENTERED, Facts, IN_REGION, Inst, JOINED, LEAVES, LOOPS, MALFORMED, MEMORY, NOT_KNOWN, View,
    Why,
};

const PTR_ACCESS_CHAIN: u16 = 67;
const IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;

const LANE_BUILTINS: [u32; 4] = [
    builtin::SUBGROUP_LOCAL_INVOCATION_ID,
    builtin::LOCAL_INVOCATION_INDEX,
    builtin::LOCAL_INVOCATION_ID,
    builtin::GLOBAL_INVOCATION_ID,
];

const MASK_BUILTINS: [u32; 5] = [
    builtin::SUBGROUP_EQ_MASK,
    builtin::SUBGROUP_GE_MASK,
    builtin::SUBGROUP_GT_MASK,
    builtin::SUBGROUP_LE_MASK,
    builtin::SUBGROUP_LT_MASK,
];

// `Facts.head` maps every block inside a region to its outermost header (never the header itself); `Facts.join` maps each such header to its join.
pub(super) fn analyze(b: &SpvBuilder, v: &View, order: &[BlockId]) -> Result<Facts, Why> {
    if !v.wg_vars.is_empty() {
        return Err(MEMORY);
    }
    if v.builtin_of.values().any(|bi| MASK_BUILTINS.contains(bi) || *bi == builtin::WORKGROUP_SIZE) {
        return Err(NOT_KNOWN);
    }
    let private = decode_words(&b.globals)?
        .iter()
        .any(|i| i.opc == op::VARIABLE && i.words.get(3) == Some(&storage::PRIVATE));
    if private {
        return Err(NOT_KNOWN);
    }
    for blk in order {
        for inst in v.insts.get(blk).ok_or(MALFORMED)? {
            if inst.opc == op::CONTROL_BARRIER {
                return Err(MEMORY);
            }
            if is_subgroup_op(inst.opc) && !is_supported_subgroup_op(inst, v) {
                return Err(NOT_KNOWN);
            }
            if inst.opc != op::LOAD {
                let mut indirect = false;
                for_each_operand_id(inst, |id| {
                    indirect |= v.builtin_of.get(&id).is_some_and(|bi| LANE_BUILTINS.contains(bi));
                });
                if indirect {
                    return Err(NOT_KNOWN);
                }
            }
        }
    }
    let idx: HashMap<BlockId, usize> = order.iter().enumerate().map(|(i, &blk)| (blk, i)).collect();
    let n = order.len();
    let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (i, blk) in order.iter().enumerate() {
        let succs = &b.blocks.get(blk).ok_or(MALFORMED)?.succs;
        if succs.is_empty() {
            back[n].push(i);
        }
        for s in succs {
            back[*idx.get(s).ok_or(MALFORMED)?].push(i);
        }
    }
    let ipdom = idoms(&back, n);
    let mut f = Facts {
        var: HashSet::new(),
        var_fn_vars: HashSet::new(),
        head: HashMap::new(),
        join: HashMap::new(),
    };
    let pinned = pinned_fn_vars(b, v, order);
    f.var_fn_vars.extend(pinned.iter().copied());
    loop {
        let mut changed = false;
        while values_pass(b, v, order, &pinned, &mut f) {
            changed = true;
        }
        let was = std::mem::take(&mut f.join);
        let (head, join) = regions(b, order, &idx, &ipdom, v, &f)?;
        f.head = head;
        f.join = join;
        if !changed && was == f.join {
            break;
        }
    }
    for blk in order {
        if !f.head.contains_key(blk) {
            continue;
        }
        if v.insts[blk].iter().any(|i| is_subgroup_op(i.opc)) {
            return Err(IN_REGION);
        }
        if is_loop_header(b, *blk) {
            return Err(LOOPS);
        }
    }
    Ok(f)
}

fn is_loop_header(b: &SpvBuilder, blk: BlockId) -> bool {
    let merge = b.blocks.get(&blk).and_then(|d| d.merge.as_deref());
    merge.and_then(|m| m.first()).is_some_and(|&w| (w & 0xffff) as u16 == op::LOOP_MERGE)
}

// The variable a pointer is rooted in, through access chains and copies.
fn root_var(mut id: SpvId, v: &View) -> SpvId {
    while let Some(&(blk, k)) = v.defs.get(&id) {
        let inst = &v.insts[&blk][k];
        match inst.opc {
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | PTR_ACCESS_CHAIN | IN_BOUNDS_PTR_ACCESS_CHAIN
            | op::COPY_OBJECT
                if inst.words.len() > 3 =>
            {
                id = inst.words[3];
            }
            _ => break,
        }
    }
    id
}

// Function variables holding a per-lane value, tracked per block: a load varies only where its variable does.
fn values_pass(b: &SpvBuilder, v: &View, order: &[BlockId], pinned: &HashSet<SpvId>, f: &mut Facts) -> bool {
    let joins: HashSet<BlockId> = f.join.values().copied().collect();
    let mut more = false;
    let mut out: HashMap<BlockId, HashSet<SpvId>> = HashMap::new();
    loop {
        let mut moved = false;
        for blk in order {
            let mut held: HashSet<SpvId> = pinned.clone();
            for p in &v.preds[blk] {
                held.extend(out.get(p).into_iter().flatten().copied());
            }
            let regional = f.head.contains_key(blk);
            for phi in &b.blocks[blk].phis {
                if f.var.contains(&phi.id) {
                    continue;
                }
                if regional || joins.contains(blk) || phi.incoming.iter().any(|(x, _)| f.var.contains(x)) {
                    f.var.insert(phi.id);
                    more = true;
                }
            }
            for inst in &v.insts[blk] {
                if let Some(r) = inst.result
                    && !f.var.contains(&r)
                    && (regional || is_varying(inst, b, v, f, &held))
                {
                    f.var.insert(r);
                    more = true;
                }
                more |= track_store(inst, regional, v, f, pinned, &mut held);
            }
            if out.get(blk) != Some(&held) {
                out.insert(*blk, held);
                moved = true;
            }
        }
        if !moved {
            return more;
        }
    }
}

fn any_operand_var(inst: &Inst, f: &Facts) -> bool {
    let mut any = false;
    for_each_operand_id(inst, |id| any |= f.var.contains(&id));
    any
}

// Whether a pointer's own indices vary, through access chains and copies.
fn ptr_varies(mut id: SpvId, v: &View, f: &Facts) -> bool {
    while let Some(&(blk, k)) = v.defs.get(&id) {
        let inst = &v.insts[&blk][k];
        match inst.opc {
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | PTR_ACCESS_CHAIN | IN_BOUNDS_PTR_ACCESS_CHAIN
            | op::COPY_OBJECT
                if inst.words.len() > 3 =>
            {
                if inst.words[4..].iter().any(|x| f.var.contains(x)) {
                    return true;
                }
                id = inst.words[3];
            }
            _ => return f.var.contains(&id),
        }
    }
    f.var.contains(&id)
}

fn is_varying(inst: &Inst, b: &SpvBuilder, v: &View, f: &Facts, held: &HashSet<SpvId>) -> bool {
    if has_side_effect(inst, b, v) {
        return true;
    }
    if is_subgroup_op(inst.opc) {
        return !is_uniform_subgroup_result(inst, v, f);
    }
    match inst.opc {
        op::LOAD if inst.words.len() > 3 => {
            let root = root_var(inst.words[3], v);
            if v.fn_vars.contains(&root) {
                return held.contains(&root) || ptr_varies(inst.words[3], v, f);
            }
            v.builtin_of.get(&root).is_some_and(|bi| LANE_BUILTINS.contains(bi)) || any_operand_var(inst, f)
        }
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | PTR_ACCESS_CHAIN | IN_BOUNDS_PTR_ACCESS_CHAIN
        | op::COPY_OBJECT
            if inst.words.len() > 3 =>
        {
            f.var_fn_vars.contains(&root_var(inst.words[3], v)) || any_operand_var(inst, f)
        }
        _ => {
            let mut hit = any_operand_var(inst, f);
            for_each_operand_id(inst, |id| hit |= held.contains(&root_var(id, v)));
            hit
        }
    }
}

// Function variables any write other than a plain store or copy reaches: per-lane everywhere.
fn pinned_fn_vars(b: &SpvBuilder, v: &View, order: &[BlockId]) -> HashSet<SpvId> {
    let mut pinned = HashSet::new();
    for blk in order {
        for inst in &v.insts[blk] {
            if matches!(inst.opc, op::STORE | op::COPY_MEMORY) || !has_side_effect(inst, b, v) {
                continue;
            }
            for_each_operand_id(inst, |id| {
                let root = root_var(id, v);
                if v.fn_vars.contains(&root) {
                    pinned.insert(root);
                }
            });
        }
    }
    pinned
}

// A store or copy into a Function variable: makes it per-lane, or, written whole with one value for the wave, no longer.
fn track_store(
    inst: &Inst,
    regional: bool,
    v: &View,
    f: &mut Facts,
    pinned: &HashSet<SpvId>,
    held: &mut HashSet<SpvId>,
) -> bool {
    let w = &inst.words;
    if !matches!(inst.opc, op::STORE | op::COPY_MEMORY) || w.len() <= 2 {
        return false;
    }
    let root = root_var(w[1], v);
    if !v.fn_vars.contains(&root) {
        return false;
    }
    let src = match inst.opc {
        op::STORE => f.var.contains(&w[2]),
        _ => held.contains(&root_var(w[2], v)) || ptr_varies(w[2], v, f),
    };
    if regional || src || ptr_varies(w[1], v, f) {
        held.insert(root);
        return f.var_fn_vars.insert(root);
    }
    if w[1] == root && !pinned.contains(&root) {
        held.remove(&root);
    }
    false
}

fn regions(
    b: &SpvBuilder,
    order: &[BlockId],
    idx: &HashMap<BlockId, usize>,
    ipdom: &[usize],
    v: &View,
    f: &Facts,
) -> Result<(HashMap<BlockId, BlockId>, HashMap<BlockId, BlockId>), Why> {
    let mut head: HashMap<BlockId, BlockId> = HashMap::new();
    let mut join: HashMap<BlockId, BlockId> = HashMap::new();
    let mut header_of: HashMap<BlockId, BlockId> = HashMap::new();
    for &u in order {
        if let Some(m) = b.blocks[&u].merge.as_deref().and_then(merge_target) {
            header_of.insert(m, u);
        }
    }
    for &h in order {
        if head.contains_key(&h) {
            continue;
        }
        let Some(term) = &b.blocks[&h].term else { continue };
        if term.first().is_some_and(|&w| (w & 0xffff) as u16 == op::SWITCH)
            && term.get(1).is_some_and(|s| f.var.contains(s))
        {
            return Err(NOT_KNOWN);
        }
        let Some((c, t, e)) = term_cond_targets(term) else { continue };
        if t == e || !f.var.contains(&c) {
            continue;
        }
        if is_loop_header(b, h) {
            return Err(LOOPS);
        }
        let j = ipdom[idx[&h]];
        if j >= order.len() {
            return Err(LEAVES);
        }
        let j = order[j];
        let mut region = Vec::new();
        let mut stack = vec![t, e];
        while let Some(x) = stack.pop() {
            if x == j || head.get(&x) == Some(&h) {
                continue;
            }
            if x == h {
                return Err(LOOPS);
            }
            if head.contains_key(&x) {
                return Err(ENTERED);
            }
            let data = b.blocks.get(&x).filter(|_| idx.contains_key(&x)).ok_or(MALFORMED)?;
            if data.term.as_deref().is_none_or(is_exit_term) {
                return Err(LEAVES);
            }
            head.insert(x, h);
            region.push(x);
            stack.extend(data.succs.iter().copied());
        }
        let inside = |p: &BlockId| *p == h || head.get(p) == Some(&h);
        if region.iter().any(|x| !v.preds[x].iter().all(inside)) {
            return Err(ENTERED);
        }
        if !v.preds[&j].iter().all(inside) || header_of.get(&j).is_some_and(|&u| u != h) {
            return Err(JOINED);
        }
        join.insert(h, j);
    }
    Ok((head, join))
}

// Immediate dominators of `succ` from `root` (Cooper, Harvey and Kennedy; `usize::MAX` when unreached).
fn idoms(succ: &[Vec<usize>], root: usize) -> Vec<usize> {
    let n = succ.len();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(root, 0usize)];
    seen[root] = true;
    while let Some(top) = stack.last_mut() {
        let (x, k) = *top;
        top.1 += 1;
        match succ[x].get(k) {
            Some(&s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(x);
                stack.pop();
            }
        }
    }
    post.reverse();
    let rpo = post;
    let mut rank = vec![usize::MAX; n];
    for (i, &x) in rpo.iter().enumerate() {
        rank[x] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &x in &rpo {
        for &s in &succ[x] {
            preds[s].push(x);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[root] = root;
    let mut changed = true;
    while changed {
        changed = false;
        for &x in rpo.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[x] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut a, mut c) = (p, new);
                    while a != c {
                        while rank[a] > rank[c] {
                            a = idom[a];
                        }
                        while rank[c] > rank[a] {
                            c = idom[c];
                        }
                    }
                    a
                };
            }
            if new != idom[x] {
                idom[x] = new;
                changed = true;
            }
        }
    }
    idom
}
