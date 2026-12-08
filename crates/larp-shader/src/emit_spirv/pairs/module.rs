// Lane pairs: reading the builder's blocks into a `View` (W28 lane P1).

use std::collections::{HashMap, HashSet};

use super::super::builder::{SpvBuilder, for_each_id_operand, is_void_op};
use super::super::types::{BlockId, SpvId, dec, group_op, op, scope, storage};
use super::{Facts, Inst, MALFORMED, View, Why};

const NO_LINE: u16 = 317;
const TERMINATE_INVOCATION: u16 = 4416;
const ATOMIC_FLAG_TEST_AND_SET: u16 = 318;
const ATOMIC_FLAG_CLEAR: u16 = 319;
const ATOMIC_F_MIN_EXT: u16 = 5614;
const ATOMIC_F_MAX_EXT: u16 = 5615;
const ATOMIC_F_ADD_EXT: u16 = 6035;

pub(super) fn read_view(b: &SpvBuilder, order: &[BlockId]) -> Result<View, Why> {
    let mut v = View {
        insts: HashMap::new(),
        defs: HashMap::new(),
        builtin_of: HashMap::new(),
        decorations: HashMap::new(),
        fn_vars: HashSet::new(),
        wg_vars: HashSet::new(),
        preds: HashMap::new(),
        var_elem_ty: HashMap::new(),
        var_ptr_ty: HashMap::new(),
        const_u32: HashMap::new(),
        const_bool: HashMap::new(),
        type_of: HashMap::new(),
    };
    for inst in decode_words(&b.annotations)? {
        let w = &inst.words;
        if inst.opc != op::DECORATE || w.len() < 3 {
            continue;
        }
        if w[2] == dec::BUILTIN {
            v.builtin_of.insert(w[1], *w.get(3).ok_or(MALFORMED)?);
        } else {
            v.decorations.entry(w[1]).or_default().push(w[2..].to_vec());
        }
    }
    let mut pointee: HashMap<SpvId, SpvId> = HashMap::new();
    let mut int32: HashSet<SpvId> = HashSet::new();
    for inst in decode_words(&b.globals)? {
        let w = &inst.words;
        match inst.opc {
            op::TYPE_INT if w.len() >= 3 && w[2] == 32 => {
                int32.insert(w[1]);
            }
            op::TYPE_POINTER if w.len() >= 4 => {
                pointee.insert(w[1], w[3]);
            }
            op::CONSTANT if w.len() == 4 && int32.contains(&w[1]) => {
                v.const_u32.insert(w[2], w[3]);
            }
            op::CONSTANT_TRUE | op::CONSTANT_FALSE if w.len() >= 3 => {
                v.const_bool.insert(w[2], inst.opc == op::CONSTANT_TRUE);
            }
            op::VARIABLE if w.len() >= 4 => {
                if w[3] == storage::WORKGROUP {
                    v.wg_vars.insert(w[2]);
                }
                record_var(&mut v, &pointee, w[1], w[2]);
            }
            _ => {}
        }
    }
    for inst in decode_words(&b.local_vars)? {
        let w = &inst.words;
        if inst.opc == op::VARIABLE && w.len() >= 4 && w[3] == storage::FUNCTION {
            v.fn_vars.insert(w[2]);
            record_var(&mut v, &pointee, w[1], w[2]);
        }
    }
    for &blk in order {
        let data = b.blocks.get(&blk).ok_or(MALFORMED)?;
        v.preds.entry(blk).or_default();
        for phi in &data.phis {
            v.type_of.insert(phi.id, phi.res_ty);
        }
        let insts = decode_words(&data.insts)?;
        for (idx, inst) in insts.iter().enumerate() {
            if let Some(r) = inst.result {
                v.defs.insert(r, (blk, idx));
                if let Some(t) = inst.ty {
                    v.type_of.insert(r, t);
                }
            }
        }
        v.insts.insert(blk, insts);
    }
    for &blk in order {
        let mut seen = HashSet::new();
        for &s in &b.blocks[&blk].succs {
            if seen.insert(s) {
                v.preds.entry(s).or_default().push(blk);
            }
        }
    }
    Ok(v)
}

fn record_var(v: &mut View, pointee: &HashMap<SpvId, SpvId>, ptr_ty: SpvId, id: SpvId) {
    v.var_ptr_ty.insert(id, ptr_ty);
    v.type_of.insert(id, ptr_ty);
    if let Some(&elem) = pointee.get(&ptr_ty) {
        v.var_elem_ty.insert(id, elem);
    }
}

pub(super) fn decode_words(words: &[u32]) -> Result<Vec<Inst>, Why> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let opc = (words[at] & 0xffff) as u16;
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err(MALFORMED);
        }
        let w = words[at..at + count].to_vec();
        let typed = count >= 3 && !is_void_op(opc) && !matches!(opc, op::NOP | op::LINE | NO_LINE);
        out.push(Inst {
            opc,
            result: typed.then(|| w[2]),
            ty: typed.then(|| w[1]),
            words: w,
        });
        at += count;
    }
    Ok(out)
}

pub(super) fn encode_inst(inst: &Inst, out: &mut Vec<u32>) {
    out.push(((inst.words.len() as u32) << 16) | u32::from(inst.opc));
    out.extend_from_slice(&inst.words[1..]);
}

// Opcode 332 is OpExecutionModeId; the non-uniform group ops are 333..=366.
pub(super) fn is_subgroup_op(opc: u16) -> bool {
    matches!(
        opc,
        op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP
            | 207..=215
            | 261..=270
            | 4421..=4432
            | 5110..=5111
            | 5296
            | 5571..=5574
    )
}

fn const_at(inst: &Inst, v: &View, k: usize) -> Option<u32> {
    inst.words.get(k).and_then(|id| v.const_u32.get(id)).copied()
}

fn is_arith(opc: u16) -> bool {
    matches!(
        opc,
        op::GROUP_NON_UNIFORM_I_ADD
            | op::GROUP_NON_UNIFORM_F_ADD
            | op::GROUP_NON_UNIFORM_S_MIN..=op::GROUP_NON_UNIFORM_LOGICAL_XOR
    )
}

pub(super) fn is_supported_subgroup_op(inst: &Inst, v: &View) -> bool {
    if !(op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP).contains(&inst.opc)
        || const_at(inst, v, 3) != Some(scope::SUBGROUP)
    {
        return false;
    }
    let n = inst.words.len();
    match inst.opc {
        op::GROUP_NON_UNIFORM_ELECT => n == 4,
        op::GROUP_NON_UNIFORM_ALL
        | op::GROUP_NON_UNIFORM_ANY
        | op::GROUP_NON_UNIFORM_ALL_EQUAL
        | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
        | op::GROUP_NON_UNIFORM_BALLOT
        | op::GROUP_NON_UNIFORM_INVERSE_BALLOT
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB => n == 5,
        op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
        | op::GROUP_NON_UNIFORM_BROADCAST
        | op::GROUP_NON_UNIFORM_SHUFFLE
        | op::GROUP_NON_UNIFORM_QUAD_BROADCAST => n == 6,
        op::GROUP_NON_UNIFORM_SHUFFLE_XOR
        | op::GROUP_NON_UNIFORM_SHUFFLE_UP
        | op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => n == 6 && const_at(inst, v, 5).is_some(),
        op::GROUP_NON_UNIFORM_QUAD_SWAP => n == 6 && matches!(const_at(inst, v, 5), Some(0..=2)),
        op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
            n == 6 && matches!(inst.words[4], group_op::REDUCE..=group_op::EXCLUSIVE_SCAN)
        }
        opc if is_arith(opc) => match (n, inst.words.get(4).copied()) {
            (6, Some(group_op::REDUCE..=group_op::EXCLUSIVE_SCAN)) => true,
            (7, Some(group_op::CLUSTERED_REDUCE)) => {
                matches!(const_at(inst, v, 6), Some(c) if c <= 32 || c == 64)
            }
            _ => false,
        },
        _ => false,
    }
}

pub(super) fn is_uniform_subgroup_result(inst: &Inst, v: &View, f: &Facts) -> bool {
    let uniform_at = |k: usize| inst.words.get(k).is_some_and(|x| !f.var.contains(x));
    match inst.opc {
        op::GROUP_NON_UNIFORM_BALLOT
        | op::GROUP_NON_UNIFORM_ALL
        | op::GROUP_NON_UNIFORM_ANY
        | op::GROUP_NON_UNIFORM_ALL_EQUAL
        | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
        | op::GROUP_NON_UNIFORM_BROADCAST => true,
        op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB | op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB => uniform_at(4),
        op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
            inst.words.get(4) == Some(&group_op::REDUCE) && uniform_at(5)
        }
        opc if is_arith(opc) => match inst.words.get(4).copied() {
            Some(group_op::REDUCE) => true,
            Some(group_op::CLUSTERED_REDUCE) => const_at(inst, v, 6) == Some(64),
            _ => false,
        },
        _ => false,
    }
}

pub(super) fn has_side_effect(inst: &Inst, b: &SpvBuilder, _v: &View) -> bool {
    match inst.opc {
        op::FUNCTION_CALL => inst.words.get(3).is_none_or(|&f| !b.is_bda_load_fn(f)),
        op::ATOMIC_LOAD..=op::ATOMIC_XOR
        | ATOMIC_FLAG_TEST_AND_SET
        | ATOMIC_FLAG_CLEAR
        | ATOMIC_F_MIN_EXT
        | ATOMIC_F_MAX_EXT
        | ATOMIC_F_ADD_EXT
        | op::RAY_QUERY_PROCEED_KHR => true,
        opc => is_void_op(opc),
    }
}

pub(super) fn for_each_operand_id(inst: &Inst, mut f: impl FnMut(SpvId)) {
    for_each_id_operand(inst.opc, inst.words.len(), |k| f(inst.words[k]));
}

pub(super) fn remap_inst_operands(words: &mut [u32], map_id: impl Fn(SpvId) -> SpvId) {
    let Some(&head) = words.first() else { return };
    let opc = (head & 0xffff) as u16;
    for_each_id_operand(opc, words.len(), |k| words[k] = map_id(words[k]));
}

pub(super) fn term_cond_targets(term: &[u32]) -> Option<(SpvId, BlockId, BlockId)> {
    let opc = (*term.first()? & 0xffff) as u16;
    (opc == op::BRANCH_CONDITIONAL && term.len() >= 4).then(|| (term[1], term[2], term[3]))
}

pub(super) fn is_exit_term(term: &[u32]) -> bool {
    term.first().is_some_and(|&h| {
        matches!(
            (h & 0xffff) as u16,
            op::RETURN | op::RETURN_VALUE | op::KILL | TERMINATE_INVOCATION | op::UNREACHABLE
        )
    })
}

pub(super) fn merge_target(merge: &[u32]) -> Option<BlockId> {
    let opc = (*merge.first()? & 0xffff) as u16;
    matches!(opc, op::SELECTION_MERGE | op::LOOP_MERGE).then(|| merge.get(1).copied()).flatten()
}

pub(super) fn set_merge_target(merge: &mut [u32], new_target: BlockId) {
    if merge_target(merge).is_some() {
        merge[1] = new_target;
    }
}

pub(super) fn remap_term_targets(term: &mut [u32], map_blk: impl Fn(BlockId) -> BlockId) {
    let Some(&head) = term.first() else { return };
    match (head & 0xffff) as u16 {
        op::BRANCH if term.len() >= 2 => term[1] = map_blk(term[1]),
        op::BRANCH_CONDITIONAL if term.len() >= 4 => {
            term[2] = map_blk(term[2]);
            term[3] = map_blk(term[3]);
        }
        op::SWITCH if term.len() >= 3 => {
            term[2] = map_blk(term[2]);
            let mut k = 4;
            while k < term.len() {
                term[k] = map_blk(term[k]);
                k += 2;
            }
        }
        _ => {}
    }
}

pub(super) fn find_builtin_var(v: &View, builtin: u32) -> Option<SpvId> {
    v.builtin_of.iter().filter(|&(_, &bi)| bi == builtin).map(|(&id, _)| id).min()
}
