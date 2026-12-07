use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use super::builder::{SpvBuilder, for_each_id_operand, is_void_op};
use super::types::{BlockId, SpvId, builtin, dec, glsl_op, mem_op, op, storage};

const SSA_MAX_PHIS_PER_VAR: usize = 12;
const SSA_MAX_TOTAL_PHIS: usize = 2000;

pub(super) fn opt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SHADER_OPT").is_none_or(|v| v != "0"))
}

fn opt_ssa_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SHADER_OPT_SSA").is_some_and(|v| v == "1"))
}

fn resolve(alias: &mut [SpvId], mut id: SpvId) -> SpvId {
    let start = id;
    while (id as usize) < alias.len() {
        let next = alias[id as usize];
        if next == 0 || next == id {
            break;
        }
        id = next;
    }
    let mut cur = start;
    while (cur as usize) < alias.len() {
        let next = alias[cur as usize];
        if next == 0 || next == id {
            break;
        }
        alias[cur as usize] = id;
        cur = next;
    }
    id
}

fn is_pure_op(opc: u16, ptr_is_local: bool, is_bda_load: bool) -> bool {
    match opc {
        op::LOAD => ptr_is_local,
        op::FUNCTION_CALL => is_bda_load,
        op::UNDEF
        | op::ACCESS_CHAIN
        | op::IN_BOUNDS_ACCESS_CHAIN
        | op::VECTOR_EXTRACT_DYNAMIC
        | op::VECTOR_INSERT_DYNAMIC
        | op::VECTOR_SHUFFLE
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_EXTRACT
        | op::COMPOSITE_INSERT
        | op::COPY_OBJECT
        | op::TRANSPOSE
        | op::SAMPLED_IMAGE
        | op::IMAGE
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::QUANTIZE_TO_F16
        | op::CONVERT_PTR_TO_U
        | op::CONVERT_U_TO_PTR
        | op::BITCAST
        | op::S_NEGATE
        | op::F_NEGATE
        | op::I_ADD
        | op::F_ADD
        | op::I_SUB
        | op::F_SUB
        | op::I_MUL
        | op::F_MUL
        | op::U_DIV
        | op::S_DIV
        | op::F_DIV
        | op::U_MOD
        | op::S_REM
        | op::S_MOD
        | op::F_REM
        | op::F_MOD
        | op::VECTOR_TIMES_SCALAR
        | op::DOT
        | op::I_ADD_CARRY
        | op::I_SUB_BORROW
        | op::U_MUL_EXTENDED
        | op::S_MUL_EXTENDED
        | op::ANY
        | op::ALL
        | op::IS_NAN
        | op::IS_INF
        | op::LOGICAL_EQUAL
        | op::LOGICAL_NOT_EQUAL
        | op::LOGICAL_OR
        | op::LOGICAL_AND
        | op::LOGICAL_NOT
        | op::SELECT
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_GREATER_THAN
        | op::S_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::S_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::S_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::S_LESS_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_UNORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_UNORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN
        | op::F_UNORD_LESS_THAN
        | op::F_ORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN
        | op::F_ORD_LESS_THAN_EQUAL
        | op::F_UNORD_LESS_THAN_EQUAL
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::F_UNORD_GREATER_THAN_EQUAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BITWISE_AND
        | op::NOT
        | op::BIT_FIELD_INSERT
        | op::BIT_FIELD_S_EXTRACT
        | op::BIT_FIELD_U_EXTRACT
        | op::BIT_REVERSE
        | op::BIT_COUNT
        | op::EXT_INST
        | op::GROUP_NON_UNIFORM_ELECT
        | op::GROUP_NON_UNIFORM_ALL
        | op::GROUP_NON_UNIFORM_ANY
        | op::GROUP_NON_UNIFORM_ALL_EQUAL
        | op::GROUP_NON_UNIFORM_BROADCAST
        | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
        | op::GROUP_NON_UNIFORM_BALLOT
        | op::GROUP_NON_UNIFORM_INVERSE_BALLOT
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB
        | op::GROUP_NON_UNIFORM_SHUFFLE
        | op::GROUP_NON_UNIFORM_SHUFFLE_XOR
        | op::GROUP_NON_UNIFORM_SHUFFLE_UP
        | op::GROUP_NON_UNIFORM_SHUFFLE_DOWN
        | op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_QUAD_SWAP => true,
        _ => false,
    }
}

struct OptTables {
    val_ty: Vec<SpvId>,
    const_u32: Vec<Option<u32>>,
    const_u64: Vec<Option<u64>>,
    const_bool: Vec<Option<bool>>,
    is_local_var: Vec<bool>,
    is_decorated: Vec<bool>,
    is_u32_ty: Vec<bool>,
    is_i32_ty: Vec<bool>,
    is_u64_ty: Vec<bool>,
    alias: Vec<SpvId>,
    removed: Vec<bool>,
    def_bitcast: Vec<SpvId>,
    def_not: Vec<SpvId>,
}

impl OptTables {
    fn new(n_ids: usize) -> Self {
        Self {
            val_ty: vec![0; n_ids],
            const_u32: vec![None; n_ids],
            const_u64: vec![None; n_ids],
            const_bool: vec![None; n_ids],
            is_local_var: vec![false; n_ids],
            is_decorated: vec![false; n_ids],
            is_u32_ty: vec![false; n_ids],
            is_i32_ty: vec![false; n_ids],
            is_u64_ty: vec![false; n_ids],
            alias: vec![0; n_ids],
            removed: vec![false; n_ids],
            def_bitcast: vec![0; n_ids],
            def_not: vec![0; n_ids],
        }
    }

    fn ensure_len(&mut self, len: usize) {
        if len <= self.val_ty.len() {
            return;
        }
        self.val_ty.resize(len, 0);
        self.const_u32.resize(len, None);
        self.const_u64.resize(len, None);
        self.const_bool.resize(len, None);
        self.is_local_var.resize(len, false);
        self.is_decorated.resize(len, false);
        self.is_u32_ty.resize(len, false);
        self.is_i32_ty.resize(len, false);
        self.is_u64_ty.resize(len, false);
        self.alias.resize(len, 0);
        self.removed.resize(len, false);
        self.def_bitcast.resize(len, 0);
        self.def_not.resize(len, 0);
    }

    fn mk_bool(&mut self, b: &mut SpvBuilder, v: bool) -> SpvId {
        let ty = b.ty_bool();
        let id = b.const_bool(v);
        self.ensure_len(b.next_id as usize);
        self.val_ty[id as usize] = ty;
        self.const_bool[id as usize] = Some(v);
        id
    }

    fn mk_int32(&mut self, b: &mut SpvBuilder, res_ty: SpvId, bits: u32) -> Option<SpvId> {
        let rt = res_ty as usize;
        let id = if rt < self.is_u32_ty.len() && self.is_u32_ty[rt] {
            b.const_u32(bits)
        } else if rt < self.is_i32_ty.len() && self.is_i32_ty[rt] {
            b.const_i32(bits as i32)
        } else {
            return None;
        };
        self.ensure_len(b.next_id as usize);
        self.val_ty[id as usize] = res_ty;
        self.const_u32[id as usize] = Some(bits);
        Some(id)
    }

    fn mk_u64(&mut self, b: &mut SpvBuilder, res_ty: SpvId, v: u64) -> Option<SpvId> {
        let rt = res_ty as usize;
        if rt >= self.is_u64_ty.len() || !self.is_u64_ty[rt] {
            return None;
        }
        let id = b.const_u64(v);
        self.ensure_len(b.next_id as usize);
        self.val_ty[id as usize] = res_ty;
        self.const_u64[id as usize] = Some(v);
        Some(id)
    }
}

fn term_succs(term: &[u32]) -> Vec<BlockId> {
    if term.is_empty() {
        return Vec::new();
    }
    let opc = (term[0] & 0xFFFF) as u16;
    match opc {
        op::BRANCH if term.len() >= 2 => vec![term[1]],
        op::BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
        op::SWITCH if term.len() >= 3 => {
            let mut out = vec![term[2]];
            let mut k = 4;
            while k < term.len() {
                out.push(term[k]);
                k += 2;
            }
            out
        }
        _ => Vec::new(),
    }
}

struct DomTree {
    rpo: Vec<BlockId>,
    pos: HashMap<BlockId, usize>,
    idom: Vec<Option<usize>>,
    preds: Vec<Vec<usize>>,
    children: Vec<Vec<usize>>,
}

impl DomTree {
    fn build(b: &SpvBuilder, entry: BlockId) -> Self {
        let mut visited: HashSet<BlockId> = HashSet::new();
        let mut post: Vec<BlockId> = Vec::new();
        let mut stack: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();
        if visited.insert(entry) {
            let succs = b
                .blocks
                .get(&entry)
                .and_then(|blk| blk.term.as_deref())
                .map(term_succs)
                .unwrap_or_default();
            stack.push((entry, 0, succs));
        }
        while let Some((blk_id, idx, succs)) = stack.last_mut() {
            if *idx < succs.len() {
                let s = succs[*idx];
                *idx += 1;
                if b.blocks.contains_key(&s) && visited.insert(s) {
                    let s_succs = b
                        .blocks
                        .get(&s)
                        .and_then(|blk| blk.term.as_deref())
                        .map(term_succs)
                        .unwrap_or_default();
                    stack.push((s, 0, s_succs));
                }
            } else {
                post.push(*blk_id);
                stack.pop();
            }
        }
        post.reverse();
        let rpo = post;
        let m = rpo.len();
        let mut pos = HashMap::with_capacity(m);
        for (i, &blk) in rpo.iter().enumerate() {
            pos.insert(blk, i);
        }
        let mut preds = vec![Vec::new(); m];
        for (i, &blk) in rpo.iter().enumerate() {
            if let Some(term) = b.blocks.get(&blk).and_then(|bd| bd.term.as_deref()) {
                for s in term_succs(term) {
                    if let Some(&si) = pos.get(&s)
                        && !preds[si].contains(&i)
                    {
                        preds[si].push(i);
                    }
                }
            }
        }
        let mut idom = vec![None; m];
        if m > 0 {
            idom[0] = Some(0);
        }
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
        let mut children = vec![Vec::new(); m];
        for u in 1..m {
            if let Some(p) = idom[u] {
                children[p].push(u);
            }
        }
        Self {
            rpo,
            pos,
            idom,
            preds,
            children,
        }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        while let Some(p) = self.idom[b] {
            if p == a {
                return true;
            }
            if p == b {
                break;
            }
            b = p;
        }
        false
    }
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct GvnKey {
    opc: u16,
    ty: SpvId,
    non_uniform: bool,
    args: Vec<u32>,
}

fn is_gvn_commutative(opc: u16, glsl_ext: Option<SpvId>, inst: &[u32]) -> bool {
    match opc {
        op::I_ADD
        | op::I_MUL
        | op::F_ADD
        | op::F_MUL
        | op::BITWISE_AND
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::LOGICAL_AND
        | op::LOGICAL_OR => true,
        op::EXT_INST if inst.len() == 7 && glsl_ext == Some(inst[3]) => {
            matches!(
                inst[4],
                glsl_op::U_MIN | glsl_op::U_MAX | glsl_op::S_MIN | glsl_op::S_MAX
            )
        }
        _ => false,
    }
}

fn is_safe_load_mem_ops(inst: &[u32]) -> bool {
    if inst.len() <= 4 {
        return true;
    }
    let mask = inst[4];
    (mask & (mem_op::VOLATILE | mem_op::MAKE_POINTER_VISIBLE | mem_op::NON_PRIVATE_POINTER)) == 0
}

fn is_gvn_eligible(
    opc: u16,
    inst: &[u32],
    glsl_ext: Option<SpvId>,
    bda_ro_fns: &[Option<SpvId>; 4],
    imm_ptr: &[bool],
    imm_load_ptr: &[bool],
    has_other_dec: &[bool],
) -> bool {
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
        | op::S_NEGATE
        | op::F_NEGATE
        | op::NOT
        | op::LOGICAL_NOT
        | op::I_ADD
        | op::I_SUB
        | op::I_MUL
        | op::U_DIV
        | op::S_DIV
        | op::U_MOD
        | op::S_MOD
        | op::S_REM
        | op::F_ADD
        | op::F_SUB
        | op::F_MUL
        | op::F_DIV
        | op::F_MOD
        | op::F_REM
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
        | op::VECTOR_INSERT_DYNAMIC
        | op::CONVERT_U_TO_PTR
        | op::CONVERT_PTR_TO_U => true,
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
            inst.len() >= 4
                && (inst[3] as usize) < imm_ptr.len()
                && imm_ptr[inst[3] as usize]
        }
        op::LOAD => {
            inst.len() >= 4
                && (inst[2] as usize) < has_other_dec.len()
                && !has_other_dec[inst[2] as usize]
                && (inst[3] as usize) < imm_load_ptr.len()
                && imm_load_ptr[inst[3] as usize]
                && is_safe_load_mem_ops(inst)
        }
        op::EXT_INST => {
            inst.len() >= 5
                && glsl_ext == Some(inst[3])
                && !matches!(inst[4], 35 | 51 | 73 | 74 | 75 | 76)
        }
        op::FUNCTION_CALL => inst.len() >= 4 && bda_ro_fns.contains(&Some(inst[3])),
        _ => false,
    }
}

fn resolve_all_uses(b: &mut SpvBuilder, active_blocks: &[BlockId], t: &mut OptTables) {
    for &blk_id in active_blocks {
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        for phi in &mut blk.phis {
            for (val, _) in &mut phi.incoming {
                *val = resolve(&mut t.alias, *val);
            }
        }
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            for_each_id_operand(opc, len, |k| {
                blk.insts[p + k] = resolve(&mut t.alias, blk.insts[p + k]);
            });
            p += len;
        }
        if let Some(ref mut term) = blk.term
            && term.len() > 1
        {
            let opc = (term[0] & 0xFFFF) as u16;
            if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE) {
                term[1] = resolve(&mut t.alias, term[1]);
            }
        }
    }
}

fn merge_structured_blocks(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &mut Vec<BlockId>,
    t: &mut OptTables,
) -> bool {
    let mut any_merged = false;
    let mut any_phi_aliased = false;
    loop {
        let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::with_capacity(active_blocks.len());
        let mut protected: HashSet<BlockId> = HashSet::new();
        let mut cont_targets: HashSet<BlockId> = HashSet::new();
        protected.insert(entry);
        for &blk_id in active_blocks.iter() {
            let Some(blk) = b.blocks.get(&blk_id) else {
                continue;
            };
            if let Some(ref merge) = blk.merge
                && !merge.is_empty()
            {
                let mopc = (merge[0] & 0xFFFF) as u16;
                if mopc == op::SELECTION_MERGE && merge.len() >= 2 {
                    protected.insert(merge[1]);
                } else if mopc == op::LOOP_MERGE && merge.len() >= 3 {
                    protected.insert(merge[1]);
                    protected.insert(merge[2]);
                    cont_targets.insert(merge[2]);
                }
            }
            if let Some(ref term) = blk.term {
                for s in term_succs(term) {
                    let ps = preds.entry(s).or_default();
                    if !ps.contains(&blk_id) {
                        ps.push(blk_id);
                    }
                }
            }
        }

        let mut merged_away: HashSet<BlockId> = HashSet::new();
        let mut sweep_merged = false;
        for idx in 0..active_blocks.len() {
            let a_id = active_blocks[idx];
            if merged_away.contains(&a_id) {
                continue;
            }
            loop {
                let b_id = match b.blocks.get(&a_id) {
                    Some(a_blk) if a_blk.merge.is_none() => match a_blk.term.as_deref() {
                        Some(term)
                            if term.len() >= 2 && (term[0] & 0xFFFF) as u16 == op::BRANCH =>
                        {
                            term[1]
                        }
                        _ => break,
                    },
                    _ => break,
                };
                if b_id == a_id
                    || protected.contains(&b_id)
                    || merged_away.contains(&b_id)
                    || !preds
                        .get(&b_id)
                        .is_some_and(|ps| ps.len() == 1 && ps[0] == a_id)
                {
                    break;
                }
                let mut phi_repls: Vec<(SpvId, SpvId)> = Vec::new();
                let can_merge = match b.blocks.get(&b_id) {
                    Some(b_blk) => {
                        let b_is_loop = b_blk.merge.as_ref().is_some_and(|m| {
                            !m.is_empty() && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE
                        });
                        if b_is_loop || (cont_targets.contains(&a_id) && b_blk.merge.is_some()) {
                            false
                        } else {
                            let mut phis_ok = true;
                            for phi in &b_blk.phis {
                                if (phi.id as usize) >= t.val_ty.len()
                                    || t.is_decorated[phi.id as usize]
                                    || phi.incoming.is_empty()
                                {
                                    phis_ok = false;
                                    break;
                                }
                                let mut first_val: Option<SpvId> = None;
                                for &(val, pred) in &phi.incoming {
                                    if pred != a_id {
                                        phis_ok = false;
                                        break;
                                    }
                                    let rv = resolve(&mut t.alias, val);
                                    if rv == phi.id {
                                        phis_ok = false;
                                        break;
                                    }
                                    match first_val {
                                        None => first_val = Some(rv),
                                        Some(prev) if prev == rv => {}
                                        Some(_) => {
                                            phis_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if !phis_ok {
                                    break;
                                }
                                let Some(v0) = first_val else {
                                    phis_ok = false;
                                    break;
                                };
                                if (v0 as usize) >= t.val_ty.len()
                                    || t.val_ty[v0 as usize] != phi.res_ty
                                {
                                    phis_ok = false;
                                    break;
                                }
                                phi_repls.push((phi.id, v0));
                            }
                            phis_ok
                        }
                    }
                    None => false,
                };
                if !can_merge {
                    break;
                }

                let Some(b_blk) = b.blocks.remove(&b_id) else {
                    break;
                };
                merged_away.insert(b_id);
                for (pid, v0) in phi_repls {
                    t.alias[pid as usize] = v0;
                    t.removed[pid as usize] = true;
                    any_phi_aliased = true;
                }
                let b_succs = b_blk
                    .term
                    .as_deref()
                    .map(term_succs)
                    .unwrap_or_default();
                if let Some(a_blk) = b.blocks.get_mut(&a_id) {
                    a_blk.insts.extend_from_slice(&b_blk.insts);
                    a_blk.merge = b_blk.merge;
                    a_blk.term = b_blk.term;
                    a_blk.succs = b_blk.succs;
                }
                for s in b_succs {
                    if let Some(s_blk) = b.blocks.get_mut(&s) {
                        for phi in &mut s_blk.phis {
                            for (_, pred) in &mut phi.incoming {
                                if *pred == b_id {
                                    *pred = a_id;
                                }
                            }
                        }
                    }
                    if let Some(ps) = preds.get_mut(&s) {
                        for p in ps.iter_mut() {
                            if *p == b_id {
                                *p = a_id;
                            }
                        }
                    }
                }
                any_merged = true;
                sweep_merged = true;
            }
        }
        if !merged_away.is_empty() {
            active_blocks.retain(|id| !merged_away.contains(id));
        }
        if !sweep_merged {
            break;
        }
    }
    if any_phi_aliased {
        resolve_all_uses(b, active_blocks, t);
    }
    any_merged
}

fn promote_scalar_locals_ssa(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    if b.local_vars.is_empty() {
        return false;
    }
    let dom = DomTree::build(b, entry);
    let m = dom.rpo.len();
    if m == 0 {
        return false;
    }

    let n_ids = t.val_ty.len();
    let mut is_scalar_ty = vec![false; n_ids];
    let mut fn_ptr_pointee = vec![0u32; n_ids];
    let mut g = 0usize;
    while g < b.globals.len() {
        let len = (b.globals[g] >> 16) as usize;
        let opc = (b.globals[g] & 0xFFFF) as u16;
        if len == 0 || g + len > b.globals.len() {
            break;
        }
        match opc {
            op::TYPE_BOOL if len >= 2 => {
                let id = b.globals[g + 1] as usize;
                if id < n_ids {
                    is_scalar_ty[id] = true;
                }
            }
            op::TYPE_INT if len >= 4 => {
                let id = b.globals[g + 1] as usize;
                let width = b.globals[g + 2];
                let signed = b.globals[g + 3];
                if id < n_ids && ((width == 32 && signed <= 1) || (width == 64 && signed == 0)) {
                    is_scalar_ty[id] = true;
                }
            }
            op::TYPE_FLOAT if len >= 3 => {
                let id = b.globals[g + 1] as usize;
                let width = b.globals[g + 2];
                if id < n_ids && width == 32 {
                    is_scalar_ty[id] = true;
                }
            }
            op::TYPE_POINTER if len >= 4 => {
                let id = b.globals[g + 1] as usize;
                let sc = b.globals[g + 2];
                let pointee = b.globals[g + 3];
                if sc == storage::FUNCTION && id < n_ids {
                    fn_ptr_pointee[id] = pointee;
                }
            }
            _ => {}
        }
        g += len;
    }

    let mut var_scalar_ty = vec![0u32; n_ids];
    let mut var_cands: Vec<SpvId> = Vec::new();
    let mut lv = 0usize;
    while lv < b.local_vars.len() {
        let len = (b.local_vars[lv] >> 16) as usize;
        let opc = (b.local_vars[lv] & 0xFFFF) as u16;
        if len == 0 || lv + len > b.local_vars.len() {
            break;
        }
        if opc == op::VARIABLE && len == 4 && b.local_vars[lv + 3] == storage::FUNCTION {
            let ptr_ty = b.local_vars[lv + 1] as usize;
            let var_id = b.local_vars[lv + 2];
            if (var_id as usize) < n_ids
                && !t.is_decorated[var_id as usize]
                && ptr_ty < n_ids
            {
                let pointee = fn_ptr_pointee[ptr_ty];
                if (pointee as usize) < n_ids && is_scalar_ty[pointee as usize] {
                    var_scalar_ty[var_id as usize] = pointee;
                    var_cands.push(var_id);
                }
            }
        }
        lv += len;
    }
    if var_cands.is_empty() {
        return false;
    }

    let nc = var_cands.len();
    let mut cand_idx = vec![u32::MAX; n_ids];
    for (ci, &vid) in var_cands.iter().enumerate() {
        cand_idx[vid as usize] = ci as u32;
    }
    let mut escaped = vec![false; nc];
    let mut loads = vec![0u32; nc];
    let mut stores = vec![0u32; nc];
    let mut def_blks: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut use_before_def: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut killed: Vec<HashSet<usize>> = vec![HashSet::new(); nc];

    for &blk_id in active_blocks {
        let rpo_opt = dom.pos.get(&blk_id).copied();
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        for phi in &blk.phis {
            for &(val, _) in &phi.incoming {
                let rv = resolve(&mut t.alias, val) as usize;
                if rv < n_ids && cand_idx[rv] != u32::MAX {
                    escaped[cand_idx[rv] as usize] = true;
                }
            }
        }
        if let Some(ref term) = blk.term
            && term.len() > 1
        {
            let opc = (term[0] & 0xFFFF) as u16;
            if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE) {
                let rv = resolve(&mut t.alias, term[1]) as usize;
                if rv < n_ids && cand_idx[rv] != u32::MAX {
                    escaped[cand_idx[rv] as usize] = true;
                }
            }
        }
        let mut seen_def: HashSet<usize> = HashSet::new();
        let mut seen_ubd: HashSet<usize> = HashSet::new();
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = resolve(&mut t.alias, blk.insts[p + 1]) as usize;
                let val = resolve(&mut t.alias, blk.insts[p + 2]) as usize;
                if val < n_ids && cand_idx[val] != u32::MAX {
                    escaped[cand_idx[val] as usize] = true;
                }
                if ptr < n_ids && cand_idx[ptr] != u32::MAX {
                    let ci = cand_idx[ptr] as usize;
                    let expected_ty = var_scalar_ty[ptr];
                    if let Some(ri) = rpo_opt
                        && val < t.val_ty.len()
                        && t.val_ty[val] == expected_ty
                    {
                        stores[ci] = stores[ci].saturating_add(1);
                        if seen_def.insert(ci) {
                            def_blks[ci].push(ri);
                            killed[ci].insert(ri);
                        }
                    } else {
                        escaped[ci] = true;
                    }
                }
            } else if opc == op::LOAD && len == 4 {
                let ty = blk.insts[p + 1];
                let id = blk.insts[p + 2] as usize;
                let ptr = resolve(&mut t.alias, blk.insts[p + 3]) as usize;
                if ptr < n_ids && cand_idx[ptr] != u32::MAX {
                    let ci = cand_idx[ptr] as usize;
                    let expected_ty = var_scalar_ty[ptr];
                    if let Some(ri) = rpo_opt
                        && ty == expected_ty
                        && id < t.is_decorated.len()
                        && !t.is_decorated[id]
                    {
                        loads[ci] = loads[ci].saturating_add(1);
                        if !seen_def.contains(&ci) && seen_ubd.insert(ci) {
                            use_before_def[ci].push(ri);
                        }
                    } else {
                        escaped[ci] = true;
                    }
                }
            } else {
                for_each_id_operand(opc, len, |k| {
                    let op_id = resolve(&mut t.alias, blk.insts[p + k]) as usize;
                    if op_id < n_ids && cand_idx[op_id] != u32::MAX {
                        escaped[cand_idx[op_id] as usize] = true;
                    }
                });
            }
            p += len;
        }
    }

    let mut df: Vec<Vec<usize>> = vec![Vec::new(); m];
    for b_idx in 1..m {
        if dom.preds[b_idx].len() < 2 {
            continue;
        }
        let Some(idom_b) = dom.idom[b_idx] else {
            continue;
        };
        for &p_idx in &dom.preds[b_idx] {
            let mut runner = p_idx;
            while runner != idom_b {
                if !df[runner].contains(&b_idx) {
                    df[runner].push(b_idx);
                }
                let Some(next) = dom.idom[runner] else {
                    break;
                };
                if next == runner {
                    break;
                }
                runner = next;
            }
        }
    }

    let mut eligible: Vec<(usize, Vec<usize>, u32)> = Vec::new();
    for ci in 0..nc {
        if escaped[ci] || loads[ci] == 0 || stores[ci] == 0 {
            continue;
        }
        let mut live_in = vec![false; m];
        let mut q: VecDeque<usize> = VecDeque::new();
        for &u in &use_before_def[ci] {
            if !live_in[u] {
                live_in[u] = true;
                q.push_back(u);
            }
        }
        while let Some(u) = q.pop_front() {
            for &p_idx in &dom.preds[u] {
                if !killed[ci].contains(&p_idx) && !live_in[p_idx] {
                    live_in[p_idx] = true;
                    q.push_back(p_idx);
                }
            }
        }
        let mut in_idf = vec![false; m];
        let mut in_work = vec![false; m];
        let mut work: VecDeque<usize> = VecDeque::new();
        for &d in &def_blks[ci] {
            if !in_work[d] {
                in_work[d] = true;
                work.push_back(d);
            }
        }
        let mut idf_blocks: Vec<usize> = Vec::new();
        let mut over_budget = false;
        while let Some(x) = work.pop_front() {
            for &y in &df[x] {
                if live_in[y] && !in_idf[y] {
                    in_idf[y] = true;
                    idf_blocks.push(y);
                    if idf_blocks.len() > SSA_MAX_PHIS_PER_VAR {
                        over_budget = true;
                        break;
                    }
                    if !in_work[y] {
                        in_work[y] = true;
                        work.push_back(y);
                    }
                }
            }
            if over_budget {
                break;
            }
        }
        if over_budget {
            continue;
        }
        idf_blocks.sort_unstable();
        eligible.push((ci, idf_blocks, loads[ci].saturating_add(stores[ci])));
    }
    if eligible.is_empty() {
        return false;
    }

    eligible.sort_by(|a, b| {
        let lhs = u64::from(a.2) * (b.1.len().max(1) as u64);
        let rhs = u64::from(b.2) * (a.1.len().max(1) as u64);
        rhs.cmp(&lhs).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0))
    });

    let mut total_phis = 0usize;
    let mut prom_idx = vec![u32::MAX; n_ids];
    let mut prom_ty: Vec<SpvId> = Vec::new();
    let mut inserted_phis: Vec<Vec<(usize, SpvId)>> = vec![Vec::new(); m];
    for (ci, idf_blocks, _) in eligible {
        if total_phis + idf_blocks.len() > SSA_MAX_TOTAL_PHIS {
            continue;
        }
        let vid = var_cands[ci];
        let scalar_ty = var_scalar_ty[vid as usize];
        let p_idx = prom_ty.len();
        prom_idx[vid as usize] = p_idx as u32;
        prom_ty.push(scalar_ty);
        total_phis += idf_blocks.len();
        for b_rpo in idf_blocks {
            let phi_id = b.emit_phi(dom.rpo[b_rpo], scalar_ty);
            t.ensure_len(b.next_id as usize);
            t.val_ty[phi_id as usize] = scalar_ty;
            inserted_phis[b_rpo].push((p_idx, phi_id));
        }
    }
    let num_promoted = prom_ty.len();
    if num_promoted == 0 {
        return false;
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (i, &blk_id) in dom.rpo.iter().enumerate() {
        if let Some(term) = b.blocks.get(&blk_id).and_then(|bd| bd.term.as_deref()) {
            for s in term_succs(term) {
                if let Some(&si) = dom.pos.get(&s)
                    && !succs[i].contains(&si)
                {
                    succs[i].push(si);
                }
            }
        }
    }

    let mut stacks: Vec<Vec<SpvId>> = vec![Vec::new(); num_promoted];
    let mut phi_incoming: HashMap<SpvId, Vec<(SpvId, BlockId)>> = HashMap::new();
    let mut dfs: Vec<(usize, usize, Vec<usize>)> = Vec::new();

    let enter_block = |u: usize,
                       b: &mut SpvBuilder,
                       t: &mut OptTables,
                       stacks: &mut [Vec<SpvId>],
                       phi_incoming: &mut HashMap<SpvId, Vec<(SpvId, BlockId)>>|
     -> Vec<usize> {
        let blk_id = dom.rpo[u];
        let mut pushed: Vec<usize> = Vec::new();
        for &(p_idx, phi_id) in &inserted_phis[u] {
            stacks[p_idx].push(phi_id);
            pushed.push(p_idx);
        }
        let raw = b
            .blocks
            .get_mut(&blk_id)
            .map(|blk| std::mem::take(&mut blk.insts))
            .unwrap_or_default();
        let mut kept = Vec::with_capacity(raw.len());
        let mut p = 0usize;
        while p < raw.len() {
            let len = (raw[p] >> 16) as usize;
            let opc = (raw[p] & 0xFFFF) as u16;
            if len == 0 || p + len > raw.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = resolve(&mut t.alias, raw[p + 1]) as usize;
                if ptr < prom_idx.len() && prom_idx[ptr] != u32::MAX {
                    let p_idx = prom_idx[ptr] as usize;
                    let val = resolve(&mut t.alias, raw[p + 2]);
                    stacks[p_idx].push(val);
                    pushed.push(p_idx);
                    p += len;
                    continue;
                }
            } else if opc == op::LOAD && len == 4 {
                let ptr = resolve(&mut t.alias, raw[p + 3]) as usize;
                if ptr < prom_idx.len() && prom_idx[ptr] != u32::MAX {
                    let p_idx = prom_idx[ptr] as usize;
                    let id = raw[p + 2] as usize;
                    let val = if let Some(&v) = stacks[p_idx].last() {
                        resolve(&mut t.alias, v)
                    } else {
                        let u_id = b.undef(prom_ty[p_idx]);
                        t.ensure_len(b.next_id as usize);
                        t.val_ty[u_id as usize] = prom_ty[p_idx];
                        u_id
                    };
                    t.alias[id] = val;
                    t.removed[id] = true;
                    p += len;
                    continue;
                }
            }
            kept.extend_from_slice(&raw[p..p + len]);
            p += len;
        }
        if let Some(blk) = b.blocks.get_mut(&blk_id) {
            blk.insts = kept;
        }
        for &s_rpo in &succs[u] {
            for &(p_idx, phi_id) in &inserted_phis[s_rpo] {
                let val = if let Some(&v) = stacks[p_idx].last() {
                    resolve(&mut t.alias, v)
                } else {
                    let u_id = b.undef(prom_ty[p_idx]);
                    t.ensure_len(b.next_id as usize);
                    t.val_ty[u_id as usize] = prom_ty[p_idx];
                    u_id
                };
                phi_incoming.entry(phi_id).or_default().push((val, blk_id));
            }
        }
        pushed
    };

    let root_pushed = enter_block(0, b, t, &mut stacks, &mut phi_incoming);
    dfs.push((0, 0, root_pushed));
    while !dfs.is_empty() {
        let next_child = {
            let (u, child_idx, _) = dfs.last_mut().unwrap();
            let u_val = *u;
            if *child_idx < dom.children[u_val].len() {
                let c = dom.children[u_val][*child_idx];
                *child_idx += 1;
                Some(c)
            } else {
                None
            }
        };
        if let Some(c) = next_child {
            let c_pushed = enter_block(c, b, t, &mut stacks, &mut phi_incoming);
            dfs.push((c, 0, c_pushed));
        } else {
            let (_, _, pushed) = dfs.pop().unwrap();
            for p_idx in pushed.into_iter().rev() {
                stacks[p_idx].pop();
            }
        }
    }

    for (b_rpo, phis) in inserted_phis.iter().enumerate() {
        if phis.is_empty() {
            continue;
        }
        let blk_id = dom.rpo[b_rpo];
        for &(_, phi_id) in phis {
            if let Some(incoming) = phi_incoming.remove(&phi_id) {
                b.set_phi_operands(blk_id, phi_id, &incoming);
            }
        }
    }
    resolve_all_uses(b, active_blocks, t);
    true
}

fn prune_unreachable(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &mut Vec<BlockId>,
    t: &mut OptTables,
) {
    let mut reachable: HashSet<BlockId> = HashSet::new();
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    reachable.insert(entry);
    queue.push_back(entry);
    while let Some(u) = queue.pop_front() {
        let Some(blk) = b.blocks.get(&u) else {
            continue;
        };
        if let Some(ref merge) = blk.merge
            && !merge.is_empty()
        {
            let mopc = (merge[0] & 0xFFFF) as u16;
            if mopc == op::SELECTION_MERGE && merge.len() >= 2 {
                if reachable.insert(merge[1]) {
                    queue.push_back(merge[1]);
                }
            } else if mopc == op::LOOP_MERGE && merge.len() >= 3 {
                if reachable.insert(merge[1]) {
                    queue.push_back(merge[1]);
                }
                if reachable.insert(merge[2]) {
                    queue.push_back(merge[2]);
                }
            }
        }
        if let Some(ref term) = blk.term {
            for s in term_succs(term) {
                if reachable.insert(s) {
                    queue.push_back(s);
                }
            }
        }
    }

    let mut preds_of: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    let mut next_active = Vec::with_capacity(active_blocks.len());
    for &blk_id in active_blocks.iter() {
        if !reachable.contains(&blk_id) {
            if let Some(dead) = b.blocks.remove(&blk_id) {
                for phi in &dead.phis {
                    if (phi.id as usize) < t.removed.len() {
                        t.removed[phi.id as usize] = true;
                    }
                }
                let mut p = 0usize;
                while p < dead.insts.len() {
                    let len = (dead.insts[p] >> 16) as usize;
                    let opc = (dead.insts[p] & 0xFFFF) as u16;
                    if len == 0 || p + len > dead.insts.len() {
                        break;
                    }
                    if !is_void_op(opc) && len >= 3 {
                        let id = dead.insts[p + 2] as usize;
                        if id < t.removed.len() {
                            t.removed[id] = true;
                        }
                    }
                    p += len;
                }
            }
            continue;
        }
        next_active.push(blk_id);
        if let Some(blk) = b.blocks.get(&blk_id)
            && let Some(ref term) = blk.term
        {
            for s in term_succs(term) {
                preds_of.entry(s).or_default().insert(blk_id);
            }
        }
    }
    *active_blocks = next_active;

    // Drop OpLoopMerge when its continue target became unreachable (0 back-edges).
    for &blk_id in active_blocks.iter() {
        let drop_loop = b.blocks.get(&blk_id).is_some_and(|blk| {
            blk.merge.as_ref().is_some_and(|m| {
                m.len() >= 3
                    && (m[0] & 0xFFFF) as u16 == op::LOOP_MERGE
                    && preds_of.get(&m[2]).is_none_or(|ps| ps.is_empty())
            })
        });
        if drop_loop && let Some(blk) = b.blocks.get_mut(&blk_id) {
            blk.merge = None;
        }
    }

    for &blk_id in active_blocks.iter() {
        if blk_id == entry {
            continue;
        }
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        let valid_preds = preds_of.get(&blk_id);
        if valid_preds.is_none_or(|ps| ps.is_empty()) {
            // Merge target kept only for a surviving OpSelectionMerge/OpLoopMerge.
            for phi in std::mem::take(&mut blk.phis) {
                if (phi.id as usize) < t.removed.len() {
                    t.removed[phi.id as usize] = true;
                }
            }
            blk.insts.clear();
            blk.merge = None;
            blk.term = Some(vec![(1u32 << 16) | u32::from(op::UNREACHABLE)]);
            blk.succs.clear();
        } else if let Some(ps) = valid_preds {
            for phi in &mut blk.phis {
                phi.incoming.retain(|&(_, pred)| ps.contains(&pred));
            }
        }
    }
}

fn forward_single_store_vars(
    b: &mut SpvBuilder,
    dom: &DomTree,
    active_blocks: &[BlockId],
    t: &mut OptTables,
) -> bool {
    let n_ids = t.is_local_var.len();
    let mut store_count: Vec<u32> = vec![0; n_ids];
    let mut store_site: Vec<(usize, usize, SpvId)> = vec![(usize::MAX, 0, 0); n_ids];
    let mut escaped: Vec<bool> = vec![false; n_ids];

    for &blk_id in active_blocks {
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        let blk_rpo = dom.pos.get(&blk_id).copied();
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::STORE && len == 3 {
                let ptr = blk.insts[p + 1] as usize;
                let val = resolve(&mut t.alias, blk.insts[p + 2]);
                if ptr < n_ids && t.is_local_var[ptr] {
                    store_count[ptr] = store_count[ptr].saturating_add(1);
                    if let Some(ri) = blk_rpo {
                        store_site[ptr] = (ri, p, val);
                    } else {
                        escaped[ptr] = true;
                    }
                }
            } else if opc == op::LOAD && len == 4 {
                // Direct load of a local var does not escape it.
            } else {
                for_each_id_operand(opc, len, |k| {
                    let op_id = blk.insts[p + k] as usize;
                    if op_id < n_ids && t.is_local_var[op_id] {
                        escaped[op_id] = true;
                    }
                });
            }
            p += len;
        }
    }

    let mut changed = false;
    for (rpo_idx, &blk_id) in dom.rpo.iter().enumerate() {
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        let mut kept = Vec::with_capacity(blk.insts.len());
        let mut p = 0usize;
        let mut blk_changed = false;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            if opc == op::LOAD && len == 4 {
                let ty = blk.insts[p + 1];
                let id = blk.insts[p + 2];
                let ptr = blk.insts[p + 3] as usize;
                if ptr < n_ids
                    && t.is_local_var[ptr]
                    && store_count[ptr] == 1
                    && !escaped[ptr]
                {
                    let (s_blk, s_pos, s_val) = store_site[ptr];
                    let s_val = resolve(&mut t.alias, s_val);
                    let dominated = (s_blk != rpo_idx && dom.dominates(s_blk, rpo_idx))
                        || (s_blk == rpo_idx && p > s_pos);
                    if dominated
                        && (s_val as usize) < t.val_ty.len()
                        && t.val_ty[s_val as usize] == ty
                    {
                        t.alias[id as usize] = s_val;
                        t.removed[id as usize] = true;
                        blk_changed = true;
                        changed = true;
                        p += len;
                        continue;
                    }
                }
            }
            kept.extend_from_slice(&blk.insts[p..p + len]);
            p += len;
        }
        if blk_changed {
            blk.insts = kept;
        }
    }
    changed
}

struct GvnMemInfo {
    imm_ptr: Vec<bool>,
    imm_load_ptr: Vec<bool>,
    has_other_dec: Vec<bool>,
    global_var_sc: Vec<u32>,
    ptr_root: Vec<SpvId>,
}

struct DomWalkCtx<'a> {
    b: &'a mut SpvBuilder,
    t: &'a mut OptTables,
    dom: &'a DomTree,
    glsl_ext: Option<SpvId>,
    bda_ro_fns: [Option<SpvId>; 4],
    bda_load_fns: [Option<SpvId>; 8],
    is_non_uniform: Vec<bool>,
    has_other_dec: Vec<bool>,
    imm_ptr: Vec<bool>,
    imm_load_ptr: Vec<bool>,
    sb_load_ptr: Vec<bool>,
    ptr_root: Vec<SpvId>,
    def_and: Vec<(SpvId, SpvId)>,
    def_or: Vec<(SpvId, SpvId)>,
    gvn: HashMap<GvnKey, SpvId>,
    gvn_undo: Vec<(GvnKey, Option<SpvId>)>,
    facts: HashMap<SpvId, bool>,
    facts_undo: Vec<(SpvId, Option<bool>)>,
    changed: bool,
    branch_folded: bool,
}

impl DomWalkCtx<'_> {
    fn inst_clobbers_sb_loads(&self, opc: u16, inst: &[u32]) -> bool {
        match opc {
            op::STORE if inst.len() >= 2 => {
                let ptr = inst[1] as usize;
                let root = if ptr < self.ptr_root.len() && self.ptr_root[ptr] != 0 {
                    self.ptr_root[ptr] as usize
                } else {
                    ptr
                };
                !(root < self.t.is_local_var.len() && self.t.is_local_var[root])
            }
            op::COPY_MEMORY
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::ATOMIC_STORE
            | op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR => true,
            op::FUNCTION_CALL if inst.len() >= 4 => {
                let callee = inst[3];
                !self.bda_load_fns.contains(&Some(callee))
            }
            _ => false,
        }
    }

    fn record_fact(&mut self, cond: SpvId, val: bool) {
        let cond = resolve(&mut self.t.alias, cond);
        if self.facts.get(&cond) == Some(&val) {
            return;
        }
        let prev = self.facts.insert(cond, val);
        self.facts_undo.push((cond, prev));
        let ci = cond as usize;
        if ci < self.t.def_not.len() && self.t.def_not[ci] != 0 {
            let inner = self.t.def_not[ci];
            self.record_fact(inner, !val);
        }
        if val && ci < self.def_and.len() && self.def_and[ci].0 != 0 {
            let (a, b) = self.def_and[ci];
            self.record_fact(a, true);
            self.record_fact(b, true);
        }
        if !val && ci < self.def_or.len() && self.def_or[ci].0 != 0 {
            let (a, b) = self.def_or[ci];
            self.record_fact(a, false);
            self.record_fact(b, false);
        }
    }

    fn walk(&mut self, u: usize) {
        let blk_id = self.dom.rpo[u];
        let gvn_mark = self.gvn_undo.len();
        let facts_mark = self.facts_undo.len();

        let mut cond_branch: Option<(SpvId, BlockId, BlockId)> = None;
        if let Some(blk) = self.b.blocks.get_mut(&blk_id) {
            for phi in &mut blk.phis {
                for (val, _) in &mut phi.incoming {
                    *val = resolve(&mut self.t.alias, *val);
                }
            }
            let raw = std::mem::take(&mut blk.insts);
            let mut kept = Vec::with_capacity(raw.len());
            let mut blk_sb_loads: HashMap<GvnKey, SpvId> = HashMap::new();
            let mut p = 0usize;
            while p < raw.len() {
                let len = (raw[p] >> 16) as usize;
                let opc = (raw[p] & 0xFFFF) as u16;
                if len == 0 || p + len > raw.len() {
                    break;
                }
                let mut inst = raw[p..p + len].to_vec();
                p += len;
                for_each_id_operand(opc, len, |k| {
                    inst[k] = resolve(&mut self.t.alias, inst[k]);
                });

                if self.inst_clobbers_sb_loads(opc, &inst) {
                    blk_sb_loads.clear();
                }

                if is_void_op(opc) || len < 3 {
                    kept.extend_from_slice(&inst);
                    continue;
                }

                let ty = inst[1];
                let id = inst[2];
                let mut repl: Option<SpvId> = None;

                match opc {
                    op::SELECT if len == 6 => {
                        if let Some(&fv) = self.facts.get(&inst[3]) {
                            repl = Some(if fv { inst[4] } else { inst[5] });
                        }
                    }
                    op::LOGICAL_NOT if len == 4 => {
                        if let Some(&fv) = self.facts.get(&inst[3]) {
                            repl = Some(self.t.mk_bool(self.b, !fv));
                        } else if (id as usize) < self.t.def_not.len() {
                            self.t.def_not[id as usize] = inst[3];
                        }
                    }
                    op::LOGICAL_AND if len == 5 => {
                        let fa = self.facts.get(&inst[3]).copied();
                        let fb = self.facts.get(&inst[4]).copied();
                        if fa == Some(false) || fb == Some(false) {
                            repl = Some(self.t.mk_bool(self.b, false));
                        } else if fa == Some(true) {
                            repl = Some(inst[4]);
                        } else if fb == Some(true) {
                            repl = Some(inst[3]);
                        } else if (id as usize) < self.def_and.len() {
                            self.def_and[id as usize] = (inst[3], inst[4]);
                        }
                    }
                    op::LOGICAL_OR if len == 5 => {
                        let fa = self.facts.get(&inst[3]).copied();
                        let fb = self.facts.get(&inst[4]).copied();
                        if fa == Some(true) || fb == Some(true) {
                            repl = Some(self.t.mk_bool(self.b, true));
                        } else if fa == Some(false) {
                            repl = Some(inst[4]);
                        } else if fb == Some(false) {
                            repl = Some(inst[3]);
                        } else if (id as usize) < self.def_or.len() {
                            self.def_or[id as usize] = (inst[3], inst[4]);
                        }
                    }
                    _ => {}
                }

                if repl.is_none()
                    && is_gvn_eligible(
                        opc,
                        &inst,
                        self.glsl_ext,
                        &self.bda_ro_fns,
                        &self.imm_ptr,
                        &self.imm_load_ptr,
                        &self.has_other_dec,
                    )
                {
                    let mut args = inst[3..].to_vec();
                    if is_gvn_commutative(opc, self.glsl_ext, &inst) {
                        if opc == op::EXT_INST && args.len() == 4 && args[2] > args[3] {
                            args.swap(2, 3);
                        } else if args.len() == 2 && args[0] > args[1] {
                            args.swap(0, 1);
                        }
                    }
                    let non_uniform = (id as usize) < self.is_non_uniform.len()
                        && self.is_non_uniform[id as usize];
                    let key = GvnKey {
                        opc,
                        ty,
                        non_uniform,
                        args,
                    };
                    if let Some(&existing) = self.gvn.get(&key) {
                        repl = Some(existing);
                    } else {
                        let prev = self.gvn.insert(key.clone(), id);
                        self.gvn_undo.push((key, prev));
                        if matches!(
                            opc,
                            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::COPY_OBJECT
                        ) && inst.len() >= 4
                        {
                            let base = inst[3] as usize;
                            let id_u = id as usize;
                            if base < self.imm_ptr.len()
                                && self.imm_ptr[base]
                                && id_u < self.imm_ptr.len()
                            {
                                self.imm_ptr[id_u] = true;
                            }
                            if base < self.imm_load_ptr.len()
                                && self.imm_load_ptr[base]
                                && id_u < self.imm_load_ptr.len()
                            {
                                self.imm_load_ptr[id_u] = true;
                            }
                            if base < self.sb_load_ptr.len()
                                && self.sb_load_ptr[base]
                                && id_u < self.sb_load_ptr.len()
                            {
                                self.sb_load_ptr[id_u] = true;
                            }
                        }
                    }
                } else if repl.is_none()
                    && opc == op::LOAD
                    && inst.len() >= 4
                    && (id as usize) < self.has_other_dec.len()
                    && !self.has_other_dec[id as usize]
                    && (inst[3] as usize) < self.sb_load_ptr.len()
                    && self.sb_load_ptr[inst[3] as usize]
                    && is_safe_load_mem_ops(&inst)
                {
                    let non_uniform = (id as usize) < self.is_non_uniform.len()
                        && self.is_non_uniform[id as usize];
                    let key = GvnKey {
                        opc,
                        ty,
                        non_uniform,
                        args: inst[3..].to_vec(),
                    };
                    if let Some(&existing) = blk_sb_loads.get(&key) {
                        repl = Some(existing);
                    } else {
                        blk_sb_loads.insert(key, id);
                    }
                }

                if let Some(r) = repl {
                    self.t.alias[id as usize] = r;
                    self.t.removed[id as usize] = true;
                    self.changed = true;
                } else {
                    kept.extend_from_slice(&inst);
                }
            }
            if let Some(blk) = self.b.blocks.get_mut(&blk_id) {
                blk.insts = kept;
                if let Some(ref mut term) = blk.term {
                    let opc = (term[0] & 0xFFFF) as u16;
                    if opc == op::BRANCH_CONDITIONAL && term.len() >= 4 {
                        term[1] = resolve(&mut self.t.alias, term[1]);
                        let (cond, t_blk, f_blk) = (term[1], term[2], term[3]);
                        if let Some(&fv) = self.facts.get(&cond) {
                            let target = if fv { t_blk } else { f_blk };
                            *term = vec![(2u32 << 16) | u32::from(op::BRANCH), target];
                            blk.succs = vec![target];
                            if blk.merge.as_ref().is_some_and(|m| {
                                !m.is_empty() && (m[0] & 0xFFFF) as u16 == op::SELECTION_MERGE
                            }) {
                                blk.merge = None;
                            }
                            self.changed = true;
                            self.branch_folded = true;
                        } else if t_blk != f_blk {
                            cond_branch = Some((cond, t_blk, f_blk));
                        }
                    } else if matches!(opc, op::SWITCH | op::RETURN_VALUE) && term.len() > 1 {
                        term[1] = resolve(&mut self.t.alias, term[1]);
                    }
                }
            }
        }

        let children = self.dom.children[u].clone();
        for c in children {
            let c_blk = self.dom.rpo[c];
            let c_fact_mark = self.facts_undo.len();
            if let Some((cond, t_blk, f_blk)) = cond_branch
                && self.dom.preds[c].len() == 1
            {
                if c_blk == t_blk {
                    self.record_fact(cond, true);
                } else if c_blk == f_blk {
                    self.record_fact(cond, false);
                }
            }
            self.walk(c);
            while self.facts_undo.len() > c_fact_mark {
                let (k, prev) = self.facts_undo.pop().unwrap();
                match prev {
                    Some(v) => {
                        self.facts.insert(k, v);
                    }
                    None => {
                        self.facts.remove(&k);
                    }
                }
            }
        }

        while self.gvn_undo.len() > gvn_mark {
            let (k, prev) = self.gvn_undo.pop().unwrap();
            match prev {
                Some(v) => {
                    self.gvn.insert(k, v);
                }
                None => {
                    self.gvn.remove(&k);
                }
            }
        }
        while self.facts_undo.len() > facts_mark {
            let (k, prev) = self.facts_undo.pop().unwrap();
            match prev {
                Some(v) => {
                    self.facts.insert(k, v);
                }
                None => {
                    self.facts.remove(&k);
                }
            }
        }
    }
}

fn run_domtree_gvn_facts(
    b: &mut SpvBuilder,
    entry: BlockId,
    active_blocks: &mut Vec<BlockId>,
    t: &mut OptTables,
) -> (bool, GvnMemInfo) {
    let dom = DomTree::build(b, entry);
    if dom.rpo.is_empty() {
        return (
            false,
            GvnMemInfo {
                imm_ptr: Vec::new(),
                imm_load_ptr: Vec::new(),
                has_other_dec: Vec::new(),
                global_var_sc: Vec::new(),
                ptr_root: Vec::new(),
            },
        );
    }
    let changed = forward_single_store_vars(b, &dom, active_blocks, t);

    let n_ids = t.val_ty.len();
    let mut is_non_uniform = vec![false; n_ids];
    let mut has_other_dec = vec![false; n_ids];
    let mut is_non_writable = vec![false; n_ids];
    let mut is_vol_coh = vec![false; n_ids];
    let mut is_helper_invocation = vec![false; n_ids];
    let mut type_vol_coh = vec![false; n_ids];
    let mut p = 0usize;
    while p < b.annotations.len() {
        let len = (b.annotations[p] >> 16) as usize;
        let opc = (b.annotations[p] & 0xFFFF) as u16;
        if len == 0 || p + len > b.annotations.len() {
            break;
        }
        if opc == op::DECORATE && len >= 3 {
            let target = b.annotations[p + 1] as usize;
            let decoration = b.annotations[p + 2];
            if target < n_ids {
                if decoration == dec::NON_UNIFORM {
                    is_non_uniform[target] = true;
                } else {
                    has_other_dec[target] = true;
                    if decoration == dec::NON_WRITABLE {
                        is_non_writable[target] = true;
                    } else if matches!(decoration, dec::VOLATILE | dec::COHERENT) {
                        is_vol_coh[target] = true;
                    } else if decoration == dec::BUILTIN
                        && len >= 4
                        && b.annotations[p + 3] == builtin::HELPER_INVOCATION
                    {
                        is_helper_invocation[target] = true;
                    }
                }
            }
        } else if opc == op::MEMBER_DECORATE && len >= 4 {
            let struct_ty = b.annotations[p + 1] as usize;
            let decoration = b.annotations[p + 3];
            if struct_ty < n_ids && matches!(decoration, dec::VOLATILE | dec::COHERENT) {
                type_vol_coh[struct_ty] = true;
            }
        }
        p += len;
    }

    let mut is_runtime_array_ty = vec![false; n_ids];
    let mut ptr_pointee = vec![0u32; n_ids];
    let mut global_var_sc = vec![u32::MAX; n_ids];
    let mut is_runtime_array_var = vec![false; n_ids];
    let mut var_vol_coh = vec![false; n_ids];
    let mut ptr_root = vec![0u32; n_ids];
    for (id, &is_loc) in t.is_local_var.iter().enumerate() {
        if is_loc && id < n_ids {
            ptr_root[id] = id as u32;
        }
    }

    let mut g = 0usize;
    while g < b.globals.len() {
        let len = (b.globals[g] >> 16) as usize;
        let opc = (b.globals[g] & 0xFFFF) as u16;
        if len == 0 || g + len > b.globals.len() {
            break;
        }
        match opc {
            op::TYPE_RUNTIME_ARRAY if len >= 3 => {
                let id = b.globals[g + 1] as usize;
                let elem = b.globals[g + 2] as usize;
                if id < n_ids {
                    is_runtime_array_ty[id] = true;
                    if elem < n_ids && type_vol_coh[elem] {
                        type_vol_coh[id] = true;
                    }
                }
            }
            op::TYPE_ARRAY if len >= 4 => {
                let id = b.globals[g + 1] as usize;
                let elem = b.globals[g + 2] as usize;
                if id < n_ids && elem < n_ids && type_vol_coh[elem] {
                    type_vol_coh[id] = true;
                }
            }
            op::TYPE_STRUCT if len >= 2 => {
                let id = b.globals[g + 1] as usize;
                if id < n_ids {
                    for k in 2..len {
                        let f = b.globals[g + k] as usize;
                        if f < n_ids && type_vol_coh[f] {
                            type_vol_coh[id] = true;
                            break;
                        }
                    }
                }
            }
            op::TYPE_POINTER if len >= 4 => {
                let id = b.globals[g + 1] as usize;
                if id < n_ids {
                    ptr_pointee[id] = b.globals[g + 3];
                }
            }
            op::VARIABLE if len >= 4 => {
                let ptr_ty = b.globals[g + 1] as usize;
                let id = b.globals[g + 2] as usize;
                let sc = b.globals[g + 3];
                if id < n_ids {
                    global_var_sc[id] = sc;
                    ptr_root[id] = id as u32;
                    let pointee = if ptr_ty < n_ids {
                        ptr_pointee[ptr_ty] as usize
                    } else {
                        0
                    };
                    if pointee < n_ids && is_runtime_array_ty[pointee] {
                        is_runtime_array_var[id] = true;
                    }
                    if is_vol_coh[id] || (pointee < n_ids && type_vol_coh[pointee]) {
                        var_vol_coh[id] = true;
                    }
                }
            }
            _ => {}
        }
        g += len;
    }

    let mut helper_writes_mem: HashSet<SpvId> = HashSet::new();
    let mut h = 0usize;
    let mut cur_helper: Option<SpvId> = None;
    while h < b.helper_funcs.len() {
        let len = (b.helper_funcs[h] >> 16) as usize;
        let opc = (b.helper_funcs[h] & 0xFFFF) as u16;
        if len == 0 || h + len > b.helper_funcs.len() {
            break;
        }
        match opc {
            op::FUNCTION if len >= 3 => cur_helper = Some(b.helper_funcs[h + 2]),
            op::FUNCTION_END => cur_helper = None,
            op::STORE
            | op::COPY_MEMORY
            | op::ATOMIC_STORE
            | op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR => {
                if let Some(fid) = cur_helper {
                    helper_writes_mem.insert(fid);
                }
            }
            _ => {}
        }
        h += len;
    }

    let mut var_written = vec![false; n_ids];
    let mut has_sb_or_psb_write = false;
    for &blk_id in &dom.rpo {
        let Some(blk) = b.blocks.get(&blk_id) else {
            continue;
        };
        let mut off = 0usize;
        while off < blk.insts.len() {
            let len = (blk.insts[off] >> 16) as usize;
            let opc = (blk.insts[off] & 0xFFFF) as u16;
            if len == 0 || off + len > blk.insts.len() {
                break;
            }
            match opc {
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::COPY_OBJECT | op::BITCAST
                    if len >= 4 =>
                {
                    let id = blk.insts[off + 2] as usize;
                    let base = resolve(&mut t.alias, blk.insts[off + 3]) as usize;
                    if id < n_ids && base < n_ids && ptr_root[base] != 0 {
                        ptr_root[id] = ptr_root[base];
                    }
                }
                op::STORE | op::COPY_MEMORY if len >= 3 => {
                    let ptr = resolve(&mut t.alias, blk.insts[off + 1]) as usize;
                    let root = if ptr < n_ids { ptr_root[ptr] as usize } else { 0 };
                    if root == 0 {
                        has_sb_or_psb_write = true;
                    } else if !t.is_local_var[root] {
                        var_written[root] = true;
                        let sc = global_var_sc[root];
                        if sc == storage::STORAGE_BUFFER || sc == storage::PHYSICAL_STORAGE_BUFFER {
                            has_sb_or_psb_write = true;
                        }
                    }
                }
                op::ATOMIC_STORE if len >= 2 => {
                    let ptr = resolve(&mut t.alias, blk.insts[off + 1]) as usize;
                    let root = if ptr < n_ids { ptr_root[ptr] as usize } else { 0 };
                    if root == 0 {
                        has_sb_or_psb_write = true;
                    } else if !t.is_local_var[root] {
                        var_written[root] = true;
                        let sc = global_var_sc[root];
                        if sc == storage::STORAGE_BUFFER || sc == storage::PHYSICAL_STORAGE_BUFFER {
                            has_sb_or_psb_write = true;
                        }
                    }
                }
                op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR if len >= 4 => {
                    let ptr = resolve(&mut t.alias, blk.insts[off + 3]) as usize;
                    let root = if ptr < n_ids { ptr_root[ptr] as usize } else { 0 };
                    if root == 0 {
                        has_sb_or_psb_write = true;
                    } else if !t.is_local_var[root] {
                        var_written[root] = true;
                        let sc = global_var_sc[root];
                        if sc == storage::STORAGE_BUFFER || sc == storage::PHYSICAL_STORAGE_BUFFER {
                            has_sb_or_psb_write = true;
                        }
                    }
                }
                op::FUNCTION_CALL if len >= 4 => {
                    let callee = blk.insts[off + 3];
                    if helper_writes_mem.contains(&callee) || b.is_bda_store_fn(callee) {
                        has_sb_or_psb_write = true;
                    }
                    for k in 4..len {
                        let arg = resolve(&mut t.alias, blk.insts[off + k]) as usize;
                        if arg < n_ids && ptr_root[arg] != 0 {
                            let root = ptr_root[arg] as usize;
                            if !t.is_local_var[root] {
                                var_written[root] = true;
                                let sc = global_var_sc[root];
                                if sc == storage::STORAGE_BUFFER
                                    || sc == storage::PHYSICAL_STORAGE_BUFFER
                                {
                                    has_sb_or_psb_write = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            off += len;
        }
    }

    let mut imm_ptr = vec![false; n_ids];
    let mut imm_load_ptr = vec![false; n_ids];
    let mut sb_load_ptr = vec![false; n_ids];
    for id in 0..n_ids {
        let sc = global_var_sc[id];
        if sc == u32::MAX {
            continue;
        }
        if matches!(
            sc,
            storage::UNIFORM_CONSTANT
                | storage::UNIFORM
                | storage::STORAGE_BUFFER
                | storage::PUSH_CONSTANT
                | storage::INPUT
                | storage::WORKGROUP
        ) {
            imm_ptr[id] = true;
        }
        let is_imm_load = match sc {
            storage::PUSH_CONSTANT | storage::UNIFORM_CONSTANT => !var_vol_coh[id],
            storage::UNIFORM => !var_written[id] && !var_vol_coh[id],
            storage::INPUT => !var_vol_coh[id] && !is_helper_invocation[id],
            storage::STORAGE_BUFFER => {
                !var_written[id]
                    && !var_vol_coh[id]
                    && (!has_sb_or_psb_write
                        || (is_non_writable[id] && !is_runtime_array_var[id]))
            }
            _ => false,
        };
        if is_imm_load {
            imm_load_ptr[id] = true;
        } else if sc == storage::STORAGE_BUFFER && !var_vol_coh[id] {
            sb_load_ptr[id] = true;
        }
    }

    let glsl_ext = b.glsl_ext_id;
    let bda_ro_fns = [
        b.fn_bda_load_ro_u32,
        b.fn_bda_load_ro_vec[0],
        b.fn_bda_load_ro_vec[1],
        b.fn_bda_load_ro_vec[2],
    ];
    let bda_load_fns = [
        b.fn_bda_load_ro_u32,
        b.fn_bda_load_ro_vec[0],
        b.fn_bda_load_ro_vec[1],
        b.fn_bda_load_ro_vec[2],
        b.fn_bda_load_rw_u32,
        b.fn_bda_load_rw_vec[0],
        b.fn_bda_load_rw_vec[1],
        b.fn_bda_load_rw_vec[2],
    ];
    let mut ctx = DomWalkCtx {
        b,
        t,
        dom: &dom,
        glsl_ext,
        bda_ro_fns,
        bda_load_fns,
        is_non_uniform,
        has_other_dec,
        imm_ptr,
        imm_load_ptr,
        sb_load_ptr,
        ptr_root,
        def_and: vec![(0, 0); n_ids],
        def_or: vec![(0, 0); n_ids],
        gvn: HashMap::new(),
        gvn_undo: Vec::new(),
        facts: HashMap::new(),
        facts_undo: Vec::new(),
        changed: false,
        branch_folded: false,
    };
    ctx.walk(0);
    let walk_changed = ctx.changed;
    let walk_branch_folded = ctx.branch_folded;
    let mem_info = GvnMemInfo {
        imm_ptr: ctx.imm_ptr,
        imm_load_ptr: ctx.imm_load_ptr,
        has_other_dec: ctx.has_other_dec,
        global_var_sc,
        ptr_root: ctx.ptr_root,
    };
    if walk_branch_folded {
        prune_unreachable(b, entry, active_blocks, t);
        merge_structured_blocks(b, entry, active_blocks, t);
    }
    (changed || walk_changed, mem_info)
}

fn is_licm_pure_alu(opc: u16, inst: &[u32], glsl_ext: Option<SpvId>) -> bool {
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

fn classify_licm_inst(
    opc: u16,
    inst: &[u32],
    is_guaranteed: bool,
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
        op::FUNCTION_CALL => {
            (inst.len() >= 4 && b.is_bda_ro_load_fn(inst[3])).then_some(true)
        }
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

fn rewrite_branch_target(term: &mut [u32], old_target: BlockId, new_target: BlockId) {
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

fn run_post_gvn_licm(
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
                        if let Some(is_anchor) = classify_licm_inst(opc, inst, is_guaranteed, b, mem)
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

pub(super) fn optimize(b: &mut SpvBuilder, block_order: &[BlockId]) -> Vec<BlockId> {
    if !opt_enabled() || block_order.is_empty() {
        return block_order.to_vec();
    }
    optimize_with_ssa(b, block_order, opt_ssa_enabled())
}

fn optimize_with_ssa(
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

        if ssa_enabled
            && !ssa_promoted
            && promote_scalar_locals_ssa(b, entry, &active_blocks, &mut t)
        {
            ssa_promoted = true;
            changed = true;
        }

        if !changed || pass == 1 {
            break;
        }
    }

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

fn strip_dead_meta(words: &mut Vec<u32>, removed: &[bool]) {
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

#[cfg(test)]
mod tests {
    use super::super::builder::SpvBuilder;
    use super::super::types::{ScalarTy, TypeKey, builtin, cap, dec, exec_mode, op, storage};
    use super::super::validate::validate_spirv;

    fn count_fn_vars(spv: &[u32]) -> usize {
        let mut n = 0;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::VARIABLE && wc >= 4 && spv[i + 3] == storage::FUNCTION {
                n += 1;
            }
            i += wc;
        }
        n
    }

    fn count_op(spv: &[u32], target: u16) -> usize {
        let mut n = 0;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == target {
                n += 1;
            }
            i += wc;
        }
        n
    }

    #[test]
    fn folds_bitcasts_identities_trivial_phis_and_local_stores() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let bool_ty = b.ty_bool();
        let v2u = b.ty_vec(ScalarTy::U32, 2);
        let ptr_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);

        let entry = b.new_block();
        let b1 = b.new_block();
        let merge = b.new_block();

        let v_live = b.add_local_var(ptr_u32);
        let v_dead = b.add_local_var(ptr_u32);
        let c0 = b.const_u32(0);
        let c7 = b.const_u32(7);
        let c_true = b.const_bool(true);

        let f = b.emit_res(entry, op::BITCAST, f32_ty, &[c7]);
        let u = b.emit_res(entry, op::BITCAST, u32_ty, &[f]);
        let add0 = b.emit_res(entry, op::I_ADD, u32_ty, &[u, c0]);
        let or0 = b.emit_res(entry, op::BITWISE_OR, u32_ty, &[add0, c0]);
        let sel = b.emit_res(entry, op::SELECT, u32_ty, &[c_true, or0, c0]);
        let vec = b.emit_res(entry, op::COMPOSITE_CONSTRUCT, v2u, &[sel, c0]);
        let ext = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[vec, 0]);
        let n1 = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[c_true]);
        let n2 = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[n1]);
        b.emit(entry, op::STORE, &[v_live, c0]);
        b.emit(entry, op::STORE, &[v_live, ext]);
        let ld = b.emit_res(entry, op::LOAD, u32_ty, &[v_live]);
        b.emit(entry, op::STORE, &[v_dead, ld]);
        b.terminate_selection(entry, n2, b1, merge, merge);

        b.terminate_branch(b1, merge);
        let phi = b.emit_phi(merge, u32_ty);
        b.set_phi_operands(merge, phi, &[(ld, entry), (c7, b1)]);
        let _dead_sum = b.emit_res(merge, op::I_ADD, u32_ty, &[phi, c7]);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, b1, merge]);
        assert_eq!(count_op(&spv, op::BITCAST), 0);
        assert_eq!(count_op(&spv, op::I_ADD), 0);
        assert_eq!(count_op(&spv, op::BITWISE_OR), 0);
        assert_eq!(count_op(&spv, op::SELECT), 0);
        assert_eq!(count_op(&spv, op::COMPOSITE_CONSTRUCT), 0);
        assert_eq!(count_op(&spv, op::COMPOSITE_EXTRACT), 0);
        assert_eq!(count_op(&spv, op::LOGICAL_NOT), 0);
        assert_eq!(count_op(&spv, op::PHI), 0);
        assert_eq!(count_op(&spv, op::LOAD), 0);
        assert_eq!(count_op(&spv, op::STORE), 0);
        assert_eq!(count_op(&spv, op::VARIABLE), 0);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 0);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 0);
        validate_spirv(&spv).expect("self-validate optimized spirv");
    }

    #[test]
    fn folds_const_arithmetic_and_prunes_dead_branch_subtree() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let entry = b.new_block();
        let dead_arm = b.new_block();
        let live_arm = b.new_block();
        let merge = b.new_block();

        let c327680 = b.const_u32(327680);
        let c16 = b.const_u32(16);
        let c32 = b.const_u32(32);
        let sh = b.emit_res(entry, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[c327680, c16]);
        let ge = b.emit_res(entry, op::U_GREATER_THAN_EQUAL, bool_ty, &[sh, c32]);
        b.terminate_selection(entry, ge, dead_arm, live_arm, merge);

        let _dead_x = b.emit_res(dead_arm, op::I_ADD, u32_ty, &[c16, c32]);
        b.terminate_branch(dead_arm, merge);
        b.terminate_branch(live_arm, merge);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, dead_arm, live_arm, merge]);
        assert_eq!(count_op(&spv, op::SHIFT_RIGHT_LOGICAL), 0);
        assert_eq!(count_op(&spv, op::U_GREATER_THAN_EQUAL), 0);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 0);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 0);
        assert_eq!(count_op(&spv, op::LABEL), 1);
        validate_spirv(&spv).expect("self-validate const-branch pruned spirv");
    }

    #[test]
    fn branchless_bda_helpers_and_ro_cse_preserve_rw() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let entry = b.new_block();

        let addr = b.const_u64(0x1000);
        let size = b.const_u32(256);
        let off = b.const_u32(16);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);

        let ro1 = b.call_bda_load_u32(entry, addr, size, off, zero_va, true);
        let ro2 = b.call_bda_load_u32(entry, addr, size, off, zero_va, true);
        let rw1 = b.call_bda_load_u32(entry, addr, size, off, zero_va, false);
        let rw2 = b.call_bda_load_u32(entry, addr, size, off, zero_va, false);
        let sum_ro = b.emit_res(entry, op::I_ADD, u32_ty, &[ro1, ro2]);
        let sum_rw = b.emit_res(entry, op::I_ADD, u32_ty, &[rw1, rw2]);
        let total = b.emit_res(entry, op::I_ADD, u32_ty, &[sum_ro, sum_rw]);
        b.call_bda_store_u32(entry, addr, size, off, total, sink_va);
        b.terminate_return(entry);

        let (spv, _) = b.finish(&[entry]);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 0);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 0);
        assert_eq!(count_op(&spv, op::FUNCTION_CALL), 4);
        validate_spirv(&spv).expect("self-validate branchless bda spirv");
    }

    #[test]
    fn domtree_facts_and_single_store_var_forwarding() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let ptr_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);
        let entry = b.new_block();
        let then_blk = b.new_block();
        let inner_t = b.new_block();
        let inner_f = b.new_block();
        let inner_m = b.new_block();
        let merge = b.new_block();

        let addr = b.const_u64(0x1000);
        let size = b.const_u32(256);
        let off = b.const_u32(0);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);
        let x = b.call_bda_load_u32(entry, addr, size, off, zero_va, true);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let cond = b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[x, c0]);

        let v = b.add_local_var(ptr_u32);
        b.emit(entry, op::STORE, &[v, x]);
        b.terminate_selection(entry, cond, then_blk, merge, merge);

        let sel = b.emit_res(then_blk, op::SELECT, u32_ty, &[cond, c1, c2]);
        let ld = b.emit_res(then_blk, op::LOAD, u32_ty, &[v]);
        let sum = b.emit_res(then_blk, op::I_ADD, u32_ty, &[sel, ld]);
        b.terminate_selection(then_blk, cond, inner_t, inner_f, inner_m);

        b.call_bda_store_u32(inner_t, addr, size, off, sum, sink_va);
        b.terminate_branch(inner_t, inner_m);
        b.terminate_branch(inner_f, inner_m);
        b.terminate_branch(inner_m, merge);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, then_blk, inner_t, inner_f, inner_m, merge]);
        assert_eq!(count_op(&spv, op::VARIABLE), 0);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 1);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 1);
        validate_spirv(&spv).expect("self-validate domtree facts spirv");
    }

    #[test]
    fn merges_unconditional_chains_and_preserves_structured_targets() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg = b.add_global_var(wg_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let mid1 = b.new_block();
        let mid2 = b.new_block();
        let sel_hdr = b.new_block();
        let then_blk = b.new_block();
        let then_tail = b.new_block();
        let else_blk = b.new_block();
        let merge = b.new_block();
        let loop_hdr = b.new_block();
        let loop_body = b.new_block();
        let loop_cont = b.new_block();
        let loop_exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c10 = b.const_u32(10);

        let x = b.emit_res(entry, op::LOAD, u32_ty, &[wg]);
        b.terminate_branch(entry, mid1);

        let y = b.emit_res(mid1, op::I_ADD, u32_ty, &[x, c1]);
        b.terminate_branch(mid1, mid2);

        let z = b.emit_res(mid2, op::I_ADD, u32_ty, &[y, c2]);
        b.terminate_branch(mid2, sel_hdr);

        let cond = b.emit_res(sel_hdr, op::I_NOT_EQUAL, bool_ty, &[z, c0]);
        b.terminate_selection(sel_hdr, cond, then_blk, else_blk, merge);

        let t1 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[z, c1]);
        b.terminate_branch(then_blk, then_tail);

        let t2 = b.emit_res(then_tail, op::I_ADD, u32_ty, &[t1, c2]);
        b.terminate_branch(then_tail, merge);

        let e1 = b.emit_res(else_blk, op::I_ADD, u32_ty, &[z, c2]);
        b.terminate_branch(else_blk, merge);

        let phi = b.emit_phi(merge, u32_ty);
        b.set_phi_operands(merge, phi, &[(t2, then_tail), (e1, else_blk)]);
        b.terminate_branch(merge, loop_hdr);

        let i_phi = b.emit_phi(loop_hdr, u32_ty);
        let lp_cond = b.emit_res(loop_hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c10]);
        b.terminate_loop_branch(
            loop_hdr,
            loop_exit,
            loop_cont,
            Some((lp_cond, loop_body, loop_exit)),
            None,
        );

        b.emit(loop_body, op::STORE, &[wg, i_phi]);
        b.terminate_branch(loop_body, loop_cont);

        let i_next = b.emit_res(loop_cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        b.terminate_branch(loop_cont, loop_hdr);
        b.set_phi_operands(loop_hdr, i_phi, &[(phi, merge), (i_next, loop_cont)]);

        b.terminate_return(loop_exit);

        let order = [
            entry, mid1, mid2, sel_hdr, then_blk, then_tail, else_blk, merge, loop_hdr, loop_body,
            loop_cont, loop_exit,
        ];
        let (spv, _) = b.finish(&order);
        assert_eq!(count_op(&spv, op::LABEL), 8);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 1);
        assert_eq!(count_op(&spv, op::LOOP_MERGE), 1);
        assert_eq!(count_op(&spv, op::PHI), 2);
        validate_spirv(&spv).expect("self-validate merged structured cfg spirv");
    }

    #[test]
    fn reuses_dominating_immutable_ssbo_and_push_constant_loads() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        b.require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);

        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let c0 = b.const_u32(0);

        let pc_struct = b.ty(TypeKey::Struct {
            fields: vec![u32_ty],
            block: true,
            offsets: vec![0],
        });
        let pc_ptr_ty = b.ty_ptr(storage::PUSH_CONSTANT, pc_struct);
        let pc_u32_ptr = b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
        let pc_var = b.add_global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

        let rt_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let sb_blk = b.ty(TypeKey::Struct {
            fields: vec![rt_u32],
            block: true,
            offsets: vec![0],
        });
        let sb_arr = b.ty(TypeKey::RuntimeArray {
            elem: sb_blk,
            stride: None,
        });
        let sb_arr_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_arr);
        let sb_blk_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_blk);
        let sb_u32_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let sb_var = b.add_global_var(sb_arr_ptr, storage::STORAGE_BUFFER);
        b.decorate(sb_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(sb_var, dec::BINDING, &[2]);
        b.decorate(sb_var, dec::NON_WRITABLE, &[]);

        let in_u32_ptr = b.ty_ptr(storage::INPUT, u32_ty);
        let lid_var = b.add_global_var(in_u32_ptr, storage::INPUT);
        b.decorate(lid_var, dec::BUILTIN, &[builtin::LOCAL_INVOCATION_INDEX]);

        let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg_out = b.add_global_var(wg_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let then_blk = b.new_block();
        let merge = b.new_block();

        let pc_p1 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc1 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p1]);
        let pc_p2 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc2 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p2]);
        let lid1 = b.emit_res(entry, op::LOAD, u32_ty, &[lid_var]);
        let buf1 = b.emit_res(entry, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el1 = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[buf1, c0, lid1]);
        let sb1 = b.emit_res(entry, op::LOAD, u32_ty, &[el1]);
        let buf2 = b.emit_res(entry, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el2 = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[buf2, c0, lid1]);
        let sb2 = b.emit_res(entry, op::LOAD, u32_ty, &[el2]);
        let cond = b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[pc1, c0]);
        b.terminate_selection(entry, cond, then_blk, merge, merge);

        let pc_p3 = b.emit_res(then_blk, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc3 = b.emit_res(then_blk, op::LOAD, u32_ty, &[pc_p3]);
        let lid2 = b.emit_res(then_blk, op::LOAD, u32_ty, &[lid_var]);
        let buf3 = b.emit_res(then_blk, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el3 = b.emit_res(then_blk, op::ACCESS_CHAIN, sb_u32_ptr, &[buf3, c0, lid2]);
        let sb3 = b.emit_res(then_blk, op::LOAD, u32_ty, &[el3]);
        let s1 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[pc1, pc2]);
        let s2 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s1, pc3]);
        let s3 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s2, sb1]);
        let s4 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s3, sb2]);
        let s5 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s4, sb3]);
        b.emit(then_blk, op::STORE, &[wg_out, s5]);
        b.terminate_branch(then_blk, merge);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, then_blk, merge]);
        assert_eq!(count_op(&spv, op::LOAD), 3);
        validate_spirv(&spv).expect("self-validate immutable load reuse spirv");
    }

    #[test]
    fn preserves_ssbo_loads_across_writes_and_reuses_within_block() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        b.require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);

        let u32_ty = b.ty_u32();
        let c0 = b.const_u32(0);

        let pc_struct = b.ty(TypeKey::Struct {
            fields: vec![u32_ty],
            block: true,
            offsets: vec![0],
        });
        let pc_ptr_ty = b.ty_ptr(storage::PUSH_CONSTANT, pc_struct);
        let pc_u32_ptr = b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
        let pc_var = b.add_global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

        let rt_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let sb_blk = b.ty(TypeKey::Struct {
            fields: vec![rt_u32],
            block: true,
            offsets: vec![0],
        });
        let sb_arr = b.ty(TypeKey::RuntimeArray {
            elem: sb_blk,
            stride: None,
        });
        let sb_arr_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_arr);
        let sb_blk_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_blk);
        let sb_u32_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let sb_var = b.add_global_var(sb_arr_ptr, storage::STORAGE_BUFFER);
        b.decorate(sb_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(sb_var, dec::BINDING, &[2]);

        let entry = b.new_block();
        let pc_p1 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc1 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p1]);
        let buf = b.emit_res(entry, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[buf, c0, c0]);
        let a1 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let a2 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let sum_pre = b.emit_res(entry, op::I_ADD, u32_ty, &[a1, a2]);
        b.emit(entry, op::STORE, &[el, sum_pre]);
        let pc_p2 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc2 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p2]);
        let b1 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let b2 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let s1 = b.emit_res(entry, op::I_ADD, u32_ty, &[b1, b2]);
        let s2 = b.emit_res(entry, op::I_ADD, u32_ty, &[s1, pc1]);
        let s3 = b.emit_res(entry, op::I_ADD, u32_ty, &[s2, pc2]);
        b.emit(entry, op::STORE, &[el, s3]);
        b.terminate_return(entry);

        let (spv, _) = b.finish(&[entry]);
        assert_eq!(count_op(&spv, op::LOAD), 3);
        assert_eq!(count_op(&spv, op::STORE), 2);
        validate_spirv(&spv).expect("self-validate store-invalidated ssbo load reuse spirv");
    }

    #[test]
    fn promotes_multi_store_scalar_locals_with_pruned_ssa_and_respects_phi_budget() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let fn_ptr_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);
        let wg_ptr_u32 = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg = b.add_global_var(wg_ptr_u32, storage::WORKGROUP);

        let v_ok = b.add_local_var(fn_ptr_u32);
        let v_big = b.add_local_var(fn_ptr_u32);
        let c1 = b.const_u32(1);

        let entry = b.new_block();
        let x = b.emit_res(entry, op::LOAD, u32_ty, &[wg]);
        b.emit(entry, op::STORE, &[v_ok, x]);
        b.emit(entry, op::STORE, &[v_big, x]);

        let mut order = vec![entry];
        let mut cur = entry;
        for i in 0..14u32 {
            let then_blk = b.new_block();
            let merge_blk = b.new_block();
            order.push(then_blk);
            order.push(merge_blk);

            let ci = b.const_u32(i + 1);
            let cond = b.emit_res(cur, op::I_NOT_EQUAL, bool_ty, &[x, ci]);
            b.terminate_selection(cur, cond, then_blk, merge_blk, merge_blk);

            if i == 0 {
                let cur_ok = b.emit_res(then_blk, op::LOAD, u32_ty, &[v_ok]);
                let next_ok = b.emit_res(then_blk, op::I_ADD, u32_ty, &[cur_ok, c1]);
                b.emit(then_blk, op::STORE, &[v_ok, next_ok]);
            }
            let cur_big = b.emit_res(then_blk, op::LOAD, u32_ty, &[v_big]);
            let next_big = b.emit_res(then_blk, op::I_ADD, u32_ty, &[cur_big, ci]);
            b.emit(then_blk, op::STORE, &[v_big, next_big]);
            b.terminate_branch(then_blk, merge_blk);
            cur = merge_blk;
        }

        let res_ok = b.emit_res(cur, op::LOAD, u32_ty, &[v_ok]);
        let res_big = b.emit_res(cur, op::LOAD, u32_ty, &[v_big]);
        let total = b.emit_res(cur, op::I_ADD, u32_ty, &[res_ok, res_big]);
        b.emit(cur, op::STORE, &[wg, total]);
        b.terminate_return(cur);

        let order = super::optimize_with_ssa(&mut b, &order, true);
        let (spv, _) = b.finish(&order);
        assert_eq!(count_fn_vars(&spv), 1);
        assert_eq!(count_op(&spv, op::PHI), 1);
        validate_spirv(&spv).expect("self-validate budgeted pruned ssa spirv");
    }

    fn run_spirv_val(spv: &[u32]) {
        let path = std::path::Path::new("/usr/bin/spirv-val");
        if !path.exists() {
            return;
        }
        let mut bytes = Vec::with_capacity(spv.len() * 4);
        for &w in spv {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut child = std::process::Command::new(path)
            .args(["--target-env", "vulkan1.3"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn spirv-val");
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .expect("stdin")
                .write_all(&bytes)
                .expect("write spirv");
        }
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn main_block_ops(spv: &[u32]) -> std::collections::HashMap<u32, Vec<u16>> {
        let mut out: std::collections::HashMap<u32, Vec<u16>> = std::collections::HashMap::new();
        let mut main_id = 0u32;
        let mut in_main = false;
        let mut cur_blk = 0u32;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::ENTRY_POINT && wc >= 3 {
                main_id = spv[i + 2];
            } else if opc == op::FUNCTION && wc >= 3 {
                in_main = spv[i + 2] == main_id;
                cur_blk = 0;
            } else if opc == op::FUNCTION_END {
                in_main = false;
            } else if in_main {
                if opc == op::LABEL && wc >= 2 {
                    cur_blk = spv[i + 1];
                    out.entry(cur_blk).or_default();
                } else if cur_blk != 0 {
                    out.entry(cur_blk).or_default().push(opc);
                }
            }
            i += wc;
        }
        out
    }

    #[test]
    fn b5_licm_hoists_invariant_checked_bda_table_loads_to_preheader() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg_out = b.add_global_var(wg_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let pre = b.new_block();
        let hdr = b.new_block();
        let body = b.new_block();
        let cont = b.new_block();
        let exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c5 = b.const_u32(5);
        let c8 = b.const_u32(8);
        let t_addr = b.const_u64(0x1000);
        let t_size = b.const_u32(256);
        let zero_va = b.const_u64(0x2000);

        let desc_raw = b.emit_res(entry, op::LOAD, u32_ty, &[wg_out]);
        b.terminate_branch(entry, pre);
        b.terminate_branch(pre, hdr);

        let i_phi = b.emit_phi(hdr, u32_ty);
        let acc_phi = b.emit_phi(hdr, u32_ty);
        let lp_cond = b.emit_res(hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c8]);
        b.terminate_loop_branch(hdr, exit, cont, Some((lp_cond, body, exit)), None);

        let idx = b.emit_res(body, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[desc_raw, c5]);
        let byte_inv = b.emit_res(body, op::SHIFT_LEFT_LOGICAL, u32_ty, &[idx, c2]);
        let inv_ld = b.call_bda_load_u32(body, t_addr, t_size, byte_inv, zero_va, true);
        let byte_var = b.emit_res(body, op::SHIFT_LEFT_LOGICAL, u32_ty, &[i_phi, c2]);
        let var_ld = b.call_bda_load_u32(body, t_addr, t_size, byte_var, zero_va, true);
        let s1 = b.emit_res(body, op::I_ADD, u32_ty, &[inv_ld, var_ld]);
        let acc_next = b.emit_res(body, op::I_ADD, u32_ty, &[acc_phi, s1]);
        b.terminate_branch(body, cont);

        let i_next = b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        b.terminate_branch(cont, hdr);
        b.set_phi_operands(hdr, i_phi, &[(c0, pre), (i_next, cont)]);
        b.set_phi_operands(hdr, acc_phi, &[(c0, pre), (acc_next, cont)]);

        b.emit(exit, op::STORE, &[wg_out, acc_phi]);
        b.terminate_return(exit);

        let (spv, _) = b.finish(&[entry, pre, hdr, body, cont, exit]);
        let blk_ops = main_block_ops(&spv);
        let pre_calls = blk_ops
            .get(&entry)
            .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count())
            + blk_ops
                .get(&pre)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
        let body_calls = blk_ops
            .get(&body)
            .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
        assert_eq!(pre_calls, 1, "invariant checked BDA table load must hoist to preheader");
        assert_eq!(body_calls, 1, "loop-variant checked BDA load must remain in loop body");
        assert_eq!(count_op(&spv, op::FUNCTION_CALL), 2);
        validate_spirv(&spv).expect("self-validate licm spirv");
        run_spirv_val(&spv);

        let mut b2 = SpvBuilder::new(5);
        b2.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b2.ty_u32();
        let bool_ty = b2.ty_bool();
        let wg_ptr = b2.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg2 = b2.add_global_var(wg_ptr, storage::WORKGROUP);
        let e2 = b2.new_block();
        let h2 = b2.new_block();
        let bd2 = b2.new_block();
        let ct2 = b2.new_block();
        let ex2 = b2.new_block();
        let aft2 = b2.new_block();
        let z0 = b2.const_u32(0);
        let z1 = b2.const_u32(1);
        let z2 = b2.const_u32(2);
        let z4 = b2.const_u32(4);
        let a2 = b2.const_u64(0x1000);
        let sz2 = b2.const_u32(64);
        let zv2 = b2.const_u64(0x2000);
        let raw2 = b2.emit_res(e2, op::LOAD, u32_ty, &[wg2]);
        let enter_c = b2.emit_res(e2, op::I_NOT_EQUAL, bool_ty, &[raw2, z0]);
        b2.terminate_selection(e2, enter_c, h2, aft2, aft2);
        let ip2 = b2.emit_phi(h2, u32_ty);
        let ap2 = b2.emit_phi(h2, u32_ty);
        let lc2 = b2.emit_res(h2, op::U_LESS_THAN, bool_ty, &[ip2, z4]);
        b2.terminate_loop_branch(h2, ex2, ct2, Some((lc2, bd2, ex2)), None);
        let b2_off = b2.emit_res(bd2, op::SHIFT_LEFT_LOGICAL, u32_ty, &[raw2, z2]);
        let ld2 = b2.call_bda_load_u32(bd2, a2, sz2, b2_off, zv2, true);
        let an2 = b2.emit_res(bd2, op::I_ADD, u32_ty, &[ap2, ld2]);
        b2.terminate_branch(bd2, ct2);
        let in2 = b2.emit_res(ct2, op::I_ADD, u32_ty, &[ip2, z1]);
        b2.terminate_branch(ct2, h2);
        b2.set_phi_operands(h2, ip2, &[(z0, e2), (in2, ct2)]);
        b2.set_phi_operands(h2, ap2, &[(z0, e2), (an2, ct2)]);
        b2.emit(ex2, op::STORE, &[wg2, ap2]);
        b2.terminate_branch(ex2, aft2);
        b2.terminate_return(aft2);
        let (spv2, _) = b2.finish(&[e2, h2, bd2, ct2, ex2, aft2]);
        let ops2 = main_block_ops(&spv2);
        assert_eq!(
            ops2.get(&bd2)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count()),
            0,
            "conditional-entry loop must split a dedicated preheader and hoist checked BDA load"
        );
        assert_eq!(count_op(&spv2, op::FUNCTION_CALL), 1);
        validate_spirv(&spv2).expect("self-validate split-preheader licm spirv");
        run_spirv_val(&spv2);
    }

    #[test]
    fn b5_licm_refuses_subgroup_mutable_bda_and_aliased_or_conditional_ssbo_loads() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        b.require_cap(cap::GROUP_NON_UNIFORM);
        b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let sg_scope = b.const_u32(super::super::types::scope::SUBGROUP);

        let rt_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let sb_blk = b.ty(TypeKey::Struct {
            fields: vec![rt_u32],
            block: true,
            offsets: vec![0],
        });
        let sb_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_blk);
        let sb_u32_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let rw_sb = b.add_global_var(sb_ptr, storage::STORAGE_BUFFER);
        b.decorate(rw_sb, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(rw_sb, dec::BINDING, &[0]);
        let ro_sb = b.add_global_var(sb_ptr, storage::STORAGE_BUFFER);
        b.decorate(ro_sb, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(ro_sb, dec::BINDING, &[1]);
        b.decorate(ro_sb, dec::NON_WRITABLE, &[]);

        let entry = b.new_block();
        let hdr = b.new_block();
        let body = b.new_block();
        let cond_blk = b.new_block();
        let cond_merge = b.new_block();
        let cont = b.new_block();
        let exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c4 = b.const_u32(4);
        let addr = b.const_u64(0x1000);
        let size = b.const_u32(64);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);

        let rw_el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[rw_sb, c0, c0]);
        let ro_el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[ro_sb, c0, c0]);
        let seed = b.emit_res(entry, op::LOAD, u32_ty, &[rw_el]);
        b.terminate_branch(entry, hdr);

        let i_phi = b.emit_phi(hdr, u32_ty);
        let acc_phi = b.emit_phi(hdr, u32_ty);
        let lp_cond = b.emit_res(hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c4]);
        b.terminate_loop_branch(hdr, exit, cont, Some((lp_cond, body, exit)), None);

        let sg_val = b.emit_res(
            body,
            op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
            u32_ty,
            &[sg_scope, seed],
        );
        let rw_bda = b.call_bda_load_u32(body, addr, size, c0, zero_va, false);
        let aliased_ld = b.emit_res(body, op::LOAD, u32_ty, &[rw_el]);
        let sum0 = b.emit_res(body, op::I_ADD, u32_ty, &[sg_val, rw_bda]);
        let sum1 = b.emit_res(body, op::I_ADD, u32_ty, &[sum0, aliased_ld]);
        b.emit(body, op::STORE, &[rw_el, sum1]);
        b.call_bda_store_u32(body, addr, size, c0, sum1, sink_va);
        let take_if = b.emit_res(body, op::I_NOT_EQUAL, bool_ty, &[i_phi, c0]);
        b.terminate_selection(body, take_if, cond_blk, cond_merge, cond_merge);

        let cond_ro_ld = b.emit_res(cond_blk, op::LOAD, u32_ty, &[ro_el]);
        b.terminate_branch(cond_blk, cond_merge);

        let picked = b.emit_phi(cond_merge, u32_ty);
        b.set_phi_operands(cond_merge, picked, &[(cond_ro_ld, cond_blk), (c0, body)]);
        let acc_next = b.emit_res(cond_merge, op::I_ADD, u32_ty, &[acc_phi, picked]);
        b.terminate_branch(cond_merge, cont);

        let i_next = b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        b.terminate_branch(cont, hdr);
        b.set_phi_operands(hdr, i_phi, &[(c0, entry), (i_next, cont)]);
        b.set_phi_operands(hdr, acc_phi, &[(c0, entry), (acc_next, cont)]);

        b.emit(exit, op::STORE, &[rw_el, acc_phi]);
        b.terminate_return(exit);

        let (spv, _) = b.finish(&[entry, hdr, body, cond_blk, cond_merge, cont, exit]);
        let blk_ops = main_block_ops(&spv);
        let entry_ops = blk_ops.get(&entry).expect("entry block");
        assert!(
            !entry_ops.contains(&op::GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "subgroup op must NEVER be hoisted out of loop"
        );
        assert!(
            !entry_ops.contains(&op::FUNCTION_CALL),
            "mutable RW BDA load must NEVER be hoisted out of loop"
        );
        assert_eq!(
            entry_ops.iter().filter(|&&o| o == op::LOAD).count(),
            1,
            "only entry's original seed load may be in entry (neither aliased nor conditional SSBO load hoisted)"
        );
        let body_ops = blk_ops.get(&body).expect("body block");
        assert!(body_ops.contains(&op::GROUP_NON_UNIFORM_BROADCAST_FIRST));
        assert!(body_ops.contains(&op::LOAD));
        assert_eq!(
            body_ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count(),
            2
        );
        let cond_ops = blk_ops.get(&cond_blk).expect("cond block");
        assert!(cond_ops.contains(&op::LOAD));
        validate_spirv(&spv).expect("self-validate licm negative guards spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn b6_bda_dwordxn_helpers_single_range_check_partial_oob_and_cse() {
        for count in [2u32, 3, 4] {
            let mut b = SpvBuilder::new(5);
            b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
            let u32_ty = b.ty_u32();
            let vec_ty = b.ty_vec(ScalarTy::U32, count as u8);
            let entry = b.new_block();
            let addr = b.const_u64(0x1000);
            let size = b.const_u32(12);
            let off = b.const_u32(4);
            let zero_va = b.const_u64(0x2000);
            let sink_va = b.const_u64(0x3000);

            let ro1 = b.call_bda_load_vec(entry, addr, size, off, zero_va, true, count);
            let ro2 = b.call_bda_load_vec(entry, addr, size, off, zero_va, true, count);
            let rw1 = b.call_bda_load_vec(entry, addr, size, off, zero_va, false, count);
            let mut elems = Vec::with_capacity(count as usize);
            for k in 0..count {
                let a = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[ro1, k]);
                let c = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[ro2, k]);
                let d = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[rw1, k]);
                let s1 = b.emit_res(entry, op::I_ADD, u32_ty, &[a, c]);
                let s2 = b.emit_res(entry, op::I_ADD, u32_ty, &[s1, d]);
                elems.push(s2);
            }
            let out_v = b.emit_res(entry, op::COMPOSITE_CONSTRUCT, vec_ty, &elems);
            b.call_bda_store_vec(entry, addr, size, off, out_v, sink_va, count);
            b.terminate_return(entry);

            let (spv, _) = b.finish(&[entry]);
            let blk_ops = main_block_ops(&spv);
            let main_calls = blk_ops
                .get(&entry)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
            assert_eq!(main_calls, 3, "count={count}: RO duplicate CSE'd, 1 RO + 1 RW + 1 store");
            assert_eq!(
                count_op(&spv, op::SELECTION_MERGE),
                3,
                "count={count}: 1 single-range-check fast/slow selection per helper (RO, RW, store)"
            );
            assert!(
                count_op(&spv, op::SELECT) >= 3 * count as usize,
                "count={count}: partial-OOB fallback must keep per-dword OpSelect to zero_va/sink_va"
            );
            validate_spirv(&spv).expect("self-validate dwordxN bda spirv");
            run_spirv_val(&spv);
        }
    }

    #[test]
    #[ignore]
    fn sweep_wave17_all_cs_and_diverse() {
        use crate::dxbc::Container;
        use crate::emit::by_hash;
        use crate::emit_spirv::translate_spirv;
        use crate::native::HwStage;
        use std::io::Write;
        use std::process::{Command, Stdio};

        crate::emit::set_host_max_wave(32);
        let data = std::fs::read("/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin")
            .expect("read created-shaders.bin");
        let targets: [u64; 6] = [
            0x39f0e9aeb156a61c,
            0x12277d3fe5b09f57,
            0x01cceb8d45b52bf8,
            0x1c02f8131c508c75,
            0xd2c52fcd936985b4,
            0xc3cb00c582d26394,
        ];
        let val_14 = |bytes: &[u8]| -> Result<(), String> {
            let mut child = Command::new("/usr/bin/spirv-val")
                .args(["--target-env", "vulkan1.4"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn spirv-val");
            child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            if out.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8_lossy(&out.stderr).into_owned())
            }
        };

        let do_full = std::env::var_os("SWEEP_FULL").is_some_and(|v| v == "1");
        let dump_top = std::env::var_os("DUMP_TOP_DIR").map(std::path::PathBuf::from);
        let mut stage_counts = [0usize; 4];
        let mut diverse_ok = 0usize;
        let mut diverse_fail = 0usize;
        let mut cs_sizes: Vec<(usize, u64, Vec<u8>)> = Vec::new();
        let mut cs_over_1mb = 0usize;
        let mut cs_total_bytes = 0usize;
        let mut off = 8usize;

        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + len > data.len() {
                break;
            }
            let slice = &data[off..off + len];
            off += len;
            let Ok(c) = Container::parse(slice) else {
                continue;
            };
            let h = u64::from_le_bytes(slice[4..12].try_into().unwrap());
            let hash_alt = by_hash::hash(&c);
            if let Some(&m) = targets.iter().find(|&&t| t == h || t == hash_alt) {
                let t0 = std::time::Instant::now();
                let sh = translate_spirv(slice).expect("translate target cs");
                let dt = t0.elapsed();
                let labels = count_op(&sh.spirv, op::LABEL);
                let merges = count_op(&sh.spirv, op::SELECTION_MERGE);
                let b3 = blake3::hash(sh.spirv_bytes());
                val_14(sh.spirv_bytes()).unwrap_or_else(|e| panic!("spirv-val {m:016x}: {e}"));
                eprintln!(
                    "TARGET {m:016x}: words={} bytes={} labels={} merges={} dt={:?} blake3={}",
                    sh.spirv.len(),
                    sh.spirv_bytes().len(),
                    labels,
                    merges,
                    dt,
                    &b3.to_hex()[..16],
                );
            }
            if !do_full {
                continue;
            }
            let Ok(native) = crate::emit::translated_program(&c) else {
                continue;
            };
            if native.stage == HwStage::Cs {
                if let Ok(sh) = translate_spirv(slice) {
                    let sz = sh.spirv_bytes().len();
                    cs_total_bytes += sz;
                    if sz > 1024 * 1024 {
                        cs_over_1mb += 1;
                    }
                    if stage_counts[3] < 150 {
                        stage_counts[3] += 1;
                        match val_14(sh.spirv_bytes()) {
                            Ok(()) => diverse_ok += 1,
                            Err(e) => {
                                diverse_fail += 1;
                                if diverse_fail <= 5 {
                                    eprintln!("VAL FAIL CS {hash_alt:016x}: {e}");
                                }
                            }
                        }
                    }
                    if cs_sizes.len() < 20 || sz > cs_sizes.last().unwrap().0 {
                        cs_sizes.push((sz, hash_alt, sh.spirv_bytes().to_vec()));
                        cs_sizes.sort_by(|a, b| b.0.cmp(&a.0));
                        cs_sizes.truncate(20);
                    }
                }
            } else {
                let si = match native.stage {
                    HwStage::Vs => 0,
                    HwStage::Ps => 1,
                    HwStage::Ms => 2,
                    _ => continue,
                };
                if stage_counts[si] < 150 {
                    if let Ok(sh) = translate_spirv(slice) {
                        stage_counts[si] += 1;
                        match val_14(sh.spirv_bytes()) {
                            Ok(()) => diverse_ok += 1,
                            Err(e) => {
                                diverse_fail += 1;
                                if diverse_fail <= 5 {
                                    eprintln!("VAL FAIL {:?} {hash_alt:016x}: {e}", native.stage);
                                }
                            }
                        }
                    }
                }
            }
        }
        if do_full {
            let mut top_val_fail = 0usize;
            if let Some(dir) = &dump_top {
                let _ = std::fs::create_dir_all(dir);
            }
            for (idx, (sz, h, bytes)) in cs_sizes.iter().enumerate() {
                if let Err(e) = val_14(bytes) {
                    top_val_fail += 1;
                    eprintln!("TOP20 VAL FAIL #{idx} {h:016x} ({sz} B): {e}");
                }
                if let Some(dir) = &dump_top
                    && idx < 10
                {
                    let _ = std::fs::write(dir.join(format!("top{idx}_{h:016x}.spv")), bytes);
                }
                if idx < 10 {
                    eprintln!("TOP{idx}: {h:016x} bytes={sz} ({:.2} MB)", *sz as f64 / 1048576.0);
                }
            }
            eprintln!(
                "WAVE17 FULL: cs_over_1mb={cs_over_1mb} cs_total_mb={:.1} diverse_ok={diverse_ok} diverse_fail={diverse_fail} top20_fail={top_val_fail}",
                cs_total_bytes as f64 / 1048576.0,
            );
            assert_eq!(diverse_fail, 0);
            assert_eq!(top_val_fail, 0);
        }
    }
}
