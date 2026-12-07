use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use super::builder::{SpvBuilder, for_each_id_operand, is_void_op};
use super::types::{BlockId, SpvId, dec, glsl_op, op, storage};

pub(super) fn opt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SHADER_OPT").is_none_or(|v| v != "0"))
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

fn is_gvn_eligible(
    opc: u16,
    inst: &[u32],
    glsl_ext: Option<SpvId>,
    bda_ro_fn: Option<SpvId>,
    imm_ptr: &[bool],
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
        op::ACCESS_CHAIN => {
            inst.len() >= 4
                && (inst[3] as usize) < imm_ptr.len()
                && imm_ptr[inst[3] as usize]
        }
        op::EXT_INST => {
            inst.len() >= 5
                && glsl_ext == Some(inst[3])
                && !matches!(inst[4], 35 | 51 | 73 | 74 | 75 | 76)
        }
        op::FUNCTION_CALL => inst.len() >= 4 && bda_ro_fn == Some(inst[3]),
        _ => false,
    }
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

struct DomWalkCtx<'a> {
    b: &'a mut SpvBuilder,
    t: &'a mut OptTables,
    dom: &'a DomTree,
    glsl_ext: Option<SpvId>,
    bda_ro_fn: Option<SpvId>,
    is_non_uniform: Vec<bool>,
    imm_ptr: Vec<bool>,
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
                    && is_gvn_eligible(opc, &inst, self.glsl_ext, self.bda_ro_fn, &self.imm_ptr)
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
                        if opc == op::ACCESS_CHAIN && (id as usize) < self.imm_ptr.len() {
                            self.imm_ptr[id as usize] = true;
                        }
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
) -> bool {
    let dom = DomTree::build(b, entry);
    if dom.rpo.is_empty() {
        return false;
    }
    let changed = forward_single_store_vars(b, &dom, active_blocks, t);

    let n_ids = t.val_ty.len();
    let mut is_non_uniform = vec![false; n_ids];
    let mut p = 0usize;
    while p < b.annotations.len() {
        let len = (b.annotations[p] >> 16) as usize;
        let opc = (b.annotations[p] & 0xFFFF) as u16;
        if len == 0 || p + len > b.annotations.len() {
            break;
        }
        if opc == op::DECORATE && len >= 3 && b.annotations[p + 2] == dec::NON_UNIFORM {
            let target = b.annotations[p + 1] as usize;
            if target < n_ids {
                is_non_uniform[target] = true;
            }
        }
        p += len;
    }

    let mut imm_ptr = vec![false; n_ids];
    let mut g = 0usize;
    while g < b.globals.len() {
        let len = (b.globals[g] >> 16) as usize;
        let opc = (b.globals[g] & 0xFFFF) as u16;
        if len == 0 || g + len > b.globals.len() {
            break;
        }
        if opc == op::VARIABLE && len >= 4 {
            let sc = b.globals[g + 3];
            if matches!(
                sc,
                storage::UNIFORM_CONSTANT
                    | storage::STORAGE_BUFFER
                    | storage::PUSH_CONSTANT
                    | storage::WORKGROUP
            ) {
                let id = b.globals[g + 2] as usize;
                if id < n_ids {
                    imm_ptr[id] = true;
                }
            }
        }
        g += len;
    }

    let glsl_ext = b.glsl_ext_id;
    let bda_ro_fn = b.fn_bda_load_ro_u32;
    let mut ctx = DomWalkCtx {
        b,
        t,
        dom: &dom,
        glsl_ext,
        bda_ro_fn,
        is_non_uniform,
        imm_ptr,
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
    if walk_branch_folded {
        prune_unreachable(b, entry, active_blocks, t);
    }
    changed || walk_changed
}

pub(super) fn optimize(b: &mut SpvBuilder, block_order: &[BlockId]) {
    if !opt_enabled() || block_order.is_empty() {
        return;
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
    let mut def_construct: HashMap<SpvId, Vec<SpvId>> = HashMap::new();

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

        let entry = active_blocks[0];
        if branch_folded {
            prune_unreachable(b, entry, &mut active_blocks, &mut t);
        }

        if run_domtree_gvn_facts(b, entry, &mut active_blocks, &mut t) {
            changed = true;
        }

        for &blk_id in &active_blocks {
            if let Some(blk) = b.blocks.get_mut(&blk_id) {
                for phi in &mut blk.phis {
                    for (val, _) in &mut phi.incoming {
                        *val = resolve(&mut t.alias, *val);
                    }
                }
            }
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

    let bda_ro_fn = b.fn_bda_load_ro_u32;
    let bda_rw_fn = b.fn_bda_load_rw_u32;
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
                    let ptr_is_local = opc == op::LOAD
                        && len == 4
                        && (blk.insts[s + 3] as usize) < n_ids
                        && t.is_local_var[blk.insts[s + 3] as usize];
                    let is_bda_load = opc == op::FUNCTION_CALL
                        && len >= 4
                        && (bda_ro_fn == Some(blk.insts[s + 3])
                            || bda_rw_fn == Some(blk.insts[s + 3]));
                    if id < n_ids
                        && use_count[id] == 0
                        && is_pure_op(opc, ptr_is_local, is_bda_load)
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
    use super::super::types::{ScalarTy, exec_mode, op, storage};
    use super::super::validate::validate_spirv;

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
        assert_eq!(count_op(&spv, op::LABEL), 3);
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
