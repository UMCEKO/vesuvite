use super::*;

pub(super) fn is_gvn_commutative(opc: u16, glsl_ext: Option<SpvId>, inst: &[u32]) -> bool {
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

pub(super) fn is_safe_load_mem_ops(inst: &[u32]) -> bool {
    if inst.len() <= 4 {
        return true;
    }
    let mask = inst[4];
    (mask & (mem_op::VOLATILE | mem_op::MAKE_POINTER_VISIBLE | mem_op::NON_PRIVATE_POINTER)) == 0
}

pub(super) fn is_gvn_eligible(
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
        op::FUNCTION_CALL => {
            inst.len() >= 4
                && (inst[2] as usize) < has_other_dec.len()
                && !has_other_dec[inst[2] as usize]
                && bda_ro_fns.contains(&Some(inst[3]))
        }
        _ => false,
    }
}

impl DomWalkCtx<'_> {
    pub(super) fn inst_clobbers_sb_loads(&self, opc: u16, inst: &[u32]) -> bool {
        match opc {
            op::STORE => {
                if inst.len() < 2 {
                    return true;
                }
                let ptr = inst[1] as usize;
                let root = if ptr < self.ptr_root.len() && self.ptr_root[ptr] != 0 {
                    self.ptr_root[ptr] as usize
                } else {
                    ptr
                };
                !(root < self.t.is_local_var.len() && self.t.is_local_var[root])
            }
            op::COPY_MEMORY
            | op::IMAGE_WRITE
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::BEGIN_INVOCATION_INTERLOCK_EXT
            | op::END_INVOCATION_INTERLOCK_EXT
            | op::ATOMIC_LOAD
            | op::ATOMIC_STORE
            | op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR => true,
            op::FUNCTION_CALL => inst.len() < 4 || !self.bda_load_fns.contains(&Some(inst[3])),
            _ => false,
        }
    }

    pub(super) fn record_fact(&mut self, cond: SpvId, val: bool) {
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

    pub(super) fn walk(&mut self, u: usize, is_precise: &[bool]) {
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
                    let precise = is_precise.get(id as usize).copied().unwrap_or(false);
                    let key = GvnKey {
                        opc,
                        ty,
                        non_uniform,
                        precise,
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
                    && inst.len() >= 4
                    && (id as usize) < self.has_other_dec.len()
                    && !self.has_other_dec[id as usize]
                    && ((opc == op::LOAD
                        && (inst[3] as usize) < self.sb_load_ptr.len()
                        && self.sb_load_ptr[inst[3] as usize]
                        && is_safe_load_mem_ops(&inst))
                        || (opc == op::FUNCTION_CALL && self.b.is_bda_ro_load_fn(inst[3])))
                {
                    let non_uniform = (id as usize) < self.is_non_uniform.len()
                        && self.is_non_uniform[id as usize];
                    let precise = is_precise.get(id as usize).copied().unwrap_or(false);
                    let key = GvnKey {
                        opc,
                        ty,
                        non_uniform,
                        precise,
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
            self.walk(c, is_precise);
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

pub(super) fn run_domtree_gvn_facts(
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
    let mut is_precise = vec![false; n_ids];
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
                } else if decoration == dec::NO_CONTRACTION {
                    is_precise[target] = true;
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
            | op::IMAGE_WRITE
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::BEGIN_INVOCATION_INTERLOCK_EXT
            | op::END_INVOCATION_INTERLOCK_EXT
            | op::ATOMIC_LOAD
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
                op::IMAGE_WRITE
                | op::CONTROL_BARRIER
                | op::MEMORY_BARRIER
                | op::BEGIN_INVOCATION_INTERLOCK_EXT
                | op::END_INVOCATION_INTERLOCK_EXT
                | op::ATOMIC_LOAD => {
                    has_sb_or_psb_write = true;
                }
                op::ATOMIC_STORE if len >= 2 => {
                    has_sb_or_psb_write = true;
                    let ptr = resolve(&mut t.alias, blk.insts[off + 1]) as usize;
                    let root = if ptr < n_ids { ptr_root[ptr] as usize } else { 0 };
                    if root != 0 && !t.is_local_var[root] {
                        var_written[root] = true;
                    }
                }
                op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR if len >= 4 => {
                    has_sb_or_psb_write = true;
                    let ptr = resolve(&mut t.alias, blk.insts[off + 3]) as usize;
                    let root = if ptr < n_ids { ptr_root[ptr] as usize } else { 0 };
                    if root != 0 && !t.is_local_var[root] {
                        var_written[root] = true;
                    }
                }
                op::FUNCTION_CALL if len >= 4 => {
                    let callee = blk.insts[off + 3];
                    let is_bda_load = b.is_bda_ro_load_fn(callee)
                        || b.fn_bda_load_rw_u32 == Some(callee)
                        || b.fn_bda_load_rw_vec.contains(&Some(callee));
                    if helper_writes_mem.contains(&callee) || b.is_bda_store_fn(callee) || !is_bda_load {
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
    let bda_ro_fns = if has_sb_or_psb_write {
        [None; 4]
    } else {
        [
            b.fn_bda_load_ro_u32,
            b.fn_bda_load_ro_vec[0],
            b.fn_bda_load_ro_vec[1],
            b.fn_bda_load_ro_vec[2],
        ]
    };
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
    ctx.walk(0, &is_precise);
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
