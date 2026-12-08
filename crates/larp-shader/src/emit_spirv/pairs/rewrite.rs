// Lane pairs: rewriting each value into its two console lanes (W28 lane P2).
use std::collections::{HashMap, HashSet};

use super::super::builder::{BlockData, PhiNode, SpvBuilder};
use super::super::types::{BlockId, ScalarTy, SpvId, builtin, cap, dec, exec_mode, op, storage};
use super::module::{
    encode_inst, find_builtin_var, has_side_effect, is_subgroup_op, merge_target,
    remap_inst_operands, remap_term_targets, set_merge_target, term_cond_targets,
};
use super::{Facts, IN_REGION, Inst, MALFORMED, Pairing, View, Why};

struct Orig {
    phis: Vec<PhiNode>,
    merge: Option<Vec<u32>>,
    term: Option<Vec<u32>>,
    succs: Vec<BlockId>,
}

struct Walk {
    orig: HashMap<BlockId, Orig>,
    phi_blk: HashMap<SpvId, BlockId>,
    joined: HashSet<BlockId>,
    lid: Option<[SpvId; 2]>,
    gid: Option<[SpvId; 2]>,
}

fn dup(i: &Inst) -> Inst {
    Inst {
        opc: i.opc,
        words: i.words.clone(),
        result: i.result,
        ty: i.ty,
    }
}

fn opcode(words: &[u32]) -> u16 {
    words.first().map_or(0, |w| (w & 0xFFFF) as u16)
}

fn succs_of(term: &[u32]) -> Vec<BlockId> {
    let mut out: Vec<BlockId> = Vec::new();
    let mut add = |b: BlockId| {
        if !out.contains(&b) {
            out.push(b);
        }
    };
    match opcode(term) {
        op::BRANCH if term.len() >= 2 => add(term[1]),
        op::BRANCH_CONDITIONAL if term.len() >= 4 => {
            add(term[2]);
            add(term[3]);
        }
        op::SWITCH if term.len() >= 3 => {
            add(term[2]);
            term[3..].chunks_exact(2).for_each(|c| add(c[1]));
        }
        _ => {}
    }
    out
}

// the builder serializes a block left without a terminator as OpUnreachable
fn unreachable_term() -> Vec<u32> {
    vec![(1 << 16) | u32::from(op::UNREACHABLE)]
}

fn remap_merge(merge: &mut [u32], f: impl Fn(BlockId) -> BlockId) {
    if let Some(m) = merge_target(merge) {
        set_merge_target(merge, f(m));
    }
    // a loop's continue target sits right after its merge block
    if opcode(merge) == op::LOOP_MERGE && merge.len() >= 3 {
        merge[2] = f(merge[2]);
    }
}

impl<'b> Pairing<'b> {
    pub(super) fn val(&self, id: SpvId, k: usize) -> SpvId {
        self.map.get(&id).map(|p| p[k]).unwrap_or(id)
    }

    pub(super) fn pair_of(&self, id: SpvId) -> [SpvId; 2] {
        [self.val(id, 0), self.val(id, 1)]
    }

    pub(super) fn set_uniform(&mut self, old: SpvId, new_id: SpvId) {
        self.map.insert(old, [new_id, new_id]);
    }

    pub(super) fn set_pair(&mut self, old: SpvId, pair: [SpvId; 2]) {
        self.map.insert(old, pair);
    }

    // a fresh copy of `orig` carries every decoration `orig` has, such as NonUniform or NoContraction
    fn copy_decorations(&mut self, orig: SpvId, new_id: SpvId) {
        if orig == new_id {
            return;
        }
        let Some(decs) = self.v.decorations.get(&orig) else { return };
        for d in decs {
            self.b.decorate(new_id, d[0], &d[1..]);
        }
    }

    pub(super) fn run(
        b: &'b mut SpvBuilder,
        v: View,
        f: Facts,
        order: &mut Vec<BlockId>,
        group: [u32; 3],
    ) -> Result<(), Why> {
        let g = group[0] * group[1] * group[2];
        if order.is_empty() || g == 0 || !g.is_multiple_of(64) {
            return Err(MALFORMED);
        }
        let mut p = Pairing {
            b,
            v,
            f,
            map: HashMap::new(),
            var_b: HashMap::new(),
            lane: [0; 2],
            flat: [0; 2],
            wave: 0,
            later: Vec::new(),
            group,
        };
        let mut w = Walk {
            orig: HashMap::new(),
            phi_blk: HashMap::new(),
            joined: HashSet::new(),
            lid: None,
            gid: None,
        };
        for &blk in order.iter() {
            let old = p.b.blocks.remove(&blk).ok_or(MALFORMED)?;
            w.orig.insert(
                blk,
                Orig {
                    phis: old.phis,
                    merge: old.merge,
                    term: Some(old.term.unwrap_or_else(unreachable_term)),
                    succs: old.succs,
                },
            );
        }
        p.second_vars()?;
        let out = p.walk(&mut w, order)?;
        p.patch_phis(&w)?;
        for blk in &out {
            let data = p.b.blocks.get(blk).ok_or(MALFORMED)?;
            let term = data.term.as_deref().ok_or(MALFORMED)?;
            if succs_of(term) != data.succs {
                return Err(MALFORMED);
            }
        }
        p.b.set_exec_mode(exec_mode::LOCAL_SIZE, &[g / 2, 1, 1]);
        *order = out;
        Ok(())
    }

    fn second_vars(&mut self) -> Result<(), Why> {
        let mut vars: Vec<SpvId> = self.f.var_fn_vars.iter().copied().collect();
        vars.sort_unstable();
        for var in vars {
            let ptr_ty = *self.v.var_ptr_ty.get(&var).ok_or(MALFORMED)?;
            let init = self.local_init(var);
            let id = self.b.alloc_id();
            let mut words = vec![0, ptr_ty, id, storage::FUNCTION];
            words.extend(init);
            words[0] = ((words.len() as u32) << 16) | u32::from(op::VARIABLE);
            self.b.local_vars.extend_from_slice(&words);
            self.var_b.insert(var, id);
            self.copy_decorations(var, id);
        }
        Ok(())
    }

    // the initializer of a Function variable, copied to its second lane's variable
    fn local_init(&self, var: SpvId) -> Option<SpvId> {
        let words = &self.b.local_vars;
        let mut at = 0;
        while at < words.len() {
            let n = ((words[at] >> 16) as usize).max(1);
            let inst = &words[at..(at + n).min(words.len())];
            if opcode(inst) == op::VARIABLE && inst.get(2) == Some(&var) {
                return inst.get(4).copied();
            }
            at += n;
        }
        None
    }

    fn input_var(&mut self, which: u32, ty: SpvId) -> SpvId {
        if let Some(var) = find_builtin_var(&self.v, which) {
            return var;
        }
        let ptr_ty = self.b.ty_ptr(storage::INPUT, ty);
        let var = self.b.add_global_var(ptr_ty, storage::INPUT);
        self.b.decorate(var, dec::BUILTIN, &[which]);
        var
    }

    fn loads_builtin(&self, which: u32) -> bool {
        self.v.insts.values().flatten().any(|i| {
            i.opc == op::LOAD
                && i.words.get(3).and_then(|p| self.v.builtin_of.get(p)) == Some(&which)
        })
    }

    fn builtin_of_load(&self, inst: &Inst) -> Option<u32> {
        if inst.opc != op::LOAD {
            return None;
        }
        inst.words
            .get(3)
            .and_then(|p| self.v.builtin_of.get(p))
            .copied()
    }

    fn res(&mut self, blk: BlockId, opc: u16, ty: SpvId, args: &[u32]) -> SpvId {
        self.b.emit_res(blk, opc, ty, args)
    }

    fn prologue(&mut self, w: &mut Walk, entry: BlockId) {
        let u32_ty = self.b.ty_u32();
        self.b.require_cap(cap::GROUP_NON_UNIFORM);
        let lane_var = self.input_var(builtin::SUBGROUP_LOCAL_INVOCATION_ID, u32_ty);
        let wave_var = self.input_var(builtin::SUBGROUP_ID, u32_ty);
        let c32 = self.b.const_u32(32);
        let c64 = self.b.const_u32(64);
        let l0 = self.res(entry, op::LOAD, u32_ty, &[lane_var]);
        let l1 = self.res(entry, op::I_ADD, u32_ty, &[l0, c32]);
        let wave = self.res(entry, op::LOAD, u32_ty, &[wave_var]);
        let base = self.res(entry, op::I_MUL, u32_ty, &[wave, c64]);
        let f0 = self.res(entry, op::I_ADD, u32_ty, &[base, l0]);
        let f1 = self.res(entry, op::I_ADD, u32_ty, &[base, l1]);
        self.lane = [l0, l1];
        self.wave = wave;
        self.flat = [f0, f1];
        let wants_gid = self.loads_builtin(builtin::GLOBAL_INVOCATION_ID);
        if !wants_gid && !self.loads_builtin(builtin::LOCAL_INVOCATION_ID) {
            return;
        }
        let v3 = self.b.ty_vec(ScalarTy::U32, 3);
        let [gx, gy, gz] = self.group;
        let zero = self.b.const_u32(0);
        let mut lid = [0; 2];
        for k in 0..2 {
            let flat = self.flat[k];
            lid[k] = if gy == 1 && gz == 1 {
                self.res(entry, op::COMPOSITE_CONSTRUCT, v3, &[flat, zero, zero])
            } else {
                let cx = self.b.const_u32(gx);
                let cy = self.b.const_u32(gy);
                let cxy = self.b.const_u32(gx * gy);
                let x = self.res(entry, op::U_MOD, u32_ty, &[flat, cx]);
                let row = self.res(entry, op::U_DIV, u32_ty, &[flat, cx]);
                let y = self.res(entry, op::U_MOD, u32_ty, &[row, cy]);
                let z = self.res(entry, op::U_DIV, u32_ty, &[flat, cxy]);
                self.res(entry, op::COMPOSITE_CONSTRUCT, v3, &[x, y, z])
            };
        }
        w.lid = Some(lid);
        if !wants_gid {
            return;
        }
        let group_var = self.input_var(builtin::WORKGROUP_ID, v3);
        let comps = [
            self.b.const_u32(gx),
            self.b.const_u32(gy),
            self.b.const_u32(gz),
        ];
        let size = self.b.const_composite(v3, &comps);
        let wg = self.res(entry, op::LOAD, v3, &[group_var]);
        let origin = self.res(entry, op::I_MUL, v3, &[wg, size]);
        let g0 = self.res(entry, op::I_ADD, v3, &[origin, lid[0]]);
        let g1 = self.res(entry, op::I_ADD, v3, &[origin, lid[1]]);
        w.gid = Some([g0, g1]);
    }

    // maps a load of a lane-identity builtin to its rebuilt value; false keeps the load
    fn map_builtin(&mut self, w: &Walk, inst: &Inst) -> Result<bool, Why> {
        let Some(which) = self.builtin_of_load(inst) else {
            return Ok(false);
        };
        let res = inst.result.ok_or(MALFORMED)?;
        match which {
            builtin::SUBGROUP_LOCAL_INVOCATION_ID => self.set_pair(res, self.lane),
            builtin::LOCAL_INVOCATION_INDEX => self.set_pair(res, self.flat),
            builtin::LOCAL_INVOCATION_ID => self.set_pair(res, w.lid.ok_or(MALFORMED)?),
            builtin::GLOBAL_INVOCATION_ID => self.set_pair(res, w.gid.ok_or(MALFORMED)?),
            builtin::SUBGROUP_ID => self.set_uniform(res, self.wave),
            builtin::SUBGROUP_SIZE => {
                let c64 = self.b.const_u32(64);
                self.set_uniform(res, c64);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // an operand as lane `k` reads it: its lane's value, or its lane's copy of a Function variable
    fn at(&self, id: SpvId, k: usize) -> SpvId {
        if k == 1
            && let Some(&second) = self.var_b.get(&id)
        {
            return second;
        }
        self.val(id, k)
    }

    fn lane_words(&self, inst: &Inst, k: usize) -> Vec<u32> {
        let mut words = inst.words.clone();
        remap_inst_operands(&mut words, |id| self.at(id, k));
        words
    }

    fn put(
        &mut self,
        blk: BlockId,
        inst: &Inst,
        words: Vec<u32>,
        res: Option<SpvId>,
    ) -> Result<(), Why> {
        let mut words = words;
        if let Some(id) = res {
            let at = if inst.ty.is_some() { 2 } else { 1 };
            *words.get_mut(at).ok_or(MALFORMED)? = id;
            if let Some(ty) = inst.ty {
                self.b.set_def(id, blk, ty);
            }
        }
        let new = Inst {
            opc: inst.opc,
            words,
            result: res,
            ty: inst.ty,
        };
        let data = self.b.blocks.get_mut(&blk).ok_or(MALFORMED)?;
        encode_inst(&new, &mut data.insts);
        Ok(())
    }

    // lane `k`'s copy of an instruction inside a per-lane region
    fn put_lane(&mut self, blk: BlockId, inst: &Inst, k: usize) -> Result<(), Why> {
        let words = self.lane_words(inst, k);
        let res = match (inst.result, k) {
            (Some(r), 0) => Some(r),
            (Some(_), _) => Some(self.b.alloc_id()),
            (None, _) => None,
        };
        self.put(blk, inst, words, res)?;
        if let (Some(orig), Some(id)) = (inst.result, res) {
            self.map.entry(orig).or_insert([orig, orig])[k] = id;
            self.copy_decorations(orig, id);
        }
        Ok(())
    }

    // an instruction all 64 lanes run: once when uniform and pure, else once per lane, A then B
    fn put_both(&mut self, blk: BlockId, inst: &Inst) -> Result<(), Why> {
        if is_subgroup_op(inst.opc) {
            return self.emit_wave_op(blk, inst);
        }
        let wa = self.lane_words(inst, 0);
        let varying = inst.result.is_some_and(|r| self.f.var.contains(&r));
        let twice = varying || has_side_effect(inst, &*self.b, &self.v);
        self.put(blk, inst, wa, inst.result)?;
        if !twice {
            return Ok(());
        }
        let wb = self.lane_words(inst, 1);
        let second = inst.result.map(|_| self.b.alloc_id());
        self.put(blk, inst, wb, second)?;
        if let (Some(orig), Some(id)) = (inst.result, second) {
            self.set_pair(orig, [orig, id]);
            self.copy_decorations(orig, id);
        }
        Ok(())
    }

    fn open(&mut self, blk: BlockId) {
        let empty = BlockData {
            phis: Vec::new(),
            insts: Vec::new(),
            merge: None,
            term: None,
            succs: Vec::new(),
        };
        self.b.blocks.insert(blk, empty);
    }

    fn add_phi(
        &mut self,
        w: &mut Walk,
        blk: BlockId,
        id: SpvId,
        ty: SpvId,
        incoming: Vec<(SpvId, BlockId)>,
        k: usize,
    ) {
        if let Some(data) = self.b.blocks.get_mut(&blk) {
            data.phis.push(PhiNode {
                id,
                res_ty: ty,
                incoming,
            });
        }
        self.b.set_def(id, blk, ty);
        w.phi_blk.insert(id, blk);
        self.later.push((id, k));
    }

    fn top_phis(&mut self, w: &mut Walk, blk: BlockId) -> Result<(), Why> {
        let phis: Vec<(SpvId, SpvId, Vec<(SpvId, BlockId)>)> = w.orig[&blk]
            .phis
            .iter()
            .map(|p| (p.id, p.res_ty, p.incoming.clone()))
            .collect();
        for (id, ty, inc) in phis {
            self.add_phi(w, blk, id, ty, inc.clone(), 0);
            if self.f.var.contains(&id) {
                let second = self.b.alloc_id();
                self.add_phi(w, blk, second, ty, inc, 1);
                self.set_pair(id, [id, second]);
                self.copy_decorations(id, second);
            }
        }
        Ok(())
    }

    fn body(&self, blk: BlockId) -> Vec<Inst> {
        self.v
            .insts
            .get(&blk)
            .map(|b| b.iter().map(dup).collect())
            .unwrap_or_default()
    }

    // copies a block's merge and terminator, targets through `to`; `lane` is None where all lanes run
    fn finish_block(
        &mut self,
        w: &Walk,
        from: BlockId,
        blk: BlockId,
        lane: Option<usize>,
        to: &dyn Fn(BlockId) -> BlockId,
    ) -> Result<(), Why> {
        let orig = &w.orig[&from];
        let mut merge = orig.merge.clone();
        let mut term = orig.term.clone().ok_or(MALFORMED)?;
        if let Some(m) = merge.as_mut() {
            remap_merge(m, to);
        }
        remap_term_targets(&mut term, to);
        if lane.is_none() && term_cond_targets(&term).is_some_and(|(_, t, e)| t == e) {
            term = vec![(2 << 16) | u32::from(op::BRANCH), term[2]];
            if merge.as_ref().is_some_and(|m| opcode(m) == op::SELECTION_MERGE) {
                merge = None;
            }
        }
        if matches!(opcode(&term), op::BRANCH_CONDITIONAL | op::SWITCH) && term.len() >= 2 {
            let c = term[1];
            if lane.is_none() && self.val(c, 0) != self.val(c, 1) {
                return Err(MALFORMED);
            }
            term[1] = self.val(c, lane.unwrap_or(0));
        }
        let succs = succs_of(&term);
        let data = self.b.blocks.get_mut(&blk).ok_or(MALFORMED)?;
        data.merge = merge;
        data.term = Some(term);
        data.succs = succs;
        Ok(())
    }

    fn walk(&mut self, w: &mut Walk, order: &[BlockId]) -> Result<Vec<BlockId>, Why> {
        let mut out = Vec::with_capacity(order.len() * 2);
        let mut taken: HashSet<BlockId> = HashSet::new();
        for (i, &blk) in order.iter().enumerate() {
            if taken.contains(&blk) {
                continue;
            }
            if !w.joined.contains(&blk) {
                self.open(blk);
                self.top_phis(w, blk)?;
            }
            if i == 0 {
                self.prologue(w, blk);
            }
            for inst in self.body(blk) {
                if !self.map_builtin(w, &inst)? {
                    self.put_both(blk, &inst)?;
                }
            }
            out.push(blk);
            match self.f.join.get(&blk).copied() {
                Some(j) => {
                    let region = self.region_blocks(w, order, blk, j)?;
                    taken.extend(region.iter().copied());
                    self.region(w, blk, j, &region, &mut out)?;
                }
                None => self.finish_block(w, blk, blk, None, &|x| x)?,
            }
        }
        Ok(out)
    }

    // the blocks strictly between header `h` and join `j`, in the order's (reverse post-) order
    fn region_blocks(
        &self,
        w: &Walk,
        order: &[BlockId],
        h: BlockId,
        j: BlockId,
    ) -> Result<Vec<BlockId>, Why> {
        let mut seen: HashSet<BlockId> = HashSet::new();
        let mut stack: Vec<BlockId> = w.orig[&h].succs.clone();
        while let Some(x) = stack.pop() {
            if x == j || x == h || !seen.insert(x) {
                continue;
            }
            let orig = w.orig.get(&x).ok_or(MALFORMED)?;
            stack.extend(orig.succs.iter().copied());
        }
        let region: Vec<BlockId> = order.iter().copied().filter(|x| seen.contains(x)).collect();
        if region.len() != seen.len() {
            return Err(MALFORMED);
        }
        Ok(region)
    }

    // lane A runs the region into `first_join`, which branches lane B into a copy joining at `j`
    fn region(
        &mut self,
        w: &mut Walk,
        h: BlockId,
        j: BlockId,
        region: &[BlockId],
        out: &mut Vec<BlockId>,
    ) -> Result<(), Why> {
        let term = w.orig[&h].term.clone().ok_or(MALFORMED)?;
        let (c, t, f) = term_cond_targets(&term).ok_or(MALFORMED)?;
        let first_join = self.b.alloc_id();
        let copy: HashMap<BlockId, BlockId> =
            region.iter().map(|&x| (x, self.b.alloc_id())).collect();
        let to_first = |x: BlockId| if x == j { first_join } else { x };
        let to_copy = |x: BlockId| copy.get(&x).copied().unwrap_or(x);
        let pred_b = |q: BlockId| if q == h { first_join } else { to_copy(q) };
        let [ca, cb] = self.pair_of(c);
        self.b
            .terminate_selection(h, ca, to_first(t), to_first(f), first_join);
        for &x in region {
            self.lane_block(w, x, x, 0, &|q| q, &to_first)?;
            out.push(x);
        }
        self.open(first_join);
        out.push(first_join);
        let join_phis: Vec<(SpvId, SpvId, Vec<(SpvId, BlockId)>)> = w.orig[&j]
            .phis
            .iter()
            .map(|p| (p.id, p.res_ty, p.incoming.clone()))
            .collect();
        for (id, ty, inc) in &join_phis {
            let first = self.b.alloc_id();
            self.add_phi(w, first_join, first, *ty, inc.clone(), 0);
            self.set_pair(*id, [first, *id]);
            self.copy_decorations(*id, first);
        }
        self.b
            .terminate_selection(first_join, cb, to_copy(t), to_copy(f), j);
        for &x in region {
            let cx = copy[&x];
            self.lane_block(w, x, cx, 1, &pred_b, &to_copy)?;
            out.push(cx);
        }
        self.open(j);
        for (id, ty, inc) in join_phis {
            let inc: Vec<(SpvId, BlockId)> = inc.into_iter().map(|(v, q)| (v, pred_b(q))).collect();
            self.add_phi(w, j, id, ty, inc, 1);
        }
        w.joined.insert(j);
        Ok(())
    }

    // one region block as lane `k` alone runs it, written to `blk`; nested branches stay single-lane
    fn lane_block(
        &mut self,
        w: &mut Walk,
        from: BlockId,
        blk: BlockId,
        k: usize,
        pred: &dyn Fn(BlockId) -> BlockId,
        to: &dyn Fn(BlockId) -> BlockId,
    ) -> Result<(), Why> {
        self.open(blk);
        let phis: Vec<(SpvId, SpvId, Vec<(SpvId, BlockId)>)> = w.orig[&from]
            .phis
            .iter()
            .map(|p| (p.id, p.res_ty, p.incoming.clone()))
            .collect();
        for (id, ty, inc) in phis {
            let new = if k == 0 { id } else { self.b.alloc_id() };
            let inc: Vec<(SpvId, BlockId)> = inc.into_iter().map(|(v, q)| (v, pred(q))).collect();
            self.add_phi(w, blk, new, ty, inc, k);
            self.map.entry(id).or_insert([id, id])[k] = new;
            self.copy_decorations(id, new);
        }
        for inst in self.body(from) {
            if self.map_builtin(w, &inst)? {
                continue;
            }
            if is_subgroup_op(inst.opc) {
                return Err(IN_REGION);
            }
            self.put_lane(blk, &inst, k)?;
        }
        self.finish_block(w, from, blk, Some(k), to)
    }

    // each phi's incoming values, as its lane sees them once every block is written
    fn patch_phis(&mut self, w: &Walk) -> Result<(), Why> {
        let later = std::mem::take(&mut self.later);
        for &(id, k) in &later {
            let blk = *w.phi_blk.get(&id).ok_or(MALFORMED)?;
            let data = self.b.blocks.get(&blk).ok_or(MALFORMED)?;
            let phi = data.phis.iter().find(|p| p.id == id).ok_or(MALFORMED)?;
            let inc: Vec<(SpvId, BlockId)> = phi
                .incoming
                .iter()
                .map(|&(v, q)| (self.val(v, k), q))
                .collect();
            self.b.set_phi_operands(blk, id, &inc);
        }
        self.later = later;
        Ok(())
    }
}
