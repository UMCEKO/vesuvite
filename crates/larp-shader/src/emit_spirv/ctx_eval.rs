use super::*;

pub(crate) const GUARD_UP_MAX: usize = 16;

/// Proven immediate-dominator links between guarded-selection blocks, for reusing a header's lane guards in its arms.
#[derive(Default)]
pub(crate) struct GuardScope {
    up: HashMap<BlockId, BlockId>,
    pinned: HashSet<(BlockId, Bool)>,
    invariant: HashMap<Bool, bool>,
}

impl GuardScope {
    pub(crate) fn record_child(&mut self, child: BlockId, parent: BlockId) {
        if child != parent {
            self.up.insert(child, parent);
        }
    }

    pub(crate) fn has_parent(&self, at: BlockId) -> bool {
        self.up.contains_key(&at)
    }

    pub(crate) fn ancestors(&self, from: BlockId) -> impl Iterator<Item = BlockId> + '_ {
        let mut at = from;
        std::iter::from_fn(move || {
            let parent = *self.up.get(&at)?;
            if parent == at || parent == from {
                return None;
            }
            at = parent;
            Some(parent)
        })
        .take(GUARD_UP_MAX)
    }

    pub(crate) fn pin(&mut self, at: BlockId, cond: Bool) {
        self.pinned.insert((at, cond));
    }

    pub(crate) fn lookup(
        &self,
        cache: &HashMap<(BlockId, bool, Bool), SpvId>,
        at: BlockId,
        cond: Bool,
        cross: bool,
    ) -> Option<SpvId> {
        if let Some(&id) = cache.get(&(at, false, cond)) {
            return Some(id);
        }
        if !cross {
            return None;
        }
        self.ancestors(at)
            .filter(|&anc| !self.pinned.contains(&(anc, cond)))
            .find_map(|anc| cache.get(&(anc, false, cond)).copied())
    }

    fn block_invariant(&mut self, bools: &crate::structure::Bools, cond: Bool) -> bool {
        *self
            .invariant
            .entry(cond)
            .or_insert_with(|| bools.support(cond).into_iter().all(atom_block_invariant))
    }
}

/// Whether an atom lowers to the same lane bit in every block its selection header dominates.
pub(crate) fn atom_block_invariant(atom: Atom) -> bool {
    match atom {
        Atom::Lane(_) | Atom::Uniform(_) | Atom::Phi(_) | Atom::Opaque(..) | Atom::Constant(_) => {
            true
        }
        Atom::Quad(_) | Atom::QuadLive(_) => false,
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static GUARD_REUSE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static GUARD_REUSE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'a> LowerCtx<'a> {
    pub fn as_f32(&mut self, id: SpvId) -> SpvId {
        let f32_ty = self.b.ty_f32();
        self.b.emit_res(self.cur, op::BITCAST, f32_ty, &[id])
    }

    pub fn as_u32(&mut self, id: SpvId) -> SpvId {
        let u32_ty = self.b.ty_u32();
        self.b.emit_res(self.cur, op::BITCAST, u32_ty, &[id])
    }

    pub fn as_i32(&mut self, id: SpvId) -> SpvId {
        let i32_ty = self.b.ty_i32();
        self.b.emit_res(self.cur, op::BITCAST, i32_ty, &[id])
    }

    pub fn write(&mut self, inst: &Inst, reg: Reg, val: SVal) {
        if let Some(v) = inst.write(reg) {
            self.vals.insert(v, val);
        }
    }

    pub fn write_placed(&mut self, v: Value, val: SVal) {
        self.vals.insert(v, val);
    }

    pub fn write_guarded(&mut self, inst: &Inst, reg: Reg, val: SpvId, guard: Option<SpvId>) {
        let Some(dst) = inst.write(reg) else {
            return;
        };
        let out = match (guard, inst.read(reg).and_then(|old| self.u32_of(old).ok())) {
            (Some(g), Some(old)) => {
                let u32_ty = self.b.ty_u32();
                self.b
                    .emit_res(self.cur, op::SELECT, u32_ty, &[g, val, old])
            }
            _ => val,
        };
        self.vals.insert(dst, SVal::U32(out));
    }

    pub fn guard(&mut self, b: usize, i: usize) -> Option<SpvId> {
        let exec = if self.unguarded {
            None
        } else {
            self.st
                .guards
                .get(b)
                .and_then(|g| g.get(i))
                .and_then(|&o| o)
                .filter(|&cond| cond != Bool::TRUE)
                .map(|cond| self.eval_bool(cond))
        };
        match (exec, self.dpp_guard) {
            (Some(g), Some(e)) => {
                let bool_ty = self.b.ty_bool();
                Some(self.b.emit_res(self.cur, op::LOGICAL_AND, bool_ty, &[g, e]))
            }
            (g, e) => g.or(e),
        }
    }

    pub fn eval_bool(&mut self, cond: Bool) -> SpvId {
        if cond == Bool::TRUE {
            return self.b.const_bool(true);
        }
        if cond == Bool::FALSE {
            return self.b.const_bool(false);
        }
        if let Some(cached) = self.cached_bool(cond) {
            return cached;
        }
        let res = match self.st.bools.node(cond) {
            None => self.b.const_bool(cond == Bool::TRUE),
            Some((atom, lo, hi)) => {
                let a = self.eval_atom(atom);
                let bool_ty = self.b.ty_bool();
                match (lo, hi) {
                    (Bool::FALSE, Bool::TRUE) => a,
                    (Bool::TRUE, Bool::FALSE) => {
                        self.b.emit_res(self.cur, op::LOGICAL_NOT, bool_ty, &[a])
                    }
                    (Bool::FALSE, h) => {
                        let h = self.eval_bool(h);
                        self.b.emit_res(self.cur, op::LOGICAL_AND, bool_ty, &[a, h])
                    }
                    (l, Bool::TRUE) => {
                        let l = self.eval_bool(l);
                        self.b.emit_res(self.cur, op::LOGICAL_OR, bool_ty, &[a, l])
                    }
                    (l, h) => {
                        let t = self.eval_bool(h);
                        let f = self.eval_bool(l);
                        self.b.emit_res(self.cur, op::SELECT, bool_ty, &[a, t, f])
                    }
                }
            }
        };
        self.bools.insert((self.cur, false, cond), res);
        if self.unguarded {
            self.guard_scope.pin(self.cur, cond);
        }
        res
    }

    fn cached_bool(&mut self, cond: Bool) -> Option<SpvId> {
        let cross = !self.unguarded
            && self.guard_scope.has_parent(self.cur)
            && guard_reuse_on()
            && self.guard_scope.block_invariant(&self.st.bools, cond);
        let hit = self.guard_scope.lookup(&self.bools, self.cur, cond, cross);
        #[cfg(test)]
        if hit.is_some() && !self.bools.contains_key(&(self.cur, false, cond)) {
            GUARD_REUSE_HITS.with(|h| h.set(h.get() + 1));
        }
        hit
    }

    pub(super) fn eval_atom(&mut self, atom: Atom) -> SpvId {
        match atom {
            Atom::Lane(v) => self
                .lane_bits
                .get(&v)
                .copied()
                .or_else(|| self.bool_of(v).ok())
                .unwrap_or_else(|| self.b.const_bool(false)),
            Atom::Uniform(v) => self.bool_of(v).unwrap_or_else(|_| self.b.const_bool(false)),
            Atom::Phi(v) => self
                .mask_phis
                .get(&v)
                .copied()
                .or_else(|| self.lane_bits.get(&v).copied())
                .unwrap_or_else(|| self.b.const_bool(false)),
            Atom::QuadLive(_) => lower_wave::lower_quad_live(self, self.cur),
            Atom::Quad(v) => {
                let bit = self
                    .lane_bits
                    .get(&v)
                    .copied()
                    .or_else(|| self.bool_of(v).ok())
                    .unwrap_or_else(|| self.b.const_bool(true));
                self.b.require_cap(cap::GROUP_NON_UNIFORM);
                self.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
                let bool_ty = self.b.ty_bool();
                let sg = self.b.const_u32(scope::SUBGROUP);
                let lane0 = self.b.const_u32(0);
                let mut acc = self.b.emit_res(
                    self.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    bool_ty,
                    &[sg, bit, lane0],
                );
                for lane in 1..4u32 {
                    let lane_c = self.b.const_u32(lane);
                    let q = self.b.emit_res(
                        self.cur,
                        op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        bool_ty,
                        &[sg, bit, lane_c],
                    );
                    acc = self
                        .b
                        .emit_res(self.cur, op::LOGICAL_OR, bool_ty, &[acc, q]);
                }
                acc
            }
            Atom::Opaque(lo, hi) => {
                if self.local && self.local_fail.is_none() {
                    self.local_fail = Some("a constant lane mask in a half-wave");
                }
                let lane = self.subgroup_lane_id();
                let u32_ty = self.b.ty_u32();
                let bool_ty = self.b.ty_bool();
                let lo_v = self.u32_of(lo).unwrap_or_else(|_| self.b.const_u32(0));
                let word = if lo == hi {
                    lo_v
                } else {
                    let hi_v = self.u32_of(hi).unwrap_or_else(|_| self.b.const_u32(0));
                    let c32 = self.b.const_u32(32);
                    let is_hi =
                        self.b
                            .emit_res(self.cur, op::U_GREATER_THAN_EQUAL, bool_ty, &[lane, c32]);
                    self.b
                        .emit_res(self.cur, op::SELECT, u32_ty, &[is_hi, hi_v, lo_v])
                };
                let c31 = self.b.const_u32(31);
                let bit_idx = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[lane, c31]);
                let shifted =
                    self.b
                        .emit_res(self.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[word, bit_idx]);
                let one = self.b.const_u32(1);
                let masked = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[shifted, one]);
                let zero = self.b.const_u32(0);
                self.b
                    .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[masked, zero])
            }
            Atom::Constant(mask) => {
                if self.local && self.local_fail.is_none() {
                    self.local_fail = Some("a constant lane mask in a half-wave");
                }
                let lane = self.subgroup_lane_id();
                let u32_ty = self.b.ty_u32();
                let bool_ty = self.b.ty_bool();
                let lo_c = self.b.const_u32(mask as u32);
                let hi_c = self.b.const_u32((mask >> 32) as u32);
                let c32 = self.b.const_u32(32);
                let is_hi =
                    self.b
                        .emit_res(self.cur, op::U_GREATER_THAN_EQUAL, bool_ty, &[lane, c32]);
                let word = self
                    .b
                    .emit_res(self.cur, op::SELECT, u32_ty, &[is_hi, hi_c, lo_c]);
                let c31 = self.b.const_u32(31);
                let bit_idx = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[lane, c31]);
                let shifted =
                    self.b
                        .emit_res(self.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[word, bit_idx]);
                let one = self.b.const_u32(1);
                let masked = self
                    .b
                    .emit_res(self.cur, op::BITWISE_AND, u32_ty, &[shifted, one]);
                let zero = self.b.const_u32(0);
                self.b
                    .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[masked, zero])
            }
        }
    }

    pub fn subgroup_lane_id(&mut self) -> SpvId {
        if self.exchange.is_some() || self.mesh_info.is_some() {
            return lower_wave::console_lane_in(self, self.cur);
        }
        if let Some(clane) = self.clane {
            return clane;
        }
        self.b.require_cap(cap::GROUP_NON_UNIFORM);
        let u32_ty = self.b.ty_u32();
        let var = self.builtin_var(
            storage::INPUT,
            builtin::SUBGROUP_LOCAL_INVOCATION_ID,
            u32_ty,
        );
        self.b.emit_res(self.cur, op::LOAD, u32_ty, &[var])
    }

    pub fn builtin_var(&mut self, storage_class: u32, builtin_id: u32, val_ty: SpvId) -> SpvId {
        if let Some(&id) = self.builtin_vars.get(&(storage_class, builtin_id)) {
            return id;
        }
        let ptr_ty = self.b.ty_ptr(storage_class, val_ty);
        let var = self.b.add_global_var(ptr_ty, storage_class);
        self.b.decorate(var, dec::BUILTIN, &[builtin_id]);
        if self.native.stage == HwStage::Ps
            && storage_class == storage::INPUT
            && builtin_id == builtin::SUBGROUP_LOCAL_INVOCATION_ID
        {
            self.b.decorate(var, dec::FLAT, &[]);
        }
        self.builtin_vars.insert((storage_class, builtin_id), var);
        var
    }

    pub fn begin_guarded(&mut self, guard: SpvId) -> (BlockId, BlockId) {
        if self.in_guard == 0 {
            self.pre_guard_block = Some(self.cur);
        }
        self.in_guard += 1;
        let then_blk = self.b.new_block();
        let merge_blk = self.b.new_block();
        self.b
            .terminate_selection(self.cur, guard, then_blk, merge_blk, merge_blk);
        self.guard_scope.record_child(then_blk, self.cur);
        self.guard_scope.record_child(merge_blk, self.cur);
        self.cur = then_blk;
        (then_blk, merge_blk)
    }

    pub fn end_guarded(&mut self, merge: BlockId) {
        if !self.b.block_is_terminated(self.cur) {
            self.b.terminate_branch(self.cur, merge);
        }
        self.cur = merge;
        self.in_guard = self.in_guard.saturating_sub(1);
        if self.in_guard == 0 {
            self.pre_guard_block = None;
        }
    }

    pub fn ensure_pc_var(&mut self) -> SpvId {
        if let Some(v) = self.pc_var {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let arr_ty = self
            .b
            .ty(TypeKey::ArrayStrided(u32_ty, PUSH_CONSTANTS_SIZE / 4, 4));
        let st_ty = self.b.ty(TypeKey::Struct {
            fields: vec![arr_ty],
            block: true,
            offsets: vec![0],
        });
        let ptr_ty = self.b.ty_ptr(storage::PUSH_CONSTANT, st_ty);
        let var = self.b.add_global_var(ptr_ty, storage::PUSH_CONSTANT);
        self.pc_var = Some(var);
        var
    }

    pub fn load_pc_u32(&mut self, block: BlockId, dword_idx: u32) -> SpvId {
        let pc = self.ensure_pc_var();
        let u32_ty = self.b.ty_u32();
        let ptr_u32 = self.b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
        let c0 = self.b.const_u32(0);
        let ci = self.b.const_u32(dword_idx);
        let ptr = self
            .b
            .emit_res(block, op::ACCESS_CHAIN, ptr_u32, &[pc, c0, ci]);
        self.b.emit_res(block, op::LOAD, u32_ty, &[ptr])
    }

    pub fn load_pc_u64(&mut self, block: BlockId, byte_offset: u32) -> SpvId {
        let lo = self.load_pc_u32(block, byte_offset / 4);
        let hi = self.load_pc_u32(block, byte_offset / 4 + 1);
        let u64_ty = self.b.ty_u64();
        let lo64 = self.b.emit_res(block, op::U_CONVERT, u64_ty, &[lo]);
        let hi64 = self.b.emit_res(block, op::U_CONVERT, u64_ty, &[hi]);
        let c32 = self.b.const_u64(32);
        let hi_sh = self
            .b
            .emit_res(block, op::SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
        self.b
            .emit_res(block, op::BITWISE_OR, u64_ty, &[lo64, hi_sh])
    }
}

#[cfg(test)]
fn guard_reuse_on() -> bool {
    !GUARD_REUSE_OFF.with(|o| o.get())
}

#[cfg(not(test))]
fn guard_reuse_on() -> bool {
    true
}
