use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Common {
    Node(usize),
    Disjoint,
    NonForward,
}

// Min-RPO node reachable from both `t` and `f` inside `in_set`; cost is O(visited · log) because edges are RPO-forward.
pub(super) fn first_common_in_rpo<'a>(
    succs: impl Fn(usize) -> &'a [usize],
    in_set: impl Fn(usize) -> bool,
    rpo_pos: &[usize],
    t: usize,
    f: usize,
) -> (Common, usize) {
    let mut color: HashMap<usize, u8> = HashMap::new();
    let mut heap = BinaryHeap::new();
    for (s, bit) in [(t, 1u8), (f, 2u8)] {
        if in_set(s) {
            let c = color.entry(s).or_insert(0);
            if *c == 0 {
                heap.push(Reverse((rpo_pos[s], s)));
            }
            *c |= bit;
        }
    }
    let mut pops = 0;
    while let Some(Reverse((px, x))) = heap.pop() {
        pops += 1;
        let cx = color[&x];
        if cx == 3 {
            return (Common::Node(x), pops);
        }
        for &y in succs(x) {
            if !in_set(y) {
                continue;
            }
            if rpo_pos[y] <= px {
                return (Common::NonForward, pops);
            }
            let cy = color.entry(y).or_insert(0);
            if *cy == 0 {
                heap.push(Reverse((rpo_pos[y], y)));
            }
            *cy |= cx;
        }
    }
    (Common::Disjoint, pops)
}

// Whether `start` reaches any of `targets` inside `in_set`, exploring only RPO positions below the last target.
pub(super) fn reaches_any<'a>(
    succs: impl Fn(usize) -> &'a [usize],
    in_set: impl Fn(usize) -> bool,
    rpo_pos: &[usize],
    start: usize,
    targets: &HashSet<usize>,
) -> bool {
    if !in_set(start) {
        return false;
    }
    if targets.contains(&start) {
        return true;
    }
    let Some(limit) = targets.iter().map(|&x| rpo_pos[x]).max() else {
        return false;
    };
    if limit < rpo_pos[start] {
        return false;
    }
    let mut vis = HashSet::from([start]);
    let mut work = vec![start];
    while let Some(x) = work.pop() {
        for &y in succs(x) {
            if !in_set(y) {
                continue;
            }
            if rpo_pos[y] <= rpo_pos[x] {
                return reaches_any_unpruned(&succs, &in_set, start, targets);
            }
            if targets.contains(&y) {
                return true;
            }
            if rpo_pos[y] < limit && vis.insert(y) {
                work.push(y);
            }
        }
    }
    false
}

fn reaches_any_unpruned<'a>(
    succs: &impl Fn(usize) -> &'a [usize],
    in_set: &impl Fn(usize) -> bool,
    start: usize,
    targets: &HashSet<usize>,
) -> bool {
    let mut vis = HashSet::from([start]);
    let mut work = vec![start];
    while let Some(x) = work.pop() {
        if targets.contains(&x) {
            return true;
        }
        for &y in succs(x) {
            if in_set(y) && vis.insert(y) {
                work.push(y);
            }
        }
    }
    false
}

impl RegionEnv {
    pub(in crate::emit_spirv) fn route(&self, target: usize) -> EdgeStep {
        if let Some(&step) = self.loop_routes.get(&target) {
            return step;
        }
        if let Some(&step) = self.sel_routes.get(&target) {
            return step;
        }
        panic!("missing route for escape target {target}");
    }

    pub(in crate::emit_spirv) fn is_loop_route(&self, target: usize) -> bool {
        self.loop_routes.contains_key(&target)
    }
}

impl<'a> Structurizer<'a> {
    pub(in crate::emit_spirv) fn ensure_route_var(&mut self) -> SpvId {
        if let Some(v) = self.route_var {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let ptr = self.b.ty_ptr(storage::FUNCTION, u32_ty);
        let v = self.b.add_local_var(ptr);
        self.route_var = Some(v);
        v
    }
    pub(in crate::emit_spirv) fn scope_nodes(&self, scope: Option<usize>) -> HashSet<usize> {
        let mut nodes = HashSet::new();
        for &u in self.rpo_order {
            if self.innermost_loop[u] == scope {
                nodes.insert(u);
            } else if self.parent_loop.get(&u) == Some(&scope) {
                nodes.insert(u);
            }
        }
        nodes
    }

    pub(in crate::emit_spirv) fn dag_succs<'b>(&'b self, scope: Option<usize>, u: usize) -> &'b [usize] {
        if self.parent_loop.get(&u) == Some(&scope) {
            self.loop_exits.get(&u).map_or(&[], Vec::as_slice)
        } else {
            &self.succs[u]
        }
    }

    pub(in crate::emit_spirv) fn reachable_in(&self, scope: Option<usize>, set: &HashSet<usize>, start: usize) -> HashSet<usize> {
        let mut vis = HashSet::new();
        if !set.contains(&start) {
            return vis;
        }
        let mut work = vec![start];
        vis.insert(start);
        while let Some(x) = work.pop() {
            for &y in self.dag_succs(scope, x) {
                if set.contains(&y) && vis.insert(y) {
                    work.push(y);
                }
            }
        }
        vis
    }

    pub(in crate::emit_spirv) fn reachable_in_without(
        &self,
        scope: Option<usize>,
        set: &HashSet<usize>,
        start: usize,
        stop: usize,
    ) -> HashSet<usize> {
        let mut vis = HashSet::new();
        if start == stop || !set.contains(&start) {
            return vis;
        }
        let mut work = vec![start];
        vis.insert(start);
        while let Some(x) = work.pop() {
            for &y in self.dag_succs(scope, x) {
                if y != stop && set.contains(&y) && vis.insert(y) {
                    work.push(y);
                }
            }
        }
        vis
    }

    pub(in crate::emit_spirv) fn loop_counter_for(&self, from: usize, to: usize) -> Option<SpvId> {
        self.loops
            .get(&to)
            .filter(|_| !dominates_with(self.idom, to, from))
            .and_then(|lp| lp.guard)
            .map(|g| g.counter_var)
    }

    pub(in crate::emit_spirv) fn emit_step_on_block(&mut self, blk: BlockId, step: EdgeStep) {
        if let Some(cv) = step.reset_loop_counter {
            let c0 = self.b.const_u32(0);
            self.b.emit(blk, op::STORE, &[cv, c0]);
        }
        if let Some((var, code)) = step.set_var {
            let c = self.b.const_u32(code);
            self.b.emit(blk, op::STORE, &[var, c]);
        }
        self.b.terminate_branch(blk, step.target);
    }

    pub(in crate::emit_spirv) fn emit_enter_ir(&mut self, from_blk: BlockId, target_ir: usize) {
        if let Some(g) = self.loops.get(&target_ir).and_then(|lp| lp.guard) {
            let c0 = self.b.const_u32(0);
            self.b.emit(from_blk, op::STORE, &[g.counter_var, c0]);
        }
        self.b
            .terminate_branch(from_blk, self.block_map[target_ir].expect("ir blk"));
    }

    pub(in crate::emit_spirv) fn collect_sel_exits(
        &self,
        scope: Option<usize>,
        nodes: &HashSet<usize>,
        extra_targets: &[usize],
        env: &RegionEnv,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        for &t in extra_targets {
            if !nodes.contains(&t) && env.sel_routes.contains_key(&t) && !out.contains(&t) {
                out.push(t);
            }
        }
        for &x in nodes {
            for &y in self.dag_succs(scope, x) {
                if !nodes.contains(&y) && env.sel_routes.contains_key(&y) && !out.contains(&y) {
                    out.push(y);
                }
            }
        }
        out.sort_by_key(|&t| self.rpo_pos[t]);
        out
    }

    pub(in crate::emit_spirv) fn emit_loop(&mut self, h: usize) -> (BlockId, Option<SpvId>) {
        let lp = self.loops[&h].clone();
        let exits = self.loop_exits[&h].clone();
        let mut loop_routes = HashMap::new();
        loop_routes.insert(
            h,
            EdgeStep {
                target: lp.latch_block,
                set_var: None,
                reset_loop_counter: None,
            },
        );
        let exit_var = if exits.len() >= 2 {
            let var = self.ensure_route_var();
            for &e in &exits {
                loop_routes.insert(
                    e,
                    EdgeStep {
                        target: lp.merge_block,
                        set_var: Some((var, e as u32)),
                        reset_loop_counter: None,
                    },
                );
            }
            Some(var)
        } else {
            if let Some(&e0) = exits.first() {
                loop_routes.insert(
                    e0,
                    EdgeStep {
                        target: lp.merge_block,
                        set_var: None,
                        reset_loop_counter: None,
                    },
                );
            }
            None
        };
        let env = RegionEnv {
            loop_routes,
            cur_merge: None,
            sel_routes: HashMap::new(),
            sel_var: None,
        };
        let body_nodes = self.scope_nodes(Some(h));
        self.emit_region(Some(h), &body_nodes, h, &env);
        (lp.merge_block, exit_var)
    }

    pub(in crate::emit_spirv) fn emit_region(
        &mut self,
        scope: Option<usize>,
        region: &HashSet<usize>,
        entry: usize,
        env: &RegionEnv,
    ) {
        let mut cur = entry;
        let mut rem = region.clone();
        loop {
            rem.remove(&cur);
            if self.parent_loop.get(&cur) == Some(&scope) {
                let (loop_merge, exit_var_opt) = self.emit_loop(cur);
                let exits = self.loop_exits[&cur].clone();
                if exits.is_empty() {
                    return;
                }
                if exits.len() == 1 {
                    let target = exits[0];
                    self.demoted_phi_blocks.insert(target);
                    if rem.contains(&target) {
                        self.emit_enter_ir(loop_merge, target);
                        cur = target;
                        continue;
                    }
                    self.emit_step_on_block(loop_merge, env.route(target));
                    return;
                }
                for &e in &exits {
                    self.demoted_phi_blocks.insert(e);
                }
                self.emit_routed_dispatch(
                    scope,
                    &rem,
                    loop_merge,
                    exit_var_opt.expect("exit_var"),
                    &exits,
                    env,
                );
                return;
            }

            match self.exits[cur] {
                LaneExit::End | LaneExit::Indirect => return,
                LaneExit::Jump(target) => {
                    if rem.contains(&target) {
                        let step = EdgeStep {
                            target: self.block_map[target].expect("blk"),
                            set_var: None,
                            reset_loop_counter: self.loop_counter_for(cur, target),
                        };
                        self.jump_edges.insert(cur, step);
                        cur = target;
                        continue;
                    }
                    self.jump_edges.insert(cur, env.route(target));
                    return;
                }
                LaneExit::Branch {
                    taken, not_taken, ..
                } if taken == not_taken => {
                    if rem.contains(&taken) {
                        let step = EdgeStep {
                            target: self.block_map[taken].expect("blk"),
                            set_var: None,
                            reset_loop_counter: self.loop_counter_for(cur, taken),
                        };
                        self.jump_edges.insert(cur, step);
                        cur = taken;
                        continue;
                    }
                    self.jump_edges.insert(cur, env.route(taken));
                    return;
                }
                LaneExit::Branch {
                    taken: t,
                    not_taken: f,
                    ..
                } => {
                    let (common, _) = first_common_in_rpo(
                        |x| self.dag_succs(scope, x),
                        |x| rem.contains(&x),
                        self.rpo_pos,
                        t,
                        f,
                    );
                    let first = match common {
                        Common::Node(m) => Some(m),
                        Common::Disjoint => None,
                        Common::NonForward => {
                            let reach_t = self.reachable_in(scope, &rem, t);
                            let reach_f = self.reachable_in(scope, &rem, f);
                            reach_t
                                .intersection(&reach_f)
                                .copied()
                                .min_by_key(|&x| self.rpo_pos[x])
                        }
                    };

                    let Some(m) = first else {
                        let reach_t = self.reachable_in(scope, &rem, t);
                        let reach_f = self.reachable_in(scope, &rem, f);
                        let mut union_tf = reach_t.clone();
                        union_tf.extend(&reach_f);
                        let used_sel = self.collect_sel_exits(scope, &union_tf, &[t, f], env);
                        let sel_merge = self.b.new_block();
                        self.used_merges.insert(sel_merge);

                        let mut child_env = RegionEnv {
                            loop_routes: env.loop_routes.clone(),
                            cur_merge: Some(sel_merge),
                            sel_routes: HashMap::new(),
                            sel_var: None,
                        };
                        if used_sel.len() == 1 {
                            let e = used_sel[0];
                            child_env.sel_routes.insert(
                                e,
                                EdgeStep {
                                    target: sel_merge,
                                    set_var: None,
                                    reset_loop_counter: None,
                                },
                            );
                            self.emit_step_on_block(sel_merge, env.route(e));
                        } else if used_sel.len() >= 2 {
                            let pvar = env.sel_var.expect("parent sel_var");
                            let pmerge = env.cur_merge.expect("parent cur_merge");
                            child_env.sel_var = Some(pvar);
                            for &e in &used_sel {
                                let mut st_e = env.route(e);
                                st_e.target = sel_merge;
                                child_env.sel_routes.insert(e, st_e);
                            }
                            self.b.terminate_branch(sel_merge, pmerge);
                        }

                        let t_edge = if rem.contains(&t) {
                            EdgeStep {
                                target: self.block_map[t].expect("blk"),
                                set_var: None,
                                reset_loop_counter: self.loop_counter_for(cur, t),
                            }
                        } else {
                            child_env.route(t)
                        };
                        let f_edge = if rem.contains(&f) {
                            EdgeStep {
                                target: self.block_map[f].expect("blk"),
                                set_var: None,
                                reset_loop_counter: self.loop_counter_for(cur, f),
                            }
                        } else {
                            child_env.route(f)
                        };
                        let both_loop_escape = !rem.contains(&t)
                            && !rem.contains(&f)
                            && env.is_loop_route(t)
                            && env.is_loop_route(f);
                        self.selection_merges.insert(
                            cur,
                            SelectionPlan {
                                merge_block: sel_merge,
                                true_edge: t_edge,
                                false_edge: f_edge,
                                both_loop_escape,
                            },
                        );
                        if rem.contains(&t) {
                            self.emit_region(scope, &reach_t, t, &child_env);
                        }
                        if rem.contains(&f) {
                            self.emit_region(scope, &reach_f, f, &child_env);
                        }
                        return;
                    };

                    let sub_t = self.reachable_in_without(scope, &rem, t, m);
                    let sub_f = self.reachable_in_without(scope, &rem, f, m);
                    let mut sub_both = sub_t.clone();
                    sub_both.extend(&sub_f);
                    let after_m = |y: usize| rem.contains(&y) && !sub_both.contains(&y);

                    let mut clean_diamond = sub_t.is_disjoint(&sub_f)
                        && !reaches_any(
                            |x| self.dag_succs(scope, x),
                            |x| rem.contains(&x),
                            self.rpo_pos,
                            m,
                            &sub_both,
                        );
                    if clean_diamond {
                        for &y in &[t, f] {
                            if after_m(y) && y != m {
                                clean_diamond = false;
                            }
                        }
                    }
                    if clean_diamond {
                        'chk: for &x in &sub_both {
                            for &y in self.dag_succs(scope, x) {
                                if after_m(y) && y != m {
                                    clean_diamond = false;
                                    break 'chk;
                                }
                            }
                        }
                    }

                    if clean_diamond {
                        for x in &sub_both {
                            rem.remove(x);
                        }
                        let used_sel = self.collect_sel_exits(scope, &sub_both, &[t, f], env);
                        if used_sel.is_empty() {
                            let m_blk = self.block_map[m].expect("m blk");
                            let can_reuse_m = !self.loops.contains_key(&m)
                                && !self.used_merges.contains(&m_blk);
                            let sel_merge = if can_reuse_m {
                                self.used_merges.insert(m_blk);
                                m_blk
                            } else {
                                let sm = self.b.new_block();
                                self.used_merges.insert(sm);
                                self.demoted_phi_blocks.insert(m);
                                self.emit_enter_ir(sm, m);
                                sm
                            };
                            let mut child_env = RegionEnv {
                                loop_routes: env.loop_routes.clone(),
                                cur_merge: Some(sel_merge),
                                sel_routes: HashMap::new(),
                                sel_var: None,
                            };
                            child_env.sel_routes.insert(
                                m,
                                EdgeStep {
                                    target: sel_merge,
                                    set_var: None,
                                    reset_loop_counter: None,
                                },
                            );
                            let t_edge = if sub_t.contains(&t) {
                                EdgeStep {
                                    target: self.block_map[t].expect("blk"),
                                    set_var: None,
                                    reset_loop_counter: self.loop_counter_for(cur, t),
                                }
                            } else {
                                child_env.route(t)
                            };
                            let f_edge = if sub_f.contains(&f) {
                                EdgeStep {
                                    target: self.block_map[f].expect("blk"),
                                    set_var: None,
                                    reset_loop_counter: self.loop_counter_for(cur, f),
                                }
                            } else {
                                child_env.route(f)
                            };
                            self.selection_merges.insert(
                                cur,
                                SelectionPlan {
                                    merge_block: sel_merge,
                                    true_edge: t_edge,
                                    false_edge: f_edge,
                                    both_loop_escape: false,
                                },
                            );
                            if sub_t.contains(&t) {
                                self.emit_region(scope, &sub_t, t, &child_env);
                            }
                            if sub_f.contains(&f) {
                                self.emit_region(scope, &sub_f, f, &child_env);
                            }
                            cur = m;
                            continue;
                        }

                        // Clean diamond whose arms also target outer sel_routes.
                        let sel_merge = self.b.new_block();
                        self.used_merges.insert(sel_merge);
                        self.demoted_phi_blocks.insert(m);
                        let var = self.ensure_route_var();
                        let mut targets = Vec::with_capacity(1 + used_sel.len());
                        targets.push(m);
                        targets.extend_from_slice(&used_sel);
                        let mut child_env = RegionEnv {
                            loop_routes: env.loop_routes.clone(),
                            cur_merge: Some(sel_merge),
                            sel_routes: HashMap::new(),
                            sel_var: Some(var),
                        };
                        for &tg in &targets {
                            child_env.sel_routes.insert(
                                tg,
                                EdgeStep {
                                    target: sel_merge,
                                    set_var: Some((var, tg as u32)),
                                    reset_loop_counter: None,
                                },
                            );
                        }
                        let t_edge = if sub_t.contains(&t) {
                            EdgeStep {
                                target: self.block_map[t].expect("blk"),
                                set_var: None,
                                reset_loop_counter: self.loop_counter_for(cur, t),
                            }
                        } else {
                            child_env.route(t)
                        };
                        let f_edge = if sub_f.contains(&f) {
                            EdgeStep {
                                target: self.block_map[f].expect("blk"),
                                set_var: None,
                                reset_loop_counter: self.loop_counter_for(cur, f),
                            }
                        } else {
                            child_env.route(f)
                        };
                        self.selection_merges.insert(
                            cur,
                            SelectionPlan {
                                merge_block: sel_merge,
                                true_edge: t_edge,
                                false_edge: f_edge,
                                both_loop_escape: false,
                            },
                        );
                        if sub_t.contains(&t) {
                            self.emit_region(scope, &sub_t, t, &child_env);
                        }
                        if sub_f.contains(&f) {
                            self.emit_region(scope, &sub_f, f, &child_env);
                        }
                        self.emit_routed_dispatch(scope, &rem, sel_merge, var, &targets, env);
                        return;
                    }

                    // Overlapping DAG: split at earliest overlap node `m`.
                    let after_cut = self.reachable_in(scope, &rem, m);
                    let mut before_cut: HashSet<usize> =
                        rem.difference(&after_cut).copied().collect();
                    before_cut.insert(cur);
                    let mut targets: Vec<usize> = Vec::new();
                    for &x in &before_cut {
                        for &y in self.dag_succs(scope, x) {
                            if !before_cut.contains(&y)
                                && !env.is_loop_route(y)
                                && !targets.contains(&y)
                            {
                                targets.push(y);
                            }
                        }
                    }
                    targets.sort_by_key(|&x| self.rpo_pos[x]);
                    for &tg in &targets {
                        if after_cut.contains(&tg) {
                            self.demoted_phi_blocks.insert(tg);
                        }
                    }
                    let cut_var = self.ensure_route_var();
                    let cut_merge = self.b.new_block();
                    self.used_merges.insert(cut_merge);

                    let mut before_env = RegionEnv {
                        loop_routes: env.loop_routes.clone(),
                        cur_merge: Some(cut_merge),
                        sel_routes: HashMap::new(),
                        sel_var: Some(cut_var),
                    };
                    for &tg in &targets {
                        before_env.sel_routes.insert(
                            tg,
                            EdgeStep {
                                target: cut_merge,
                                set_var: Some((cut_var, tg as u32)),
                                reset_loop_counter: None,
                            },
                        );
                    }
                    self.emit_region(scope, &before_cut, cur, &before_env);
                    self.emit_routed_dispatch(scope, &after_cut, cut_merge, cut_var, &targets, env);
                    return;
                }
            }
        }
    }

    pub(in crate::emit_spirv) fn emit_routed_dispatch(
        &mut self,
        scope: Option<usize>,
        nodes: &HashSet<usize>,
        dispatch_blk: BlockId,
        route_var: SpvId,
        initial_targets: &[usize],
        env: &RegionEnv,
    ) {
        let mut known_targets: BTreeSet<usize> = initial_targets.iter().copied().collect();

        let mut remaining = HashSet::new();
        for &t in initial_targets {
            if nodes.contains(&t) {
                remaining.extend(self.reachable_in(scope, nodes, t));
            }
        }

        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let mut cur_blk = dispatch_blk;

        loop {
            let next_j = known_targets
                .iter()
                .copied()
                .filter(|x| remaining.contains(x))
                .min_by_key(|&x| self.rpo_pos[x]);
            let Some(j) = next_j else {
                break;
            };

            let mut reach_other = HashSet::new();
            for &x in &known_targets {
                if x != j && remaining.contains(&x) {
                    reach_other.extend(self.reachable_in(scope, &remaining, x));
                }
            }
            let allowed: HashSet<usize> = remaining.difference(&reach_other).copied().collect();
            let s_j = self.reachable_in(scope, &allowed, j);

            let mut s_j_sorted: Vec<usize> = s_j.iter().copied().collect();
            s_j_sorted.sort_by_key(|&x| self.rpo_pos[x]);
            let mut newly_demoted = Vec::new();
            for x in s_j_sorted {
                for &y in self.dag_succs(scope, x) {
                    if !s_j.contains(&y) && !env.is_loop_route(y) {
                        known_targets.insert(y);
                        if remaining.contains(&y) {
                            newly_demoted.push(y);
                        }
                    }
                }
            }
            for y in newly_demoted {
                self.demoted_phi_blocks.insert(y);
            }

            let next_blk = self.b.new_block();
            self.used_merges.insert(next_blk);
            let loaded = self.b.emit_res(cur_blk, op::LOAD, u32_ty, &[route_var]);
            let cj = self.b.const_u32(j as u32);
            let cond = self
                .b
                .emit_res(cur_blk, op::I_EQUAL, bool_ty, &[loaded, cj]);
            let target_j = if self.loops.contains_key(&j) {
                let enter_j = self.b.new_block();
                self.emit_enter_ir(enter_j, j);
                enter_j
            } else {
                self.block_map[j].expect("ir blk")
            };
            self.b
                .terminate_selection(cur_blk, cond, target_j, next_blk, next_blk);

            let mut j_env = RegionEnv {
                loop_routes: env.loop_routes.clone(),
                cur_merge: Some(next_blk),
                sel_routes: HashMap::new(),
                sel_var: Some(route_var),
            };
            for &tg in &known_targets {
                if !s_j.contains(&tg) && !env.is_loop_route(tg) {
                    j_env.sel_routes.insert(
                        tg,
                        EdgeStep {
                            target: next_blk,
                            set_var: Some((route_var, tg as u32)),
                            reset_loop_counter: None,
                        },
                    );
                }
            }
            self.emit_region(scope, &s_j, j, &j_env);

            for x in &s_j {
                remaining.remove(x);
            }
            cur_blk = next_blk;
        }

        let mut outer_exits: Vec<usize> = known_targets
            .into_iter()
            .filter(|t| !nodes.contains(t))
            .collect();
        outer_exits.sort_by_key(|&t| self.rpo_pos[t]);
        if outer_exits.is_empty() {
            return;
        }
        if outer_exits.len() == 1 {
            let t = outer_exits[0];
            let mut step = env.route(t);
            if step.set_var == Some((route_var, t as u32)) {
                step.set_var = None;
            }
            self.emit_step_on_block(cur_blk, step);
            return;
        }

        let all_sel_passthrough = env.cur_merge.is_some()
            && outer_exits.iter().all(|&t| {
                !env.is_loop_route(t) && {
                    let st = env.route(t);
                    st.target == env.cur_merge.expect("cur_merge")
                        && st.reset_loop_counter.is_none()
                        && (st.set_var.is_none() || st.set_var == Some((route_var, t as u32)))
                }
            });
        if all_sel_passthrough {
            self.b
                .terminate_branch(cur_blk, env.cur_merge.expect("parent cur_merge"));
            return;
        }

        let sw_merge = self.b.new_block();
        self.used_merges.insert(sw_merge);
        let mut needs_parent_merge = false;
        let mut cases = Vec::with_capacity(outer_exits.len() - 1);
        let mut default_blk = None;
        for (i, &t) in outer_exits.iter().enumerate() {
            let cblk = self.b.new_block();
            if env.is_loop_route(t) {
                self.emit_step_on_block(cblk, env.route(t));
            } else {
                needs_parent_merge = true;
                let mut st_t = env.route(t);
                st_t.target = sw_merge;
                if st_t.set_var == Some((route_var, t as u32)) {
                    st_t.set_var = None;
                }
                self.emit_step_on_block(cblk, st_t);
            }
            if i == 0 {
                default_blk = Some(cblk);
            } else {
                cases.push((t as u32, cblk));
            }
        }
        let loaded = self.b.emit_res(cur_blk, op::LOAD, u32_ty, &[route_var]);
        self.b.terminate_switch(
            cur_blk,
            loaded,
            default_blk.expect("default"),
            &cases,
            sw_merge,
        );
        if needs_parent_merge {
            self.b
                .terminate_branch(sw_merge, env.cur_merge.expect("parent cur_merge"));
        }
    }
}
