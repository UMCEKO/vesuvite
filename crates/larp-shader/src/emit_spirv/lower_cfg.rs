use std::collections::{BTreeSet, HashMap, HashSet};

use crate::emit::lower::LOOP_LIMIT;
use crate::emit::{LOOP_REPORT_ENTRIES, by_hash, loop_limit, loop_report, loop_report_slot};
use crate::native::HwStage;
use crate::structure::{Bool, LaneExit, Structured};

use super::LowerCtx;
use super::builder::SpvBuilder;
use super::types::{
    BIND_STORAGE_BUFFER, BlockId, SpvId, TypeKey, cap, op, storage,
};

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct LoopInfo {
    pub header: usize,
    pub latches: Vec<usize>,
    pub body: HashSet<usize>,
    pub merge_ir: Option<usize>,
    pub merge_block: BlockId,
    pub latch_block: BlockId,
    pub abort_block: BlockId,
    pub counter_var: SpvId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EdgeStep {
    pub target: BlockId,
    pub set_var: Option<(SpvId, u32)>,
    pub reset_loop_counter: Option<SpvId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SelectionPlan {
    pub merge_block: BlockId,
    pub true_edge: EdgeStep,
    pub false_edge: EdgeStep,
    pub both_loop_escape: bool,
}

#[derive(Debug, Clone)]
pub(super) struct DispatchPlan {
    pub state_var: SpvId,
    pub dispatch_hdr: BlockId,
    pub dispatch_switch: BlockId,
    pub switch_merge: BlockId,
    pub dispatch_cont: BlockId,
    pub dispatch_merge: BlockId,
    pub loop_counters: HashMap<usize, (SpvId, BlockId)>,
    pub global_counter: Option<(SpvId, BlockId)>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DispatchEdge {
    pub edge_block: BlockId,
    pub from_ir: usize,
    pub to_ir: usize,
    pub next_block: BlockId,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct CfgPlan {
    pub rpo_order: Vec<usize>,
    pub rpo_pos: Vec<usize>,
    pub idom: Vec<Option<usize>>,
    pub ipdom: Vec<Option<usize>>,
    pub loops: HashMap<usize, LoopInfo>,
    pub innermost_loop: Vec<Option<usize>>,
    pub selection_merges: HashMap<usize, SelectionPlan>,
    pub jump_edges: HashMap<usize, EdgeStep>,
    pub demoted_phi_blocks: HashSet<usize>,
    pub block_map: Vec<Option<BlockId>>,
    pub dispatch: Option<DispatchPlan>,
}

#[allow(dead_code)]
impl CfgPlan {
    pub(super) fn ir_block(&self, ir_b: usize) -> Option<BlockId> {
        self.block_map.get(ir_b).copied().flatten()
    }

    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        dominates_with(&self.idom, a, b)
    }

    pub(super) fn is_loop_header(&self, ir_b: usize) -> bool {
        self.loops.contains_key(&ir_b)
    }

    pub(super) fn is_back_edge(&self, from: usize, to: usize) -> bool {
        self.loops.contains_key(&to) && self.dominates(to, from)
    }

    pub(super) fn resolve_edge_target(&self, from: usize, to: usize) -> BlockId {
        if let Some(lp) = self.loops.get(&to)
            && self.dominates(to, from)
        {
            return lp.latch_block;
        }
        self.block_map[to].expect("reachable target block")
    }
}

pub(super) fn analyze_cfg(st: &Structured, b: &mut SpvBuilder) -> CfgPlan {
    analyze_exits(&st.exits, b)
}

pub(super) fn analyze_exits(exits: &[LaneExit], b: &mut SpvBuilder) -> CfgPlan {
    let n = exits.len();
    if n == 0 {
        return CfgPlan {
            rpo_order: Vec::new(),
            rpo_pos: Vec::new(),
            idom: Vec::new(),
            ipdom: Vec::new(),
            loops: HashMap::new(),
            innermost_loop: Vec::new(),
            selection_merges: HashMap::new(),
            jump_edges: HashMap::new(),
            demoted_phi_blocks: HashSet::new(),
            block_map: Vec::new(),
            dispatch: None,
        };
    }

    let (rpo_order, rpo_pos, succs, preds) = compute_rpo_and_graph(exits);
    let idom = compute_dominators(n, &rpo_order, &rpo_pos, &preds);
    let ipdom = compute_post_dominators(n, &rpo_order, &succs, &preds);

    let mut block_map = vec![None; n];
    for &u in &rpo_order {
        block_map[u] = Some(b.new_block());
    }

    let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
    for &u in &rpo_order {
        for &s in &succs[u] {
            if dominates_with(&idom, s, u) {
                latches_by_header.entry(s).or_default().push(u);
            }
        }
    }

    let mut raw_bodies: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &h in &rpo_order {
        let Some(latches) = latches_by_header.get(&h) else {
            continue;
        };
        let mut body = HashSet::new();
        body.insert(h);
        let mut work = Vec::new();
        for &l in latches {
            if body.insert(l) {
                work.push(l);
            }
        }
        while let Some(x) = work.pop() {
            for &p in &preds[x] {
                if body.insert(p) {
                    work.push(p);
                }
            }
        }
        raw_bodies.insert(h, body);
    }

    let mut innermost_loop = vec![None; n];
    for &h in &rpo_order {
        let Some(body) = raw_bodies.get(&h) else {
            continue;
        };
        let size = body.len();
        for &u in &rpo_order {
            if !body.contains(&u) {
                continue;
            }
            let replace = match innermost_loop[u] {
                None => true,
                Some(prev) => size < raw_bodies[&prev].len(),
            };
            if replace {
                innermost_loop[u] = Some(h);
            }
        }
    }

    let has_irreducible = has_irreducible_cycle(n, &rpo_order, &succs, &idom);
    let u32_ty = b.ty_u32();
    let ptr_func_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);

    if has_irreducible {
        let state_var = b.add_local_var(ptr_func_u32);
        let dispatch_hdr = b.new_block();
        let dispatch_switch = b.new_block();
        let switch_merge = b.new_block();
        let dispatch_cont = b.new_block();
        let dispatch_merge = b.new_block();
        let mut loop_counters = HashMap::new();
        for &h in &rpo_order {
            if latches_by_header.contains_key(&h) {
                let cv = b.add_local_var(ptr_func_u32);
                let ab = b.new_block();
                loop_counters.insert(h, (cv, ab));
            }
        }
        let global_counter = Some((b.add_local_var(ptr_func_u32), b.new_block()));
        return CfgPlan {
            rpo_order,
            rpo_pos,
            idom,
            ipdom,
            loops: HashMap::new(),
            innermost_loop,
            selection_merges: HashMap::new(),
            jump_edges: HashMap::new(),
            demoted_phi_blocks: HashSet::new(),
            block_map,
            dispatch: Some(DispatchPlan {
                state_var,
                dispatch_hdr,
                dispatch_switch,
                switch_merge,
                dispatch_cont,
                dispatch_merge,
                loop_counters,
                global_counter,
            }),
        };
    }

    let mut parent_loop: HashMap<usize, Option<usize>> = HashMap::new();
    for &h in &rpo_order {
        if !raw_bodies.contains_key(&h) {
            continue;
        }
        let mut enclosing: Option<usize> = None;
        for &oh in &rpo_order {
            let Some(obody) = raw_bodies.get(&oh) else {
                continue;
            };
            if oh != h && obody.contains(&h) {
                let replace = match enclosing {
                    None => true,
                    Some(prev) => obody.len() < raw_bodies[&prev].len(),
                };
                if replace {
                    enclosing = Some(oh);
                }
            }
        }
        parent_loop.insert(h, enclosing);
    }

    let mut loop_exits: HashMap<usize, Vec<usize>> = HashMap::new();
    for &h in &rpo_order {
        let Some(body) = raw_bodies.get(&h) else {
            continue;
        };
        let mut exits = Vec::new();
        for &u in &rpo_order {
            if !body.contains(&u) {
                continue;
            }
            for &s in &succs[u] {
                if !body.contains(&s) && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        exits.sort_by_key(|&e| rpo_pos[e]);
        loop_exits.insert(h, exits);
    }

    let mut loops = HashMap::new();
    let mut demoted_phi_blocks = HashSet::new();
    for &h in &rpo_order {
        let Some(latches) = latches_by_header.remove(&h) else {
            continue;
        };
        if latches.len() > 1 {
            demoted_phi_blocks.insert(h);
        }
        let body = raw_bodies[&h].clone();
        let hdr_blk = block_map[h].expect("reachable loop header");
        let latch_block = b.new_block();
        b.terminate_branch(latch_block, hdr_blk);
        let abort_block = b.new_block();
        let counter_var = b.add_local_var(ptr_func_u32);
        let merge_block = b.new_block();
        loops.insert(
            h,
            LoopInfo {
                header: h,
                latches,
                body,
                merge_ir: None,
                merge_block,
                latch_block,
                abort_block,
                counter_var,
            },
        );
    }

    let mut s = Structurizer {
        exits,
        b,
        rpo_order: &rpo_order,
        rpo_pos: &rpo_pos,
        succs: &succs,
        idom: &idom,
        innermost_loop: &innermost_loop,
        parent_loop: &parent_loop,
        loop_exits: &loop_exits,
        block_map: &block_map,
        loops,
        selection_merges: HashMap::new(),
        jump_edges: HashMap::new(),
        used_merges: HashSet::new(),
        demoted_phi_blocks,
        route_var: None,
    };
    let top_nodes = s.scope_nodes(None);
    let top_env = RegionEnv::default();
    if let Some(&entry) = rpo_order.first() {
        s.emit_region(None, &top_nodes, entry, &top_env);
    }

    let Structurizer {
        loops,
        selection_merges,
        jump_edges,
        mut demoted_phi_blocks,
        ..
    } = s;

    for (&u, edge) in &jump_edges {
        let target = match exits[u] {
            LaneExit::Jump(t) | LaneExit::Branch { taken: t, .. } => t,
            _ => continue,
        };
        let is_single_latch = loops
            .get(&target)
            .is_some_and(|lp| lp.latches.len() == 1 && lp.latch_block == edge.target);
        if edge.set_var.is_some()
            || (edge.target != block_map[target].expect("blk") && !is_single_latch)
        {
            demoted_phi_blocks.insert(target);
        }
    }
    for (&u, sel) in &selection_merges {
        let LaneExit::Branch {
            taken, not_taken, ..
        } = exits[u]
        else {
            continue;
        };
        for (target, edge) in [(taken, sel.true_edge), (not_taken, sel.false_edge)] {
            let is_single_latch = loops
                .get(&target)
                .is_some_and(|lp| lp.latches.len() == 1 && lp.latch_block == edge.target);
            if edge.set_var.is_some()
                || edge.reset_loop_counter.is_some()
                || sel.both_loop_escape
                || (edge.target != block_map[target].expect("blk") && !is_single_latch)
            {
                demoted_phi_blocks.insert(target);
            }
        }
    }

    CfgPlan {
        rpo_order,
        rpo_pos,
        idom,
        ipdom,
        loops,
        innermost_loop,
        selection_merges,
        jump_edges,
        demoted_phi_blocks,
        block_map,
        dispatch: None,
    }
}

#[derive(Default, Clone)]
struct RegionEnv {
    loop_routes: HashMap<usize, EdgeStep>,
    cur_merge: Option<BlockId>,
    sel_routes: HashMap<usize, EdgeStep>,
    sel_var: Option<SpvId>,
}

impl RegionEnv {
    fn route(&self, target: usize) -> EdgeStep {
        if let Some(&step) = self.loop_routes.get(&target) {
            return step;
        }
        if let Some(&step) = self.sel_routes.get(&target) {
            return step;
        }
        panic!("missing route for escape target {target}");
    }

    fn is_loop_route(&self, target: usize) -> bool {
        self.loop_routes.contains_key(&target)
    }
}

struct Structurizer<'a> {
    exits: &'a [LaneExit],
    b: &'a mut SpvBuilder,
    rpo_order: &'a [usize],
    rpo_pos: &'a [usize],
    succs: &'a [Vec<usize>],
    idom: &'a [Option<usize>],
    innermost_loop: &'a [Option<usize>],
    parent_loop: &'a HashMap<usize, Option<usize>>,
    loop_exits: &'a HashMap<usize, Vec<usize>>,
    block_map: &'a [Option<BlockId>],
    loops: HashMap<usize, LoopInfo>,
    selection_merges: HashMap<usize, SelectionPlan>,
    jump_edges: HashMap<usize, EdgeStep>,
    used_merges: HashSet<BlockId>,
    demoted_phi_blocks: HashSet<usize>,
    route_var: Option<SpvId>,
}

impl<'a> Structurizer<'a> {
    fn ensure_route_var(&mut self) -> SpvId {
        if let Some(v) = self.route_var {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let ptr = self.b.ty_ptr(storage::FUNCTION, u32_ty);
        let v = self.b.add_local_var(ptr);
        self.route_var = Some(v);
        v
    }
    fn scope_nodes(&self, scope: Option<usize>) -> HashSet<usize> {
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

    fn dag_succs<'b>(&'b self, scope: Option<usize>, u: usize) -> &'b [usize] {
        if self.parent_loop.get(&u) == Some(&scope) {
            self.loop_exits.get(&u).map_or(&[], Vec::as_slice)
        } else {
            &self.succs[u]
        }
    }

    fn reachable_in(&self, scope: Option<usize>, set: &HashSet<usize>, start: usize) -> HashSet<usize> {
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

    fn reachable_in_without(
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

    fn loop_counter_for(&self, from: usize, to: usize) -> Option<SpvId> {
        self.loops
            .get(&to)
            .filter(|_| !dominates_with(self.idom, to, from))
            .map(|lp| lp.counter_var)
    }

    fn emit_step_on_block(&mut self, blk: BlockId, step: EdgeStep) {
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

    fn emit_enter_ir(&mut self, from_blk: BlockId, target_ir: usize) {
        if let Some(lp) = self.loops.get(&target_ir) {
            let c0 = self.b.const_u32(0);
            self.b.emit(from_blk, op::STORE, &[lp.counter_var, c0]);
        }
        self.b
            .terminate_branch(from_blk, self.block_map[target_ir].expect("ir blk"));
    }

    fn collect_sel_exits(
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

    fn emit_loop(&mut self, h: usize) -> (BlockId, Option<SpvId>) {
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

    fn emit_region(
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
                    let reach_t = self.reachable_in(scope, &rem, t);
                    let reach_f = self.reachable_in(scope, &rem, f);
                    let mut overlap: Vec<usize> = reach_t.intersection(&reach_f).copied().collect();
                    overlap.sort_by_key(|&x| self.rpo_pos[x]);

                    if overlap.is_empty() {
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
                    }

                    let m = overlap[0];
                    let sub_t = self.reachable_in_without(scope, &rem, t, m);
                    let sub_f = self.reachable_in_without(scope, &rem, f, m);
                    let mut sub_both = sub_t.clone();
                    sub_both.extend(&sub_f);
                    let reach_m = self.reachable_in(scope, &rem, m);
                    let after_m: HashSet<usize> = rem.difference(&sub_both).copied().collect();

                    let mut clean_diamond =
                        sub_t.is_disjoint(&sub_f) && sub_both.is_disjoint(&reach_m);
                    if clean_diamond {
                        for &y in &[t, f] {
                            if after_m.contains(&y) && y != m {
                                clean_diamond = false;
                            }
                        }
                    }
                    if clean_diamond {
                        'chk: for &x in &sub_both {
                            for &y in self.dag_succs(scope, x) {
                                if after_m.contains(&y) && y != m {
                                    clean_diamond = false;
                                    break 'chk;
                                }
                            }
                        }
                    }

                    if clean_diamond {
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
                            rem = after_m;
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
                        self.emit_routed_dispatch(scope, &after_m, sel_merge, var, &targets, env);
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

    fn emit_routed_dispatch(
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

pub(super) fn emit_dispatch_skeleton(ctx: &mut LowerCtx<'_>, cfg: &CfgPlan) {
    let Some(d) = cfg.dispatch.as_ref() else {
        return;
    };
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);

    let first_ir = cfg.rpo_order.first().copied().unwrap_or(0) as u32;
    let first_c = ctx.b.const_u32(first_ir);
    ctx.b.emit(ctx.cur, op::STORE, &[d.state_var, first_c]);
    for &h in &cfg.rpo_order {
        if let Some(&(cv, _)) = d.loop_counters.get(&h) {
            ctx.b.emit(ctx.entry, op::STORE, &[cv, c0]);
        }
    }
    if let Some((gcv, gab)) = d.global_counter {
        ctx.b.emit(ctx.entry, op::STORE, &[gcv, c0]);
        let guard_blk = ctx.b.new_block();
        ctx.b.terminate_loop_branch(
            d.dispatch_hdr,
            d.dispatch_merge,
            d.dispatch_cont,
            None,
            Some(guard_blk),
        );
        let cnt = ctx.b.emit_res(guard_blk, op::LOAD, u32_ty, &[gcv]);
        let next = ctx.b.emit_res(guard_blk, op::I_ADD, u32_ty, &[cnt, c1]);
        ctx.b.emit(guard_blk, op::STORE, &[gcv, next]);
        let limit = stage_loop_limit(ctx).saturating_mul(cfg.rpo_order.len().max(1) as u32);
        let limit_c = ctx.b.const_u32(limit);
        let ok = ctx
            .b
            .emit_res(guard_blk, op::U_LESS_THAN, bool_ty, &[cnt, limit_c]);
        ctx.b
            .terminate_selection(guard_blk, ok, d.dispatch_switch, gab, d.dispatch_switch);
        if !ctx.b.block_is_terminated(gab) {
            if ctx.native.stage == HwStage::Ps {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(gab, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.b.terminate_return(gab);
        }
        ctx.abort.get_or_insert(gab);
    } else {
        ctx.b.terminate_loop_branch(
            d.dispatch_hdr,
            d.dispatch_merge,
            d.dispatch_cont,
            None,
            Some(d.dispatch_switch),
        );
    }
    ctx.b.terminate_branch(ctx.cur, d.dispatch_hdr);

    let st_val = ctx
        .b
        .emit_res(d.dispatch_switch, op::LOAD, u32_ty, &[d.state_var]);
    let cases: Vec<(u32, BlockId)> = cfg
        .rpo_order
        .iter()
        .filter_map(|&u| cfg.ir_block(u).map(|blk| (u as u32, blk)))
        .collect();
    let default_blk = ctx.b.new_block();
    ctx.b.terminate_branch(default_blk, d.dispatch_merge);
    ctx.b.terminate_switch(
        d.dispatch_switch,
        st_val,
        default_blk,
        &cases,
        d.switch_merge,
    );
    ctx.b.terminate_branch(d.switch_merge, d.dispatch_cont);
    ctx.b.terminate_branch(d.dispatch_cont, d.dispatch_hdr);
    ctx.b.terminate_return(d.dispatch_merge);
}

pub(super) fn emit_loop_header_guard(ctx: &mut LowerCtx<'_>, cfg: &CfgPlan, ir_b: usize) {
    if let Some(d) = cfg.dispatch.as_ref() {
        let Some(&(counter_var, abort_blk)) = d.loop_counters.get(&ir_b) else {
            return;
        };
        let hdr = ctx.cur();
        let u32_ty = ctx.b.ty_u32();
        let bool_ty = ctx.b.ty_bool();
        let c1 = ctx.b.const_u32(1);
        let cnt = ctx.b.emit_res(hdr, op::LOAD, u32_ty, &[counter_var]);
        let next = ctx.b.emit_res(hdr, op::I_ADD, u32_ty, &[cnt, c1]);
        ctx.b.emit(hdr, op::STORE, &[counter_var, next]);
        let limit = stage_loop_limit(ctx);
        let limit_c = ctx.b.const_u32(limit);
        let ok = ctx
            .b
            .emit_res(hdr, op::U_LESS_THAN, bool_ty, &[cnt, limit_c]);
        let body_blk = ctx.b.new_block();
        ctx.b
            .terminate_selection(hdr, ok, body_blk, abort_blk, body_blk);
        if !ctx.b.block_is_terminated(abort_blk) {
            if loop_report() {
                let offset = ctx.p.blocks[ir_b].offset as u32;
                emit_loop_report_store(ctx, abort_blk, by_hash::current_hash(), offset);
            }
            if ctx.native.stage == HwStage::Ps {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(abort_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.b.terminate_return(abort_blk);
        }
        ctx.abort.get_or_insert(abort_blk);
        ctx.set_cur(body_blk);
        return;
    }
    let Some(lp) = cfg.loops.get(&ir_b) else {
        return;
    };
    let hdr = ctx.cur();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);

    ctx.b.emit(ctx.entry, op::STORE, &[lp.counter_var, c0]);

    let guard_blk = ctx.b.new_block();
    ctx.b.terminate_loop_branch(
        hdr,
        lp.merge_block,
        lp.latch_block,
        None,
        Some(guard_blk),
    );

    let cnt = ctx.b.emit_res(guard_blk, op::LOAD, u32_ty, &[lp.counter_var]);
    let next = ctx.b.emit_res(guard_blk, op::I_ADD, u32_ty, &[cnt, c1]);
    ctx.b.emit(guard_blk, op::STORE, &[lp.counter_var, next]);

    let limit = stage_loop_limit(ctx);
    let limit_c = ctx.b.const_u32(limit);
    let ok = ctx
        .b
        .emit_res(guard_blk, op::U_LESS_THAN, bool_ty, &[cnt, limit_c]);

    let body_blk = ctx.b.new_block();
    let abort_blk = lp.abort_block;
    ctx.b
        .terminate_selection(guard_blk, ok, body_blk, abort_blk, body_blk);

    if !ctx.b.block_is_terminated(abort_blk) {
        if loop_report() {
            let offset = ctx.p.blocks[ir_b].offset as u32;
            emit_loop_report_store(ctx, abort_blk, by_hash::current_hash(), offset);
        }
        if ctx.native.stage == HwStage::Ps {
            ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
            ctx.b.emit(abort_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
        }
        ctx.b.terminate_return(abort_blk);
    }
    ctx.abort.get_or_insert(abort_blk);
    ctx.set_cur(body_blk);
}

fn materialize_branch_arm(
    ctx: &mut LowerCtx<'_>,
    cfg: &CfgPlan,
    ir_b: usize,
    target_ir: usize,
    step: EdgeStep,
    force_block: bool,
    sm_edges: &mut Vec<DispatchEdge>,
) -> BlockId {
    let needs_phi = cfg.demoted_phi_blocks.contains(&target_ir);
    if !force_block
        && !needs_phi
        && step.set_var.is_none()
        && step.reset_loop_counter.is_none()
    {
        return step.target;
    }
    let eb = ctx.b.new_block();
    if let Some(cv) = step.reset_loop_counter {
        let c0 = ctx.b.const_u32(0);
        ctx.b.emit(eb, op::STORE, &[cv, c0]);
    }
    if let Some((var, code)) = step.set_var {
        let c = ctx.b.const_u32(code);
        ctx.b.emit(eb, op::STORE, &[var, c]);
    }
    if needs_phi {
        sm_edges.push(DispatchEdge {
            edge_block: eb,
            from_ir: ir_b,
            to_ir: target_ir,
            next_block: step.target,
        });
    } else {
        ctx.b.terminate_branch(eb, step.target);
    }
    eb
}

pub(super) fn emit_block_exit(
    ctx: &mut LowerCtx<'_>,
    cfg: &CfgPlan,
    ir_b: usize,
    sm_edges: &mut Vec<DispatchEdge>,
) -> Result<(), &'static str> {
    if ctx.b.block_is_terminated(ctx.cur) {
        ctx.tail_map[ir_b] = Some(ctx.cur);
        return Ok(());
    }

    if let Some(d) = cfg.dispatch.as_ref() {
        return emit_dispatch_exit(ctx, cfg, d, ir_b, sm_edges);
    }

    match ctx.st.exits[ir_b] {
        LaneExit::Jump(target) => {
            let step = cfg.jump_edges[&ir_b];
            ctx.tail_map[ir_b] = Some(ctx.cur);
            if let Some(cv) = step.reset_loop_counter {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(ctx.cur, op::STORE, &[cv, c0]);
            }
            if let Some((var, code)) = step.set_var {
                let c = ctx.b.const_u32(code);
                ctx.b.emit(ctx.cur, op::STORE, &[var, c]);
            }
            if cfg.demoted_phi_blocks.contains(&target) {
                sm_edges.push(DispatchEdge {
                    edge_block: ctx.cur,
                    from_ir: ir_b,
                    to_ir: target,
                    next_block: step.target,
                });
            } else {
                ctx.b.terminate_branch(ctx.cur, step.target);
            }
            Ok(())
        }
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } => {
            if taken == not_taken {
                let step = cfg.jump_edges[&ir_b];
                ctx.tail_map[ir_b] = Some(ctx.cur);
                if let Some(cv) = step.reset_loop_counter {
                    let c0 = ctx.b.const_u32(0);
                    ctx.b.emit(ctx.cur, op::STORE, &[cv, c0]);
                }
                if let Some((var, code)) = step.set_var {
                    let c = ctx.b.const_u32(code);
                    ctx.b.emit(ctx.cur, op::STORE, &[var, c]);
                }
                if cfg.demoted_phi_blocks.contains(&taken) {
                    sm_edges.push(DispatchEdge {
                        edge_block: ctx.cur,
                        from_ir: ir_b,
                        to_ir: taken,
                        next_block: step.target,
                    });
                } else {
                    ctx.b.terminate_branch(ctx.cur, step.target);
                }
                return Ok(());
            }

            let cond = if ctx.st.wide.contains(&ir_b) {
                emit_wide_branch_cond(ctx, ir_b, when)?
            } else {
                ctx.eval_bool(when)
            };

            ctx.tail_map[ir_b] = Some(ctx.cur);
            let sel = cfg.selection_merges[&ir_b];
            let t_blk = materialize_branch_arm(
                ctx,
                cfg,
                ir_b,
                taken,
                sel.true_edge,
                sel.both_loop_escape,
                sm_edges,
            );
            let f_blk = materialize_branch_arm(
                ctx,
                cfg,
                ir_b,
                not_taken,
                sel.false_edge,
                sel.both_loop_escape,
                sm_edges,
            );
            if t_blk == f_blk {
                ctx.b.terminate_branch(ctx.cur, t_blk);
            } else {
                ctx.b
                    .terminate_selection(ctx.cur, cond, t_blk, f_blk, sel.merge_block);
            }
            Ok(())
        }
        LaneExit::End => {
            if ctx.native.stage == HwStage::Ps && !ctx.exported[ir_b] && !has_done_export(ctx, ir_b)
            {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(ctx.cur, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.tail_map[ir_b] = Some(ctx.cur);
            ctx.b.terminate_return(ctx.cur);
            Ok(())
        }
        LaneExit::Indirect => Err("an indirect jump"),
    }
}

pub(super) fn linearize_rpo(b: &SpvBuilder, entry: BlockId) -> Vec<BlockId> {
    let mut seen = HashSet::new();
    let mut post = Vec::new();
    let mut stack: Vec<(BlockId, Vec<BlockId>, usize)> = Vec::new();
    let children_of = |blk: BlockId| -> Vec<BlockId> {
        let mut out = Vec::new();
        if let Some((merge, cont)) = b.block_merge_targets(blk) {
            out.push(merge);
            if let Some(c) = cont {
                out.push(c);
            }
        }
        for &s in b.block_successors(blk) {
            if !out.contains(&s) {
                out.push(s);
            }
        }
        out
    };
    seen.insert(entry);
    stack.push((entry, children_of(entry), 0));
    while let Some((blk, children, idx)) = stack.last_mut() {
        if *idx < children.len() {
            let next = children[*idx];
            *idx += 1;
            if seen.insert(next) {
                stack.push((next, children_of(next), 0));
            }
        } else {
            post.push(*blk);
            stack.pop();
        }
    }
    post.reverse();
    post
}

fn compute_rpo_and_graph(
    exits: &[LaneExit],
) -> (Vec<usize>, Vec<usize>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = exits.len();
    let mut succs = vec![Vec::new(); n];
    for (u, exit) in exits.iter().enumerate() {
        match *exit {
            LaneExit::Jump(t) => succs[u].push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                succs[u].push(taken);
                if not_taken != taken {
                    succs[u].push(not_taken);
                }
            }
            LaneExit::End | LaneExit::Indirect => {}
        }
    }

    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((u, idx)) = stack.last_mut() {
        if *idx < succs[*u].len() {
            let next = succs[*u][*idx];
            *idx += 1;
            if !seen[next] {
                seen[next] = true;
                stack.push((next, 0));
            }
        } else {
            post.push(*u);
            stack.pop();
        }
    }
    post.reverse();

    let mut rpo_pos = vec![usize::MAX; n];
    for (i, &u) in post.iter().enumerate() {
        rpo_pos[u] = i;
    }

    let mut preds = vec![Vec::new(); n];
    for &u in &post {
        for &s in &succs[u] {
            if rpo_pos[s] != usize::MAX {
                preds[s].push(u);
            }
        }
    }

    (post, rpo_pos, succs, preds)
}

fn compute_dominators(
    n: usize,
    rpo_order: &[usize],
    rpo_pos: &[usize],
    preds: &[Vec<usize>],
) -> Vec<Option<usize>> {
    let mut idom = vec![None; n];
    if rpo_order.is_empty() {
        return idom;
    }
    idom[rpo_order[0]] = Some(rpo_order[0]);
    let mut changed = true;
    while changed {
        changed = false;
        for &u in &rpo_order[1..] {
            let mut new_idom = None;
            for &p in &preds[u] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect_dom(&idom, rpo_pos, p, cur),
                });
            }
            if new_idom.is_some() && idom[u] != new_idom {
                idom[u] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

fn compute_post_dominators(
    n: usize,
    rpo_order: &[usize],
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
) -> Vec<Option<usize>> {
    let vexit = n;
    let total = n + 1;
    let mut rev_succs = vec![Vec::new(); total];
    for &u in rpo_order {
        if succs[u].is_empty() {
            rev_succs[vexit].push(u);
        }
        for &p in &preds[u] {
            rev_succs[u].push(p);
        }
    }

    let mut seen = vec![false; total];
    let mut rev_post = Vec::with_capacity(total);
    let mut stack = vec![(vexit, 0usize)];
    seen[vexit] = true;
    while let Some((u, idx)) = stack.last_mut() {
        if *idx < rev_succs[*u].len() {
            let next = rev_succs[*u][*idx];
            *idx += 1;
            if !seen[next] {
                seen[next] = true;
                stack.push((next, 0));
            }
        } else {
            rev_post.push(*u);
            stack.pop();
        }
    }
    rev_post.reverse();

    let mut rev_pos = vec![usize::MAX; total];
    for (i, &u) in rev_post.iter().enumerate() {
        rev_pos[u] = i;
    }

    let mut rev_preds = vec![Vec::new(); total];
    for &u in &rev_post {
        for &s in &rev_succs[u] {
            if rev_pos[s] != usize::MAX {
                rev_preds[s].push(u);
            }
        }
    }

    let mut ipdom_all = vec![None; total];
    ipdom_all[vexit] = Some(vexit);
    let mut changed = true;
    while changed {
        changed = false;
        for &u in &rev_post[1..] {
            let mut new_ipdom = None;
            for &p in &rev_preds[u] {
                if ipdom_all[p].is_none() {
                    continue;
                }
                new_ipdom = Some(match new_ipdom {
                    None => p,
                    Some(cur) => intersect_dom(&ipdom_all, &rev_pos, p, cur),
                });
            }
            if new_ipdom.is_some() && ipdom_all[u] != new_ipdom {
                ipdom_all[u] = new_ipdom;
                changed = true;
            }
        }
    }

    ipdom_all[..n]
        .iter()
        .map(|&d| d.filter(|&x| x != vexit))
        .collect()
}

fn intersect_dom(idom: &[Option<usize>], pos: &[usize], mut a: usize, mut b: usize) -> usize {
    while a != b {
        while pos[a] > pos[b] {
            a = idom[a].expect("processed dominator");
        }
        while pos[b] > pos[a] {
            b = idom[b].expect("processed dominator");
        }
    }
    a
}

fn dominates_with(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    if a == b {
        return idom.get(a).copied().flatten().is_some();
    }
    while let Some(p) = idom.get(b).copied().flatten() {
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

fn stage_loop_limit(ctx: &LowerCtx<'_>) -> u32 {
    match loop_limit() {
        LOOP_LIMIT if ctx.native.stage == HwStage::Ps => 1 << 7,
        LOOP_LIMIT if ctx.mesh_info.is_some() || ctx.threads.is_none() => 1 << 8,
        LOOP_LIMIT => 1 << 12,
        named => named,
    }
}

fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

fn emit_loop_report_store(ctx: &mut LowerCtx<'_>, block: BlockId, hash: u64, offset: u32) {
    let (entry, dwords) = loop_report_entry(hash, offset);
    let u32_ty = ctx.b.ty_u32();
    let rarr = ctx.b.ty(TypeKey::RuntimeArray {
        elem: u32_ty,
        stride: Some(4),
    });
    let blk_ty = ctx.b.ty(TypeKey::Struct {
        fields: vec![rarr],
        block: true,
        offsets: vec![0],
    });
    let buf_var = ctx.set0_var(BIND_STORAGE_BUFFER, blk_ty, storage::STORAGE_BUFFER, false);
    let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
    let slot_c = ctx.b.const_u32(loop_report_slot());
    let c0 = ctx.b.const_u32(0);
    for (k, &val) in dwords.iter().enumerate() {
        let idx_c = ctx.b.const_u32(entry * 4 + k as u32);
        let ptr = ctx.b.emit_res(
            block,
            op::ACCESS_CHAIN,
            ptr_u32,
            &[buf_var, slot_c, c0, idx_c],
        );
        let val_c = ctx.b.const_u32(val);
        ctx.b.emit(block, op::STORE, &[ptr, val_c]);
    }
    ctx.writes_uavs = true;
}

fn has_done_export(ctx: &LowerCtx<'_>, ir_b: usize) -> bool {
    (0..ctx.p.blocks[ir_b].insts.len()).any(|i| ctx.exports.get(&(ir_b, i)).is_some_and(|e| e.done))
}

fn emit_wide_branch_cond(
    ctx: &mut LowerCtx<'_>,
    ir_b: usize,
    when: Bool,
) -> Result<SpvId, &'static str> {
    let any = ctx
        .st
        .wave_any
        .get(ir_b)
        .copied()
        .flatten()
        .ok_or("a wave-wide branch on a scalar condition")?;
    if let Some((_, false, all_lanes)) = ctx.exchange.as_ref()
        && !all_lanes.get(ir_b).copied().unwrap_or(true)
    {
        crate::emit::lower::need(ir_b);
        return Err("a wave-wide branch where not every lane runs");
    }
    let mine = ctx.eval_bool(when);
    Ok(super::lower_wave::lower_wide_branch_cond(
        ctx, ctx.cur, mine, any,
    ))
}

fn emit_dispatch_exit(
    ctx: &mut LowerCtx<'_>,
    cfg: &CfgPlan,
    d: &DispatchPlan,
    ir_b: usize,
    sm_edges: &mut Vec<DispatchEdge>,
) -> Result<(), &'static str> {
    match ctx.st.exits[ir_b] {
        LaneExit::Jump(target) => {
            ctx.tail_map[ir_b] = Some(ctx.cur);
            let edge_blk = ctx.b.new_block();
            ctx.b.terminate_branch(ctx.cur, edge_blk);
            if let Some(&(cv, _)) = d.loop_counters.get(&target)
                && !cfg.dominates(target, ir_b)
            {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(edge_blk, op::STORE, &[cv, c0]);
            }
            sm_edges.push(DispatchEdge {
                edge_block: edge_blk,
                from_ir: ir_b,
                to_ir: target,
                next_block: d.switch_merge,
            });
            Ok(())
        }
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } => {
            if taken == not_taken {
                ctx.tail_map[ir_b] = Some(ctx.cur);
                let edge_blk = ctx.b.new_block();
                ctx.b.terminate_branch(ctx.cur, edge_blk);
                if let Some(&(cv, _)) = d.loop_counters.get(&taken)
                    && !cfg.dominates(taken, ir_b)
                {
                    let c0 = ctx.b.const_u32(0);
                    ctx.b.emit(edge_blk, op::STORE, &[cv, c0]);
                }
                sm_edges.push(DispatchEdge {
                    edge_block: edge_blk,
                    from_ir: ir_b,
                    to_ir: taken,
                    next_block: d.switch_merge,
                });
                return Ok(());
            }
            let cond = if ctx.st.wide.contains(&ir_b) {
                emit_wide_branch_cond(ctx, ir_b, when)?
            } else {
                ctx.eval_bool(when)
            };
            ctx.tail_map[ir_b] = Some(ctx.cur);
            let then_edge = ctx.b.new_block();
            let else_edge = ctx.b.new_block();
            let br_merge = ctx.b.new_block();
            ctx.b
                .terminate_selection(ctx.cur, cond, then_edge, else_edge, br_merge);
            ctx.b.terminate_branch(br_merge, d.switch_merge);
            if let Some(&(cv, _)) = d.loop_counters.get(&taken)
                && !cfg.dominates(taken, ir_b)
            {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(then_edge, op::STORE, &[cv, c0]);
            }
            if let Some(&(cv, _)) = d.loop_counters.get(&not_taken)
                && !cfg.dominates(not_taken, ir_b)
            {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(else_edge, op::STORE, &[cv, c0]);
            }
            sm_edges.push(DispatchEdge {
                edge_block: then_edge,
                from_ir: ir_b,
                to_ir: taken,
                next_block: br_merge,
            });
            sm_edges.push(DispatchEdge {
                edge_block: else_edge,
                from_ir: ir_b,
                to_ir: not_taken,
                next_block: br_merge,
            });
            Ok(())
        }
        LaneExit::End => {
            if ctx.native.stage == HwStage::Ps && !ctx.exported[ir_b] && !has_done_export(ctx, ir_b)
            {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(ctx.cur, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.tail_map[ir_b] = Some(ctx.cur);
            ctx.b.terminate_return(ctx.cur);
            Ok(())
        }
        LaneExit::Indirect => Err("an indirect jump"),
    }
}

fn has_irreducible_cycle(
    n: usize,
    rpo_order: &[usize],
    succs: &[Vec<usize>],
    idom: &[Option<usize>],
) -> bool {
    let Some(&start) = rpo_order.first() else {
        return false;
    };
    let mut state = vec![0u8; n];
    let mut stack = vec![(start, 0usize)];
    state[start] = 1;
    while let Some((u, idx)) = stack.last_mut() {
        if *idx < succs[*u].len() {
            let s = succs[*u][*idx];
            *idx += 1;
            if state[s] == 0 {
                state[s] = 1;
                stack.push((s, 0));
            } else if state[s] == 1 && !dominates_with(idom, s, *u) {
                return true;
            }
        } else {
            state[*u] = 2;
            stack.pop();
        }
    }
    false
}
