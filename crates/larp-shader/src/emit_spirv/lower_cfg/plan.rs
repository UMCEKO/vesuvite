use super::*;
use crate::ir::Program;

#[allow(dead_code)]
impl CfgPlan {
    pub(in crate::emit_spirv) fn ir_block(&self, ir_b: usize) -> Option<BlockId> {
        self.block_map.get(ir_b).copied().flatten()
    }

    pub(in crate::emit_spirv) fn dominates(&self, a: usize, b: usize) -> bool {
        dominates_with(&self.idom, a, b)
    }

    pub(in crate::emit_spirv) fn is_loop_header(&self, ir_b: usize) -> bool {
        self.loops.contains_key(&ir_b)
    }

    pub(in crate::emit_spirv) fn is_back_edge(&self, from: usize, to: usize) -> bool {
        self.loops.contains_key(&to) && self.dominates(to, from)
    }

    pub(in crate::emit_spirv) fn resolve_edge_target(&self, from: usize, to: usize) -> BlockId {
        if let Some(lp) = self.loops.get(&to)
            && self.dominates(to, from)
        {
            return lp.latch_block;
        }
        self.block_map[to].expect("reachable target block")
    }
}

pub(in crate::emit_spirv) type Passes<'a> = &'a dyn Fn(usize, &dyn Fn(usize) -> bool) -> Option<u32>;

pub(in crate::emit_spirv) fn analyze_cfg(st: &Structured, p: &Program, b: &mut SpvBuilder) -> CfgPlan {
    let counted = crate::emit::Counted::new(p);
    analyze_exits(&st.exits, b, &|header, back| counted.passes(header, back))
}

pub(in crate::emit_spirv) fn analyze_exits(exits: &[LaneExit], b: &mut SpvBuilder, passes: Passes<'_>) -> CfgPlan {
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

    let mut counted: HashMap<usize, u32> = HashMap::new();
    for &h in &rpo_order {
        if latches_by_header.get(&h).is_none_or(|l| l.len() != 1) {
            continue;
        }
        let back = |q: usize| block_map[q].is_some() && rpo_pos[h] <= rpo_pos[q];
        if let Some(n) = passes(h, &back) {
            counted.insert(h, n);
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
            if latches_by_header.contains_key(&h) && !counted.contains_key(&h) {
                let cv = b.add_local_var(ptr_func_u32);
                let ab = b.new_block();
                loop_counters.insert(h, (cv, ab));
            }
        }
        let global_counter = Some((b.add_local_var(ptr_func_u32), b.new_block()));
        let counted_scale = dispatch_counted_scale(&counted, &raw_bodies);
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
                counted_scale,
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
        let guard = if counted.contains_key(&h) {
            None
        } else {
            Some(LoopGuard {
                abort_block: b.new_block(),
                counter_var: b.add_local_var(ptr_func_u32),
            })
        };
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
                guard,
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

fn dispatch_counted_scale(
    counted: &HashMap<usize, u32>,
    raw_bodies: &HashMap<usize, HashSet<usize>>,
) -> u32 {
    if counted.is_empty() {
        return 1;
    }
    let mut order: Vec<usize> = counted.keys().copied().collect();
    order.sort_by_key(|h| (raw_bodies.get(h).map_or(0, HashSet::len), *h));
    let mut child_sum: HashMap<usize, u32> = HashMap::new();
    let mut top_sum = 0u32;
    for h in order {
        let own = counted[&h].saturating_mul(child_sum.get(&h).copied().unwrap_or(0).max(1));
        let parent = counted
            .keys()
            .copied()
            .filter(|&oh| oh != h && raw_bodies.get(&oh).is_some_and(|b| b.contains(&h)))
            .min_by_key(|oh| (raw_bodies.get(oh).map_or(usize::MAX, HashSet::len), *oh));
        match parent {
            Some(p) => {
                let entry = child_sum.entry(p).or_insert(0);
                *entry = entry.saturating_add(own);
            }
            None => top_sum = top_sum.saturating_add(own),
        }
    }
    top_sum.max(1)
}
