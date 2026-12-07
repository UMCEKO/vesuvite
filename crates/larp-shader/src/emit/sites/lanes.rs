use super::*;

impl<'a> Lanes<'a> {
    /// The conditions of `st`, the structurised `p`, with the compares of the per-lane
    /// resource loops that resource tracking proved (`res`) true in every lane: so
    /// `lower.rs` `valu` emits them, and each lane that enters such a loop runs its body once
    /// and leaves (its retry mask is empty).
    pub(super) fn new(p: &'a Program, st: &Structured, res: Option<&crate::resource::Resources>) -> Result<Self, String> {
        let mut b = st.bools.clone();
        let mut proven = Vec::new();
        let mut own = HashSet::new();
        if let Some(res) = res {
            own.extend(res.waterfall.reads.iter().copied());
            for &(blk, i) in &res.waterfall.compares {
                let inst = &p.blocks[blk].insts[i];
                // (the lane atom of a compare names the low dword of the mask it writes)
                let mask = if inst.name().starts_with("v_cmpx") {
                    inst.write(Reg::S(EXEC))
                } else {
                    inst.writes.iter().find(|w| matches!(w.0, Reg::S(_))).map(|w| w.1)
                };
                if let Some(var) = mask.and_then(|v| b.var(Atom::Lane(v))) {
                    proven.push(var);
                }
            }
        }
        let lowered = |b: &mut Bools, x: Bool| proven.iter().fold(x, |x, &v| b.compose(x, v, Bool::TRUE));
        let guards = st
            .guards
            .iter()
            .map(|block| block.iter().map(|g| g.map(|g| lowered(&mut b, g))).collect())
            .collect();
        let reach = st.reach.iter().map(|&r| lowered(&mut b, r)).collect();
        let when = st
            .exits
            .iter()
            .map(|e| match *e {
                crate::structure::LaneExit::Branch { when, .. } => Some(lowered(&mut b, when)),
                _ => None,
            })
            .collect();
        let n = p.blocks.len();
        let mut defs = HashMap::new();
        for (blk, block) in p.blocks.iter().enumerate() {
            defs.extend(block.phis.iter().map(|ph| (ph.value, blk)));
            defs.extend(block.insts.iter().flat_map(|i| i.writes.iter()).map(|w| (w.1, blk)));
        }
        // (in the order of the joins' values: the same conditions from run to run)
        let mut masks: Vec<(&Value, &Vec<Bool>)> = st.phi_masks.iter().collect();
        masks.sort_unstable_by_key(|m| *m.0);
        let mut joins = vec![Vec::new(); n];
        for (id, brought) in masks {
            if let (Some(&blk), Some(var)) = (defs.get(id), b.var(Atom::Phi(*id))) {
                let brought = brought.iter().map(|&m| lowered(&mut b, m)).collect();
                joins[blk].push((var, brought));
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; n];
        for (i, &blk) in order.iter().enumerate() {
            index[blk] = i;
        }
        let mut incoming = vec![Vec::new(); n];
        for (q, block) in p.blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((q, k == 0));
            }
        }
        // Natural loops: each back edge's header with the blocks that reach the edge's
        // source without passing the header (the graph is reducible: `structure`).
        let mut loops: HashMap<usize, Vec<bool>> = HashMap::new();
        for &q in &order {
            for s in p.blocks[q].exit.successors() {
                if index[s] > index[q] {
                    continue;
                }
                let set = loops.entry(s).or_insert_with(|| vec![false; order.len()]);
                set[index[s]] = true;
                let mut work = vec![q];
                while let Some(x) = work.pop() {
                    if index[x] == usize::MAX || std::mem::replace(&mut set[index[x]], true) {
                        continue;
                    }
                    work.extend(p.blocks[x].preds.iter().copied());
                }
            }
        }
        let within = (0..n)
            .map(|blk| {
                let mut hs: Vec<usize> =
                    loops.iter().filter(|(_, set)| index[blk] != usize::MAX && set[index[blk]]).map(|(&h, _)| h).collect();
                hs.sort_unstable();
                hs
            })
            .collect();
        if b.overflowed() {
            return Err("lane conditions too large".into());
        }
        Ok(Lanes {
            p,
            b,
            index,
            incoming,
            loops,
            within,
            joins,
            guards,
            reach,
            when,
            defs,
            own,
            walk_of: vec![None; n],
            walk_sets: Vec::new(),
        })
    }

    /// The sites' walks (each the blocks of one).
    pub(super) fn set_walks(&mut self, walks: &[Vec<bool>]) {
        let reached = self.index.iter().filter(|&&i| i != usize::MAX).count();
        self.walk_sets = walks
            .iter()
            .map(|w| {
                let mut set = vec![false; reached];
                for (blk, _) in w.iter().enumerate().filter(|(_, x)| **x) {
                    if self.index[blk] != usize::MAX {
                        set[self.index[blk]] = true;
                    }
                }
                set
            })
            .collect();
        for (k, w) in walks.iter().enumerate() {
            for (blk, _) in w.iter().enumerate().filter(|(_, x)| **x) {
                self.walk_of[blk] = Some(k);
            }
        }
        // Which lanes reach code kept outside the walks is said of the program as it is, in
        // part by the walks' conditions, which the substitution takes away: what is left
        // holds for any value of them (a block's reach only ever says which lanes may run it).
        for blk in 0..self.reach.len() {
            if self.walk_of[blk].is_none() {
                self.reach[blk] = self.forget_walks(self.reach[blk]);
            }
        }
    }

    /// `c` with the atoms born in any walk forgotten.
    pub(super) fn forget_walks(&mut self, c: Bool) -> Bool {
        if c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let walks = &self.walk_sets;
        self.b.forget_where(c, &|i| walks.iter().any(|w| w.get(i).copied().unwrap_or(false)))
    }

    pub(super) fn or(&mut self, a: Bool, c: Bool) -> Bool {
        self.b.or(a, c)
    }

    pub(super) fn and(&mut self, a: Bool, c: Bool) -> Bool {
        self.b.and(a, c)
    }

    pub(super) fn not(&mut self, a: Bool) -> Bool {
        self.b.not(a)
    }

    /// What holds in a lane that leaves block `q` over its taken edge (`taken`) or the other.
    pub(super) fn edge(&mut self, q: usize, taken: bool) -> Bool {
        match (self.when[q], self.p.blocks[q].exit) {
            (Some(w), Exit::Branch { taken: t, not_taken: nt }) if t != nt => {
                if taken {
                    w
                } else {
                    self.b.not(w)
                }
            }
            _ => Bool::TRUE,
        }
    }

    /// `c` with the atoms born in the loops of `headers` forgotten.
    pub(super) fn forget_loops(&mut self, c: Bool, headers: &[usize]) -> Bool {
        if headers.is_empty() || c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let loops = &self.loops;
        let inside = |h: &usize, i: usize| loops.get(h).is_some_and(|set| set.get(i).copied().unwrap_or(false));
        self.b.forget_where(c, &|i| headers.iter().any(|h| inside(h, i)))
    }

    /// `c` with the atoms born in site `k`'s walk, and in the loops of `headers`, forgotten.
    pub(super) fn forget_walk(&mut self, c: Bool, k: usize, headers: &[usize]) -> Bool {
        if c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let (loops, walk) = (&self.loops, &self.walk_sets[k]);
        let inside = |h: &usize, i: usize| loops.get(h).is_some_and(|set| set.get(i).copied().unwrap_or(false));
        self.b.forget_where(c, &|i| walk.get(i).copied().unwrap_or(false) || headers.iter().any(|h| inside(h, i)))
    }

    /// The headers of the loops holding `from` or `also` and not `to`.
    pub(super) fn left(&self, from: usize, also: Option<usize>, to: usize) -> Vec<usize> {
        let mut hs: Vec<usize> = self.within[from].iter().chain(also.map_or(&[][..], |d| &self.within[d][..])).copied().collect();
        hs.retain(|h| !self.within[to].contains(h));
        hs.sort_unstable();
        hs.dedup();
        hs
    }

    /// Backwards over the edge into block `s` from its `n`-th predecessor: of the lanes at
    /// that predecessor's end, those that go to `s` and for which `c` then holds at `s`.
    pub(super) fn carry_back(&mut self, c: Bool, s: usize, n: usize) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        let c = if self.index[s] <= self.index[q] {
            // back to the previous pass
            self.forget_loops(c, &[s])
        } else {
            // A mask joined at `s` is, in a lane that comes from `q`, the one `q` brings.
            let mut c = c;
            for k in 0..self.joins[s].len() {
                let (var, f) = (self.joins[s][k].0, self.joins[s][k].1[n]);
                c = self.b.compose(c, var, f);
            }
            // into a loop's first pass from before it
            if self.loops.contains_key(&s) { self.forget_loops(c, &[s]) } else { c }
        };
        let e = self.edge(q, taken);
        self.b.and(c, e)
    }

    /// Forwards over the same edge: of the lanes at the predecessor's end in which `c` holds
    /// (about a value defined in block `d`), those that arrive at `s` over it.
    pub(super) fn carry_fwd(&mut self, c: Bool, s: usize, n: usize, d: Option<usize>) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        // Out of a walk, which the query replaces: what the walk's code says is gone.
        if let Some(k) = self.walk_of[q].filter(|&k| self.walk_of[s] != Some(k)) {
            let out = self.left(q, d, s);
            return self.forget_walk(c, k, &out);
        }
        let e = self.edge(q, taken);
        let c = self.b.and(c, e);
        let reach = self.reach[q];
        let c = self.b.and(c, reach);
        if self.index[s] <= self.index[q] {
            // into the next pass
            return self.forget_loops(c, &[s]);
        }
        let out = self.left(q, d, s);
        let mut c = self.forget_loops(c, &out);
        for k in 0..self.joins[s].len() {
            let (var, f) = (self.joins[s][k].0, self.joins[s][k].1[n]);
            let differ = self.b.xor(var, f);
            let same = self.b.not(differ);
            c = self.b.and(c, same);
        }
        c
    }

    /// `c`, which says in which lanes value `v` is so, where block `u` reads `v`: out of the
    /// loops holding its definition and not `u`.
    pub(super) fn at_use(&mut self, c: Bool, v: Value, u: usize) -> Bool {
        match self.defs.get(&v) {
            Some(&d) if c != Bool::FALSE => {
                let out = self.left(d, None, u);
                self.forget_loops(c, &out)
            }
            _ => c,
        }
    }

    /// Whether some lane can run instruction `i` of block `blk` with `c` holding.
    pub(super) fn runs(&mut self, blk: usize, i: usize, c: Bool) -> bool {
        if c == Bool::FALSE {
            return false;
        }
        let mut all = vec![(self.reach[blk], true), (c, true)];
        all.extend(self.guards[blk][i].map(|g| (g, true)));
        self.b.meet(&all)
    }

    /// The lanes in which what `inst` writes to `r` (block `blk`, index `i`) carries what
    /// `of` follows, where its new value carries it in `new`: a vector write under a guard is
    /// a choice per lane, the new value in the guard's lanes and the old one in the others;
    /// a write that keeps part of the old value or adds into it ([`old_reads`]) carries the
    /// old value in every lane. Only lanes that reach the block hold what it writes.
    pub(super) fn written(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, i: usize, r: Reg, new: Bool) -> Bool {
        let old = |s: &mut Self| match inst.read(r).and_then(|v| of.get(&v).map(|&c| (v, c))) {
            Some((v, c)) => s.at_use(c, v, blk),
            None => Bool::FALSE,
        };
        let c = match self.guards[blk][i] {
            _ if old_reads(inst).contains(&r) => {
                let old = old(self);
                self.b.or(new, old)
            }
            Some(g) if matches!(r, Reg::V(_)) => {
                let old = old(self);
                let ran = self.b.and(g, new);
                let ng = self.b.not(g);
                let kept = self.b.and(ng, old);
                self.b.or(ran, kept)
            }
            _ => new,
        };
        let reach = self.reach[blk];
        self.b.and(c, reach)
    }

    /// The lanes in which the registers `data` that `inst` (in block `blk`) reads carry what
    /// `of` follows. An instruction that reads other lanes' registers carries it in every
    /// lane if any lane's does.
    pub(super) fn sources(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, data: &[Reg]) -> Bool {
        let mut c = Bool::FALSE;
        for &(r, v) in &inst.reads {
            if let Some(&x) = of.get(&v).filter(|_| data.contains(&r)) {
                let x = self.at_use(x, v, blk);
                c = self.b.or(c, x);
            }
        }
        if c != Bool::FALSE && other_lanes(inst, &self.own) { Bool::TRUE } else { c }
    }

    /// The registers among `operands` through which `inst` (in block `blk`) reads a value
    /// `of` gives, each with the lanes in which it does: the lanes `of` gives where `inst`
    /// reads its own lane's register, every lane where it reads other lanes' (a read
    /// across lanes is a read in any lane).
    pub(super) fn used(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, operands: &[Reg]) -> Vec<(Reg, Bool)> {
        let anywhere = other_lanes(inst, &self.own);
        let mut out = Vec::new();
        for &(r, v) in inst.reads.iter().filter(|(r, _)| operands.contains(r)) {
            if let Some(&c) = of.get(&v).filter(|&&c| c != Bool::FALSE) {
                out.push((r, if anywhere { Bool::TRUE } else { self.at_use(c, v, blk) }));
            }
        }
        out
    }

    /// The lanes in which phi `ph` of block `blk` carries what `of` follows.
    pub(super) fn phi(&mut self, of: &HashMap<Value, Bool>, blk: usize, ph: &crate::ir::Phi) -> Bool {
        let mut c = Bool::FALSE;
        for (n, a) in ph.args.iter().enumerate() {
            if let Some(&x) = of.get(a) {
                let d = self.defs.get(a).copied();
                let x = self.carry_fwd(x, blk, n, d);
                c = self.b.or(c, x);
            }
        }
        c
    }
}

/// Whether `inst` reads other lanes' registers: a cross-lane read (`v_readlane`, a first-lane
/// read other than a proven per-lane resource loop's, which the lowering makes the lane's
/// own), DPP, a lane permute.
pub(super) fn other_lanes(inst: &Inst, own: &HashSet<Value>) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.starts_with("v_readlane")
                || name.starts_with("v_permlane")
                || name.starts_with("v_readfirstlane") && !inst.writes.iter().any(|w| own.contains(&w.1))
        }
        Fields::Ds { .. } => matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"),
        _ => false,
    }
}

/// `of` with the lanes `c` added to value `v`'s; whether that changed it.
pub(super) fn raise(lanes: &mut Lanes, of: &mut HashMap<Value, Bool>, v: Value, c: Bool) -> bool {
    if c == Bool::FALSE {
        return false;
    }
    let old = of.get(&v).copied().unwrap_or(Bool::FALSE);
    let new = lanes.or(old, c);
    if new == old {
        return false;
    }
    of.insert(v, new);
    true
}

/// `r` read in block `at` in the lanes `c`, added to `live`.
pub(super) fn add_read(lanes: &mut Lanes, live: &mut Live, r: Reg, at: usize, c: Bool) {
    if c == Bool::FALSE {
        return;
    }
    let e = live.entry(r).or_default().entry(at).or_insert(Bool::FALSE);
    *e = lanes.or(*e, c);
}

/// Registers live into each block as one lane runs the program with each walk (`walks`, with
/// its E, X, site and body in `ends`) a query: E reads the query's inputs and EXEC and goes to
/// the loop head P; P goes to X', which writes the outputs and goes to X, and where the site
/// has a body, to P', which writes the candidate registers and goes to the body's first
/// instruction C; the body's instruction before J goes back to P, and J reads the decision
/// register. Each read that keeps a register live carries the lanes in
/// which it still sees the value (at first the read's guard); a vector write under a guard
/// takes the guard's lanes out of them, and the read goes when none is left; any other write
/// ends it. Carried backwards over an edge, a read keeps the lanes that take the edge
/// ([`Lanes::carry_back`]). A read for which `skip` holds does not count. Each live register
/// comes with its reads ([`may_read`] judges them). Also, per site, what is live at its
/// body's C.
pub(super) fn lane_live_in(
    p: &Program,
    lanes: &mut Lanes,
    ends: &[End],
    skip: &dyn Fn(&Inst, Reg) -> bool,
) -> Result<(Vec<Live>, Vec<Live>), String> {
    let successors = |lanes: &mut Lanes, live: &[Live], b: usize| -> Result<Live, String> {
        let edges = match p.blocks[b].exit {
            Exit::Jump(t) => vec![(t, true)],
            Exit::Branch { taken, not_taken } => vec![(taken, true), (not_taken, false)],
            Exit::End => Vec::new(),
            Exit::Indirect => return Err("live out: an indirect branch".into()),
        };
        let mut now = Live::new();
        for (s, taken) in edges {
            let n = lanes.incoming[s].iter().position(|&e| e == (b, taken)).expect("an edge is an incoming edge");
            for (r, reads) in &live[s] {
                for (&at, &c) in reads {
                    let c = if at == ANYWHERE { Bool::TRUE } else { lanes.carry_back(c, s, n) };
                    add_read(lanes, &mut now, *r, at, c);
                }
            }
        }
        Ok(now)
    };
    let guarded: Vec<bool> = ends.iter().map(|end| entry_guarded(p, &lanes.guards, end.e)).collect();
    // Live at the loop head P of site `k`, as E (from before the loop) and J (over its back
    // edge) see it: what X' and P' leave live, with what the walk's atoms said forgotten.
    let head = |lanes: &mut Lanes, live: &[Live], at_c: &[Live], k: usize| -> Live {
        let end = &ends[k];
        let mut now = live[end.x].clone();
        if !guarded[k] {
            now.retain(|r, _| !end.site.output(*r));
        }
        if end.body.is_some() {
            for (r, reads) in &at_c[k] {
                if guarded[k] || !end.site.candidate(*r) {
                    for (&at, &c) in reads {
                        add_read(lanes, &mut now, *r, at, c);
                    }
                }
            }
        }
        for reads in now.values_mut() {
            for (&at, c) in reads.iter_mut() {
                if at != ANYWHERE {
                    *c = lanes.forget_walk(*c, k, &[]);
                }
            }
        }
        now
    };
    let mut live: Vec<Live> = vec![Default::default(); p.blocks.len()];
    let mut at_c: Vec<Live> = vec![Default::default(); ends.len()];
    let mut changed = true;
    while changed {
        // (past an overflow the conditions are wrong and the loop need not end)
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
        changed = false;
        for b in (0..p.blocks.len()).rev() {
            if let Some(k) = ends.iter().position(|end| end.e == b) {
                let mut now = head(lanes, &live, &at_c, k);
                for r in ends[k].site.inputs().into_iter().chain([Reg::S(EXEC)]) {
                    add_read(lanes, &mut now, r, b, Bool::TRUE);
                }
                if now != live[b] {
                    live[b] = now;
                    changed = true;
                }
                continue;
            }
            if let Some((k, range)) =
                ends.iter().enumerate().find_map(|(k, end)| end.body.as_ref().filter(|r| r.blocks[b]).map(|r| (k, r)))
            {
                let from = if b == range.c.0 { range.c.1 } else { 0 };
                let (to, mut now) = if b == range.j.0 {
                    let mut after = head(lanes, &live, &at_c, k);
                    let decision = ends[k].site.body.as_ref().map_or(0, |body| body.decision);
                    add_read(lanes, &mut after, Reg::V(decision), b, Bool::TRUE);
                    (range.j.1, after)
                } else {
                    (p.blocks[b].insts.len(), successors(lanes, &live, b)?)
                };
                backward(p, lanes, b, from..to, &mut now, skip);
                let into = if b == range.c.0 { &mut at_c[k] } else { &mut live[b] };
                if now != *into {
                    *into = now;
                    changed = true;
                }
                continue;
            }
            if lanes.walk_of[b].is_some() {
                continue;
            }
            let mut now = successors(lanes, &live, b)?;
            backward(p, lanes, b, 0..p.blocks[b].insts.len(), &mut now, skip);
            if now != live[b] {
                live[b] = now;
                changed = true;
            }
        }
    }
    Ok((live, at_c))
}

/// [`lane_live_in`] over the instructions `range` of block `b`, from `now` (live after them)
/// to live before them.
pub(super) fn backward(
    p: &Program,
    lanes: &mut Lanes,
    b: usize,
    range: std::ops::Range<usize>,
    now: &mut Live,
    skip: &dyn Fn(&Inst, Reg) -> bool,
) {
    let block = &p.blocks[b];
    for k in range.rev() {
        let inst = &block.insts[k];
        let guard = lanes.guards[b][k];
        for (r, _) in &inst.writes {
            let Some(reads) = now.get_mut(r) else { continue };
            match guard {
                // Under a guard, only the guard's lanes have the old value ended.
                Some(g) if matches!(r, Reg::V(_)) => {
                    let ng = lanes.not(g);
                    for (&at, c) in reads.iter_mut() {
                        if at != ANYWHERE {
                            *c = lanes.and(*c, ng);
                        }
                    }
                    reads.retain(|_, c| *c != Bool::FALSE);
                }
                _ => reads.retain(|&at, _| at == ANYWHERE),
            }
            if reads.is_empty() {
                now.remove(r);
            }
        }
        let anywhere = other_lanes(inst, &lanes.own);
        for r in reads_of(p, inst) {
            if skip(inst, r) {
                continue;
            }
            if anywhere && matches!(r, Reg::V(_)) {
                add_read(lanes, now, r, ANYWHERE, Bool::TRUE);
            } else {
                add_read(lanes, now, r, b, guard.unwrap_or(Bool::TRUE));
            }
        }
    }
}

/// Whether one of `reads` may see a value a lane holds when it enters X: some lane can enter
/// X (`x_reach`: what holds there, with what the walk and the loops around X say forgotten)
/// and the read's block with what is left of the read's condition holding.
pub(super) fn may_read(lanes: &mut Lanes, x_reach: Bool, reads: &Reads) -> bool {
    reads.iter().any(|(&at, &c)| {
        at == ANYWHERE || {
            let r = lanes.reach[at];
            lanes.b.meet(&[(x_reach, true), (r, true), (c, true)])
        }
    })
}

/// What holds in every lane entering site `k`'s X (block `x`), for [`may_read`].
pub(super) fn x_reach(lanes: &mut Lanes, k: usize, x: usize) -> Bool {
    let r = lanes.reach[x];
    let around = lanes.within[x].clone();
    lanes.forget_walk(r, k, &around)
}

/// Whether a lane may reach block `e` outside EXEC (the query would then keep its outputs'
/// old values in that lane): the guard of E's first vector instruction, if no instruction
/// before it writes EXEC; otherwise taken as guarded.
pub(super) fn entry_guarded(p: &Program, guards: &[Vec<Option<Bool>>], e: usize) -> bool {
    for (k, inst) in p.blocks[e].insts.iter().enumerate() {
        if inst.write(Reg::S(EXEC)).is_some() || guards[e][k].is_some() {
            return true;
        }
        if !matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) {
            return false;
        }
    }
    true
}

/// The registers whose values an ALU instruction's results carry as data, which the
/// derivation of [`Kept::derive`] follows: its sources, except a compare's (its result is a lane
/// mask) and a select's condition. `None`: not an ALU instruction.
pub(super) fn data_sources(inst: &Inst) -> Option<Vec<Reg>> {
    let name = inst.name();
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(_) if name.starts_with("v_cmp") => return Some(Vec::new()),
        Fields::Valu(v) if name == "v_cndmask_b32" => &v.src[..v.src.len().min(2)],
        Fields::Valu(v) => &v.src,
        Fields::Sop { .. } if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") => return Some(Vec::new()),
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    Some(src.iter().flat_map(regs_of).collect())
}

/// One step of following `tainted` forward through `block` (phis, then ALU results per
/// [`data_sources`]); whether anything was added.
pub(super) fn follow(block: &Block, tainted: &mut HashSet<Value>) -> bool {
    let mut changed = false;
    for ph in &block.phis {
        if !tainted.contains(&ph.value) && ph.args.iter().any(|a| tainted.contains(a)) {
            tainted.insert(ph.value);
            changed = true;
        }
    }
    for inst in &block.insts {
        let Some(data) = data_sources(inst) else { continue };
        if inst.reads.iter().any(|(r, v)| data.contains(r) && tainted.contains(v)) {
            for w in &inst.writes {
                changed |= tainted.insert(w.1);
            }
        }
    }
    changed
}

/// The values the view load at `offset` writes (its descriptor's four dwords).
pub(super) fn view_words(p: &Program, offset: usize) -> Result<HashSet<Value>, String> {
    let (_, view) = inst_at(p, offset).ok_or_else(|| format!("no instruction at the view load {offset:#x}"))?;
    if view.name() != "s_load_dwordx4" {
        return Err(format!("the view load at {offset:#x} is not s_load_dwordx4"));
    }
    Ok(view.writes.iter().map(|w| w.1).collect())
}
