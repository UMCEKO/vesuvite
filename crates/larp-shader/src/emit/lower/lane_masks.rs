use super::*;

impl Readers {
    pub(super) fn of(p: &Program, res: &Resources) -> Self {
        let mut r = Readers {
            phis: HashMap::new(),
            insts: HashMap::new(),
            taken: HashMap::new(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, at) in block.insts.iter().enumerate() {
                for &(_, v) in &at.reads {
                    r.insts.entry(v).or_default().push((b, i));
                }
            }
        }
        for d in &res.descriptors {
            for leaf in d.source.leaves() {
                if let Source::Loaded { load, .. } | Source::Fetched { load, .. } = leaf {
                    r.taken.entry(*load).or_default().insert(d.site);
                }
            }
        }
        r
    }

    #[cfg(test)]
    pub(in crate::emit) fn from_program(p: &Program) -> Self {
        let mut r = Readers {
            phis: HashMap::new(),
            insts: HashMap::new(),
            taken: HashMap::new(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, at) in block.insts.iter().enumerate() {
                for &(_, v) in &at.reads {
                    r.insts.entry(v).or_default().push((b, i));
                }
            }
        }
        r
    }
}

pub(in crate::emit) fn computed_with_readers(p: &Program, readers: &Readers, v: Value, depth: u32) -> bool {
    let Some(sites) = readers.insts.get(&v) else {
        return false;
    };
    let mut prev = None;
    for &(b, idx) in sites {
        if prev == Some((b, idx)) {
            continue;
        }
        prev = Some((b, idx));
        let i = &p.blocks[b].insts[idx];
        let name = i.name();
        let moves = matches!(
            name,
            "s_mov_b32"
                | "s_mov_b64"
                | "v_mov_b32"
                | "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_cndmask_b32"
        );
        let hit = match &i.fields {
            Fields::Sop { .. } | Fields::Valu(_) if moves => {
                depth > 0 && i.writes.iter().any(|w| computed_with_readers(p, readers, w.1, depth - 1))
            }
            Fields::Sop { .. } | Fields::Valu(_) => {
                !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(crate) fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(crate) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    branch_regions(st, false)
}

/// [`lane_regions`]; with `every`, of every branch (a wave-wide or uniform one too).
pub(crate) fn branch_regions(st: &Structured, every: bool) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<([usize; 2], u8)> = vec![([0, 0], 0); n];
    let mut branches: Vec<usize> = Vec::new();
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b] = ([t, 0], 1),
            LaneExit::Branch { taken, not_taken, when } => {
                succ[b] = ([taken, not_taken], 2);
                if every
                    || !(st.wide.contains(&b)
                        || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))))
                {
                    branches.push(b);
                }
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    if branches.is_empty() {
        return Some(Vec::new());
    }
    // post-dominators (flat bitset: n * words u64s, zero allocations inside fixed-point loop)
    let words = n.div_ceil(64);
    let mut pdom = vec![u64::MAX; n * words];
    for b in 0..n {
        if succ[b].1 == 0 {
            let row = &mut pdom[b * words..(b + 1) * words];
            row.fill(0);
            row[b / 64] = 1u64 << (b % 64);
        }
    }
    let mut scratch = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let (ts, cnt) = succ[b];
            if cnt == 0 {
                continue;
            }
            let t0 = ts[0] * words;
            scratch.copy_from_slice(&pdom[t0..t0 + words]);
            if cnt == 2 {
                let t1 = ts[1] * words;
                for w in 0..words {
                    scratch[w] &= pdom[t1 + w];
                }
            }
            scratch[b / 64] |= 1u64 << (b % 64);
            let row = &mut pdom[b * words..(b + 1) * words];
            if row != scratch.as_slice() {
                row.copy_from_slice(&scratch);
                changed = true;
            }
        }
    }
    let own = CONSOLE_BRANCHES.get();
    let mut regions = Vec::with_capacity(branches.len());
    let mut stack: Vec<usize> = Vec::new();
    for d in branches {
        let e = st.exits[d];
        // blocks reachable from the lane branch that do not post-dominate it
        let mut seen = vec![false; n];
        stack.clear();
        let (ds, dcnt) = succ[d];
        stack.extend_from_slice(&ds[..dcnt as usize]);
        let d_row = d * words;
        while let Some(b) = stack.pop() {
            if seen[b] || !(own && b == d) && (pdom[d_row + b / 64] >> (b % 64)) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            let (bs, bcnt) = succ[b];
            stack.extend_from_slice(&bs[..bcnt as usize]);
        }
        // [`with_console_branches`]: a branch that is reached again that way closes a loop the
        // lanes go around on their own, so after the first round its own block holds only the
        // lanes still going around. What else is not whole depends on the side the console's
        // wave takes as soon as one lane asks for it ([`Structured::wave_any`]), carrying the
        // other lanes along masked. If that side stays in the loop (a loop each lane leaves on
        // its own), the lanes that left wait where the loop ends and the wave arrives there
        // whole, once. If it is the side that leaves the loop (lanes that step out and come
        // back: a `continue` with work, a `break` that may yet return), the console runs that
        // side's blocks once per round with every lane, but here only the lanes that asked
        // come, each in its own round: those blocks, as far as they lead back to the
        // branch, are not whole either.
        if own && seen[d] {
            seen[d] = true;
            let reach = |from: usize, inside: Option<&[bool]>, back: bool| {
                let mut r = vec![false; n];
                let mut stack = vec![from];
                while let Some(b) = stack.pop() {
                    if std::mem::replace(&mut r[b], true) || inside.is_some_and(|i| !i[b]) {
                        continue;
                    }
                    if back {
                        stack.extend((0..n).filter(|&q| {
                            let (qs, qcnt) = succ[q];
                            qs[..qcnt as usize].contains(&b)
                        }));
                    } else {
                        let (bs, bcnt) = succ[b];
                        stack.extend_from_slice(&bs[..bcnt as usize]);
                    }
                }
                r
            };
            let LaneExit::Branch { taken, not_taken, .. } = e else { unreachable!() };
            let sides = match st.wave_any.get(d).copied().flatten() {
                Some(true) => vec![taken],
                Some(false) => vec![not_taken],
                None => vec![taken, not_taken],
            };
            let before = reach(d, None, true);
            for side in sides {
                if seen[side] && reach(side, Some(&seen), false)[d] {
                    continue; // the wave's side is the loop itself
                }
                let after = reach(side, None, false);
                for b in 0..n {
                    seen[b] |= after[b] && before[b];
                }
            }
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// Per IR block: it ends in a per-lane branch that is reached again from itself by way of
/// blocks only some lanes run ([`lane_regions`]), and the lanes it lets go come together again
/// with those that stay (the branch has a post-dominator) – the test of a loop each lane
/// leaves on its own. Every lane runs such a block once ([`all_lane_blocks`] counts it in),
/// but a further round holds only the lanes still going around: the threads of a group pass
/// through it a different number of times, and all of them run on behind the loop. None with
/// an indirect exit.
pub(crate) fn own_loop_tests(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    let mut tests = vec![false; n];
    for (d, region) in lane_regions(st)? {
        // what the branch leads to: its region, and the blocks the region ends at
        let next: Vec<usize> = (0..n).filter(|&b| b == d || region[b]).flat_map(succ).collect();
        let again = region[d] || next.contains(&d);
        let rejoin = next.iter().any(|&b| b != d && !region[b]);
        tests[d] = again && rejoin;
    }
    Some(tests)
}

/// Per IR block: the lanes of a quad are in it together, all of them or none, so quad reads
/// there see the whole quad. No per-lane branch whose lanes can differ within a quad
/// separates the block from the entry: branches on uniform conditions, those the wave takes
/// together, and those whose condition is made of whole-quad answers ([`Atom::Quad`],
/// [`Atom::QuadLive`]) do not. A kill's way out ([`Atom::QuadLive`]) is not followed: a
/// quad takes it whole, or no lane does ([`Lower::quad_live`]), so it does not keep the
/// lanes of another branch from meeting again. None with an indirect exit.
pub(crate) fn quad_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let by_quad = |d: usize, when: Bool| {
        st.wide.contains(&d)
            || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_) | Atom::Quad(_) | Atom::QuadLive(_)))
    };
    let kill = |when: Bool| st.bools.support(when).iter().any(|a| matches!(a, Atom::QuadLive(_)));
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            // (the way out of a kill: the side the lanes of a quad without a live lane take)
            LaneExit::Branch { when, taken, not_taken } if by_quad(b, when) && kill(when) => {
                let leaves = |t: usize| matches!(st.exits[t], LaneExit::End);
                match (leaves(taken), leaves(not_taken)) {
                    (true, false) => succ[b].push(not_taken),
                    (false, true) => succ[b].push(taken),
                    _ => succ[b].extend([taken, not_taken]),
                }
            }
            LaneExit::Branch { taken, not_taken, .. } => succ[b].extend([taken, not_taken]),
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            let mut v = if succ[b].is_empty() { vec![0; words] } else { full.clone() };
            v[b / 64] |= 1 << (b % 64);
            v
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev().filter(|&b| !succ[b].is_empty()) {
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut whole = vec![true; n];
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if by_quad(d, when) {
            continue;
        }
        // the blocks reachable from the branch that do not post-dominate it
        let mut seen = vec![false; n];
        let mut stack = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        for b in (0..n).filter(|&b| seen[b]) {
            whole[b] = false;
        }
    }
    Some(whole)
}

/// Scalars (SGPR values that are not lane masks, and SCC) written where only some lanes run
/// (in the region of a per-lane branch) and read where the others run too: (code offset of
/// the block that writes, of the block that reads). A thread that was not in the region
/// holds another value there than one that was, where the console has one value for the
/// wave; a wave-wide branch, a scalar branch or an exchange that depends on such a value
/// would not be the same in every thread. None with an indirect exit.
pub(in crate::emit) fn scalar_escapes(p: &Program, st: &Structured) -> Option<Vec<(usize, usize)>> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let scalar = |r: Reg, v: Value| match r {
        Reg::S(c) => c != EXEC && c != EXEC + 1 && !is_mask(v),
        Reg::Scc => !st.scc_some.contains_key(&v),
        _ => false,
    };
    let mut def: HashMap<Value, usize> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            if scalar(phi.reg, phi.value) {
                def.insert(phi.value, b);
            }
        }
        for inst in &block.insts {
            for &(r, w) in &inst.writes {
                if scalar(r, w) {
                    def.insert(w, b);
                }
            }
        }
    }
    let mut out = Vec::new();
    for (_, region) in lane_regions(st)? {
        let inside = |b: usize| region.get(b).copied().unwrap_or(false);
        for (b, block) in p.blocks.iter().enumerate() {
            if inside(b) {
                continue;
            }
            for phi in &block.phis {
                // (a join outside the region takes what the region's edges bring)
                for &q in &block.preds {
                    if inside(q) && scalar(phi.reg, phi.value) {
                        out.push((p.blocks[q].offset, p.blocks[b].offset));
                    }
                }
            }
            for inst in &block.insts {
                for &(_, v) in &inst.reads {
                    if let Some(&d) = def.get(&v)
                        && inside(d)
                    {
                        out.push((p.blocks[d].offset, p.blocks[b].offset));
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(in crate::emit) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// [`branches_around`] for the program being emitted: with `by_hash::ALIKE`, the branches
/// at which lanes may part are those [`super::alike`] finds.
pub(crate) fn branches_around_of(
    p: &Program,
    st: &Structured,
    res: &crate::resource::Resources,
    needs: &[usize],
) -> Option<Vec<usize>> {
    if super::super::by_hash::current_lowering().alike {
        return super::super::alike::find(p, st, &res.waterfall.reads)?.branches_around(p, st, needs);
    }
    branches_around(st, needs)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(crate) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// Runs `f` with a descriptor joined where lanes that took a per-lane branch meet again made
/// each lane's own, a non-uniform handle ([`Lower::split_join`]), not asked of the retry that
/// takes the branch wave-wide: the form after that retry failed. The setting before is back
/// when `f` returns or unwinds (a compile worker that catches a panic goes on with it).
pub(in crate::emit) fn with_split_joins<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SPLIT_JOINS.set(self.0);
        }
    }
    let _restore = Restore(SPLIT_JOINS.replace(true));
    f()
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(crate) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

/// The kills of the lowerings on this thread since the last call whose branch a lane takes
/// by its quad ([`Lower::quad_live`]): those whose quads with no live lane leave there, and
/// those whose lanes all go on (the kill sits where a quad's lanes may be apart).
pub(in crate::emit) fn take_live_quads() -> [u32; 2] {
    LIVE_QUADS.take()
}

pub(crate) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

fn scalar_op_uniform(
    inst: &Inst,
    op: &Operand,
    same: &HashSet<Value>,
    st: &Structured,
    allow_mask: bool,
) -> bool {
    let ok = |x: Value| {
        same.contains(&x)
            && (allow_mask || !(st.masks.contains_key(&x) || st.highs.contains_key(&x)))
    };
    match *op {
        Operand::Scalar { code: NULL, .. } | Operand::Literal(_) => true,
        Operand::Const(c) => match c {
            251 | 252 | 254 => false,
            253 => inst.read(Reg::Scc).is_some_and(ok),
            _ => true,
        },
        Operand::Scalar { code, dwords } => (u16::from(code)..u16::from(code) + u16::from(dwords))
            .all(|c| {
                u8::try_from(c).is_ok_and(|c| {
                    c != EXEC && c != EXEC + 1 && inst.read(Reg::S(c)).is_some_and(ok)
                })
            }),
        Operand::Vector { .. } | Operand::Attr { .. } => false,
    }
}

fn uniform_analysis(
    p: &Program,
    st: &Structured,
    all: &[bool],
    per_lane: &[Value],
) -> (Vec<bool>, HashSet<Value>) {
    use super::super::wave::Shape;
    let n = p.blocks.len();
    let Some(regions) = branch_regions(st, true) else {
        return (vec![false; n], HashSet::new());
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut reached = vec![false; n];
    for &b in &order {
        reached[b] = true;
    }
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let is_exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let per_lane: HashSet<Value> = per_lane.iter().copied().collect();
    let sections: Vec<_> = (0..n).map(|b| super::super::wave::sections(p, b)).collect();
    let succ_has = |b: usize, target: usize| match st.exits[b] {
        LaneExit::Jump(t) => t == target,
        LaneExit::Branch { taken, not_taken, .. } => taken == target || not_taken == target,
        LaneExit::End | LaneExit::Indirect => false,
    };
    let branches: Vec<(usize, Vec<bool>, bool)> = regions
        .into_iter()
        .map(|(d, region)| {
            let reenters = region[d] || (0..n).any(|b| (b == d || region[b]) && succ_has(b, d));
            (d, region, reenters)
        })
        .collect();
    let reads_special = |ops: &[Operand]| {
        ops.iter().any(|op| {
            matches!(*op, Operand::Scalar { code, .. } if code == EXEC || code == EXEC + 1)
                || matches!(*op, Operand::Const(252 | 254) | Operand::Attr { .. })
        })
    };
    enum Cand {
        Scalar { regs: Vec<Reg> },
        Valu { regs: Vec<Reg> },
        ReadFirstLane,
        ReadLane,
        Section(Vec<(Reg, Value, Shape)>),
    }
    let mut same: HashSet<Value> = HashSet::new();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::S(c) if c != EXEC && c != EXEC + 1)
            && !is_mask(v)
            && !per_lane.contains(&v)
        {
            same.insert(v);
        }
    }
    let add_writes = |same: &mut HashSet<Value>, inst: &Inst, allow_mask: bool, allow_scc: bool| {
        let mut any = false;
        for &(reg, w) in &inst.writes {
            if !is_exec(reg)
                && (allow_scc || reg != Reg::Scc)
                && (allow_mask || !is_mask(w))
                && !per_lane.contains(&w)
            {
                same.insert(w);
                any = true;
            }
        }
        any
    };
    let mut cands: Vec<(usize, usize, Cand)> = Vec::new();
    for &b in &order {
        let block = &p.blocks[b];
        for phi in &block.phis {
            if !is_exec(phi.reg) && !is_mask(phi.value) && !per_lane.contains(&phi.value) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                let mut entries = Vec::new();
                for &(reg, w) in &inst.writes {
                    if !is_exec(reg)
                        && !is_mask(w)
                        && !per_lane.contains(&w)
                        && let Some(&sh) = sec.shapes.get(&w)
                        && matches!(sh, Shape::K(_) | Shape::Value(_) | Shape::Active(..) | Shape::ActiveF64(..))
                    {
                        same.insert(w);
                        entries.push((reg, w, sh));
                    }
                }
                if !entries.is_empty() {
                    cands.push((b, i, Cand::Section(entries)));
                }
                continue;
            }
            if super::super::sites::Synthetic::of(&inst.machine).is_some() {
                continue;
            }
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { src, .. }
                    if !matches!(name, "s_getreg_b32" | "s_version") && !reads_special(src) =>
                {
                    if add_writes(&mut same, inst, false, true) {
                        cands.push((b, i, Cand::Scalar { regs: crate::ir::operand_reads(p, inst) }));
                    }
                }
                Fields::Smem { .. }
                    if name.starts_with("s_load_") || name.starts_with("s_buffer_load_") =>
                {
                    if add_writes(&mut same, inst, false, true) {
                        cands.push((b, i, Cand::Scalar { regs: crate::ir::operand_reads(p, inst) }));
                    }
                }
                Fields::Valu(_) if name == "v_readfirstlane_b32" || name == "v_readlane_b32" => {
                    if add_writes(&mut same, inst, false, false) {
                        let kind = if name == "v_readfirstlane_b32" {
                            Cand::ReadFirstLane
                        } else {
                            Cand::ReadLane
                        };
                        cands.push((b, i, kind));
                    }
                }
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && st.guards[b][i].is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane")
                        && !name.starts_with("v_interp_")
                        && !name.contains("rel")
                        && !reads_special(&v.src) =>
                {
                    if add_writes(&mut same, inst, true, false) {
                        let mut regs = super::super::made::operands(p, inst);
                        if super::super::made::partial(name) {
                            for &(reg, _) in &inst.writes {
                                if matches!(reg, Reg::V(_)) && !regs.contains(&reg) {
                                    regs.push(reg);
                                }
                            }
                        }
                        regs.retain(|r| !is_exec(*r));
                        cands.push((b, i, Cand::Valu { regs }));
                    }
                }
                _ => {}
            }
        }
    }
    loop {
        let mut whole: Vec<bool> = (0..n).map(|b| all.get(b).copied().unwrap_or(false)).collect();
        for (d, region, reenters) in &branches {
            let wave_uniform = st.wide.contains(d)
                || match st.exits[*d] {
                    LaneExit::Branch { when, .. } => st
                        .bools
                        .support(when)
                        .iter()
                        .all(|a| matches!(*a, Atom::Uniform(v) if same.contains(&v))),
                    _ => true,
                };
            if !wave_uniform {
                for (b, &inside) in region.iter().enumerate() {
                    if inside {
                        whole[b] = false;
                    }
                }
                if *reenters {
                    whole[*d] = false;
                }
            }
        }
        let mut struck = Vec::new();
        for &b in &order {
            let block = &p.blocks[b];
            if !block.phis.is_empty() {
                let preds_whole = whole[b] && block.preds.iter().all(|&q| !reached[q] || whole[q]);
                for phi in &block.phis {
                    if !same.contains(&phi.value) {
                        continue;
                    }
                    let ok = preds_whole
                        && block
                            .preds
                            .iter()
                            .zip(&phi.args)
                            .all(|(&q, arg)| !reached[q] || same.contains(arg));
                    if !ok {
                        struck.push(phi.value);
                    }
                }
            }
        }
        for (b, i, cand) in &cands {
            let inst = &p.blocks[*b].insts[*i];
            match cand {
                Cand::Section(entries) => {
                    for &(reg, w, sh) in entries {
                        if !same.contains(&w) {
                            continue;
                        }
                        let ok = match sh {
                            Shape::K(_) => matches!(reg, Reg::V(_)) || whole[*b],
                            Shape::Value(v) => (matches!(reg, Reg::V(_)) || whole[*b]) && same.contains(&v),
                            Shape::Active(..) | Shape::ActiveF64(..) => whole[*b],
                            _ => false,
                        };
                        if !ok {
                            struck.push(w);
                        }
                    }
                }
                Cand::Scalar { regs } => {
                    if !inst.writes.iter().any(|w| same.contains(&w.1)) {
                        continue;
                    }
                    let ok = whole[*b]
                        && regs.iter().all(|&r| !is_exec(r) && inst.read(r).is_some_and(|x| same.contains(&x)))
                        && inst.reads.iter().all(|&(r, x)| !is_exec(r) && same.contains(&x));
                    if !ok {
                        struck.extend(inst.writes.iter().map(|w| w.1).filter(|w| same.contains(w)));
                    }
                }
                Cand::ReadFirstLane => {
                    if !inst.writes.iter().any(|w| same.contains(&w.1)) {
                        continue;
                    }
                    let Fields::Valu(v) = &inst.fields else { unreachable!() };
                    let ok = whole[*b]
                        && match v.src.first() {
                            Some(&Operand::Vector { reg, .. }) => {
                                inst.read(Reg::V(reg)).is_some_and(|x| !per_lane.contains(&x))
                            }
                            Some(op) => scalar_op_uniform(inst, op, &same, st, true),
                            None => false,
                        };
                    if !ok {
                        struck.extend(inst.writes.iter().map(|w| w.1).filter(|w| same.contains(w)));
                    }
                }
                Cand::ReadLane => {
                    if !inst.writes.iter().any(|w| same.contains(&w.1)) {
                        continue;
                    }
                    let Fields::Valu(v) = &inst.fields else { unreachable!() };
                    let ok = whole[*b]
                        && v.src.get(1).is_some_and(|op| scalar_op_uniform(inst, op, &same, st, true));
                    if !ok {
                        struck.extend(inst.writes.iter().map(|w| w.1).filter(|w| same.contains(w)));
                    }
                }
                Cand::Valu { regs } => {
                    if !inst.writes.iter().any(|w| same.contains(&w.1)) {
                        continue;
                    }
                    let ops_ok = regs.iter().all(|&r| inst.read(r).is_some_and(|x| same.contains(&x)));
                    for &(reg, w) in &inst.writes {
                        if same.contains(&w) && !(ops_ok && (matches!(reg, Reg::V(_)) || whole[*b])) {
                            struck.push(w);
                        }
                    }
                }
            }
        }
        if struck.is_empty() {
            return (whole, same);
        }
        for v in struck {
            same.remove(&v);
        }
    }
}

/// Wave64-uniform values (scalars, VGPRs, and compare masks) via greatest fixed point.
pub(crate) fn lane_uniform(
    p: &Program,
    st: &Structured,
    all: &[bool],
    per_lane: &[Value],
) -> HashSet<Value> {
    uniform_analysis(p, st, all, per_lane).1
}

/// The compiler computes with scalars in VGPRs (a float operation has no scalar form) and
/// takes the result back with `v_readfirstlane_b32`: every lane in EXEC holds the same number,
/// a function of scalars. Two host waves need not exchange such a read (two or four group
/// barriers): each lane computes the number itself, with the operation's operands replaced by
/// the numbers they were made as, whether it is in EXEC or not (a lane outside EXEC keeps
/// its register, which the value proper still says).
///
/// A value is made of scalars when a plain operation (or a buffer load at such an address)
/// writes it from constants, scalars the whole console wave shares, and such values; or a
/// join brings such values over edges the wave takes together (`all`: the blocks every lane
/// runs). An operand, and the read at the end, must stand where the lanes in EXEC all hold
/// the made number: the write was not masked (every lane that passed it has it), or it was
/// masked by an EXEC that holds every lane of the EXEC here and that no block between the
/// two can have changed (`covers`).
/// `shared` are the scalars that are not the wave's: a waterfall loop's first-lane reads and
/// what a loop over a wave OR's own bits keeps per host wave, with all that derives from them.
// shortcut: with no lane in EXEC the console's first-lane read gives lane 0's register, which
// such a lane does not hold as made; the made number is given all the same. The compiler reads
// a first lane only for values it uses under that EXEC.
pub(crate) fn scalar_made(p: &Program, st: &Structured, all: &[bool], per_lane: &[Value]) -> Made {
    const PLAIN: &[&str] = &[
        "v_mov_b32", "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32",
        "v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_max_f32", "v_min_f32",
        "v_fma_f32", "v_mad_f32", "v_mad_legacy_f32", "v_cvt_f32_u32", "v_cvt_f32_i32",
        "v_cvt_u32_f32", "v_cvt_i32_f32", "v_add_nc_u32", "v_sub_nc_u32", "v_subrev_nc_u32",
        "v_mul_lo_u32", "v_mul_hi_u32", "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32",
        "v_and_b32", "v_or_b32", "v_xor_b32", "v_not_b32", "v_lshl_add_u32", "v_add3_u32",
        "v_min_u32", "v_max_u32", "v_floor_f32", "v_trunc_f32", "v_rndne_f32", "v_ceil_f32",
        "v_cvt_f32_f16", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2",
        "v_cvt_f32_ubyte3", "v_fma_mix_f32",
    ];
    let n = p.blocks.len();
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let scalar = |r: Reg| matches!(r, Reg::Scc) || matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1);
    let (whole, same) = uniform_analysis(p, st, all, per_lane);
    let per_lane_set: HashSet<Value> = per_lane.iter().copied().collect();
    let mut def: HashMap<Value, usize> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        def.extend(block.phis.iter().map(|phi| (phi.value, b)));
        def.extend(block.insts.iter().flat_map(|i| i.writes.iter().map(move |w| (w.1, b))));
    }
    // The blocks that can run after block `from` before one of `walls` runs again (the walls
    // themselves where reached).
    let onward = |from: usize, walls: &[(usize, usize)]| -> Vec<bool> {
        let mut seen = vec![false; n];
        let mut stack = p.blocks[from].exit.successors().to_vec();
        while let Some(x) = stack.pop() {
            if !std::mem::replace(&mut seen[x], true) && !walls.iter().any(|w| w.0 == x) {
                stack.extend(p.blocks[x].exit.successors());
            }
        }
        seen
    };
    // Whether the lanes in EXEC at `at` were in EXEC at each of `sites` (the writes a made
    // value comes from; a lane that holds the value passed the one that wrote it last).
    let bools = std::cell::RefCell::new(st.bools.clone());
    let covers = |sites: &[(usize, usize)], at: (usize, usize)| -> bool {
        let here = st.guards[at.0][at.1];
        sites.iter().all(|&(b, i)| {
            let there = st.guards[b][i];
            let Some(g) = there else {
                return true; // no lane passed that write outside EXEC
            };
            // EXEC here is that EXEC or a part of it (as functions of the lanes' mask bits;
            // what holds in every lane that enters this block counts for the lanes here)
            if there != here
                && !here.is_some_and(|h| bools.borrow_mut().implies(h, g))
                && !bools.borrow_mut().implies(st.reach[at.0], g)
            {
                return false;
            }
            if b == at.0 && i < at.1 {
                return true;
            }
            // That function names the same lanes as it did at the write, unless a value it
            // reads was written anew on the way from that write to here. A way that passes
            // another of the writes does not count: the value is then that one's.
            let after = onward(b, sites);
            st.bools.support(g).iter().all(|a| {
                a.values().all(|v| {
                    def.get(&v).is_none_or(|&d| {
                        !after[d] || !(d == at.0 || !sites.iter().any(|w| w.0 == d) && onward(d, sites)[at.0])
                    })
                })
            })
        })
    };
    let sections: Vec<_> = (0..n).map(|b| super::super::wave::sections(p, b)).collect();
    let mut sites: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut out = Made::default();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_))
                    || sites.contains_key(&phi.value)
                    || per_lane_set.contains(&phi.value)
                    || !whole.get(b).copied().unwrap_or(false)
                    || !block.preds.iter().all(|&q| whole.get(q).copied().unwrap_or(false))
                    || !phi.args.iter().all(|a| sites.contains_key(a))
                {
                    continue;
                }
                let mut from: Vec<(usize, usize)> = phi.args.iter().flat_map(|a| sites[a].clone()).collect();
                from.sort_unstable();
                from.dedup();
                sites.insert(phi.value, from);
                out.makes.insert(phi.value);
                changed = true;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                if sections[b].iter().any(|(s, sec)| i > *s && i < sec.end) {
                    continue;
                }
                let made_at = |reg: u8, sites: &HashMap<Value, Vec<(usize, usize)>>, covers: &dyn Fn(&[(usize, usize)], (usize, usize)) -> bool| {
                    inst.read(Reg::V(reg)).is_some_and(|y| sites.get(&y).is_some_and(|s| covers(s, (b, i))))
                };
                if name == "v_readfirstlane_b32" {
                    if let Fields::Valu(v) = &inst.fields
                        && let Some(&Operand::Vector { reg, .. }) = v.src.first()
                        && made_at(reg, &sites, &covers)
                    {
                        changed |= out.reads.insert((b, i));
                    }
                    continue;
                }
                if out.evals.contains(&(b, i)) {
                    continue;
                }
                if inst.reads.iter().any(|&(r, x)| scalar(r) && (!same.contains(&x) || is_mask(x)))
                    || inst.writes.iter().any(|&(r, w)| !matches!(r, Reg::V(_)) || per_lane_set.contains(&w))
                    || inst.writes.is_empty()
                {
                    continue;
                }
                let ok = match &inst.fields {
                    Fields::Valu(v) => {
                        PLAIN.contains(&name)
                            && v.dpp.is_none()
                            && v.sdwa.is_none()
                            && inst.writes.len() == 1
                            && matches!(v.dst, Some(Operand::Vector { dwords: 1, .. }))
                            && v.src.iter().all(|op| match *op {
                                Operand::Vector { reg, dwords } => dwords == 1 && made_at(reg, &sites, &covers),
                                _ => scalar_op_uniform(inst, op, &same, st, false),
                            })
                    }
                    Fields::Buffer { addr, rsrc, soffset, offen, idxen, lds, tfe, .. } => {
                        name.starts_with("buffer_load_")
                            && !lds
                            && !tfe
                            && scalar_op_uniform(inst, rsrc, &same, st, false)
                            && scalar_op_uniform(inst, soffset, &same, st, false)
                            && match *addr {
                                Operand::Vector { reg, dwords } if *offen || *idxen => {
                                    (0..dwords).all(|k| made_at(reg + k, &sites, &covers))
                                }
                                _ => true,
                            }
                    }
                    Fields::Image { addr, rsrc, .. } => {
                        matches!(name, "image_load" | "image_load_mip")
                            && scalar_op_uniform(inst, rsrc, &same, st, false)
                            && addr.iter().all(|op| match *op {
                                Operand::Vector { reg, dwords } => (0..dwords).all(|k| made_at(reg + k, &sites, &covers)),
                                _ => false,
                            })
                    }
                    _ => false,
                };
                if ok {
                    for w in &inst.writes {
                        sites.insert(w.1, vec![(b, i)]);
                        out.makes.insert(w.1);
                    }
                    out.evals.insert((b, i));
                    changed = true;
                }
            }
        }
    }
    out
}
