use super::*;

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left
/// walk the body with EXEC clear. The body is then code every lane runs,
/// which a console wave run as two host waves needs for the barriers of its
/// exchanges and LDS accesses.
/// Vector instructions and every effect are masked by EXEC, as on the
/// console. Scalar code is not: the console takes the branch when no lane of
/// the wave is left and then runs none of the body, while here such a wave
/// would walk the body's scalar loads and loops on whatever its registers
/// hold. So the branch instruction stays where it was, as the last of a
/// block that only goes on ([`left`]): the lowering asks there whether the
/// wave has a lane left, and a wave that has none loads and stores nothing
/// behind it and leaves every loop at its next test ([`ways`]). A branch
/// whose region that cannot be done for is not left out ([`unfit`]).
/// `None` if the program has no such branch.
pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    let ends = |b: usize| {
        p.blocks[b].exit == Exit::End
            && p.blocks[b].insts.iter().all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    let which = (0..p.blocks.len())
        .filter(|&b| {
            matches!(p.blocks[b].exit, Exit::Branch { taken, .. } if ends(taken))
                && p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz")
        })
        .collect();
    strip(p, which)
}

/// `p` with the branches closing the blocks of `which` (all `s_cbranch_execz`) left out:
/// each block goes on to what followed the branch, and keeps the instruction as the mark
/// of where a wave would have left ([`left`]). Branches that turn out [`unfit`] are put
/// back, until none is. `None` if no branch is left out.
pub(super) fn strip(p: &Program, mut which: Vec<usize>) -> Option<Program> {
    loop {
        if which.is_empty() {
            return None;
        }
        let mut blocks = p.blocks.clone();
        for &b in &which {
            if let Exit::Branch { not_taken, .. } = blocks[b].exit {
                blocks[b].exit = Exit::Jump(not_taken);
                // (without the repair the instruction goes, as it always did)
                if !gone_on() {
                    blocks[b].insts.pop();
                }
            }
        }
        for block in &mut blocks {
            block.phis.clear();
        }
        link(&mut blocks);
        split_irreducible(&mut blocks).ok()?;
        let stripped = rename(blocks, p.wave64, p.vgprs);
        if !gone_on() {
            return Some(stripped);
        }
        let bad = unfit(&stripped);
        if bad.is_empty() {
            return Some(stripped);
        }
        let mark = |b: usize| p.blocks[b].insts.last().map(|i| i.machine.offset);
        let before = which.len();
        which.retain(|&b| mark(b).is_none_or(|m| !bad.contains(&m)));
        if which.len() == before {
            return None;
        }
    }
}

/// Whether the stripped forms of the program being translated keep the branches they leave
/// out as marks and keep a wave with no lane left there from the region behind them: for the
/// programs `emit::by_hash::STRIPPED_GONE` names ([`with_gone`]). The stripped forms of other
/// programs leave such a wave to walk the region like any other (its scalar loads and loops on
/// whatever its registers hold).
pub(crate) fn gone_on() -> bool {
    GONE.get()
}

thread_local! {
    /// See [`gone_on`].
    pub(super) static GONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// See [`stall_guard_off`].
    pub(super) static STALL_GUARD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`note_still_wide`].
    pub(super) static STILL_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`without_skips`] leaves out the cautious half of its stall guard (the skips kept
/// in front of a region that reads lanes and has any loop): for a console wave64 compute
/// program that the guard leaves at 64 lanes on a host of 32-lane waves, which refuses its
/// pipeline, so the program would not run at all ([`without_stall_guard`]). A skip in front
/// of a loop that provably never ends for a wave with no lane is kept either way.
pub(crate) fn stall_guard_off() -> bool {
    STALL_GUARD_OFF.get()
}

/// Runs `f` with [`stall_guard_off`]; says whether the program was still left at 64 lanes
/// ([`note_still_wide`]).
pub(crate) fn without_stall_guard<R>(f: impl FnOnce() -> R) -> (R, bool) {
    let before = STALL_GUARD_OFF.replace(true);
    let wide = STILL_WIDE.replace(false);
    let r = f();
    STALL_GUARD_OFF.set(before);
    (r, STILL_WIDE.replace(wide))
}

/// The program translated under [`without_stall_guard`] is left at 64 lanes all the same.
pub(crate) fn note_still_wide() {
    STILL_WIDE.set(true);
}

/// Runs `f` with [`gone_on`] for the program being translated on this thread.
pub(crate) fn with_gone<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = GONE.replace(on);
    let r = f();
    GONE.set(before);
    r
}

/// The natural loops of a reducible graph: per header, the blocks of its loop (the header,
/// and every block that reaches one of its back edges without passing it).
pub(super) fn loops(blocks: &[Block]) -> Vec<(usize, Vec<bool>)> {
    let n = blocks.len();
    let order = reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let mut out: Vec<(usize, Vec<bool>)> = Vec::new();
    for &q in &order {
        for h in blocks[q].exit.successors() {
            if index[h] > index[q] {
                continue;
            }
            let k = match out.iter().position(|l| l.0 == h) {
                Some(k) => k,
                None => {
                    let mut body = vec![false; n];
                    body[h] = true;
                    out.push((h, body));
                    out.len() - 1
                }
            };
            let body = &mut out[k].1;
            let mut stack = vec![q];
            while let Some(x) = stack.pop() {
                if body[x] || index[x] == usize::MAX {
                    continue;
                }
                body[x] = true;
                stack.extend(blocks[x].preds.iter().copied());
            }
        }
    }
    out
}


/// Per block closed by a conditional branch inside a loop: the successor a lane takes that
/// was out of EXEC at a branch a stripped form left out ([`left`]), whatever the branch
/// tests - so that it leaves every loop of the region at the loop's next test, having run
/// none of its body twice. Distances count blocks along edges that go on (a back edge
/// never leads out):
/// - a test of a lane mask (`execz`, `vccz`, ...): the way of a lane outside the mask, if
///   that leads out of the loop; the other one if only that does ([`Way::against`]);
/// - any other test (a scalar's; SCC of a mask operation): the way from which the loop's
///   end is nearer.
///
/// `None` where neither way leads out without a back edge or both are as long (the lane
/// may take either: it does nothing on the way), or the block is in no loop.
pub(crate) fn ways(p: &Program) -> Vec<Option<Way>> {
    let n = p.blocks.len();
    let all = loops(&p.blocks);
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let size = |l: &(usize, Vec<bool>)| l.1.iter().filter(|&&x| x).count();
    // per block: its innermost loop
    let inner: Vec<Option<usize>> =
        (0..n).map(|b| (0..all.len()).filter(|&l| all[l].1[b]).min_by_key(|&l| size(&all[l]))).collect();
    const NEVER: usize = usize::MAX;
    let mut out = vec![None; n];
    for (l, (header, body)) in all.iter().enumerate() {
        // blocks to the nearest block outside the loop, along edges that go on
        let mut far = vec![NEVER; n];
        let step = |far: &[usize], from: usize, to: usize| {
            if !body[to] {
                0
            } else if index[to] <= index[from] {
                NEVER
            } else {
                far[to]
            }
        };
        for &b in order.iter().rev().filter(|&&b| body[b]) {
            let nearest = p.blocks[b].exit.successors().into_iter().map(|t| step(&far, b, t)).min();
            far[b] = nearest.map_or(NEVER, |d| d.saturating_add(1));
        }
        for b in (0..n).filter(|&b| inner[b] == Some(l)) {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                continue;
            };
            let (t, f) = (step(&far, b, taken), step(&far, b, not_taken));
            let way = |to: usize, against: bool| Some(Way { to, header: *header, against });
            // the way of a lane that is in no mask
            let masked = match p.blocks[b].insts.last().map(Inst::name) {
                Some("s_cbranch_execz" | "s_cbranch_vccz") => Some((taken, t, not_taken, f)),
                Some("s_cbranch_execnz" | "s_cbranch_vccnz") => Some((not_taken, f, taken, t)),
                _ => None,
            };
            out[b] = match masked {
                Some((own, d, _, _)) if d != NEVER => way(own, false),
                Some((_, _, other, d)) if d != NEVER => way(other, true),
                Some(_) => None,
                None => match t.cmp(&f) {
                    std::cmp::Ordering::Less => way(taken, false),
                    std::cmp::Ordering::Greater => way(not_taken, false),
                    std::cmp::Ordering::Equal => None,
                },
            };
        }
    }
    out
}

/// The branches a stripped form left out ([`left`], by the offset of the instruction) that
/// must stay branches after all:
/// - one whose region is not all behind it (some block of the region is reached by a way
///   that does not pass the branch: the answer to "has the wave a lane left" taken at the
///   branch would not be known there);
/// - one whose region holds a loop a wave with no lane left could go round ([`ways`] sends
///   it out of the region's loops at conditional branches; a way round a loop that passes
///   none of those would be walked to the iteration limit).
pub(super) fn unfit(p: &Program) -> Vec<usize> {
    let n = p.blocks.len();
    let sites = left(p);
    if sites.is_empty() {
        return Vec::new();
    }
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = idoms(&p.blocks, &order, &index);
    let ways = ways(p);
    let mut bad = Vec::new();
    for site in &sites {
        let behind = (0..n).filter(|&x| site.region[x]).all(|mut x| {
            loop {
                if x == site.block {
                    return true;
                }
                if idom[x] == x || idom[x] == usize::MAX {
                    return false;
                }
                x = idom[x];
            }
        });
        // the ways a wave with no lane left may go, inside the region: no cycle
        let next = |x: usize| -> Vec<usize> {
            let all = match ways[x] {
                Some(w) if site.region[w.header] => Successors::one(w.to),
                _ => p.blocks[x].exit.successors(),
            };
            all.into_iter().filter(|&t| site.region[t]).collect()
        };
        // (0 new, 1 on the stack, 2 done)
        let mut state = vec![0u8; n];
        let mut round = false;
        for start in (0..n).filter(|&x| site.region[x]) {
            if state[start] != 0 {
                continue;
            }
            let mut stack = vec![(start, 0usize)];
            state[start] = 1;
            while let Some(top) = stack.last_mut() {
                let (x, k) = *top;
                top.1 += 1;
                match next(x).get(k) {
                    Some(&t) if state[t] == 1 => round = true,
                    Some(&t) if state[t] == 0 => {
                        state[t] = 1;
                        stack.push((t, 0));
                    }
                    Some(_) => {}
                    None => {
                        state[x] = 2;
                        stack.pop();
                    }
                }
            }
        }
        if (!behind || round)
            && let Some(mark) = p.blocks[site.block].insts.last()
        {
            bad.push(mark.machine.offset);
        }
    }
    bad
}

/// As [`without_early_outs`], and also without the branches that only skip a
/// region when no lane is left for it: an `s_cbranch_execz` whose target is
/// where the skipped code ends up anyway (`if (c) { ... }` with nothing
/// else leaving the region). Every lane then walks the region with EXEC
/// clear for those that would have skipped it, and LDS accesses and
/// exchanges inside it are in code every lane runs.
/// The console takes such a branch only when no lane of the wave is left,
/// and then its scalar code does not run: a branch is kept if the code
/// after it could see that (a scalar register or SCC that the region
/// changes and the join merges with the value from before; EXEC aside,
/// which is empty either way). What the region itself would do on such a
/// wave's registers is kept from happening as for the early-outs: the
/// instruction stays as the mark ([`left`]). `None` if nothing changes.
///
/// `deep` looks closer at what the code after the branch can see. A scalar the region moves
/// away and back (the compiler parks scalars in VGPR lanes around a branch and takes them
/// back before the join, `unspill`) is the value it copies; a join nothing reads shows no
/// one the difference (a restore of EXEC that the next one overwrites reads nothing); and
/// the join may have other ways in (an inner branch that ends together with an outer one).
/// That leaves out most of the skips of the title's large lighting programs, whose bodies
/// are then code every lane runs.
pub(crate) fn without_skips(p: &Program, deep: bool) -> Option<Program> {
    let n = p.blocks.len();
    let ends = |b: usize| {
        p.blocks[b].exit == Exit::End
            && p.blocks[b].insts.iter().all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    // Scalars moved from register to register (a scalar the compiler parked in a VGPR lane
    // comes back by such a move, `unspill`) are the value they copy.
    let mut copy: std::collections::HashMap<Value, Value> = Default::default();
    // Values something reads, directly or through joins. A scalar operation none of whose
    // results is read reads nothing either (the compiler restores EXEC from a saved mask
    // and overwrites it at once where two branches end together).
    let mut live: std::collections::HashSet<Value> = Default::default();
    let idle = |inst: &Inst, live: &std::collections::HashSet<Value>| {
        let name = inst.name();
        matches!(inst.fields, crate::gfx10::Fields::Sop { .. })
            && !(name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || name.starts_with("s_call")
                || name.starts_with("s_rfe")
                || name.starts_with("s_movrel")
                || name.starts_with("s_subvector"))
            && inst.writes.iter().all(|w| !live.contains(&w.1))
    };
    for block in &p.blocks {
        for inst in &block.insts {
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
            {
                copy.extend(inst.writes.iter().zip(&inst.reads).map(|(w, r)| (w.1, r.1)));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                if !idle(inst, &live) {
                    for r in &inst.reads {
                        changed |= live.insert(r.1);
                    }
                }
            }
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= live.insert(a);
                    }
                }
            }
        }
    }
    let root = |mut v: Value| {
        while deep && let Some(&c) = copy.get(&v) {
            v = c;
        }
        v
    };
    // Port of Darner water mosaic fix (`water_shading:CS_TransmissionVolumetrics_Tiled`):
    // keep `s_cbranch_execz` skips whose skipped region contains a loop that never ends
    // when EXEC is empty (otherwise the watchdog aborts the tile and leaves dark 8x8
    // mosaic slabs on the water surface, Issue #24).
    let stalls = |b: usize, target: usize, first: usize, inside: &[bool]| -> bool {
        use std::collections::{BTreeMap, BTreeSet, HashSet};
        type Facts = (BTreeSet<Value>, BTreeMap<Value, bool>);
        type State = (usize, usize, Facts);
        let exec = |r: &(Reg, Value)| matches!(r.0, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let empty_mask = |inst: &Inst, facts: &Facts, low: u8| {
            let mut dwords = inst
                .reads
                .iter()
                .filter(|r| matches!(r.0, Reg::S(c) if c == low || c == low + 1))
                .peekable();
            dwords.peek().is_some() && dwords.all(|r| facts.0.contains(&r.1))
        };
        let Some(branch) = p.blocks[b].insts.last() else {
            return false;
        };
        let mut facts: Facts = Default::default();
        facts.0.extend(branch.reads.iter().filter(|r| exec(r)).map(|r| r.1));
        if facts.0.is_empty() {
            return false;
        }
        let step = |(x, from, mut facts): State| -> (bool, Vec<State>) {
            let block = &p.blocks[x];
            let at = block.preds.iter().position(|&q| q == from);
            let merged: Vec<(Value, bool, Option<bool>)> = block
                .phis
                .iter()
                .map(|phi| match at.and_then(|at| phi.args.get(at)) {
                    Some(a) => (phi.value, facts.0.contains(a), facts.1.get(a).copied()),
                    None => (phi.value, false, None),
                })
                .collect();
            let set = |facts: &mut Facts, v: Value, empty: bool, scc: Option<bool>| {
                if empty {
                    facts.0.insert(v);
                } else {
                    facts.0.remove(&v);
                }
                match scc {
                    Some(s) => {
                        facts.1.insert(v, s);
                    }
                    None => {
                        facts.1.remove(&v);
                    }
                }
            };
            for (v, empty, scc) in merged {
                set(&mut facts, v, empty, scc);
            }
            for inst in &block.insts {
                let name = inst.name();
                let none = empty_mask(inst, &facts, EXEC);
                let mut empty = vec![false; inst.writes.len()];
                let mut scc = None;
                if matches!(name, "s_mov_b32" | "s_mov_b64")
                    && inst.reads.len() == inst.writes.len()
                    && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
                {
                    for (e, r) in empty.iter_mut().zip(&inst.reads) {
                        *e = facts.0.contains(&r.1);
                    }
                } else if none && name.contains("saveexec") {
                    let narrows = name.starts_with("s_and_saveexec") || name.starts_with("s_andn1_saveexec");
                    for (e, w) in empty.iter_mut().zip(&inst.writes) {
                        *e = match w.0 {
                            Reg::S(_) if exec(w) => narrows,
                            Reg::S(_) => true,
                            _ => false,
                        };
                    }
                    scc = narrows.then_some(false);
                } else if none && name.starts_with("v_cmp") {
                    empty.fill(true);
                }
                for (e, w) in empty.into_iter().zip(&inst.writes) {
                    set(&mut facts, w.1, e, if w.0 == Reg::Scc { scc } else { None });
                }
            }
            let on = |t: usize, facts: Facts| (t != target && inside[t]).then_some((t, x, facts));
            match block.exit {
                Exit::Jump(t) => (true, on(t, facts).into_iter().collect()),
                Exit::Branch { taken, not_taken } => {
                    let decided = block.insts.last().and_then(|last| match last.name() {
                        "s_cbranch_execz" => empty_mask(last, &facts, EXEC).then_some(taken),
                        "s_cbranch_execnz" => empty_mask(last, &facts, EXEC).then_some(not_taken),
                        "s_cbranch_vccz" => empty_mask(last, &facts, VCC).then_some(taken),
                        "s_cbranch_vccnz" => empty_mask(last, &facts, VCC).then_some(not_taken),
                        name @ ("s_cbranch_scc0" | "s_cbranch_scc1") => last
                            .read(Reg::Scc)
                            .and_then(|v| facts.1.get(&v))
                            .map(|&s| if s == (name == "s_cbranch_scc1") { taken } else { not_taken }),
                        _ => None,
                    });
                    match decided {
                        Some(t) => (true, on(t, facts).into_iter().collect()),
                        None => (
                            false,
                            on(taken, facts.clone()).into_iter().chain(on(not_taken, facts)).collect(),
                        ),
                    }
                }
                Exit::End | Exit::Indirect => (false, Vec::new()),
            }
        };
        let decided_cycle = |start: State| -> bool {
            let mut seen: HashSet<State> = HashSet::new();
            let mut work = vec![start];
            let mut budget = 20_000u32;
            while let Some(start) = work.pop() {
                if !seen.insert(start.clone()) {
                    continue;
                }
                let mut chain = vec![start.clone()];
                let mut at = start;
                loop {
                    budget -= 1;
                    if budget == 0 {
                        return false;
                    }
                    let (decided, next) = step(at);
                    if !decided {
                        work.extend(next);
                        break;
                    }
                    let Some(next) = next.into_iter().next() else {
                        break;
                    };
                    if chain.contains(&next) {
                        return true;
                    }
                    if !seen.insert(next.clone()) {
                        break;
                    }
                    chain.push(next.clone());
                    at = next;
                }
            }
            false
        };
        let any_cycle = |start: State| -> bool {
            let mut visiting = HashSet::new();
            let mut finished = HashSet::new();
            let mut work = vec![(false, start)];
            let mut budget = 20_000u32;
            while let Some((leaving, state)) = work.pop() {
                if leaving {
                    visiting.remove(&state);
                    finished.insert(state);
                    continue;
                }
                if finished.contains(&state) {
                    continue;
                }
                if budget == 0 || !visiting.insert(state.clone()) {
                    return true;
                }
                budget -= 1;
                let (_, next) = step(state.clone());
                work.push((true, state));
                work.extend(next.into_iter().map(|s| (false, s)));
            }
            false
        };
        let reads_lanes = (0..n).filter(|&x| inside[x]).any(|x| {
            p.blocks[x]
                .insts
                .iter()
                .any(|i| i.name().starts_with("v_readfirstlane") || i.name().starts_with("v_readlane"))
        });
        let start: State = (first, b, facts);
        // A loop that provably never ends for a wave with no lane is always guarded. The
        // second test (a region that reads lanes and has any loop at all) is a cautious one
        // that also holds for loops bounded by scalar counters, which end on any wave; it is
        // left out under `stall_guard_off`.
        decided_cycle(start.clone()) || !stall_guard_off() && reads_lanes && any_cycle(start)
    };
    // The region a skip of `b` to `target` leaves out, if it is a pure skip.
    let skipped = |b: usize, target: usize, first: usize| -> Option<Vec<bool>> {
        let mut inside = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if x == target || inside[x] {
                continue;
            }
            if x == b {
                return None; // a loop back to the branch
            }
            inside[x] = true;
            match p.blocks[x].exit {
                Exit::End | Exit::Indirect => return None,
                exit => stack.extend(exit.successors()),
            }
        }
        // entered only through the branch
        for x in (0..n).filter(|&x| inside[x]) {
            if p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]) {
                return None;
            }
        }
        // the join sees no scalar the region changed
        let join = &p.blocks[target];
        for phi in &join.phis {
            let scalar = match phi.reg {
                Reg::S(c) => c != 126 && c != 127,
                Reg::Scc => true,
                Reg::V(_) => false,
            };
            // (a join nothing reads shows no one the difference)
            if !scalar || deep && !live.contains(&phi.value) {
                continue;
            }
            let before: Vec<Value> =
                join.preds.iter().zip(&phi.args).filter(|(q, _)| **q == b).map(|(_, a)| root(*a)).collect();
            let within = join.preds.iter().zip(&phi.args).filter(|(q, _)| inside[**q]).map(|(_, a)| root(*a));
            if within.into_iter().any(|a| !before.contains(&a)) {
                return None;
            }
        }
        // Other ways into the join than the branch and the region (an inner branch that ends
        // together with an outer one) change nothing in that: the lanes that would have
        // skipped arrive from the region instead, with the same scalars.
        if !deep && join.preds.iter().any(|&q| q != b && !inside[q]) {
            return None;
        }
        if stalls(b, target, first, &inside) {
            return None;
        }
        Some(inside)
    };
    let which = (0..n)
        .filter(|&b| {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                return false;
            };
            p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz")
                && (ends(taken) || skipped(b, taken, not_taken).is_some())
        })
        .collect();
    strip(p, which)
}


/// The branches a stripped form of the program left out ([`Left`]), in block order. A block
/// that ends in `s_cbranch_execz` and only goes on is such a branch: [`build`] gives every
/// conditional branch two ways out.
pub(crate) fn left(p: &Program) -> Vec<Left> {
    let n = p.blocks.len();
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let (Exit::Jump(first), Some(last)) = (block.exit, block.insts.last()) else {
            continue;
        };
        if last.name() != "s_cbranch_execz" {
            continue;
        }
        let next = last.machine.offset as i64 + 4 * last.machine.words.len() as i64;
        let target = next + 4 * i64::from(last.machine.words[0] as u16 as i16);
        let at_target = |x: usize| p.blocks[x].offset as i64 == target;
        let mut region = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if at_target(x) || region[x] {
                continue;
            }
            region[x] = true;
            stack.extend(p.blocks[x].exit.successors());
        }
        let ends = (0..n).any(|x| at_target(x) && p.blocks[x].exit == Exit::End);
        let to = (0..n).find(|&x| at_target(x));
        out.push(Left { block: b, region, ends, to });
    }
    out
}
