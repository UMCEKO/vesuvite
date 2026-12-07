use super::*;

pub(in crate::emit_spirv) fn linearize_rpo(b: &SpvBuilder, entry: BlockId) -> Vec<BlockId> {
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

pub(super) fn compute_rpo_and_graph(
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

pub(super) fn compute_dominators(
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

pub(super) fn compute_post_dominators(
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

pub(super) fn intersect_dom(idom: &[Option<usize>], pos: &[usize], mut a: usize, mut b: usize) -> usize {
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

pub(super) fn dominates_with(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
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

pub(super) fn has_irreducible_cycle(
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
