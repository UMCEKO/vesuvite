use super::demote::euler_dom;

fn reference_dom(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    if a == b {
        return true;
    }
    while let Some(p) = idom[b] {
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

fn compute_idom(succs: &[Vec<usize>]) -> Vec<Option<usize>> {
    let m = succs.len();
    let mut preds = vec![Vec::new(); m];
    for (i, ss) in succs.iter().enumerate() {
        for &s in ss {
            preds[s].push(i);
        }
    }
    let mut idom = vec![None; m];
    if m == 0 {
        return idom;
    }
    idom[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for u in 1..m {
            let mut new_idom = None;
            for &p in &preds[u] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(mut cur) => {
                        let mut a = p;
                        while a != cur {
                            while a > cur {
                                a = idom[a].expect("idom");
                            }
                            while cur > a {
                                cur = idom[cur].expect("idom");
                            }
                        }
                        a
                    }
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

fn assert_equivalent(idom: &[Option<usize>]) {
    let (tin, tout) = euler_dom(idom);
    assert_eq!(tin.len(), idom.len());
    assert_eq!(tout.len(), idom.len());
    let dom = |a: usize, b: usize| {
        a == b
            || (tin[a] != u32::MAX && tin[b] != u32::MAX && tin[a] <= tin[b] && tout[b] <= tout[a])
    };
    for a in 0..idom.len() {
        for b in 0..idom.len() {
            assert_eq!(dom(a, b), reference_dom(idom, a, b), "a={a} b={b} idom={idom:?}");
        }
    }
}

fn assert_cfg_equivalent(succs: &[Vec<usize>]) {
    assert_equivalent(&compute_idom(succs));
}

fn renumber_rpo(succs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let m = succs.len();
    let mut seen = vec![false; m];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (u, ref mut i)) = stack.last_mut() {
        if let Some(&s) = succs[u].get(*i) {
            *i += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(u);
            stack.pop();
        }
    }
    post.reverse();
    post.extend((0..m).filter(|&u| !seen[u]));
    let mut new_id = vec![0; m];
    for (n, &old) in post.iter().enumerate() {
        new_id[old] = n;
    }
    post.iter()
        .map(|&old| succs[old].iter().map(|&s| new_id[s]).collect())
        .collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn euler_dom_empty_and_single() {
    let (tin, tout) = euler_dom(&[]);
    assert!(tin.is_empty() && tout.is_empty());
    assert_equivalent(&[Some(0)]);
    assert_cfg_equivalent(&[vec![0]]);
}

#[test]
fn euler_dom_diamond_and_loops() {
    assert_cfg_equivalent(&[vec![1, 2], vec![3], vec![3], vec![]]);
    assert_cfg_equivalent(&[vec![1], vec![2], vec![1, 3], vec![]]);
    assert_cfg_equivalent(&[vec![1], vec![2, 4], vec![3], vec![1], vec![]]);
    assert_cfg_equivalent(&[vec![1], vec![1, 2], vec![]]);
}

#[test]
fn euler_dom_unreachable_blocks() {
    let succs = vec![vec![1], vec![], vec![3], vec![2, 1], vec![4]];
    let idom = compute_idom(&succs);
    assert_eq!(idom[2], None);
    assert_eq!(idom[3], None);
    assert_eq!(idom[4], None);
    assert_equivalent(&idom);
    let (tin, _) = euler_dom(&idom);
    assert_eq!(tin[4], u32::MAX);
    assert_ne!(tin[1], u32::MAX);
}

#[test]
fn euler_dom_deep_linear_chain_does_not_overflow_stack() {
    let n: usize = 25_000;
    let idom: Vec<Option<usize>> = (0..n).map(|i| Some(i.saturating_sub(1))).collect();
    let (tin, tout) = euler_dom(&idom);
    for i in [0, 1, 2, n / 2, n - 2, n - 1] {
        for j in [0, 1, 2, n / 2, n - 2, n - 1] {
            let got = i == j
                || (tin[i] != u32::MAX && tin[j] != u32::MAX && tin[i] <= tin[j] && tout[j] <= tout[i]);
            assert_eq!(got, i <= j, "i={i} j={j}");
        }
    }
}

#[test]
fn euler_dom_random_trees_match_reference() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..200 {
        let m = 1 + rng.below(40);
        let mut idom = vec![None; m];
        idom[0] = Some(0);
        for u in 1..m {
            if rng.below(6) != 0 {
                let mut p = rng.below(u);
                while idom[p].is_none() {
                    p = rng.below(u);
                }
                idom[u] = Some(p);
            }
        }
        assert_equivalent(&idom);
    }
}

#[test]
fn euler_dom_random_cfgs_match_reference() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for _ in 0..300 {
        let m = 1 + rng.below(30);
        let succs: Vec<Vec<usize>> = (0..m)
            .map(|_| (0..rng.below(4)).map(|_| rng.below(m)).collect())
            .collect();
        assert_cfg_equivalent(&renumber_rpo(&succs));
    }
}
