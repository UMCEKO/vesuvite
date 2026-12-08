use super::graph::compute_rpo_and_graph;
use super::region::{Common, first_common_in_rpo, reaches_any};
use super::*;
use crate::emit_spirv::types::exec_model;
use crate::structure::Bool;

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

fn reach(succs: &[Vec<usize>], in_set: &HashSet<usize>, start: usize) -> HashSet<usize> {
    let mut vis = HashSet::new();
    if !in_set.contains(&start) {
        return vis;
    }
    let mut work = vec![start];
    vis.insert(start);
    while let Some(x) = work.pop() {
        for &y in &succs[x] {
            if in_set.contains(&y) && vis.insert(y) {
                work.push(y);
            }
        }
    }
    vis
}

fn exact_first_common(
    succs: &[Vec<usize>],
    in_set: &HashSet<usize>,
    rpo_pos: &[usize],
    t: usize,
    f: usize,
) -> Option<usize> {
    let rt = reach(succs, in_set, t);
    let rf = reach(succs, in_set, f);
    rt.intersection(&rf).copied().min_by_key(|&x| rpo_pos[x])
}

struct Dag {
    succs: Vec<Vec<usize>>,
    rpo_pos: Vec<usize>,
}

fn random_dag(rng: &mut Rng, n: usize) -> Dag {
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let mut rpo_pos = vec![0; n];
    for (i, &u) in order.iter().enumerate() {
        rpo_pos[u] = i;
    }
    let shape = rng.below(4);
    let mut succs = vec![Vec::new(); n];
    for i in 0..n {
        let u = order[i];
        let fanout = match shape {
            0 => rng.below(3),
            1 => 2,
            _ => 1 + rng.below(2),
        };
        for _ in 0..fanout {
            if i + 1 >= n {
                break;
            }
            let span = if shape == 3 {
                3.min(n - i - 1)
            } else {
                n - i - 1
            };
            let v = order[i + 1 + rng.below(span)];
            if !succs[u].contains(&v) {
                succs[u].push(v);
            }
        }
    }
    Dag { succs, rpo_pos }
}

fn diamond_chain(diamonds: usize) -> Vec<LaneExit> {
    let mut exits = Vec::with_capacity(3 * diamonds + 1);
    for i in 0..diamonds {
        let base = 3 * i;
        exits.push(LaneExit::Branch {
            when: Bool::TRUE,
            taken: base + 1,
            not_taken: base + 2,
        });
        exits.push(LaneExit::Jump(base + 3));
        exits.push(LaneExit::Jump(base + 3));
    }
    exits.push(LaneExit::End);
    exits
}

#[test]
fn first_common_in_rpo_matches_exact_intersection_on_random_dags() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut found = 0;
    let mut disjoint = 0;
    for case in 0..2000 {
        let n = case % 48;
        let dag = random_dag(&mut rng, n.max(1));
        let n = dag.rpo_pos.len();
        let keep = rng.below(5);
        let in_set: HashSet<usize> = (0..n).filter(|_| keep == 0 || rng.below(5) != 0).collect();
        let t = rng.below(n);
        let f = if case % 7 == 0 { t } else { rng.below(n) };
        let (got, pops) = first_common_in_rpo(
            |x| dag.succs[x].as_slice(),
            |x| in_set.contains(&x),
            &dag.rpo_pos,
            t,
            f,
        );
        let want = exact_first_common(&dag.succs, &in_set, &dag.rpo_pos, t, f);
        match want {
            Some(m) => {
                assert_eq!(got, Common::Node(m), "case {case}: t={t} f={f}");
                found += 1;
            }
            None => {
                assert_eq!(got, Common::Disjoint, "case {case}: t={t} f={f}");
                disjoint += 1;
            }
        }
        assert!(pops <= n, "case {case}: {pops} pops on {n} nodes");

        let targets: HashSet<usize> = (0..n).filter(|_| rng.below(6) == 0).collect();
        let start = rng.below(n);
        let want_hit = !reach(&dag.succs, &in_set, start).is_disjoint(&targets);
        let got_hit = reaches_any(
            |x| dag.succs[x].as_slice(),
            |x| in_set.contains(&x),
            &dag.rpo_pos,
            start,
            &targets,
        );
        assert_eq!(got_hit, want_hit, "case {case}: start={start}");
    }
    assert!(
        found > 400 && disjoint > 400,
        "coverage: {found} common, {disjoint} disjoint"
    );
}

#[test]
fn first_common_in_rpo_handles_edge_shapes() {
    let succs = vec![vec![1, 2], vec![3], vec![4], vec![5], vec![5], vec![]];
    let rpo_pos: Vec<usize> = (0..6).collect();
    let all: HashSet<usize> = (0..6).collect();
    let run = |set: &HashSet<usize>, t: usize, f: usize| {
        first_common_in_rpo(
            |x| succs[x].as_slice(),
            |x| set.contains(&x),
            &rpo_pos,
            t,
            f,
        )
        .0
    };
    assert_eq!(run(&all, 1, 2), Common::Node(5));
    assert_eq!(run(&all, 3, 3), Common::Node(3));
    assert_eq!(run(&HashSet::new(), 1, 2), Common::Disjoint);
    let no_merge: HashSet<usize> = [1, 2, 3, 4].into();
    assert_eq!(run(&no_merge, 1, 2), Common::Disjoint);
    let only_t: HashSet<usize> = [1, 3, 5].into();
    assert_eq!(run(&only_t, 1, 2), Common::Disjoint);
    assert_eq!(run(&all, 1, 5), Common::Node(5));
    assert_eq!(run(&all, 3, 1), Common::Node(3));

    let nested = vec![
        vec![1, 6],
        vec![2, 3],
        vec![4],
        vec![4],
        vec![5],
        vec![7],
        vec![7],
        vec![],
    ];
    let rpo8: Vec<usize> = (0..8).collect();
    let all8: HashSet<usize> = (0..8).collect();
    let (got, _) =
        first_common_in_rpo(|x| nested[x].as_slice(), |x| all8.contains(&x), &rpo8, 2, 3);
    assert_eq!(got, Common::Node(4));
    let (got, _) =
        first_common_in_rpo(|x| nested[x].as_slice(), |x| all8.contains(&x), &rpo8, 1, 6);
    assert_eq!(got, Common::Node(7));
}

#[test]
fn non_forward_edges_are_reported_and_reaches_any_stays_exact() {
    let succs = vec![vec![1, 2], vec![3], vec![1], vec![]];
    let rpo_pos: Vec<usize> = (0..4).collect();
    let all: HashSet<usize> = (0..4).collect();
    let (got, _) = first_common_in_rpo(
        |x| succs[x].as_slice(),
        |x| all.contains(&x),
        &rpo_pos,
        3,
        2,
    );
    assert_eq!(got, Common::NonForward);
    let targets: HashSet<usize> = [3].into();
    assert!(reaches_any(
        |x| succs[x].as_slice(),
        |x| all.contains(&x),
        &rpo_pos,
        2,
        &targets
    ));
    let targets: HashSet<usize> = [0].into();
    assert!(!reaches_any(
        |x| succs[x].as_slice(),
        |x| all.contains(&x),
        &rpo_pos,
        2,
        &targets
    ));
}

#[test]
fn diamond_chain_first_common_is_constant_per_diamond() {
    let diamonds = 20_000;
    let exits = diamond_chain(diamonds);
    let (_, rpo_pos, succs, _) = compute_rpo_and_graph(&exits);
    let mut rem: HashSet<usize> = (0..exits.len()).collect();
    let mut cur = 0;
    let mut total_pops = 0;
    let mut merges = 0;
    while let LaneExit::Branch {
        taken, not_taken, ..
    } = exits[cur]
    {
        rem.remove(&cur);
        let (got, pops) = first_common_in_rpo(
            |x| succs[x].as_slice(),
            |x| rem.contains(&x),
            &rpo_pos,
            taken,
            not_taken,
        );
        total_pops += pops;
        let Common::Node(m) = got else {
            panic!("diamond at {cur} has no merge: {got:?}");
        };
        assert_eq!(m, cur + 3);
        let arms: HashSet<usize> = [taken, not_taken].into();
        assert!(!reaches_any(
            |x| succs[x].as_slice(),
            |x| rem.contains(&x),
            &rpo_pos,
            m,
            &arms
        ));
        for x in &arms {
            rem.remove(x);
        }
        merges += 1;
        cur = m;
    }
    assert_eq!(merges, diamonds);
    assert!(
        total_pops <= 4 * diamonds,
        "{total_pops} heap pops for {diamonds} diamonds"
    );
}

#[test]
fn diamond_chain_structurizes_every_diamond_with_its_merge() {
    let diamonds = 20_000;
    let exits = diamond_chain(diamonds);
    let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
    let cfg = analyze_exits(&exits, &mut b, &|_, _| None);
    assert!(cfg.dispatch.is_none());
    assert_eq!(cfg.selection_merges.len(), diamonds);
    for i in 0..diamonds {
        let plan = &cfg.selection_merges[&(3 * i)];
        assert_eq!(
            Some(plan.merge_block),
            cfg.ir_block(3 * i + 3),
            "diamond {i}"
        );
    }
}
