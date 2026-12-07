use super::*;

#[test]
fn repeated_copy_spans_keep_the_last_input_index() {
    let mut batch = Vec::new();
    for _ in 0..32 {
        batch.extend([(1, 12, 7), (2, 12, 7), (1, 19, 7)]);
    }
    let runs = copy_runs_core(batch.len(), |i| batch[i]);
    assert_eq!(runs, vec![vec![93, 94, 95]]);
    assert_eq!(runs, copy_runs_ref(&batch));

    // A shorter write at the same start, a partial overlap, and
    // an empty span must retain the general planner's semantics.
    for tail in [(1, 12, 5), (1, 18, 3), (1, 19, 0)] {
        batch.push(tail);
        assert_eq!(copy_runs_core(batch.len(), |i| batch[i]), copy_runs_ref(&batch));
        batch.pop();
    }
}

fn copy_runs_ref(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
    if copies.is_empty() {
        return Vec::new();
    }
    if copies.len() == 1 {
        return vec![vec![0]];
    }
    let mut later: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
    let mut kept = vec![false; copies.len()];
    let mut scratch = Vec::new();
    for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
        let later = later.entry(to).or_default();
        if !later.covers(at, at + len) {
            kept[i] = true;
            later.add(at, at + len, &mut scratch);
        }
    }
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut run: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
    for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
        if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
            runs.push(Vec::new());
            run.clear();
        }
        run.entry(to).or_default().add(at, at + len, &mut scratch);
        if let Some(last) = runs.last_mut() {
            last.push(i);
        }
    }
    runs
}

#[test]
fn copy_runs_matches_reference_fuzz() {
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let fixed: Vec<Vec<(usize, u64, u64)>> = vec![
        vec![],
        vec![(1, 0, 16)],
        vec![(1, 0, 20), (1, 0, 10), (1, 10, 10)],
        vec![(1, 5, 10), (1, 0, 10), (1, 10, 10)],
        vec![(1, 0, 10), (1, 10, 10), (1, 5, 10)],
        vec![(1, 5, 0), (1, 0, 5), (1, 5, 10)],
        vec![(1, 0, 5), (1, 5, 0), (1, 5, 10)],
        vec![(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
    ];
    for case in &fixed {
        let expected = copy_runs_ref(case);
        let actual = copy_runs_core(case.len(), |i| case[i]);
        assert_eq!(actual, expected, "fixed case failed: {case:?}");
    }
    for _ in 0..2000 {
        let n = (next() % 40) as usize;
        let bufs = 1 + (next() % 5) as usize;
        let max_off = 1 + (next() % 64);
        let mut case = Vec::with_capacity(n);
        for _ in 0..n {
            let to = 1 + (next() as usize % bufs);
            let at = next() % max_off;
            let len = if next() % 20 == 0 { 0 } else { 1 + (next() % 16) };
            case.push((to, at, len));
        }
        let expected = copy_runs_ref(&case);
        let actual = copy_runs_core(case.len(), |i| case[i]);
        assert_eq!(actual, expected, "fuzz case failed: {case:?}");
    }
}
