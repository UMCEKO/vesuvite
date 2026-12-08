use super::*;

#[test]
fn commit_headroom_saturates_at_zero() {
    let commit = SystemCommit { used: 60 << 30, limit: 64 << 30 };
    assert_eq!(commit.headroom(), 4 << 30);
    let over_limit = SystemCommit { used: 65 << 30, ..commit };
    assert_eq!(over_limit.headroom(), 0);
}

#[test]
fn only_disk_warmed_unasked_pipelines_become_eligible_for_recreation() {
    let base = Arc::new(Pending::new(Vec::new(), None));
    let quad = Pending::quad_of(&base);
    for pipeline in [&*base, &quad] {
        pipeline.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(!pipeline.release_if_unasked(true));
        assert!(!pipeline.warmed.load(Ordering::Relaxed));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

        pipeline.asked.store(0, Ordering::Relaxed);
        assert!(!pipeline.release_if_unasked(false));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

        pipeline.asked.store(u64::MAX, Ordering::Relaxed);
        assert!(pipeline.release_if_unasked(false));
        assert!(pipeline.warmed.load(Ordering::Relaxed));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }
}

#[test]
fn preload_runs_only_when_asked_for() {
    assert!(!preload_asked(None));
    // `set LARP_PRELOAD=0 && larp ...` in cmd keeps the space before `&&`.
    for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
        assert!(!preload_asked(Some(off)), "{off:?}");
    }
    for on in ["1", " 1 ", "on", "True", "yes"] {
        assert!(preload_asked(Some(on)), "{on:?}");
    }
}

#[test]
fn flush_limit_reads_a_padded_number() {
    assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
    assert_eq!(flush_limit_s(Some("30")), 30);
    assert_eq!(flush_limit_s(Some("30 ")), 30);
    assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
}

#[test]
fn parse_wait_budget_handles_opt_in_values() {
    assert_eq!(parse_wait_budget(None), None);
    assert_eq!(parse_wait_budget(Some("")), None);
    assert_eq!(parse_wait_budget(Some("0")), None);
    assert_eq!(parse_wait_budget(Some(" 0 ")), None);
    assert_eq!(parse_wait_budget(Some("-5")), None);
    assert_eq!(parse_wait_budget(Some("invalid")), None);
    assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
    assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
}

#[cfg(target_os = "linux")]
fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
    })
}

#[cfg(target_os = "linux")]
fn test_gfx(vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, num_rts: u32, topology: u32) -> Arc<Pending> {
    let mut shaders = vec![vs.clone()];
    if let Some(p) = ps {
        shaders.push(p.clone());
    }
    let mut g = GraphicsState::default();
    g.targets.num_render_targets = num_rts;
    g.topology = topology;
    Arc::new(Pending::new(shaders, Some(Box::new(g))))
}

#[cfg(target_os = "linux")]
#[test]
fn order_listed_for_warm_partitions_and_preserves_all_jobs() {
    let vs1 = test_shader("vertex", "vs_01");
    let vs2 = test_shader("vertex", "vs_02");
    let ps1 = test_shader("pixel", "ps_01");
    let ps2 = test_shader("pixel", "ps_02");
    let cs1 = test_shader("compute", "cs_01");

    let g1 = test_gfx(&vs1, Some(&ps1), 1, 3);
    let g1_dup = test_gfx(&vs1, Some(&ps1), 2, 3);
    let g1_quad = Arc::new(Pending::quad_of(&g1));
    let g1_dup_quad = Arc::new(Pending::quad_of(&g1_dup));
    let g2 = test_gfx(&vs2, Some(&ps2), 1, 3);
    let g3_cross_dup = test_gfx(&vs1, Some(&ps2), 1, 3);
    let rect1 = test_gfx(&vs1, Some(&ps1), 1, 19);
    let rect2 = test_gfx(&vs1, Some(&ps2), 1, 19);
    let c1 = Arc::new(Pending::new(vec![cs1.clone()], None));
    let c1_dup = Arc::new(Pending::new(vec![cs1], None));

    let input = vec![
        g1.clone(),
        g1_dup.clone(),
        g1_quad.clone(),
        g1_dup_quad.clone(),
        g2.clone(),
        g3_cross_dup.clone(),
        rect1.clone(),
        rect2.clone(),
        c1.clone(),
        c1_dup.clone(),
    ];
    let mut expected_keys: Vec<String> = input.iter().map(|p| p.key().to_owned()).collect();
    expected_keys.sort();

    let (ordered, unique_len) = order_listed_for_warm(input);
    assert_eq!(ordered.len(), expected_keys.len());
    let mut actual_keys: Vec<String> = ordered.iter().map(|p| p.key().to_owned()).collect();
    actual_keys.sort();
    assert_eq!(actual_keys, expected_keys);

    assert_eq!(unique_len, 7);
    let pos = |p: &Arc<Pending>| ordered.iter().position(|x| Arc::ptr_eq(x, p)).unwrap();
    let gfx_unique_max = [pos(&g1), pos(&g1_quad), pos(&g2), pos(&g3_cross_dup), pos(&rect1), pos(&rect2)]
        .into_iter()
        .max()
        .unwrap();
    let gfx_dup_min = [pos(&g1_dup), pos(&g1_dup_quad)].into_iter().min().unwrap();
    let gfx_dup_max = [pos(&g1_dup), pos(&g1_dup_quad)].into_iter().max().unwrap();
    assert!(gfx_unique_max < gfx_dup_min);
    assert!(gfx_dup_max < pos(&c1));
    assert!(pos(&c1) < pos(&c1_dup));
}

#[cfg(target_os = "linux")]
#[test]
fn only_unique_graphics_jobs_are_stage_jobs() {
    let [vs1, vs2] = [test_shader("vertex", "vs_s1"), test_shader("vertex", "vs_s2")];
    let [ps1, ps2] = [test_shader("pixel", "ps_s1"), test_shader("pixel", "ps_s2")];
    let cs = test_shader("compute", "cs_s1");
    let g1 = test_gfx(&vs1, Some(&ps1), 1, 3);
    let g1_dup = test_gfx(&vs1, Some(&ps1), 2, 3);
    let g2 = test_gfx(&vs2, Some(&ps2), 1, 3);
    let c1 = Arc::new(Pending::new(vec![cs.clone()], None));
    let c1_dup = Arc::new(Pending::new(vec![cs], None));
    let (ordered, _) = order_listed_with_hot(vec![g1.clone(), g1_dup.clone(), g2.clone(), c1.clone(), c1_dup.clone()], &HashSet::new());
    assert_eq!(ordered.len(), 5);
    let stage = |p: &Arc<Pending>| p.stage_job.load(Ordering::Relaxed);
    assert!(stage(&g1) && stage(&g2));
    assert!(!stage(&g1_dup));
    assert!(!stage(&c1) && !stage(&c1_dup));
}

#[cfg(target_os = "linux")]
fn prewarm_count(s: &Arc<Shader>) -> Option<u32> {
    with_prewarm_code(|c| c.refs.get(&(Arc::as_ptr(s) as usize)).map(|(n, _)| *n))
}

#[cfg(target_os = "linux")]
#[test]
fn prewarm_code_keeps_a_shared_shader_until_its_last_job_gives_it_back() {
    let vs = test_shader("vertex", "vs_p1");
    let [ps1, ps2] = [test_shader("pixel", "ps_p1"), test_shader("pixel", "ps_p2")];
    let ptr = |s: &Arc<Shader>| Arc::as_ptr(s) as usize;
    let mut code = PrewarmCode::default();
    let a = [vs.clone(), ps1.clone()];
    let b = [vs.clone(), ps2.clone()];
    code.add_refs(&a);
    code.add_refs(&b);
    assert!(code.keeps(ptr(&vs), 0, 100));
    let gone = code.dec_refs(&a);
    assert_eq!(gone.len(), 1);
    assert!(Arc::ptr_eq(&gone[0], &ps1));
    assert!(code.keeps(ptr(&vs), 0, 100), "still referenced by the second job");
    assert!(!code.keeps(ptr(&ps1), 0, 100));
    let gone = code.dec_refs(&b);
    assert_eq!(gone.len(), 2);
    assert!(!code.keeps(ptr(&vs), 0, 100));
    assert!(code.refs.is_empty());
    assert!(code.dec_refs(&b).is_empty(), "nothing left to give back");
}

#[cfg(target_os = "linux")]
#[test]
fn prewarm_code_budget_refuses_at_its_limit_and_tracks_the_peak() {
    let vs = test_shader("vertex", "vs_b1");
    let ptr = Arc::as_ptr(&vs) as usize;
    let mut code = PrewarmCode::default();
    assert!(!code.keeps(ptr, 10, 100), "not pinned: not kept, not refused");
    assert_eq!((code.peak, code.refused), (0, 0));
    code.add_refs(std::slice::from_ref(&vs));
    assert!(code.keeps(ptr, 99, 100));
    assert!(!code.keeps(ptr, 100, 100));
    assert!(!code.keeps(ptr, 150, 100));
    assert!(code.keeps(ptr, 20, 100));
    assert_eq!((code.peak, code.refused), (150, 2));
    assert_eq!(code.take_all().len(), 1);
    assert!(code.refs.is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn prewarm_code_budget_reads_megabytes_and_zero_disables() {
    assert_eq!(parse_prewarm_code_budget(None), PREWARM_CODE_BUDGET_DEFAULT_MB << 20);
    assert_eq!(parse_prewarm_code_budget(Some("garbage")), PREWARM_CODE_BUDGET_DEFAULT_MB << 20);
    assert_eq!(parse_prewarm_code_budget(Some(" 256 ")), 256 << 20);
    assert_eq!(parse_prewarm_code_budget(Some("0")), 0);
    assert_eq!(parse_prewarm_code_budget(Some("18446744073709551615")), 1 << 40);
}

#[cfg(target_os = "linux")]
#[test]
fn code_refs_give_back_once_and_release_drains_the_rest() {
    let vs = test_shader("vertex", "vs_r1");
    let [ps1, ps2] = [test_shader("pixel", "ps_r1"), test_shader("pixel", "ps_r2")];
    let j1 = test_gfx(&vs, Some(&ps1), 1, 3);
    let j2 = test_gfx(&vs, Some(&ps2), 1, 3);
    for j in [&j1, &j2] {
        j.code_refs.store(true, Ordering::Release);
        with_prewarm_code(|c| c.add_refs(&j.shaders));
    }
    assert_eq!(prewarm_count(&vs), Some(2));
    drop(CodeRefs(&j1));
    drop(CodeRefs(&j1));
    assert_eq!(prewarm_count(&vs), Some(1), "a second end of the same making gives nothing back");
    assert_eq!(prewarm_count(&ps1), None);
    assert_eq!(prewarm_count(&ps2), Some(1));
    release_prewarm_code();
    assert_eq!(prewarm_count(&vs), None);
    assert_eq!(prewarm_count(&ps2), None);
    drop(CodeRefs(&j2));
    assert!(!j2.code_refs.load(Ordering::Acquire));
    assert_eq!(prewarm_count(&vs), None, "given back after the release: no underflow, nothing re-added");
}

#[cfg(target_os = "linux")]
#[test]
fn graphics_prewarm_step_covers_every_residency_and_verdict() {
    use super::super::blobs::WarmCheck;
    use GraphicsPrewarmStep::*;
    let verdicts = [None, Some(WarmCheck::Trusted), Some(WarmCheck::Verified), Some(WarmCheck::Compile)];
    for v in verdicts {
        assert_eq!(graphics_prewarm_step(true, v), FastPath, "{v:?}");
    }
    assert_eq!(graphics_prewarm_step(false, Some(WarmCheck::Trusted)), Probe);
    assert_eq!(graphics_prewarm_step(false, Some(WarmCheck::Verified)), Probe);
    assert_eq!(graphics_prewarm_step(false, Some(WarmCheck::Compile)), Compile);
    assert_eq!(graphics_prewarm_step(false, None), Compile);
}

#[cfg(target_os = "linux")]
#[test]
fn order_listed_with_hot_puts_drawn_graphics_before_other_graphics_and_compute() {
    let [vs1, vs2, vs3] = ["vs_h1", "vs_h2", "vs_h3"].map(|h| test_shader("vertex", h));
    let [ps1, ps2, ps3] = ["ps_h1", "ps_h2", "ps_h3"].map(|h| test_shader("pixel", h));
    let cold1 = test_gfx(&vs1, Some(&ps1), 1, 3);
    let cold2 = test_gfx(&vs2, Some(&ps2), 1, 3);
    let hot = test_gfx(&vs3, Some(&ps3), 1, 3);
    let hot_dup = test_gfx(&vs3, Some(&ps3), 2, 3);
    let compute = Arc::new(Pending::new(vec![test_shader("compute", "cs_h1")], None));
    let drawn: HashSet<String> = [hot.key().to_owned(), hot_dup.key().to_owned()].into();

    let input = vec![cold1.clone(), cold2.clone(), compute.clone(), hot.clone(), hot_dup.clone()];
    let (ordered, _) = order_listed_with_hot(input, &drawn);
    assert_eq!(ordered.len(), 5);
    let pos = |p: &Arc<Pending>| ordered.iter().position(|x| Arc::ptr_eq(x, p)).unwrap();
    assert!(pos(&hot).max(pos(&hot_dup)) < pos(&cold1).min(pos(&cold2)));
    assert!(pos(&cold1).max(pos(&cold2)) < pos(&compute));
    assert!(pos(&hot) < pos(&hot_dup));
}

#[cfg(target_os = "linux")]
#[test]
fn order_listed_with_hot_is_the_plain_order_when_nothing_was_drawn() {
    let [vs1, vs2] = [test_shader("vertex", "vs_n1"), test_shader("vertex", "vs_n2")];
    let [ps1, ps2] = [test_shader("pixel", "ps_n1"), test_shader("pixel", "ps_n2")];
    let jobs = vec![test_gfx(&vs1, Some(&ps1), 1, 3), test_gfx(&vs2, Some(&ps2), 1, 3)];
    let (ordered, unique_len) = order_listed_with_hot(jobs.clone(), &HashSet::new());
    assert_eq!(unique_len, 2);
    assert!(ordered.iter().zip(&jobs).all(|(a, b)| Arc::ptr_eq(a, b)));
}

#[cfg(target_os = "linux")]
#[test]
fn order_listed_for_warm_interleaves_to_avoid_adjacent_shader_convoys() {
    let vs1 = test_shader("vertex", "vs_a");
    let vs2 = test_shader("vertex", "vs_b");
    let vs3 = test_shader("vertex", "vs_c");
    let vs4 = test_shader("vertex", "vs_d");
    let ps1 = test_shader("pixel", "ps_1");
    let ps2 = test_shader("pixel", "ps_2");
    let ps3 = test_shader("pixel", "ps_3");
    let ps4 = test_shader("pixel", "ps_4");
    let ps5 = test_shader("pixel", "ps_5");
    let ps6 = test_shader("pixel", "ps_6");

    let input = vec![
        test_gfx(&vs1, Some(&ps1), 1, 3),
        test_gfx(&vs1, Some(&ps2), 1, 3),
        test_gfx(&vs1, Some(&ps3), 1, 3),
        test_gfx(&vs2, Some(&ps1), 1, 3),
        test_gfx(&vs2, Some(&ps4), 1, 3),
        test_gfx(&vs3, Some(&ps5), 1, 3),
        test_gfx(&vs4, Some(&ps6), 1, 3),
    ];
    let (ordered, unique_len) = order_listed_for_warm(input);
    assert_eq!(unique_len, 7);

    for pair in ordered.windows(2) {
        assert_ne!(pair[0].shaders[0].hash.as_str(), pair[1].shaders[0].hash.as_str());
        assert_ne!(
            pair[0].shaders.get(1).map(|s| s.hash.as_str()),
            pair[1].shaders.get(1).map(|s| s.hash.as_str()),
        );
    }
}

#[test]
fn default_workers_are_capped_by_memory_and_never_exceed_the_processors_share() {
    // 12 threads: 9 by the processors, 8 with 32 GiB (reported as 31).
    assert_eq!(default_workers_for(12, Some(31)), 9);
    assert_eq!(default_workers_for(12, Some(32)), 9);
    assert_eq!(default_workers_for(24, Some(31)), 12);
    assert_eq!(default_workers_for(12, Some(15)), 4);
    assert_eq!(default_workers_for(12, Some(23)), 6);
    assert_eq!(default_workers_for(12, Some(63)), 9);
    assert_eq!(default_workers_for(12, None), 8);
    // A large PC keeps what it had without the cap.
    assert_eq!(default_workers_for(32, Some(63)), 16);
    assert_eq!(default_workers_for(32, Some(127)), 24);
    assert_eq!(default_workers_for(64, Some(255)), 24);
    // Never fewer than 2, and memory never raises the count.
    assert_eq!(default_workers_for(1, Some(7)), 2);
    assert_eq!(default_workers_for(4, Some(127)), 3);
}

fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
    let shader = Arc::new(Shader {
        stage,
        hash: name.to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
    });
    Arc::new(Pending::new(vec![shader], None))
}

fn drained(queue: &mut Queue) -> Vec<String> {
    std::iter::from_fn(|| queue.pop()).map(|p| p.shaders[0].hash.clone()).collect()
}

#[test]
fn queue_makes_asked_first_then_compute_then_graphics() {
    let mut queue = Queue::new();
    let [v1, c1, v2, c2] =
        [pending("vertex", "v1"), pending("compute", "c1"), pending("vertex", "v2"), pending("compute", "c2")];
    for p in [&v1, &c1, &v2, &c2] {
        assert_eq!(queue.push(p, QUEUED), Some(true));
    }
    // Queued again changes nothing; asked for, it goes ahead of all.
    assert_eq!(queue.push(&v1, QUEUED), None);
    assert_eq!(queue.push(&v2, REQUESTED), Some(false));
    assert_eq!(drained(&mut queue), ["v2", "c1", "c2", "v1"]);
    assert_eq!(v1.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn queue_makes_hot_before_compute_and_queued_and_asked_before_hot() {
    let mut queue = Queue::new();
    let [v1, c1, h1, h2, r] = [
        pending("vertex", "v1"),
        pending("compute", "c1"),
        pending("vertex", "h1"),
        pending("vertex", "h2"),
        pending("vertex", "r"),
    ];
    for p in [&v1, &c1] {
        assert_eq!(queue.push(p, QUEUED), Some(true));
    }
    for p in [&h1, &h2] {
        assert_eq!(queue.push(p, HOT), Some(true));
    }
    assert_eq!(queue.push(&r, REQUESTED), Some(true));
    assert_eq!(queue.push(&h1, HOT), None);
    assert_eq!(drained(&mut queue), ["r", "h1", "h2", "c1", "v1"]);
    assert_eq!(h1.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn queue_raises_a_queued_pipeline_to_hot_once_and_passes_over_its_stale_entry() {
    let mut queue = Queue::new();
    let [v1, v2] = [pending("vertex", "v1"), pending("vertex", "v2")];
    queue.push(&v1, QUEUED);
    queue.push(&v2, QUEUED);
    assert_eq!(queue.push(&v2, HOT), Some(false));
    assert_eq!(queue.push(&v2, QUEUED), None);
    assert_eq!(queue.pop_background().map(|p| p.shaders[0].hash.clone()).as_deref(), Some("v2"));
    assert_eq!(drained(&mut queue), ["v1"]);
}

#[test]
fn queue_passes_over_a_hot_pipeline_a_title_thread_claimed() {
    let mut queue = Queue::new();
    let [a, b] = [pending("vertex", "a"), pending("vertex", "b")];
    queue.push(&a, HOT);
    queue.push(&b, HOT);
    a.queue_state.store(MAKING, Ordering::Relaxed);
    assert_eq!(drained(&mut queue), ["b"]);
}

#[test]
fn queue_passes_over_one_a_title_thread_claimed() {
    let mut queue = Queue::new();
    let [a, b] = [pending("compute", "a"), pending("compute", "b")];
    queue.push(&a, QUEUED);
    queue.push(&b, QUEUED);
    a.queue_state.store(MAKING, Ordering::Relaxed);
    assert_eq!(drained(&mut queue), ["b"]);
}

#[test]
fn hold_priority_switch_parses() {
    assert!(parse_raise_in_hold(Some("normal")));
    assert!(parse_raise_in_hold(Some(" 1 ")));
    assert_eq!(parse_raise_in_hold(Some("other")), RAISE_IN_HOLD_DEFAULT);
    assert!(!parse_raise_in_hold(Some("Below")));
    assert_eq!(parse_raise_in_hold(None), RAISE_IN_HOLD_DEFAULT);
}

#[test]
fn the_hold_has_a_worker_for_each_processor_within_the_memory_and_the_extra_leave_after() {
    assert_eq!(hold_workers_for(12, Some(31)), 12);
    assert_eq!(hold_workers_for(12, Some(15)), 4);
    assert_eq!(hold_workers_for(12, Some(23)), 6);
    assert_eq!(hold_workers_for(16, Some(31)), 12);
    assert_eq!(hold_workers_for(32, Some(63)), 16);
    assert_eq!(hold_workers_for(64, Some(255)), 24);
    assert_eq!(hold_workers_for(1, None), 2);
    for (logical, ram) in [(1, None), (4, Some(7)), (12, Some(31)), (32, Some(127)), (128, Some(15))] {
        assert!(hold_workers_for(logical, ram) >= default_workers_for(logical, ram), "{logical} {ram:?}");
    }
    // Workers 0..9 stay; 9..12 leave once the hold is over, not before.
    assert!(!leaves(8, 9, false));
    assert!(!leaves(9, 9, true));
    assert!(leaves(9, 9, false));
    assert!(leaves(11, 9, false));
}

#[test]
fn a_preload_run_leaves_when_the_writer_has_none_queued_or_at_its_limit() {
    let s = Duration::from_secs;
    assert!(!flushed(5, s(0), s(120)));
    assert!(!flushed(5, s(119), s(120)));
    assert!(flushed(5, s(120), s(120)));
    // Not in its first second: the last blobs may not be queued yet.
    assert!(!flushed(0, Duration::from_millis(500), s(120)));
    assert!(flushed(0, s(1), s(120)));
    assert!(flushed(0, s(0), s(0)));
}

#[test]
fn a_wait_is_said_only_when_long_and_in_play() {
    assert!(long_in_play(LONG_WAIT, false));
    assert!(long_in_play(Duration::from_secs(5), false));
    assert!(!long_in_play(LONG_WAIT - Duration::from_millis(1), false));
    assert!(!long_in_play(Duration::from_secs(5), true));
}

#[test]
fn workers_are_raised_only_while_the_title_is_held_and_only_if_asked() {
    assert!(raised_now(true, true));
    assert!(!raised_now(false, true));
    assert!(!raised_now(true, false));
    assert!(!raised_now(false, false));
}

#[test]
fn drawn_pipeline_residency_defaults_on_with_opt_out_and_commit_guard() {
    assert!(parse_keep_drawn_pipelines(None));
    assert!(parse_keep_drawn_pipelines(Some("")));
    assert!(parse_keep_drawn_pipelines(Some("1")));
    assert!(parse_keep_drawn_pipelines(Some("on")));
    assert!(!parse_keep_drawn_pipelines(Some("0")));
    assert!(!parse_keep_drawn_pipelines(Some("off")));
    assert!(!parse_keep_drawn_pipelines(Some("FALSE")));
    assert!(!parse_keep_drawn_pipelines(Some(" no ")));

    assert!(drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES - 1));
    assert!(!drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES));
    assert!(!drawn_commit_headroom_low(16 << 30));
}

#[test]
fn quad_mask_variants_skip_wait_budget_while_normal_pipelines_keep_dropped_once_guard() {
    let b = Some(Duration::from_millis(8));
    // With LARP_QUAD_VARIANT_WAIT=1, an unset budget keeps the default path.
    for lasting in [false, true] {
        for is_quad in [false, true] {
            for dropped_once in [false, true] {
                assert_eq!(budgeted_wait(lasting, is_quad, dropped_once, None, true), BudgetedWait::DefaultPath);
            }
        }
    }
    // Lasting pipelines keep the default wait path.
    assert_eq!(budgeted_wait(true, false, false, b, true), BudgetedWait::DefaultPath);
    assert_eq!(budgeted_wait(true, true, false, b, true), BudgetedWait::DefaultPath);
    // Non-lasting quad_mask variants skip spending wait budget (base fallback).
    assert_eq!(budgeted_wait(false, true, false, b, true), BudgetedWait::SkipQuadVariant);
    assert_eq!(budgeted_wait(false, true, true, b, true), BudgetedWait::SkipQuadVariant);
    // Normal non-lasting pipelines spend budget once, then fall back to DefaultPath.
    assert_eq!(
        budgeted_wait(false, false, false, b, true),
        BudgetedWait::Wait(Duration::from_millis(8))
    );
    assert_eq!(budgeted_wait(false, false, true, b, true), BudgetedWait::DefaultPath);
}

#[test]
fn quad_mask_variants_stay_resident_only_while_commit_headroom_holds() {
    assert!(keeps_quad_variant(true, false));
    // Low Windows commit headroom pauses their retention, as the drawn pipelines'.
    assert!(!keeps_quad_variant(true, true));
    assert!(!keeps_quad_variant(false, false));
    assert!(!keeps_quad_variant(false, true));
}

#[test]
fn quad_mask_variants_are_not_waited_for_by_default() {
    let b = Some(Duration::from_millis(8));
    for budget in [None, b] {
        for dropped_once in [false, true] {
            assert_eq!(budgeted_wait(false, true, dropped_once, budget, false), BudgetedWait::SkipQuadVariant);
            // A lasting variant (a bake target) keeps the default wait.
            assert_eq!(budgeted_wait(true, true, dropped_once, budget, false), BudgetedWait::DefaultPath);
        }
    }
    // Other pipelines are unchanged by it.
    assert_eq!(budgeted_wait(false, false, false, None, false), BudgetedWait::DefaultPath);
    assert_eq!(budgeted_wait(true, false, false, None, false), BudgetedWait::DefaultPath);
    assert_eq!(
        budgeted_wait(false, false, false, b, false),
        BudgetedWait::Wait(Duration::from_millis(8))
    );
}

#[test]
fn blocked_time_counts_the_whole_wait_past_the_frame_budget() {
    // A title thread making a pipeline itself does not stop at `left`:
    // the counter keeps the compile past the budget, which the clamped
    // value used for the give-back would drop.
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let before = BLOCKED_US.load(Ordering::Relaxed);
    run_with_frame_budget(&SPENT, Duration::from_millis(2), 42, |left| {
        assert!(left <= Duration::from_millis(2));
        std::thread::sleep(Duration::from_millis(20));
    });
    let added = BLOCKED_US.load(Ordering::Relaxed).saturating_sub(before);
    assert!(added >= 10_000, "only {added} us of a >=20 ms wait counted");
}
