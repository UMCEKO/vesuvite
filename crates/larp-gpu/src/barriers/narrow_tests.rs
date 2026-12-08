use super::*;

const SYNC_DRAW: u32 = 0x2;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_RAYTRACING: u32 = 0x100;
const ACCESS_RENDER_TARGET: u32 = 0x8;

const SHADER_SYNCS: [u32; 5] = [
    SYNC_VERTEX_SHADING,
    SYNC_PIXEL_SHADING,
    SYNC_COMPUTE_SHADING,
    SYNC_NON_PIXEL_SHADING,
    SYNC_ALL_SHADING,
];
const SHADER_ACCESSES: [u32; 3] = [
    ACCESS_CONSTANT_BUFFER,
    ACCESS_SHADER_RESOURCE,
    ACCESS_UNORDERED_ACCESS,
];

fn global(sync: [u32; 2], access: [u32; 2]) -> Global {
    Global { sync, access }
}

fn subsets(bits: &[u32]) -> Vec<u32> {
    (1..1u32 << bits.len())
        .map(|mask| {
            bits.iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 != 0)
                .fold(0, |all, (_, b)| all | b)
        })
        .collect()
}

fn read_of(entries: &[Global]) -> Read {
    let mut read = Read::default();
    for g in entries {
        read.take(*g);
    }
    read
}

const SHADER_PAIR: Global = Global {
    sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
    access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
};

const NOT_TAKEN: Global = Global {
    sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
    access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
};

#[test]
fn shader_only_accepts_every_single_stage_and_access() {
    for sync in SHADER_SYNCS {
        for access in SHADER_ACCESSES {
            assert!(
                global([sync, sync], [access, access]).shader_only(),
                "sync {sync:#x} access {access:#x}"
            );
        }
    }
}

#[test]
fn shader_only_accepts_every_bitmask_combination() {
    let syncs = subsets(&SHADER_SYNCS);
    let accesses = subsets(&SHADER_ACCESSES);
    assert_eq!((syncs.len(), accesses.len()), (31, 7));
    for &before in &syncs {
        for &after in &syncs {
            for &a in &accesses {
                for &b in &accesses {
                    assert!(global([before, after], [a, b]).shader_only());
                }
            }
        }
    }
}

#[test]
fn shader_only_accepts_mixed_stage_pairs() {
    assert!(SHADER_PAIR.shader_only());
    assert!(
        global(
            [SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING, SYNC_ALL_SHADING],
            [
                ACCESS_CONSTANT_BUFFER,
                ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE
            ]
        )
        .shader_only()
    );
    assert!(
        global(
            [SYNC_NON_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]
        )
        .shader_only()
    );
}

#[test]
fn shader_only_rejects_other_syncs_on_either_side() {
    let others = [
        SYNC_NONE,
        SYNC_ALL,
        SYNC_DRAW,
        SYNC_COPY,
        SYNC_RENDER_TARGET,
        SYNC_DEPTH_STENCIL,
        SYNC_EXECUTE_INDIRECT,
        SYNC_RAYTRACING,
    ];
    for other in others {
        assert!(
            !global([other, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE; 2]).shader_only(),
            "before {other:#x}"
        );
        assert!(
            !global([SYNC_COMPUTE_SHADING, other], [ACCESS_SHADER_RESOURCE; 2]).shader_only(),
            "after {other:#x}"
        );
    }
}

#[test]
fn shader_only_rejects_other_accesses_on_either_side() {
    let others = [
        ACCESS_COMMON,
        ACCESS_NO_ACCESS,
        ACCESS_RENDER_TARGET,
        ACCESS_INDIRECT_ARGUMENT,
        ACCESS_COPY_SOURCE,
        ACCESS_COPY_DEST,
        ACCESS_DEPTH_STENCIL_WRITE,
    ];
    for other in others {
        assert!(
            !global([SYNC_COMPUTE_SHADING; 2], [other, ACCESS_SHADER_RESOURCE]).shader_only(),
            "before {other:#x}"
        );
        assert!(
            !global([SYNC_COMPUTE_SHADING; 2], [ACCESS_SHADER_RESOURCE, other]).shader_only(),
            "after {other:#x}"
        );
    }
}

#[test]
fn shader_only_rejects_a_stray_bit_beside_valid_ones() {
    let stray_sync = SYNC_COMPUTE_SHADING | SYNC_COPY;
    let stray_access = ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE;
    assert!(
        !global(
            [stray_sync, SYNC_COMPUTE_SHADING],
            [ACCESS_SHADER_RESOURCE; 2]
        )
        .shader_only()
    );
    assert!(
        !global(
            [SYNC_COMPUTE_SHADING, stray_sync],
            [ACCESS_SHADER_RESOURCE; 2]
        )
        .shader_only()
    );
    assert!(
        !global(
            [SYNC_ALL | SYNC_ALL_SHADING; 2],
            [ACCESS_SHADER_RESOURCE; 2]
        )
        .shader_only()
    );
    assert!(
        !global(
            [SYNC_COMPUTE_SHADING; 2],
            [stray_access, ACCESS_SHADER_RESOURCE]
        )
        .shader_only()
    );
    assert!(
        !global(
            [SYNC_COMPUTE_SHADING; 2],
            [ACCESS_SHADER_RESOURCE, stray_access]
        )
        .shader_only()
    );
    assert!(
        !global(
            [SYNC_COMPUTE_SHADING; 2],
            [
                ACCESS_NO_ACCESS | ACCESS_UNORDERED_ACCESS,
                ACCESS_SHADER_RESOURCE
            ]
        )
        .shader_only()
    );
}

#[test]
fn shader_only_rejects_the_full_barrier_and_the_indirect_pair() {
    assert!(!FULL.shader_only());
    let indirect = global(
        [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
    );
    assert!(!indirect.shader_only());
}

#[test]
fn shader_only_pairs_are_all_taken_by_a_global_barrier() {
    for &a in &subsets(&SHADER_ACCESSES) {
        for &b in &subsets(&SHADER_ACCESSES) {
            assert!(
                global([SYNC_COMPUTE_SHADING; 2], [a, b]).global_takes(),
                "{a:#x} > {b:#x}"
            );
        }
    }
    assert!(!NOT_TAKEN.global_takes());
    assert!(!NOT_TAKEN.shader_only());
}

const SYNC_DEPTH_TO_PIXEL: [u32; 2] = [SYNC_DEPTH_STENCIL, SYNC_PIXEL_SHADING];

fn refused_pairs() -> [(&'static str, Global); 6] {
    [
        (
            "RENDER_TARGET > SRV",
            global(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            ),
        ),
        (
            "DEPTH_STENCIL_WRITE > SRV",
            global(
                SYNC_DEPTH_TO_PIXEL,
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
            ),
        ),
        (
            "COMMON > UAV",
            global(
                [SYNC_ALL, SYNC_COMPUTE_SHADING],
                [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
            ),
        ),
        (
            "NO_ACCESS > SRV",
            global(
                [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
            ),
        ),
        (
            "UAV > NO_ACCESS",
            global(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS],
            ),
        ),
        (
            "NO_ACCESS > NO_ACCESS",
            global(
                [SYNC_COPY, SYNC_COMPUTE_SHADING],
                [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
            ),
        ),
    ]
}

fn any_access_of(g: Global) -> Global {
    global(g.sync, [ACCESS_COMMON; 2])
}

#[test]
fn the_refused_pairs_are_refused_by_a_global_barrier() {
    for (name, g) in refused_pairs() {
        assert!(!g.global_takes(), "{name}");
    }
}

#[test]
fn without_narrowing_each_refused_pair_is_given_any_access() {
    for (name, g) in refused_pairs() {
        let mut read = read_of(&[g]);
        assert_eq!(read.kept, [g], "{name}");
        read.host_access_with(false);
        assert_eq!(read.kept, [any_access_of(g)], "{name}");
        assert_eq!(read.any_access, 1, "{name}");
    }
}

#[test]
fn without_narrowing_every_refused_pair_of_a_batch_is_counted() {
    let entries: Vec<Global> = refused_pairs().iter().map(|(_, g)| *g).collect();
    let mut read = read_of(&entries);
    read.host_access_with(false);
    assert_eq!(
        read.kept,
        entries
            .iter()
            .copied()
            .map(any_access_of)
            .collect::<Vec<_>>()
    );
    assert_eq!(read.any_access, 6);
}

#[test]
fn without_narrowing_a_taken_shader_pair_stays_exact() {
    let mut read = read_of(&[SHADER_PAIR]);
    read.host_access_with(false);
    assert_eq!(read.kept, [SHADER_PAIR]);
    assert_eq!(read.any_access, 0);
}

#[cfg(not(target_os = "linux"))]
#[test]
fn off_linux_host_access_always_widens() {
    for (name, g) in refused_pairs() {
        let mut read = read_of(&[g]);
        read.host_access();
        assert_eq!(read.kept, [any_access_of(g)], "{name}");
        assert_eq!(read.any_access, 1, "{name}");
    }
}

#[test]
fn narrowing_keeps_each_refused_pair_exact() {
    for (name, g) in refused_pairs() {
        let mut read = read_of(&[g]);
        read.host_access_with(true);
        assert_eq!(read.kept, [g], "{name}");
        assert_eq!(read.any_access, 0, "{name}");
    }
}

#[test]
fn narrowing_keeps_a_whole_mixed_batch_exact() {
    let mut entries: Vec<Global> = refused_pairs().iter().map(|(_, g)| *g).collect();
    entries.extend([SHADER_PAIR, NOT_TAKEN, FULL]);
    let mut read = read_of(&entries);
    read.host_access_with(true);
    assert_eq!(read.kept, entries);
    assert_eq!(read.any_access, 0);
}

#[test]
fn narrowing_keeps_a_shader_only_batch_exact() {
    let entries = [
        SHADER_PAIR,
        global(
            [SYNC_VERTEX_SHADING, SYNC_ALL_SHADING],
            [ACCESS_CONSTANT_BUFFER, ACCESS_UNORDERED_ACCESS],
        ),
        global(
            [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS; 2],
        ),
    ];
    let mut read = read_of(&entries);
    read.host_access_with(true);
    assert_eq!(read.kept, entries);
    assert_eq!(read.any_access, 0);
}

#[test]
fn narrowing_never_changes_a_sync() {
    let mut entries: Vec<Global> = refused_pairs().iter().map(|(_, g)| *g).collect();
    entries.extend([SHADER_PAIR, NOT_TAKEN, FULL]);
    let syncs: Vec<[u32; 2]> = entries.iter().map(|g| g.sync).collect();
    for narrow in [false, true] {
        let mut read = read_of(&entries);
        read.host_access_with(narrow);
        assert_eq!(
            read.kept.iter().map(|g| g.sync).collect::<Vec<_>>(),
            syncs,
            "narrow {narrow}"
        );
    }
}

#[test]
fn narrowing_an_empty_batch_does_nothing() {
    for narrow in [false, true] {
        let mut read = Read::default();
        read.host_access_with(narrow);
        assert!(read.kept.is_empty());
        assert_eq!(read.any_access, 0);
    }
}

#[test]
fn dropped_entries_stay_dropped_with_or_without_narrowing() {
    let before_none = global(
        [SYNC_NONE, SYNC_COMPUTE_SHADING],
        [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
    );
    let after_none = global([SYNC_COPY, SYNC_NONE], [ACCESS_COPY_SOURCE, ACCESS_COMMON]);
    for narrow in [false, true] {
        let mut read = read_of(&[before_none, SHADER_PAIR, after_none]);
        assert_eq!(read.dropped, [1, 1]);
        assert_eq!(read.kept, [SHADER_PAIR]);
        read.host_access_with(narrow);
        assert_eq!(read.kept, [SHADER_PAIR]);
        assert_eq!(read.dropped, [1, 1]);
        assert_eq!(read.any_access, 0);
    }
}

#[test]
fn a_batch_of_only_dropped_entries_stays_empty() {
    for narrow in [false, true] {
        let mut read = read_of(&[global(
            [SYNC_NONE, SYNC_COMPUTE_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
        )]);
        read.host_access_with(narrow);
        assert!(read.kept.is_empty());
        assert_eq!(read.any_access, 0);
    }
}

#[test]
fn an_unknown_value_becomes_the_full_barrier_and_is_kept() {
    let mut read = read_of(&[
        SHADER_PAIR,
        global([SYNC_RAYTRACING; 2], [ACCESS_SHADER_RESOURCE; 2]),
    ]);
    assert_eq!(read.kept, [SHADER_PAIR, FULL]);
    read.host_access_with(true);
    assert_eq!(read.kept, [SHADER_PAIR, FULL]);
}

#[test]
fn non_pixel_shading_entries_are_kept_exact() {
    let entry = global([SYNC_NON_PIXEL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2]);
    assert_eq!(read_of(&[entry]).kept, [entry]);
}

#[test]
fn non_pixel_shading_with_sync_after_none_is_dropped() {
    let read = read_of(&[global(
        [SYNC_NON_PIXEL_SHADING, SYNC_NONE],
        [ACCESS_SHADER_RESOURCE; 2],
    )]);
    assert!(read.kept.is_empty());
    assert_eq!(read.dropped, [0, 1]);
}

#[test]
fn uav_narrow_is_on_only_for_one() {
    assert!(!parse_uav_narrow(None));
    assert!(!parse_uav_narrow(Some("0")));
    assert!(parse_uav_narrow(Some("1")));
    assert!(!parse_uav_narrow(Some("true")));
    assert!(!parse_uav_narrow(Some("false")));
    assert!(!parse_uav_narrow(Some("")));
}

fn indirect_entry() -> Global {
    global(
        [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        [ACCESS_RENDER_TARGET, ACCESS_INDIRECT_ARGUMENT],
    )
}

#[test]
fn widen_and_orders_indirect_are_intact_when_narrowing() {
    let mut read = Read::default();
    read.keep(SHADER_PAIR);
    read.keep(indirect_entry());
    assert!(read.orders_indirect);
    read.widen();
    let widened_sync = [
        SYNC_COMPUTE_SHADING,
        SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING,
    ];
    let widened_access = [
        ACCESS_RENDER_TARGET,
        ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE,
    ];
    assert_eq!(read.widened, 1);
    assert_eq!(read.kept[1], global(widened_sync, widened_access));
    read.host_access_with(true);
    assert_eq!(
        read.kept,
        [SHADER_PAIR, global(widened_sync, widened_access)]
    );
    assert_eq!(read.widened, 1);
    assert_eq!(read.any_access, 0);
    assert!(read.orders_indirect);
}

#[test]
fn widen_is_followed_by_any_access_when_not_narrowing() {
    let mut read = Read::default();
    read.keep(indirect_entry());
    read.widen();
    read.host_access_with(false);
    let widened_sync = [
        SYNC_COMPUTE_SHADING,
        SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING,
    ];
    assert_eq!(read.kept, [global(widened_sync, [ACCESS_COMMON; 2])]);
    assert_eq!(read.widened, 1);
    assert_eq!(read.any_access, 1);
    assert!(read.orders_indirect);
}

#[test]
fn widen_leaves_a_shader_only_batch_alone() {
    let mut read = read_of(&[SHADER_PAIR]);
    read.widen();
    assert_eq!(read.widened, 0);
    assert!(!read.orders_indirect);
    read.host_access_with(true);
    assert_eq!(read.kept, [SHADER_PAIR]);
}

fn shading_rate_pairs() -> [(&'static str, Global); 2] {
    [
        (
            "RENDER_TARGET > SHADING_RATE_SOURCE",
            global(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADING_RATE_SOURCE],
            ),
        ),
        (
            "UAV > SHADING_RATE_SOURCE",
            global(
                [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADING_RATE_SOURCE],
            ),
        ),
    ]
}

#[test]
fn narrowing_still_widens_a_refused_shading_rate_pair() {
    for (name, g) in shading_rate_pairs() {
        assert!(!g.global_takes(), "{name}");
        let mut read = read_of(&[g]);
        assert_eq!(read.kept, [g], "{name}");
        read.host_access_with(true);
        assert_eq!(read.kept, [any_access_of(g)], "{name}");
        assert_eq!(read.any_access, 1, "{name}");
    }
}

#[test]
fn narrowing_widens_only_the_shading_rate_entries_of_a_batch() {
    let [(_, rate_target), (_, rate_uav)] = shading_rate_pairs();
    let exact = refused_pairs()[0].1;
    let mut read = read_of(&[exact, rate_target, SHADER_PAIR, rate_uav]);
    read.host_access_with(true);
    assert_eq!(
        read.kept,
        [
            exact,
            any_access_of(rate_target),
            SHADER_PAIR,
            any_access_of(rate_uav)
        ]
    );
    assert_eq!(read.any_access, 2);
}

#[test]
fn narrowing_keeps_a_taken_shading_rate_pair_exact() {
    let taken = global(
        [SYNC_PIXEL_SHADING; 2],
        [ACCESS_SHADER_RESOURCE, ACCESS_SHADING_RATE_SOURCE],
    );
    assert!(taken.global_takes());
    for narrow in [false, true] {
        let mut read = read_of(&[taken]);
        read.host_access_with(narrow);
        assert_eq!(read.kept, [taken], "narrow {narrow}");
        assert_eq!(read.any_access, 0, "narrow {narrow}");
    }
}

#[test]
fn shading_rate_pairs_are_widened_the_same_with_and_without_narrowing() {
    for (name, g) in shading_rate_pairs() {
        let [mut off, mut on] = [read_of(&[g]), read_of(&[g])];
        off.host_access_with(false);
        on.host_access_with(true);
        assert_eq!(off.kept, on.kept, "{name}");
        assert_eq!(off.any_access, on.any_access, "{name}");
    }
}
