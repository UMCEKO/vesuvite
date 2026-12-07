use super::{NvidiaShadowPolicy, nvidia_shadow_policy};

#[cfg(target_os = "linux")]
#[test]
fn patch_replaced_spirv_heap_limits_remaps_u32_constants_only() {
    let words = vec![
        0x0723_0203, 0x0001_0500, 0, 16, 0,
        (4 << 16) | 21, 1, 32, 0,
        (4 << 16) | 21, 2, 32, 1,
        (3 << 16) | 22, 3, 32,
        (4 << 16) | 43, 1, 4, 606_783,
        (4 << 16) | 43, 1, 5, 606_782,
        (4 << 16) | 43, 1, 6, 999_999,
        (4 << 16) | 43, 1, 7, 123_456,
        (4 << 16) | 43, 2, 8, 606_783,
        (4 << 16) | 43, 3, 9, 999_999,
    ];
    let patched = super::patch_replaced_spirv_heap_limits(&words, 487_423, 487_422, 524_287);
    assert_eq!(patched[19], 487_423);
    assert_eq!(patched[23], 487_422);
    assert_eq!(patched[27], 524_287);
    assert_eq!(patched[31], 123_456);
    assert_eq!(patched[35], 606_783);
    assert_eq!(patched[39], 999_999);

    let unchanged = super::patch_replaced_spirv_heap_limits(&words, 606_783, 606_782, 999_999);
    assert_eq!(unchanged, words);
}

#[test]
fn replacement_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts() {
    use std::path::Path;
    let repo = Path::new("repo");
    let target = repo.join("target");
    // `cargo build --release -p larp`: target\release\larp.exe, and build.rs
    // writes target\shader-replace, one level up.
    let plain = target.join("release");
    assert_eq!(
        super::candidates(&plain),
        vec![
            plain.join(super::FOLDER_NAME),
            target.join(super::FOLDER_NAME),
            repo.join(super::FOLDER_NAME),
        ]
    );
    // `--target x86_64-pc-windows-msvc`: target\<target>\release\larp.exe,
    // two levels up, as before.
    let explicit = target.join("x86_64-pc-windows-msvc").join("release");
    assert_eq!(super::candidates(&explicit)[2], target.join(super::FOLDER_NAME));
}

#[test]
fn folder_name_separates_diagnostics_and_release_builds() {
    #[cfg(all(target_os = "linux", not(feature = "diagnostics")))]
    assert_eq!(super::FOLDER_NAME, "shader-replace-spv");
    #[cfg(all(target_os = "linux", feature = "diagnostics"))]
    assert_eq!(super::FOLDER_NAME, "shader-replace-spv-diag");
    #[cfg(all(not(target_os = "linux"), not(feature = "diagnostics")))]
    assert_eq!(super::FOLDER_NAME, "shader-replace");
    #[cfg(all(not(target_os = "linux"), feature = "diagnostics"))]
    assert_eq!(super::FOLDER_NAME, "shader-replace-diag");
}

#[test]
fn replacement_hash_uses_inline_u64_and_preserves_filename_format() {
    assert_eq!(
        std::mem::size_of::<super::ReplacementHash>(),
        std::mem::size_of::<u64>()
    );
    let hash = super::ReplacementHash::parse("191ecaed66eea3b1").unwrap();
    assert_eq!(hash.0, 0x191ecaed66eea3b1);

    assert!(super::ReplacementHash::parse("191ECAED66EEA3B1").is_none());
    assert!(super::ReplacementHash::parse("191ecaed66eea3").is_none());
    assert!(super::ReplacementHash::parse("191ecaed66eea3bZ").is_none());
    let (parsed, stage, _) = super::key("191ecaed66eea3b1.compute.dxil", ".dxil").unwrap();
    assert_eq!(super::ReplacementHash::parse(&parsed), Some(hash));
    assert_eq!(stage, "compute");
    assert!(super::key("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
}

#[test]
fn nvidia_shadow_policy_scopes_oom_workaround_to_blackwell_and_selects_od() {
    const H: &str = "191ecaed66eea3b1";
    assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(61742), false, true), NvidiaShadowPolicy::UseO3);
    assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(61692), false, false), NvidiaShadowPolicy::UseO3);

    for drv in [61656, 61664, 61692, 61714] {
        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, true), NvidiaShadowPolicy::UseOd);
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, Some(drv), true, false),
            NvidiaShadowPolicy::SkipMissingOd
        );
    }

    assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(62147), true, true), NvidiaShadowPolicy::UseO3);
    assert_eq!(nvidia_shadow_policy(H, "compute", None, None, true, true), NvidiaShadowPolicy::UseO3);

    assert_eq!(nvidia_shadow_policy(H, "compute", Some("1"), Some(61664), true, true), NvidiaShadowPolicy::UseO3);
    assert_eq!(nvidia_shadow_policy(H, "compute", Some("o3"), Some(61664), true, true), NvidiaShadowPolicy::UseO3);
    assert_eq!(nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, true), NvidiaShadowPolicy::UseOd);
    assert_eq!(nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, false), NvidiaShadowPolicy::UseO3);
    assert_eq!(nvidia_shadow_policy(H, "compute", Some("0"), Some(61742), false, true), NvidiaShadowPolicy::SkipByOverride);
    assert_eq!(nvidia_shadow_policy(H, "compute", Some("off"), Some(62147), true, true), NvidiaShadowPolicy::SkipByOverride);
    assert_eq!(nvidia_shadow_policy(H, "compute", Some("0"), Some(62147), true, true), NvidiaShadowPolicy::SkipByOverride);
    assert_eq!(nvidia_shadow_policy("07c93bfb77fecebb", "compute", Some("0"), Some(61664), true, true), NvidiaShadowPolicy::UseO3);
}
