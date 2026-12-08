use ash::vk;

use super::{
    CacheMode, CompileScope, FxHashMap, PipelineId, SingleFlightCache, create_flags_for,
    desc_create_flags_for, in_memory_cache_policy, load_initial_pipeline_cache, make_pipeline_id,
    pipeline_cache_key, pipeline_cache_path, pipeline_id_parts, should_mark_dirty,
    should_skip_cache_shrink, vk_cache_header_valid, vk_err,
};

const MODE_PLAIN: CacheMode = CacheMode {
    maintenance8: false,
    descriptor_buffer: false,
};
const MODE_MAINT8: CacheMode = CacheMode {
    maintenance8: true,
    descriptor_buffer: false,
};
const MODE_DESCBUF: CacheMode = CacheMode {
    maintenance8: false,
    descriptor_buffer: true,
};
const MODE_MAINT8_DESCBUF: CacheMode = CacheMode {
    maintenance8: true,
    descriptor_buffer: true,
};

fn make_cache_header(
    header_size: u32,
    ver: u32,
    vendor: u32,
    device: u32,
    uuid: [u8; 16],
) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[0..4].copy_from_slice(&header_size.to_le_bytes());
    h[4..8].copy_from_slice(&ver.to_le_bytes());
    h[8..12].copy_from_slice(&vendor.to_le_bytes());
    h[12..16].copy_from_slice(&device.to_le_bytes());
    h[16..32].copy_from_slice(&uuid);
    h
}

#[test]
fn pipeline_cache_header_validation() {
    let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let valid = make_cache_header(32, 1, 0x10DE, 0x2684, uuid);
    assert!(vk_cache_header_valid(&valid, 64, 0x10DE, 0x2684, &uuid));
    assert!(vk_cache_header_valid(&valid, 32, 0x10DE, 0x2684, &uuid));
    let bad_size = make_cache_header(16, 1, 0x10DE, 0x2684, uuid);
    assert!(!vk_cache_header_valid(&bad_size, 64, 0x10DE, 0x2684, &uuid));
    let oversize = make_cache_header(128, 1, 0x10DE, 0x2684, uuid);
    assert!(!vk_cache_header_valid(&oversize, 64, 0x10DE, 0x2684, &uuid));
    let bad_ver = make_cache_header(32, 2, 0x10DE, 0x2684, uuid);
    assert!(!vk_cache_header_valid(&bad_ver, 64, 0x10DE, 0x2684, &uuid));
    assert!(!vk_cache_header_valid(&valid, 64, 0x1002, 0x2684, &uuid));
    assert!(!vk_cache_header_valid(&valid, 64, 0x10DE, 0x2685, &uuid));
    let mut other_uuid = uuid;
    other_uuid[15] ^= 0xFF;
    assert!(!vk_cache_header_valid(&valid, 64, 0x10DE, 0x2684, &other_uuid));
}

#[test]
fn desc_create_flags_follow_the_descriptor_buffer_decision() {
    assert_eq!(
        desc_create_flags_for(false),
        vk::PipelineCreateFlags::empty()
    );
    assert_eq!(
        desc_create_flags_for(true),
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
}

#[test]
fn pipeline_cache_shrink_guard() {
    assert!(should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 98_000_000));
    assert!(should_skip_cache_shrink(1_500_000_000, 1_600_000_000, 1_550_000_000));
    assert!(!should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 1_500_000_000));
    assert!(!should_skip_cache_shrink(1_500_000_000, 1_500_000_000, 1_600_000_000));
    assert!(!should_skip_cache_shrink(0, 1_500_000_000, 98_000_000));
    assert!(!should_skip_cache_shrink(1_500_000_000, 0, 98_000_000));
    assert!(!should_skip_cache_shrink(0, 0, 98_000_000));
}

#[test]
fn pipeline_id_slot_mapping_preserves_nonzero_index() {
    let id = make_pipeline_id(0, 1);
    assert_eq!(id.index(), 1);
    assert_eq!(pipeline_id_parts(id), (0, 1));
    let recycled = make_pipeline_id(42, 7);
    assert_eq!(recycled.index(), 43);
    assert_eq!(pipeline_id_parts(recycled), (42, 7));
    let sentinel = PipelineId::from_parts(0, 1);
    assert_eq!(pipeline_id_parts(sentinel), (u32::MAX, 0));
}

#[test]
fn fx_hashmap_roundtrip() {
    let mut map: FxHashMap<PipelineId, u32> = FxHashMap::default();
    for slot in 0..64u32 {
        let id = make_pipeline_id(slot, 1);
        map.insert(id, slot * 10);
    }
    assert_eq!(map.len(), 64);
    for slot in 0..64u32 {
        let id = make_pipeline_id(slot, 1);
        assert_eq!(map.get(&id), Some(&(slot * 10)));
    }
    let removed = make_pipeline_id(7, 1);
    assert_eq!(map.remove(&removed), Some(70));
    assert_eq!(map.get(&removed), None);
}

#[test]
fn pipeline_cache_maint8_isolates_filename_and_blocks_legacy_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "larp-vk-maint8-cache-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let uuid = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0x01];
    let path_m0 = pipeline_cache_path(&dir, &uuid, MODE_PLAIN);
    let path_m1 = pipeline_cache_path(&dir, &uuid, MODE_MAINT8);
    assert_ne!(path_m0, path_m1);
    assert!(path_m1.file_name().unwrap().to_str().unwrap().contains("maint8"));
    assert!(!path_m0.file_name().unwrap().to_str().unwrap().contains("maint8"));

    let mut legacy_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy_blob.extend_from_slice(b"legacy-non-maint8");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy_blob).unwrap();

    let (got_path_m1, got_data_m1) =
        load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_MAINT8);
    assert_eq!(got_path_m1, path_m1);
    assert!(got_data_m1.is_none());

    let (got_path_m0, got_data_m0) =
        load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_PLAIN);
    assert_eq!(got_path_m0, path_m0);
    assert_eq!(got_data_m0.as_deref(), Some(legacy_blob.as_slice()));

    let mut maint8_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    maint8_blob.extend_from_slice(b"maint8-cache");
    std::fs::write(&path_m1, &maint8_blob).unwrap();

    let (_, loaded_m1) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_MAINT8);
    assert_eq!(loaded_m1.as_deref(), Some(maint8_blob.as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pipeline_cache_key_appends_mode_suffixes_in_fixed_order() {
    let uuid = [0xabu8; 16];
    let hex = "ab".repeat(16);
    assert_eq!(pipeline_cache_key(&uuid, MODE_PLAIN), hex);
    assert_eq!(pipeline_cache_key(&uuid, MODE_MAINT8), format!("{hex}-maint8"));
    assert_eq!(pipeline_cache_key(&uuid, MODE_DESCBUF), format!("{hex}-descbuf"));
    assert_eq!(
        pipeline_cache_key(&uuid, MODE_MAINT8_DESCBUF),
        format!("{hex}-maint8-descbuf")
    );
}

#[test]
fn pipeline_cache_descbuf_isolates_path_and_refuses_legacy_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "larp-vk-descbuf-cache-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let uuid = [0x11u8; 16];
    let hex = "11".repeat(16);
    let path_d = pipeline_cache_path(&dir, &uuid, MODE_DESCBUF);
    let path_md = pipeline_cache_path(&dir, &uuid, MODE_MAINT8_DESCBUF);
    assert_eq!(
        path_d.file_name().unwrap().to_str().unwrap(),
        format!("vk-pipeline-cache-{hex}-descbuf.bin")
    );
    assert_eq!(
        path_md.file_name().unwrap().to_str().unwrap(),
        format!("vk-pipeline-cache-{hex}-maint8-descbuf.bin")
    );
    assert_ne!(path_d, path_md);

    let mut legacy_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy_blob.extend_from_slice(b"legacy-plain");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy_blob).unwrap();

    for mode in [MODE_DESCBUF, MODE_MAINT8_DESCBUF] {
        let (_, data) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, mode);
        assert!(data.is_none());
    }
    let (_, plain) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_PLAIN);
    assert_eq!(plain.as_deref(), Some(legacy_blob.as_slice()));

    let mut blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    blob.extend_from_slice(b"descbuf-cache");
    std::fs::write(&path_d, &blob).unwrap();
    let (_, loaded) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_DESCBUF);
    assert_eq!(loaded.as_deref(), Some(blob.as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn in_memory_cache_policy_truth_table() {
    assert!(in_memory_cache_policy(Some("1"), true, Some("1")));
    assert!(in_memory_cache_policy(Some(" 1 "), true, None));
    assert!(!in_memory_cache_policy(Some("0"), false, None));
    assert!(!in_memory_cache_policy(Some(" 0 "), false, Some("0")));
    assert!(!in_memory_cache_policy(None, true, None));
    assert!(!in_memory_cache_policy(None, true, Some("1")));
    assert!(in_memory_cache_policy(None, true, Some(" 0 ")));
    assert!(in_memory_cache_policy(None, false, None));
    assert!(in_memory_cache_policy(None, false, Some("1")));
    assert!(in_memory_cache_policy(None, false, Some("0")));
    assert!(!in_memory_cache_policy(Some("yes"), true, None));
    assert!(in_memory_cache_policy(Some("yes"), false, None));
}

#[test]
fn create_flags_for_combines_descbuf_and_compile_probe() {
    assert_eq!(create_flags_for(false, false), vk::PipelineCreateFlags::empty());
    assert_eq!(
        create_flags_for(true, false),
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
    assert_eq!(
        create_flags_for(false, true),
        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    );
    assert_eq!(
        create_flags_for(true, true),
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
            | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    );
}

#[test]
fn should_mark_dirty_gates_on_in_memory_scope_and_probe() {
    for scope in [
        CompileScope::Default,
        CompileScope::Foreground,
        CompileScope::Prewarm,
    ] {
        assert!(!should_mark_dirty(false, scope, false));
        assert!(!should_mark_dirty(false, scope, true));
        assert!(!should_mark_dirty(true, scope, true));
    }
    assert!(!should_mark_dirty(true, CompileScope::Prewarm, false));
    assert!(should_mark_dirty(true, CompileScope::Default, false));
    assert!(should_mark_dirty(true, CompileScope::Foreground, false));
}

#[test]
fn single_flight_probe_miss_does_not_poison_subsequent_compile() {
    let cache: SingleFlightCache<u64, u32> = SingleFlightCache::new();
    let miss = cache.get_or_try_init(7, || {
        Err(vk_err(
            "create compute pipeline",
            vk::Result::PIPELINE_COMPILE_REQUIRED,
        ))
    });
    assert!(miss.expect_err("probe miss").is_compile_required());
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.get_or_try_init(7, || Ok::<u32, ()>(42)), Ok(42));
    assert_eq!(cache.len(), 1);
}

#[test]
fn probe_miss_latches_only_compile_required_until_reset() {
    use super::{PROBE, ProbeState, note_probe_error, probe_active, probe_missed};
    use larp_gpu_abi::BackendError;

    PROBE.with(|p| p.set(ProbeState::Active));
    assert!(probe_active());
    assert!(!probe_missed());
    note_probe_error(&BackendError::Other("non-compile failure".into()));
    assert!(!probe_missed());
    note_probe_error(&vk_err(
        "warm graphics pipeline",
        vk::Result::PIPELINE_COMPILE_REQUIRED,
    ));
    assert!(probe_active());
    assert!(probe_missed());
    PROBE.with(|p| p.set(ProbeState::Off));
    assert!(!probe_active());
    assert!(!probe_missed());
}
