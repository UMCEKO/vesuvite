use super::{
    FxHashMap, PipelineId, load_initial_pipeline_cache, make_pipeline_id,
    pipeline_cache_path, pipeline_id_parts, should_skip_cache_shrink, vk_cache_header_valid,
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
    let path_m0 = pipeline_cache_path(&dir, &uuid, false);
    let path_m1 = pipeline_cache_path(&dir, &uuid, true);
    assert_ne!(path_m0, path_m1);
    assert!(path_m1.file_name().unwrap().to_str().unwrap().contains("maint8"));
    assert!(!path_m0.file_name().unwrap().to_str().unwrap().contains("maint8"));

    let mut legacy_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy_blob.extend_from_slice(b"legacy-non-maint8");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy_blob).unwrap();

    let (got_path_m1, got_data_m1) =
        load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, true);
    assert_eq!(got_path_m1, path_m1);
    assert!(got_data_m1.is_none());

    let (got_path_m0, got_data_m0) =
        load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, false);
    assert_eq!(got_path_m0, path_m0);
    assert_eq!(got_data_m0.as_deref(), Some(legacy_blob.as_slice()));

    let mut maint8_blob = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    maint8_blob.extend_from_slice(b"maint8-cache");
    std::fs::write(&path_m1, &maint8_blob).unwrap();

    let (_, loaded_m1) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, true);
    assert_eq!(loaded_m1.as_deref(), Some(maint8_blob.as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
}
