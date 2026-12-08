use ash::vk;
use ash::vk::Handle as _;
use larp_gpu_abi::{
    BlendDesc, DxgiFormat, GraphicsPipelineDesc, IndexStripCut, PrimitiveTopologyType,
    RasterizerDesc, RenderTargetBlendDesc, ShaderBytecode, ShaderStage,
};

use super::binary_store::{capture_flags2, strip_probe_fail};
use super::lto::{RetiredLtoQueue, install_lto, lto_worker_count, try_claim};
use super::helpers::{all_flags_retain_lto, parse_trim_libs_env};
use super::{
    CacheMode, Pinnable, CompileScope, DynamicGraphicsState, FxHashMap, LTO_DONE, LTO_INELIGIBLE,
    LTO_PENDING, LTO_QUEUED, PipelineEntry, PipelineId, SingleFlightCache, compile_limit,
    create_flags_for, d3d12_polygon_mode, default_compile_limit, desc_create_flags_for,
    frag_out_key, frag_shader_key, gpl_lib_flags, in_memory_cache_policy,
    load_initial_pipeline_cache, lto_link_flags, make_pipeline_id, pipeline_cache_key,
    pipeline_cache_path, pipeline_id_parts, pre_rast_key, should_mark_dirty,
    should_skip_cache_shrink, spirv_requires_sample_shading, vk_cache_header_valid, vk_err,
};
use crate::device::Eds3Caps;
use crate::device::pipeline_binary::CAPTURE_DATA_BIT_KHR;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const fn mode(
    maintenance8: bool,
    descriptor_buffer: bool,
    eds3_depth_clip: bool,
    eds3_polygon_mode: bool,
    gpl_lto: bool,
) -> CacheMode {
    CacheMode {
        maintenance8,
        descriptor_buffer,
        eds3_depth_clip,
        eds3_polygon_mode,
        gpl_lto,
    }
}

const MODE_PLAIN: CacheMode = mode(false, false, false, false, false);
const MODE_MAINT8: CacheMode = mode(true, false, false, false, false);
const MODE_DESCBUF: CacheMode = mode(false, true, false, false, false);
const MODE_MAINT8_DESCBUF: CacheMode = mode(true, true, false, false, false);
const MODE_ALL: CacheMode = mode(true, true, true, true, true);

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
    let nv = vk::DriverId::NVIDIA_PROPRIETARY;
    let radv = vk::DriverId::MESA_RADV;
    let other = vk::DriverId::MESA_LLVMPIPE;
    assert!(in_memory_cache_policy(Some("1"), nv, Some("1"), None));
    assert!(in_memory_cache_policy(Some(" 1 "), radv, None, None));
    assert!(!in_memory_cache_policy(Some("0"), other, None, None));
    assert!(!in_memory_cache_policy(Some(" 0 "), other, Some("0"), Some("1")));
    assert!(!in_memory_cache_policy(None, nv, None, None));
    assert!(!in_memory_cache_policy(None, nv, Some("1"), None));
    assert!(in_memory_cache_policy(None, nv, Some(" 0 "), None));
    assert!(in_memory_cache_policy(None, other, None, None));
    assert!(in_memory_cache_policy(None, other, Some("1"), None));
    assert!(in_memory_cache_policy(None, other, Some("0"), Some("0")));
    assert!(!in_memory_cache_policy(Some("yes"), nv, None, None));
    assert!(in_memory_cache_policy(Some("yes"), other, None, None));
}

#[test]
fn in_memory_cache_policy_radv_follows_mesa_disk_cache() {
    let radv = vk::DriverId::MESA_RADV;
    assert!(!in_memory_cache_policy(None, radv, None, None));
    assert!(!in_memory_cache_policy(None, radv, Some("0"), Some("0")));
    assert!(!in_memory_cache_policy(None, radv, None, Some("")));
    assert!(in_memory_cache_policy(None, radv, None, Some("1")));
    assert!(in_memory_cache_policy(None, radv, None, Some(" 1 ")));
    assert!(in_memory_cache_policy(None, radv, None, Some("true")));
    assert!(in_memory_cache_policy(None, radv, None, Some("TRUE")));
    assert!(in_memory_cache_policy(Some("1"), radv, None, None));
    assert!(!in_memory_cache_policy(Some("0"), radv, None, Some("1")));
}

#[test]
fn in_memory_cache_policy_mesa_disable_values_and_driver_scope() {
    let radv = vk::DriverId::MESA_RADV;
    for off in [None, Some("0"), Some("false"), Some("FALSE"), Some("yes"), Some("")] {
        assert!(!in_memory_cache_policy(None, radv, None, off), "{off:?}");
    }
    for on in [Some("1"), Some("true"), Some("TRUE"), Some(" true "), Some(" 1 ")] {
        assert!(in_memory_cache_policy(None, radv, None, on), "{on:?}");
    }
    for mesa in [None, Some("0"), Some("1"), Some("true")] {
        assert!(in_memory_cache_policy(Some("1"), radv, None, mesa), "{mesa:?}");
        assert!(!in_memory_cache_policy(Some("0"), radv, None, mesa), "{mesa:?}");
        assert!(!in_memory_cache_policy(None, vk::DriverId::NVIDIA_PROPRIETARY, None, mesa));
        for other in [
            vk::DriverId::MESA_LLVMPIPE,
            vk::DriverId::AMD_PROPRIETARY,
            vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        ] {
            assert!(in_memory_cache_policy(None, other, None, mesa), "{other:?} {mesa:?}");
        }
    }
}

struct Dummy(AtomicBool);

impl Pinnable for Dummy {
    fn is_pinned(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[test]
fn retain_shared_or_pinned_evicts_only_unpinned_unshared() {
    let cache = SingleFlightCache::<u32, Arc<Dummy>>::new();
    let mut held = Vec::new();
    for k in 0..4u32 {
        let v = cache
            .get_or_try_init(k, || Ok::<_, ()>(Arc::new(Dummy(AtomicBool::new(k == 1)))))
            .unwrap();
        if k >= 2 {
            held.push(v);
        }
    }
    assert_eq!(cache.retain_shared_or_pinned(), (1, 3));
    assert_eq!(cache.len(), 3);
    held.pop();
    assert_eq!(cache.retain_shared_or_pinned(), (1, 2));
    assert_eq!(cache.retain_shared_or_pinned(), (0, 2));
    held.clear();
    assert_eq!(cache.retain_shared_or_pinned(), (1, 1));
}

#[test]
fn retain_shared_or_pinned_drops_evicted_outside_write_lock() {
    struct Probe(Arc<SingleFlightCache<u32, Arc<Probe>>>, Arc<AtomicBool>);
    impl Pinnable for Probe {
        fn is_pinned(&self) -> bool {
            false
        }
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let free = self.0.ready.try_write().is_ok();
            self.1.store(free, Ordering::Release);
        }
    }
    let cache = Arc::new(SingleFlightCache::<u32, Arc<Probe>>::new());
    let lock_free_at_drop = Arc::new(AtomicBool::new(false));
    let probe = Arc::new(Probe(Arc::clone(&cache), Arc::clone(&lock_free_at_drop)));
    cache.get_or_try_init(0, || Ok::<_, ()>(probe)).unwrap();
    assert_eq!(cache.retain_shared_or_pinned(), (1, 0));
    assert!(lock_free_at_drop.load(Ordering::Acquire));
}

#[test]
fn all_flags_retain_lto_requires_nonempty_and_all_true() {
    assert!(!all_flags_retain_lto([]));
    assert!(!all_flags_retain_lto([false]));
    assert!(!all_flags_retain_lto([true, false, true]));
    assert!(all_flags_retain_lto([true]));
    assert!(all_flags_retain_lto([true, true, true, true]));
}

#[test]
fn parse_trim_libs_env_is_default_on() {
    for on in [None, Some(""), Some("1"), Some("yes"), Some(" on ")] {
        assert!(parse_trim_libs_env(on), "{on:?}");
    }
    for off in [Some("0"), Some(" 0 "), Some("false"), Some("OFF"), Some("No")] {
        assert!(!parse_trim_libs_env(off), "{off:?}");
    }
}

#[test]
fn warm_and_draw_share_library_keys_while_lto_gates_on_retain() {
    let r = RasterizerDesc::default();
    assert_eq!(
        pre_rast_key(1, None, false, None, &r, EDS3_NONE, 9),
        pre_rast_key(1, Some(0), false, None, &r, EDS3_NONE, 9)
    );
    let d = base_desc();
    assert_eq!(frag_shader_key(&d, 7), frag_shader_key(&d, 7));
    assert_eq!(frag_out_key(&d), frag_out_key(&d));
    assert!(!all_flags_retain_lto([true, false, true, true]));
    assert!(all_flags_retain_lto([true, true, true, true]));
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

#[test]
fn compile_limit_defaults_clamp_to_4_32() {
    assert_eq!(default_compile_limit(1), 4);
    assert_eq!(default_compile_limit(2), 4);
    assert_eq!(default_compile_limit(24), 24);
    assert_eq!(default_compile_limit(32), 32);
    assert_eq!(default_compile_limit(64), 32);
    assert_eq!(compile_limit(None, 2), 4);
    assert_eq!(compile_limit(None, 24), 24);
    assert_eq!(compile_limit(None, 64), 32);
}

#[test]
fn compile_limit_env_override_rules() {
    assert_eq!(compile_limit(Some("6"), 24), 6);
    assert_eq!(compile_limit(Some(" 48 "), 24), 48);
    assert_eq!(compile_limit(Some("1"), 24), 1);
    assert_eq!(compile_limit(Some("0"), 24), 24);
    assert_eq!(compile_limit(Some("-3"), 24), 24);
    assert_eq!(compile_limit(Some("abc"), 24), 24);
    assert_eq!(compile_limit(Some(""), 2), 4);
}

#[test]
fn pipeline_cache_key_suffix_order_covers_eds3_and_lto() {
    let uuid = [0xabu8; 16];
    let hex = "ab".repeat(16);
    assert_eq!(
        pipeline_cache_key(&uuid, MODE_ALL),
        format!("{hex}-maint8-descbuf-eds3dc-eds3pm-lto")
    );
    assert_eq!(
        pipeline_cache_key(&uuid, mode(false, false, true, false, false)),
        format!("{hex}-eds3dc")
    );
    assert_eq!(
        pipeline_cache_key(&uuid, mode(false, false, false, true, true)),
        format!("{hex}-eds3pm-lto")
    );
}

#[test]
fn every_new_cache_flag_blocks_legacy_fallback() {
    let dir = std::env::temp_dir().join(format!("larp-vk-flags-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let uuid = [0x22u8; 16];
    let mut legacy = make_cache_header(32, 1, 0x10DE, 0x2684, uuid).to_vec();
    legacy.extend_from_slice(b"legacy");
    std::fs::write(dir.join("vk-pipeline-cache.bin"), &legacy).unwrap();

    let (_, plain) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, MODE_PLAIN);
    assert_eq!(plain.as_deref(), Some(legacy.as_slice()));
    for m in [
        mode(false, false, true, false, false),
        mode(false, false, false, true, false),
        mode(false, false, false, false, true),
        MODE_ALL,
    ] {
        let (path, data) = load_initial_pipeline_cache(&dir, 0x10DE, 0x2684, &uuid, m);
        assert!(data.is_none());
        assert_eq!(path, pipeline_cache_path(&dir, &uuid, m));
        assert_ne!(path, pipeline_cache_path(&dir, &uuid, MODE_PLAIN));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn base_desc() -> GraphicsPipelineDesc {
    GraphicsPipelineDesc {
        vs: None,
        ms: None,
        ps: None,
        gs: None,
        stage0_schema: Default::default(),
        ps_schema: Default::default(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc::default(),
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats: Default::default(),
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    }
}

fn spirv_stream(instrs: &[&[u32]]) -> Vec<u8> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, 64, 0];
    for ins in instrs {
        let op = ins[0];
        words.push(((ins.len() as u32) << 16) | op);
        words.extend_from_slice(&ins[1..]);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

const OP_CAPABILITY: u32 = 17;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_FUNCTION: u32 = 54;

fn plain_ps_bytes() -> Vec<u8> {
    spirv_stream(&[&[OP_CAPABILITY, 1], &[OP_DECORATE, 5, 30, 0]])
}

fn shader(bytes: Vec<u8>, hash: u64, sg: Option<u32>) -> ShaderBytecode {
    ShaderBytecode {
        target: Default::default(),
        stage: ShaderStage::Pixel,
        bytes: bytes.into(),
        hash,
        required_subgroup_size: sg,
    }
}

fn ps_desc(bytes: Vec<u8>) -> GraphicsPipelineDesc {
    let mut d = base_desc();
    d.ps = Some(shader(bytes, 0xABCD, None));
    d
}

const EDS3_NONE: Eds3Caps = Eds3Caps {
    depth_clip: false,
    polygon_mode: false,
};
const EDS3_ALL: Eds3Caps = Eds3Caps {
    depth_clip: true,
    polygon_mode: true,
};

#[test]
fn spirv_sample_shading_detection() {
    assert!(!spirv_requires_sample_shading(&plain_ps_bytes()));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_CAPABILITY, 35]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 11, 40]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 11, 41]])));
    assert!(!spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 11, 15]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_DECORATE, 7, 17]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 7, 0, 17]])));
    assert!(spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 7, 0, 11, 40]])));
    assert!(!spirv_requires_sample_shading(&spirv_stream(&[&[OP_MEMBER_DECORATE, 7, 0, 11, 0]])));
}

#[test]
fn spirv_sample_shading_stops_at_first_function_and_rejects_malformed() {
    let after_fn = spirv_stream(&[&[OP_FUNCTION, 1, 2, 0, 3], &[OP_CAPABILITY, 35]]);
    assert!(!spirv_requires_sample_shading(&after_fn));

    let good = spirv_stream(&[&[OP_CAPABILITY, 35]]);
    assert!(spirv_requires_sample_shading(&good));
    assert!(!spirv_requires_sample_shading(&good[..good.len() - 1]));
    assert!(!spirv_requires_sample_shading(&good[..16]));
    assert!(!spirv_requires_sample_shading(&[]));

    let mut bad_magic = good.clone();
    bad_magic[0] ^= 0xFF;
    assert!(!spirv_requires_sample_shading(&bad_magic));

    let mut zero_wc = good.clone();
    zero_wc[20..24].copy_from_slice(&0u32.to_le_bytes());
    assert!(!spirv_requires_sample_shading(&zero_wc));

    let mut oob = good.clone();
    oob[20..24].copy_from_slice(&((9u32 << 16) | OP_CAPABILITY).to_le_bytes());
    assert!(!spirv_requires_sample_shading(&oob));

    let short_cap = spirv_stream(&[&[OP_CAPABILITY, 35]]);
    let mut truncated_wc = short_cap.clone();
    truncated_wc[20..24].copy_from_slice(&((1u32 << 16) | OP_CAPABILITY).to_le_bytes());
    assert!(!spirv_requires_sample_shading(&truncated_wc));
}

#[test]
fn pre_rast_key_normalizes_zero_subgroup() {
    let r = RasterizerDesc::default();
    let a = pre_rast_key(1, Some(0), false, None, &r, EDS3_NONE, 9);
    let b = pre_rast_key(1, None, false, None, &r, EDS3_NONE, 9);
    let c = pre_rast_key(1, Some(32), false, None, &r, EDS3_NONE, 9);
    assert_eq!(a, b);
    assert_eq!(c.stage0_subgroup, Some(32));
    assert_ne!(b, c);
}

#[test]
fn pre_rast_key_eds3_strips_dynamic_rasterizer_state() {
    let solid = RasterizerDesc { fill_mode: 3, depth_clip_enable: 1, ..Default::default() };
    let wire = RasterizerDesc { fill_mode: 2, depth_clip_enable: 0, ..Default::default() };
    let key = |r: &RasterizerDesc, e| pre_rast_key(1, None, false, None, r, e, 9);

    assert_ne!(key(&solid, EDS3_NONE), key(&wire, EDS3_NONE));
    assert_eq!(key(&solid, EDS3_ALL), key(&wire, EDS3_ALL));

    let pm = Eds3Caps { depth_clip: false, polygon_mode: true };
    let dc = Eds3Caps { depth_clip: true, polygon_mode: false };
    let wire_clip = RasterizerDesc { fill_mode: 2, depth_clip_enable: 1, ..Default::default() };
    assert_eq!(key(&solid, pm), key(&wire_clip, pm));
    assert_ne!(key(&solid, pm), key(&wire, pm));
    let solid_noclip = RasterizerDesc { fill_mode: 3, depth_clip_enable: 0, ..Default::default() };
    assert_eq!(key(&solid, dc), key(&solid_noclip, dc));
    assert_ne!(key(&solid, dc), key(&wire, dc));
}

#[test]
fn frag_shader_key_without_sample_shading_ignores_ms_and_dsv() {
    let a = ps_desc(plain_ps_bytes());
    let mut b = ps_desc(plain_ps_bytes());
    b.dsv_format = DxgiFormat::D32_FLOAT;
    b.sample_desc.count = 4;
    b.sample_mask = 0x5;
    b.blend.alpha_to_coverage_enable = 1;
    let ka = frag_shader_key(&a, 7);
    assert_eq!(ka, frag_shader_key(&b, 7));
    assert_eq!(ka.ms, None);
    assert_ne!(ka, frag_shader_key(&a, 8));
}

#[test]
fn frag_shader_key_with_sample_shading_keys_ms_but_not_dsv() {
    let variants = [
        spirv_stream(&[&[OP_CAPABILITY, 35]]),
        spirv_stream(&[&[OP_DECORATE, 7, 11, 40]]),
        spirv_stream(&[&[OP_DECORATE, 7, 17]]),
    ];
    for bytes in variants {
        let a = ps_desc(bytes.clone());
        let mut dsv = a.clone();
        dsv.dsv_format = DxgiFormat::D32_FLOAT;
        assert_eq!(frag_shader_key(&a, 7), frag_shader_key(&dsv, 7));
        assert!(frag_shader_key(&a, 7).ms.is_some());

        let mut count = a.clone();
        count.sample_desc.count = 4;
        assert_ne!(frag_shader_key(&a, 7), frag_shader_key(&count, 7));

        let mut mask = count.clone();
        mask.sample_mask = 0x3;
        assert_ne!(frag_shader_key(&count, 7), frag_shader_key(&mask, 7));

        let mut a2c = a.clone();
        a2c.blend.alpha_to_coverage_enable = 1;
        assert_ne!(frag_shader_key(&a, 7), frag_shader_key(&a2c, 7));
    }
}

#[test]
fn frag_shader_key_normalizes_subgroup_and_no_ps() {
    let mut d = ps_desc(plain_ps_bytes());
    d.ps.as_mut().unwrap().required_subgroup_size = Some(0);
    assert_eq!(frag_shader_key(&d, 1).ps_subgroup, None);
    d.ps.as_mut().unwrap().required_subgroup_size = Some(64);
    assert_eq!(frag_shader_key(&d, 1).ps_subgroup, Some(64));
    let none = frag_shader_key(&base_desc(), 1);
    assert_eq!((none.ps_hash, none.ps_subgroup, none.ms), (None, None, None));
}

fn rt_blend() -> RenderTargetBlendDesc {
    RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 5,
        dest_blend: 6,
        blend_op: 1,
        src_blend_alpha: 2,
        dest_blend_alpha: 1,
        blend_op_alpha: 1,
        render_target_write_mask: 0xF,
        ..Default::default()
    }
}

fn out_desc(num_rts: u32) -> GraphicsPipelineDesc {
    let mut d = base_desc();
    d.rt_formats.num_render_targets = num_rts;
    for i in 0..num_rts as usize {
        d.rt_formats.rt_formats[i] = DxgiFormat::R8G8B8A8_UNORM;
    }
    d.blend.render_target[0] = rt_blend();
    d
}

#[test]
fn frag_out_key_ignores_state_above_num_rts() {
    let a = out_desc(2);
    let mut b = a.clone();
    b.rt_formats.rt_formats[2] = DxgiFormat::R16G16B16A16_FLOAT;
    b.rt_formats.rt_formats[7] = DxgiFormat::R32_FLOAT;
    b.blend.independent_blend_enable = 1;
    b.blend.render_target[1] = rt_blend();
    b.blend.render_target[2] = rt_blend();
    b.blend.render_target[7].blend_enable = 1;
    let mut a_indep = a.clone();
    a_indep.blend.independent_blend_enable = 1;
    a_indep.blend.render_target[1] = rt_blend();
    assert_eq!(frag_out_key(&a_indep), frag_out_key(&b));
    let k = frag_out_key(&b);
    assert_eq!(k.num_rts, 2);
    assert_eq!(k.color_formats[2], DxgiFormat::UNKNOWN);
    assert_eq!(k.blend.render_target[2], RenderTargetBlendDesc::default());
}

#[test]
fn frag_out_key_non_independent_blend_expands_rt0() {
    let a = out_desc(3);
    let mut garbage = a.clone();
    garbage.blend.render_target[1].src_blend = 9;
    garbage.blend.render_target[2].blend_enable = 0;
    assert_eq!(frag_out_key(&a), frag_out_key(&garbage));

    let mut indep = a.clone();
    indep.blend.independent_blend_enable = 1;
    indep.blend.render_target[1] = rt_blend();
    indep.blend.render_target[2] = rt_blend();
    assert_eq!(frag_out_key(&a), frag_out_key(&indep));

    indep.blend.render_target[2].dest_blend = 2;
    assert_ne!(frag_out_key(&a), frag_out_key(&indep));
}

#[test]
fn frag_out_key_blend_factors_ignored_when_disabled_and_write_mask_masked() {
    let mut a = out_desc(1);
    a.blend.render_target[0].blend_enable = 0;
    let mut b = a.clone();
    b.blend.render_target[0].src_blend = 11;
    b.blend.render_target[0].dest_blend = 3;
    b.blend.render_target[0].blend_op = 5;
    b.blend.render_target[0].src_blend_alpha = 4;
    b.blend.render_target[0].dest_blend_alpha = 7;
    b.blend.render_target[0].blend_op_alpha = 3;
    assert_eq!(frag_out_key(&a), frag_out_key(&b));

    let mut enabled = a.clone();
    enabled.blend.render_target[0].blend_enable = 7;
    assert_eq!(frag_out_key(&enabled).blend.render_target[0].blend_enable, 1);
    assert_ne!(frag_out_key(&a), frag_out_key(&enabled));

    let mut hi = out_desc(1);
    hi.blend.render_target[0].render_target_write_mask = 0xFF;
    assert_eq!(frag_out_key(&hi), frag_out_key(&out_desc(1)));
    hi.blend.render_target[0].render_target_write_mask = 0xA;
    assert_ne!(frag_out_key(&hi), frag_out_key(&out_desc(1)));
}

#[test]
fn frag_out_key_logic_op_only_counts_when_enabled_on_rt0() {
    let a = out_desc(2);
    let mut disabled = a.clone();
    disabled.blend.render_target[0].logic_op = 6;
    disabled.blend.render_target[1].logic_op_enable = 1;
    disabled.blend.render_target[1].logic_op = 3;
    assert_eq!(frag_out_key(&a), frag_out_key(&disabled));

    let mut on = a.clone();
    on.blend.render_target[0].logic_op_enable = 1;
    on.blend.render_target[0].logic_op = 6;
    assert_ne!(frag_out_key(&a), frag_out_key(&on));
    let mut on_other = on.clone();
    on_other.blend.render_target[0].logic_op = 7;
    assert_ne!(frag_out_key(&on), frag_out_key(&on_other));
}

#[test]
fn frag_out_key_dsv_ms_and_a2c() {
    let a = out_desc(1);
    let mut invalid_dsv = a.clone();
    invalid_dsv.dsv_format = DxgiFormat::R8G8B8A8_UNORM;
    assert_eq!(frag_out_key(&a), frag_out_key(&invalid_dsv));
    let mut dsv = a.clone();
    dsv.dsv_format = DxgiFormat::D32_FLOAT;
    assert_eq!(frag_out_key(&dsv).dsv_format, DxgiFormat::D32_FLOAT);
    assert_ne!(frag_out_key(&a), frag_out_key(&dsv));

    let mut a2c = a.clone();
    a2c.blend.alpha_to_coverage_enable = 1;
    assert!(frag_out_key(&a2c).ms.alpha_to_coverage);
    assert_eq!(frag_out_key(&a2c).blend.alpha_to_coverage_enable, 0);
    assert_ne!(frag_out_key(&a), frag_out_key(&a2c));

    let mut ms = a.clone();
    ms.sample_desc.count = 4;
    ms.sample_mask = 0xFFFF_FFF3;
    assert_eq!(frag_out_key(&ms).ms.sample_mask, 0x3);
    assert_ne!(frag_out_key(&a), frag_out_key(&ms));
}

#[test]
fn dynamic_state_from_desc_gates_eds3_fields() {
    let mut d = base_desc();
    d.rasterizer.fill_mode = 2;
    d.rasterizer.depth_clip_enable = 0;
    let off = DynamicGraphicsState::from_desc(&d, false, EDS3_NONE);
    assert!(off.depth_clip_enable);
    assert_eq!(off.polygon_mode, vk::PolygonMode::FILL);
    let on = DynamicGraphicsState::from_desc(&d, false, EDS3_ALL);
    assert!(!on.depth_clip_enable);
    assert_eq!(on.polygon_mode, vk::PolygonMode::LINE);
    d.rasterizer.depth_clip_enable = 1;
    d.rasterizer.fill_mode = 3;
    let on = DynamicGraphicsState::from_desc(&d, false, EDS3_ALL);
    assert!(on.depth_clip_enable);
    assert_eq!(on.polygon_mode, vk::PolygonMode::FILL);
    let default = DynamicGraphicsState::default();
    assert!(default.depth_clip_enable);
    assert_eq!(default.polygon_mode, vk::PolygonMode::FILL);
    assert_eq!(d3d12_polygon_mode(2), vk::PolygonMode::LINE);
    assert_eq!(d3d12_polygon_mode(3), vk::PolygonMode::FILL);
}

#[test]
fn gpl_lib_and_lto_link_flags() {
    use vk::PipelineCreateFlags as F;
    for descbuf in [false, true] {
        for probe in [false, true] {
            for retain in [false, true] {
                let f = gpl_lib_flags(descbuf, probe, retain);
                assert!(f.contains(F::LIBRARY_KHR));
                assert_eq!(f.contains(F::DESCRIPTOR_BUFFER_EXT), descbuf);
                assert_eq!(f.contains(F::FAIL_ON_PIPELINE_COMPILE_REQUIRED), probe);
                assert_eq!(f.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT), retain);
                assert!(!f.contains(F::LINK_TIME_OPTIMIZATION_EXT));
            }
        }
        let link = lto_link_flags(descbuf);
        assert!(link.contains(F::LINK_TIME_OPTIMIZATION_EXT));
        assert_eq!(link.contains(F::DESCRIPTOR_BUFFER_EXT), descbuf);
        assert!(!link.contains(F::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
        assert!(!link.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT));
        assert!(!link.contains(F::LIBRARY_KHR));
    }
}

#[test]
fn capture_flags2_keeps_legacy_bits_strips_probe_and_sets_capture() {
    use vk::PipelineCreateFlags as F;
    use vk::PipelineCreateFlags2KHR as F2;
    for descbuf in [false, true] {
        for probe in [false, true] {
            for retain in [false, true] {
                let lib = capture_flags2(gpl_lib_flags(descbuf, probe, retain));
                assert!(lib.contains(F2::LIBRARY));
                assert_eq!(lib.contains(F2::DESCRIPTOR_BUFFER_EXT), descbuf);
                assert_eq!(lib.contains(F2::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT), retain);
                assert!(!lib.contains(F2::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
                assert!(!lib.contains(F2::LINK_TIME_OPTIMIZATION_EXT));
                assert_eq!(lib.as_raw() & CAPTURE_DATA_BIT_KHR, CAPTURE_DATA_BIT_KHR);
            }
        }
        let link = capture_flags2(lto_link_flags(descbuf));
        assert!(link.contains(F2::LINK_TIME_OPTIMIZATION_EXT));
        assert_eq!(link.contains(F2::DESCRIPTOR_BUFFER_EXT), descbuf);
        assert!(!link.contains(F2::LIBRARY));
        assert_eq!(link.as_raw() & CAPTURE_DATA_BIT_KHR, CAPTURE_DATA_BIT_KHR);
    }
    let all = F::LIBRARY_KHR
        | F::DESCRIPTOR_BUFFER_EXT
        | F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT
        | F::LINK_TIME_OPTIMIZATION_EXT
        | F::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    let expected = u64::from((all & !F::FAIL_ON_PIPELINE_COMPILE_REQUIRED).as_raw());
    assert_eq!(capture_flags2(all).as_raw(), expected | CAPTURE_DATA_BIT_KHR);
    assert_eq!(capture_flags2(F::empty()).as_raw(), CAPTURE_DATA_BIT_KHR);
}

#[test]
fn helper_libs_drop_probe_fail_only_with_pipeline_binaries() {
    use vk::PipelineCreateFlags as F;
    let probing = gpl_lib_flags(true, true, true);
    assert_eq!(strip_probe_fail(probing, false), probing);
    let stripped = strip_probe_fail(probing, true);
    assert!(!stripped.contains(F::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
    assert_eq!(stripped | F::FAIL_ON_PIPELINE_COMPILE_REQUIRED, probing);
    assert_eq!(strip_probe_fail(create_flags_for(false, true), true), F::empty());
    assert_eq!(strip_probe_fail(lto_link_flags(true), true), lto_link_flags(true));
}

#[test]
fn gpl_lib_flags_retain_only_for_pinned_libraries() {
    use vk::PipelineCreateFlags as F;
    let pinned = gpl_lib_flags(false, false, true);
    let unpinned = gpl_lib_flags(false, false, false);
    assert!(pinned.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT));
    assert!(!unpinned.contains(F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT));
    assert_eq!(pinned & !F::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT, unpinned);
}

#[test]
fn lto_skipped_when_any_of_four_libraries_lacks_retain() {
    assert!(all_flags_retain_lto([true; 4]));
    for missing in 0..4 {
        let mut flags = [true; 4];
        flags[missing] = false;
        assert!(!all_flags_retain_lto(flags), "library {missing} lacks RETAIN");
    }
    assert!(!all_flags_retain_lto([false; 4]));
}

#[test]
fn lto_claim_is_single_winner_from_pending_only() {
    let state = AtomicU8::new(LTO_PENDING);
    assert!(try_claim(&state));
    assert_eq!(state.load(Ordering::Acquire), LTO_QUEUED);
    assert!(!try_claim(&state));
    let ineligible = AtomicU8::new(LTO_INELIGIBLE);
    assert!(!try_claim(&ineligible));
    assert_eq!(ineligible.load(Ordering::Acquire), LTO_INELIGIBLE);
    assert_eq!(lto_worker_count(4), 1);
    assert_eq!(lto_worker_count(15), 1);
    assert_eq!(lto_worker_count(16), 2);
}

#[test]
fn install_lto_swaps_pipeline_and_retires_old() {
    let table = super::HandleTable::<PipelineEntry>::new();
    let entry = PipelineEntry {
        pipeline: AtomicU64::new(0x11),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        set1: None,
        set2: None,
        is_mesh: false,
        strip_cut: IndexStripCut::Disabled,
        dyn_state: None,
        owned: None,
        retired: Mutex::new(Vec::new()),
        gpl_libs: Mutex::new(Vec::<Arc<super::GplLib>>::new()),
        lto: AtomicU8::new(LTO_QUEUED),
    };
    let id = table.insert(make_pipeline_id, entry);
    let retired_lto = RetiredLtoQueue::new();
    assert_eq!(install_lto(&table, id, 0x22, &retired_lto), Ok(()));
    let swap_gen = retired_lto.current_gen();
    assert_eq!(swap_gen, 1);
    table.with(id, pipeline_id_parts, |e| {
        assert_eq!(e.pipeline.load(Ordering::Acquire), 0x22);
        assert_eq!(e.lto.load(Ordering::Acquire), LTO_DONE);
        assert!(e.retired.lock().unwrap().is_empty());
        assert!(e.gpl_libs.lock().unwrap().is_empty());
    })
    .expect("entry present");
    assert!(retired_lto.drain_up_to(swap_gen - 1).is_empty());
    assert_eq!(retired_lto.drain_up_to(swap_gen), vec![vk::Pipeline::from_raw(0x11)]);
    let stale = PipelineId::from_parts(id.index(), id.generation() + 1);
    assert_eq!(install_lto(&table, stale, 0x33, &retired_lto), Err(0x33));
    assert_eq!(retired_lto.current_gen(), swap_gen);
    assert!(retired_lto.drain_all().is_empty());
}
