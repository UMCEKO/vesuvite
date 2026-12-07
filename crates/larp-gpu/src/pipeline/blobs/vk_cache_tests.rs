use super::*;
use std::cell::Cell;

const UUID: &str = "00112233445566778899aabbccddeeff";
const OTHER_UUID: &str = "ffeeddccbbaa99887766554433221100";
const FP_A: [u8; 16] = [0xab; 16];
const FP_B: [u8; 16] = [0xcd; 16];

fn test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("larp-vk-cache-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn cache_bytes(uuid_hex: &str) -> Vec<u8> {
    let mut bytes = vec![0u8; 64];
    bytes[0..4].copy_from_slice(&32u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    for (i, byte) in bytes[16..32].iter_mut().enumerate() {
        *byte = u8::from_str_radix(&uuid_hex[i * 2..i * 2 + 2], 16).unwrap();
    }
    bytes
}

fn write_legacy_cache(dir: &Path) {
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes("00000000000000000000000000000000")).unwrap();
}

#[test]
fn same_build_entries_load_as_trusted_with_and_without_fingerprints() {
    let text = format!("#build=b1\n#v=2\nwith_fp\t{}\nlegacy_bare\nbad_fp\tzz\n", fp_hex(&FP_A));
    let names = WarmedNames::parse(&text, "b1").unwrap();
    assert_eq!(names.trusted.len(), 3);
    assert_eq!(names.trusted["with_fp"], Some(FP_A));
    assert_eq!(names.trusted["legacy_bare"], None);
    assert_eq!(names.trusted["bad_fp"], None);
    assert!(names.candidates.is_empty());
}

#[test]
fn other_build_entries_load_as_candidates_only_with_a_valid_fingerprint() {
    let text = format!("#build=old\n#v=2\nwith_fp\t{}\nlegacy_bare\nbad_fp\tzz\n", fp_hex(&FP_A));
    let names = WarmedNames::parse(&text, "new").unwrap();
    assert!(names.trusted.is_empty());
    assert_eq!(names.candidates.len(), 1);
    assert_eq!(names.candidates["with_fp"], FP_A);
}

#[test]
fn v1_file_without_version_line_loads_cleanly() {
    let dir = test_dir("v1");
    write_legacy_cache(&dir);
    std::fs::write(dir.join(VK_WARMED_FILE), "#build=b1\nkey_one\nkey_two\n").unwrap();
    let same = load_warmed_names_from_uuid(&dir, "b1", None);
    assert_eq!(same.trusted.len(), 2);
    assert!(same.trusted.values().all(Option::is_none));
    let other = load_warmed_names_from_uuid(&dir, "b2", None);
    assert!(other.is_empty());
    assert!(dir.join(VK_WARMED_FILE).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_without_a_header_line_is_removed() {
    let dir = test_dir("empty");
    write_legacy_cache(&dir);
    std::fs::write(dir.join(VK_WARMED_FILE), "").unwrap();
    assert!(load_warmed_names_from_uuid(&dir, "b1", None).is_empty());
    assert!(!dir.join(VK_WARMED_FILE).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn other_build_file_is_kept_on_disk_with_its_candidates() {
    let dir = test_dir("keep");
    write_legacy_cache(&dir);
    let text = format!("#build=old\n#v=2\nk\t{}\n", fp_hex(&FP_A));
    std::fs::write(dir.join(VK_WARMED_FILE), &text).unwrap();
    let names = load_warmed_names_from_uuid(&dir, "new", None);
    assert_eq!(names.candidates["k"], FP_A);
    assert_eq!(std::fs::read_to_string(dir.join(VK_WARMED_FILE)).unwrap(), text);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_writes_header_version_and_only_trusted_entries() {
    let dir = test_dir("save");
    write_legacy_cache(&dir);
    let text = format!("#build=old\n#v=2\npromoted\t{}\ndropped\t{}\n", fp_hex(&FP_A), fp_hex(&FP_B));
    let mut names = WarmedNames::parse(&text, "new").unwrap();
    assert!(names.note("promoted", Some(FP_A)));
    assert!(names.note("fresh_with_fp", Some(FP_B)));
    assert!(names.note("fresh_bare", None));
    save_warmed_names_to_uuid(&dir, "new", &names, None).unwrap();
    let written = std::fs::read_to_string(dir.join(VK_WARMED_FILE)).unwrap();
    let expected = format!(
        "#build=new\n#v=2\nfresh_bare\nfresh_with_fp\t{}\npromoted\t{}\n",
        fp_hex(&FP_B),
        fp_hex(&FP_A)
    );
    assert_eq!(written, expected);
    assert!(!written.contains("dropped"));
    let reloaded = load_warmed_names_from_uuid(&dir, "new", None);
    assert_eq!(reloaded.trusted.len(), 3);
    assert_eq!(reloaded.trusted["promoted"], Some(FP_A));
    assert!(reloaded.candidates.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn note_keeps_an_existing_fingerprint_when_none_is_given() {
    let mut names = WarmedNames::default();
    assert!(names.note("k", Some(FP_A)));
    assert!(!names.note("k", None));
    assert!(!names.note("k", Some(FP_A)));
    assert_eq!(names.trusted["k"], Some(FP_A));
    assert!(names.note("k", Some(FP_B)));
    assert_eq!(names.trusted["k"], Some(FP_B));
}

#[test]
fn warm_check_trusts_same_build_entries_without_asking_for_a_fingerprint() {
    linux_warmed().write().unwrap().trusted.insert("vkt_trusted".to_owned(), Some(FP_A));
    let asked = Cell::new(false);
    let verdict = linux_warm_check("vkt_trusted", || {
        asked.set(true);
        Some(FP_B)
    });
    assert_eq!(verdict, WarmCheck::Trusted);
    assert!(!asked.get());
}

#[test]
fn warm_check_promotes_a_candidate_whose_fingerprint_matches() {
    linux_warmed().write().unwrap().candidates.insert("vkt_match".to_owned(), FP_A);
    assert_eq!(linux_warm_check("vkt_match", || Some(FP_A)), WarmCheck::Verified);
    {
        let names = linux_warmed().read().unwrap();
        assert_eq!(names.trusted["vkt_match"], Some(FP_A));
        assert!(!names.candidates.contains_key("vkt_match"));
    }
    assert!(linux_on_disk("vkt_match"));
    let asked = Cell::new(false);
    let again = linux_warm_check("vkt_match", || {
        asked.set(true);
        None
    });
    assert_eq!(again, WarmCheck::Trusted);
    assert!(!asked.get());
}

#[test]
fn warm_check_compiles_on_mismatch_missing_fingerprint_or_unknown_key() {
    linux_warmed().write().unwrap().candidates.insert("vkt_miss".to_owned(), FP_A);
    assert_eq!(linux_warm_check("vkt_miss", || Some(FP_B)), WarmCheck::Compile);
    assert_eq!(linux_warm_check("vkt_miss", || None), WarmCheck::Compile);
    assert!(!linux_on_disk("vkt_miss"));
    let asked = Cell::new(false);
    let unknown = linux_warm_check("vkt_unknown", || {
        asked.set(true);
        Some(FP_A)
    });
    assert_eq!(unknown, WarmCheck::Compile);
    assert!(!asked.get());
}

#[test]
fn maint8_uuid_matches_the_cache_header_after_stripping_the_suffix() {
    let dir = test_dir("maint8-match");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(UUID)).unwrap();
    assert!(vk_cache_file_matches(&path, Some(&format!("{UUID}-maint8"))));
    assert!(vk_cache_file_matches(&path, Some(UUID)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn maint8_uuid_mismatch_is_rejected() {
    let dir = test_dir("maint8-mismatch");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(OTHER_UUID)).unwrap();
    assert!(!vk_cache_file_matches(&path, Some(&format!("{UUID}-maint8"))));
    assert!(!vk_cache_file_matches(&path, Some(UUID)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn maint8_uuid_accepts_only_the_suffixed_cache_file() {
    let dir = test_dir("maint8-valid");
    let maint8 = format!("{UUID}-maint8");
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    assert!(!vk_cache_valid_for(&dir, Some(&maint8)));
    assert!(vk_cache_valid_for(&dir, Some(UUID)));
    std::fs::write(vk_cache_path(&dir, Some(&maint8)), cache_bytes(OTHER_UUID)).unwrap();
    assert!(!vk_cache_valid_for(&dir, Some(&maint8)));
    std::fs::write(vk_cache_path(&dir, Some(&maint8)), cache_bytes(UUID)).unwrap();
    assert!(vk_cache_valid_for(&dir, Some(&maint8)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn maint8_uuid_ignores_the_legacy_warmed_names_cache() {
    let dir = test_dir("maint8-warmed");
    let maint8 = format!("{UUID}-maint8");
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    let warmed = vk_warmed_path(&dir, Some(&maint8));
    std::fs::write(&warmed, "#build=b1\n#v=2\nk\n").unwrap();
    assert!(load_warmed_names_from_uuid(&dir, "b1", Some(&maint8)).is_empty());
    assert!(!warmed.exists());
    let _ = std::fs::remove_dir_all(&dir);
}
