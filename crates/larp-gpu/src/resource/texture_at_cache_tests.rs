use super::*;

#[test]
fn texture_at_cache_defaults_off_and_honors_enable_values() {
    assert!(!parse_texture_at_cache(None));
    assert!(!parse_texture_at_cache(Some("")));
    assert!(!parse_texture_at_cache(Some("0")));
    assert!(!parse_texture_at_cache(Some("off")));
    assert!(!parse_texture_at_cache(Some("FALSE")));
    assert!(!parse_texture_at_cache(Some(" no ")));
    assert!(!parse_texture_at_cache(Some("invalid")));

    assert!(parse_texture_at_cache(Some("1")));
    assert!(parse_texture_at_cache(Some("on")));
    assert!(parse_texture_at_cache(Some("TRUE")));
    assert!(parse_texture_at_cache(Some(" yes ")));
}

#[test]
fn texture_at_tls_cache_hits_canonical_key_skips_none_and_bounds_size() {
    let mut cache = TextureAtCache::new(2);
    let mut raw_a = [0u32; 14];
    raw_a[0] = 3;
    raw_a[1] = 0xDEAD_BEEF; // filler word stripped by placed_desc_key
    raw_a[13] = 0xCAFE_BABE; // filler word stripped by placed_desc_key
    let mut raw_a_other_filler = raw_a;
    raw_a_other_filler[1] = 0x1111_2222;
    raw_a_other_filler[13] = 0x3333_4444;
    let key_a = placed_desc_key(&raw_a);
    assert_eq!(key_a, placed_desc_key(&raw_a_other_filler));

    let mut key_b = key_a;
    key_b[2] = 1024;
    let mut key_c = key_a;
    key_c[2] = 2048;

    let mut misses = 0u32;
    assert_eq!(
        cache.get_or_insert_with(0x1000, key_a, |_, _| {
            misses += 1;
            Some(0xA001)
        }),
        Some(0xA001)
    );
    assert_eq!(misses, 1);

    // Same canonical key hits without calling lookup.
    assert_eq!(
        cache.get_or_insert_with(0x1000, placed_desc_key(&raw_a_other_filler), |_, _| {
            misses += 1;
            Some(0xBAD0)
        }),
        Some(0xA001)
    );
    assert_eq!(misses, 1);

    // None is never cached.
    assert_eq!(
        cache.get_or_insert_with(0x2000, key_a, |_, _| {
            misses += 1;
            None
        }),
        None
    );
    assert_eq!(
        cache.get_or_insert_with(0x2000, key_a, |_, _| {
            misses += 1;
            None
        }),
        None
    );
    assert_eq!(misses, 3);

    // Second distinct entry fills up to max=2; third triggers bounded clear.
    assert_eq!(
        cache.get_or_insert_with(0x1000, key_b, |_, _| {
            misses += 1;
            Some(0xB002)
        }),
        Some(0xB002)
    );
    assert_eq!(cache.entries.len(), 2);
    assert_eq!(
        cache.get_or_insert_with(0x1000, key_c, |_, _| {
            misses += 1;
            Some(0xC003)
        }),
        Some(0xC003)
    );
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(misses, 5);
}
