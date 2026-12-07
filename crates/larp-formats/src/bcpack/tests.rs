use super::*;

/// The BC7 dictionary as the console's decoder reads it: the word after
/// the widths is pixel 0's index (the widths again in all entries but the
/// first), so set 1 holds only the spilled 32nd word. The old reading
/// (`LARP_BCPACK_OLD_BC7=1`) is the same words one pixel earlier.
#[test]
fn bc7_dictionary_indices_line_up() {
    let (new, old) = (
        Tables::parse_with(BUILTIN, false).unwrap(),
        Tables::parse_with(BUILTIN, true).unwrap(),
    );
    for (k, ((_, ix), (_, was))) in new.bc7.iter().zip(&old.bc7).enumerate() {
        assert!(ix.bits[1] != 0 || ix.ix[1][1..] == [0; 15], "entry {k}: {:?}", ix.ix);
        if k > 0 {
            let widths = i16::from(ix.bits[0]) | i16::from(ix.bits[1]) << 8;
            assert_eq!(ix.ix[0][0], widths, "entry {k}");
        }
        assert_eq!(ix.ix.as_flattened()[1..], was.ix.as_flattened()[..31], "entry {k}");
    }
}

#[test]
fn decode_reuses_thread_local_scratch() {
    let tables = Tables::parse_with(BUILTIN, false).unwrap();
    let src = [0u8; 4096];
    let mut dst = vec![0u8; 16 * 16];
    // Valid-sized empty/short calls or error recovery both exercise scratch resize/reuse cleanly.
    let _ = decode(7, &src, &mut dst, &tables);
    let cap_first = RECORDS.with(|s| s.borrow().capacity());
    assert!(cap_first >= 16 * 32);
    let _ = decode(1, &src, &mut dst[..8 * 8], &tables);
    let cap_second = RECORDS.with(|s| s.borrow().capacity());
    assert_eq!(cap_second, cap_first);
}
