use super::{init_result_text, result_name, result_text, succeeded};

/// Every failure of the header's `NVSDK_NGX_Result`, in its order.
const NAMES: [(u32, &str); 19] = [
    (0xBAD0_0000, "Fail"),
    (0xBAD0_0001, "FeatureNotSupported"),
    (0xBAD0_0002, "PlatformError"),
    (0xBAD0_0003, "FeatureAlreadyExists"),
    (0xBAD0_0004, "FeatureNotFound"),
    (0xBAD0_0005, "InvalidParameter"),
    (0xBAD0_0006, "ScratchBufferTooSmall"),
    (0xBAD0_0007, "NotInitialized"),
    (0xBAD0_0008, "UnsupportedInputFormat"),
    (0xBAD0_0009, "RWFlagMissing"),
    (0xBAD0_000A, "MissingInput"),
    (0xBAD0_000B, "UnableToInitializeFeature"),
    (0xBAD0_000C, "OutOfDate"),
    (0xBAD0_000D, "OutOfGPUMemory"),
    (0xBAD0_000E, "UnsupportedFormat"),
    (0xBAD0_000F, "UnableToWriteToAppDataPath"),
    (0xBAD0_0010, "UnsupportedParameter"),
    (0xBAD0_0011, "Denied"),
    (0xBAD0_0012, "NotImplemented"),
];

#[test]
fn every_failure_of_the_header_has_its_name() {
    for (at, (result, name)) in NAMES.into_iter().enumerate() {
        assert_eq!(result, 0xBAD0_0000 + at as u32, "{name}");
        assert!(!succeeded(result), "{name}");
        assert_eq!(
            result_name(result).map(|named| named.name),
            Some(name),
            "{result:#x}"
        );
    }
}

#[test]
fn every_name_has_a_meaning_of_its_own() {
    let meanings: std::collections::BTreeSet<&str> = NAMES
        .iter()
        .filter_map(|&(result, _)| result_name(result))
        .map(|named| named.meaning)
        .collect();
    assert_eq!(meanings.len(), NAMES.len(), "{meanings:?}");
    assert!(meanings.iter().all(|meaning| !meaning.is_empty()));
}

#[test]
fn a_result_the_header_names_is_shown_with_its_name_and_meaning() {
    assert_eq!(
        result_text(0xBAD0_0005),
        "0xbad00005 (InvalidParameter: a parameter had the wrong value or type, or a required one was missing)"
    );
    assert_eq!(
        result_text(0xBAD0_0000),
        "0xbad00000 (Fail: a failure of no named kind)"
    );
    assert!(result_text(0xBAD0_0012).starts_with("0xbad00012 (NotImplemented: "));
}

#[test]
fn a_result_the_header_does_not_name_is_shown_as_its_number() {
    // One past the header's last, a success and a number of another library's.
    for (result, shown) in [
        (0xBAD0_0013, "0xbad00013"),
        (1, "0x1"),
        (0x8007_000E, "0x8007000e"),
    ] {
        assert_eq!(result_name(result), None, "{shown}");
        assert_eq!(result_text(result), shown);
    }
}

#[test]
fn a_feature_init_result_is_shown_as_the_result_code_it_is() {
    // 0xBAD0000B as NGX gives it, in a signed integer.
    let shown = init_result_text(Some(0xBAD0_000B_u32 as i32));
    assert!(
        shown.starts_with("0xbad0000b (UnableToInitializeFeature: "),
        "{shown}"
    );
    assert_eq!(init_result_text(Some(1)), "0x1");
    assert_eq!(init_result_text(None), "not given");
}
