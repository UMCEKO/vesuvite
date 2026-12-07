use super::{count_note, dlssg_version, dlssg_version_said, file_version, models_place};

/// A `VS_FIXEDFILEINFO` up to its file version.
fn fixed(structure: u32, version: [u16; 4]) -> Vec<u8> {
    let [major, minor, build, revision] = version.map(u32::from);
    [
        0xFEEF_04BD,
        structure,
        (major << 16) | minor,
        (build << 16) | revision,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect()
}

#[test]
fn a_file_version_is_read_from_the_version_resource() {
    let mut file = vec![0x4D, 0x5A, 0x90, 0x00, 0x03];
    file.extend(fixed(0x0001_0000, [310, 2, 1, 0]));
    file.extend([0u8; 16]);
    assert_eq!(file_version(&file), Some([310, 2, 1, 0]));
}

/// The driver's `nvngx_dlssg.dll` 310.2.1 has the signature three times
/// in its code before its resource, each with other bytes behind it.
#[test]
fn the_signature_in_code_before_the_resource_is_passed_over() {
    let mut file = fixed(0x00D8_850F, [442, 0, 18432, 0]);
    file.extend([0xCC; 3]);
    file.extend(fixed(0x0001_0000, [310, 9, 16, 0]));
    assert_eq!(file_version(&file), Some([310, 9, 16, 0]));
}

#[test]
fn a_file_without_a_version_resource_has_no_version() {
    assert_eq!(file_version(b"MZ, and nothing of a version"), None);
    assert_eq!(file_version(&fixed(0x00D8_850F, [442, 0, 18432, 0])), None);
    // The resource cut short of its version.
    assert_eq!(
        file_version(&fixed(0x0001_0000, [310, 2, 1, 0])[..12]),
        None
    );
    assert_eq!(file_version(&[]), None);
}

#[test]
fn the_loaded_file_is_the_one_whose_version_is_said_to_be_in_use() {
    let said = dlssg_version_said(Some([310, 2, 1, 0]), Some([310, 9, 16, 0]));
    assert_eq!(said, "the nvngx_dlssg.dll loaded is version 310.2.1.0");
}

#[test]
fn the_folders_file_is_not_said_to_be_the_one_in_use() {
    let said = dlssg_version_said(None, Some([310, 9, 16, 0]));
    assert_eq!(
        said,
        "the nvngx_dlssg.dll in the model folder is version 310.9.16.0; NGX may have loaded another"
    );
}

#[test]
fn no_file_found_is_said_so() {
    let said = dlssg_version_said(None, None);
    assert_eq!(
        said,
        "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known"
    );
}

/// Whatever this process and its environment have, one of the three is said.
#[test]
fn something_is_said_of_this_process() {
    let said = dlssg_version();
    assert!(said.contains("nvngx_dlssg.dll"), "{said}");
}

#[test]
fn a_missing_most_count_is_noted_with_the_models_version() {
    let note = count_note(None, true, || {
        "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
    })
    .expect("a note");
    assert!(
        note.contains("at most 1 is generated to each frame of the title (2x)"),
        "{note}"
    );
    assert!(note.starts_with("frame generation by DLSS: "), "{note}");
    assert!(note.contains("DLSSG.MultiFrameCountMax"), "{note}");
    assert!(
        note.contains("3x and 4x may need a newer nvngx_dlssg.dll"),
        "{note}"
    );
    assert!(
        note.ends_with(
            "in the model folder LARP_DLSS_PATH; the nvngx_dlssg.dll loaded is version 310.2.1.0"
        ),
        "{note}"
    );
}

#[test]
fn without_a_model_folder_the_note_names_the_programs_own() {
    let note =
        count_note(None, false, || "its version is not known".to_owned()).expect("a note");
    assert!(
        note.ends_with(
            "nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder; its version is not known"
        ),
        "{note}"
    );
    assert!(!note.contains("the model folder LARP_DLSS_PATH"), "{note}");
}

#[test]
fn the_models_place_is_the_folder_named_or_the_programs_own() {
    assert_eq!(models_place(true), "the model folder LARP_DLSS_PATH");
    assert_eq!(
        models_place(false),
        "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
    );
}

#[test]
fn a_most_count_ngx_reports_is_not_noted_and_no_file_is_read() {
    for most in [1, 3] {
        assert_eq!(
            count_note(Some(most), true, || panic!("the version was asked for")),
            None
        );
        assert_eq!(
            count_note(Some(most), false, || panic!("the version was asked for")),
            None
        );
    }
}
