use super::{
    FAILURES_TO_GIVE_UP, Generator, failures_in_a_row, give_up_line, gives_up, to_try,
};

#[test]
fn a_generator_is_given_up_at_the_eighth_failure_in_a_row() {
    assert_eq!(FAILURES_TO_GIVE_UP, 8);
    assert!((0..8).all(|failures| !gives_up(failures)));
    assert!(gives_up(8) && gives_up(9));
}

#[test]
fn the_reason_names_the_count_and_the_last_failure() {
    let why =
        failures_in_a_row("an evaluation returned 0xbad00005 (InvalidParameter: a parameter)");
    assert_eq!(
        why,
        "8 generations failed in a row, the last: an evaluation returned 0xbad00005 (InvalidParameter: a parameter)"
    );
}

#[test]
fn what_to_try_is_said_for_dlss_with_the_models_version_and_the_other_generators() {
    let said = to_try(Generator::Dlss, true, || {
        "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
    })
    .expect("advice");
    assert!(
        said.starts_with(
            "another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (the nvngx_dlssg.dll loaded \
                 is version 310.2.1.0), or another generator"
        ),
        "{said}"
    );
    assert!(
        said.contains("with none named, FSR takes over where it can"),
        "{said}"
    );
    assert!(
        said.contains("LARP_FRAME_GENERATOR=fsr, mvfg or ditto"),
        "{said}"
    );
}

#[test]
fn without_a_model_folder_what_to_try_names_the_programs_own() {
    let said = to_try(Generator::Dlss, false, || {
        "its version is not known".to_owned()
    })
    .expect("advice");
    assert!(
        said.starts_with(
            "another version of nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder (its \
                 version is not known), or another generator"
        ),
        "{said}"
    );
}

#[test]
fn nothing_to_try_is_said_for_the_other_generators_and_no_file_is_read() {
    for generator in [Generator::Fsr, Generator::Mvfg, Generator::Ditto] {
        assert_eq!(
            to_try(generator, true, || panic!("the version was asked for")),
            None,
            "{generator:?}"
        );
    }
}

#[test]
fn the_line_says_the_generator_why_and_what_follows() {
    assert_eq!(
        give_up_line(Generator::Fsr, "no fence", false, None),
        "FSR frame generation is off for the rest of the run: no fence; the other generator takes over where it can"
    );
    assert_eq!(
        give_up_line(Generator::Dlss, "no fence", true, None),
        "DLSS frame generation is off for the rest of the run: no fence; the title's frames are presented as they are"
    );
}

#[test]
fn what_to_try_is_on_a_second_indented_line() {
    let line = give_up_line(
        Generator::Dlss,
        "8 failed, the last: 0xbad00005",
        true,
        Some("another model"),
    );
    let lines: Vec<&str> = line.lines().collect();
    assert_eq!(lines.len(), 2, "{line}");
    assert!(
        lines[0].contains("0xbad00005") && lines[0].ends_with("presented as they are"),
        "{line}"
    );
    assert_eq!(lines[1], "  to try: another model");
}
