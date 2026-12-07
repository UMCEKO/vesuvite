use std::path::PathBuf;

use larp_game::settings::{BLOCK_SIZE, SETTINGS, Setting, Target, size_of};

use super::{
    Opt, Pick, State, applying, env, file, get, legacy_ui_size, menu, parse, put, state,
};

#[test]
fn output_size_parses_exact_and_shorthand_presets() {
    let res = SETTINGS
        .iter()
        .find(|s| matches!(s.target, Target::OutputSize { .. }))
        .expect("resolution setting exists");
    let parsed_dims = |raw: &str| {
        parse(res, raw)
            .flatten()
            .map(|idx| size_of(res.choices[idx].value))
    };
    assert_eq!(parsed_dims("2560x1440"), Some((2560, 1440)));
    assert_eq!(parsed_dims("1440p"), Some((2560, 1440)));
    assert_eq!(parsed_dims("1080P"), Some((1920, 1080)));
    assert_eq!(parsed_dims("936p"), Some((1664, 936)));
    assert_eq!(parsed_dims("720p"), Some((1280, 720)));
    assert_eq!(parsed_dims("4k"), Some((3840, 2160)));
    assert_eq!(parsed_dims("2160p"), Some((3840, 2160)));
    assert_eq!(parse(res, "default"), Some(None));
    assert_eq!(parse(res, "800x600"), None);
}

#[test]
fn legacy_ui_size_only_uses_active_virtual_hud() {
    assert_eq!(legacy_ui_size(None), (3840, 2160));
    assert_eq!(legacy_ui_size(Some((5160, 2160))), (5160, 2160));
}

/// The title's first [`applying`] of a block holding its own `taa`:
/// with `taa` at default the block keeps the title's value (nothing of
/// ours goes in); an explicit 0, 1 or 2 is written over it. Either way
/// the title's value is read first. The only test of this module that
/// sets [`super::STATE`].
#[test]
fn taa_at_default_leaves_the_titles_value_untouched() {
    let taa = SETTINGS
        .iter()
        .find(|s| s.key == "taa")
        .expect("setting exists");
    let values: Vec<f64> = taa.choices.iter().map(|c| c.value).collect();
    assert_eq!(values, [0.0, 1.0, 2.0]);
    // Non-zero title value (`1` or `2` depending on profile).
    const TITLE: f64 = 2.0;
    // With `taa` at `pick`: the block's `taa` after the apply, and the
    // title's value as read.
    let apply = |pick: Pick| {
        *state() = Some(State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts: vec![Opt {
                def: taa,
                wanted: pick,
                running: pick,
                queued: None,
                title: None,
                env: None,
            }],
            menu: menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        });
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
        let after = unsafe {
            put(block, taa.target, TITLE);
            applying(block);
            get(block, taa.target)
        };
        let title = state().take().and_then(|s| s.opts[0].title);
        (after, title)
    };
    assert_eq!(apply(None), (Some(TITLE), Some(TITLE)));
    for (i, c) in taa.choices.iter().enumerate() {
        assert_eq!(apply(Some(i)), (Some(c.value), Some(TITLE)), "taa {}", c.text);
    }
}

/// `upscaler_mode` read from a variable of its own, so no other test
/// or the user's environment can race it.
fn scale_from_env(value: &str) -> Option<(String, f64)> {
    const VAR: &str = "LARP_TEST_663_UPSCALER_SCALE";
    let def = SETTINGS
        .iter()
        .find(|s| s.target == Target::UpscalerScale)
        .unwrap();
    let s = Setting {
        env: Some(VAR),
        ..*def
    };
    // SAFETY: only this test reads or writes this variable.
    unsafe { std::env::set_var(VAR, value) };
    let got = env(&s);
    // SAFETY: as above.
    unsafe { std::env::remove_var(VAR) };
    got
}

#[test]
fn upscaler_scale_env_takes_the_choice_names() {
    assert_eq!(
        scale_from_env("quality"),
        Some(("quality".to_owned(), 2.0 / 3.0))
    );
    assert_eq!(
        scale_from_env(" Ultra Performance "),
        Some(("Ultra Performance".to_owned(), 1.0 / 3.0))
    );
    assert_eq!(scale_from_env("NATIVE"), Some(("NATIVE".to_owned(), 1.0)));
    // A number still works, in range only.
    assert_eq!(scale_from_env("0.75"), Some(("0.75".to_owned(), 0.75)));
    assert_eq!(scale_from_env("0.2"), None);
    assert_eq!(scale_from_env("junk"), None);
}
