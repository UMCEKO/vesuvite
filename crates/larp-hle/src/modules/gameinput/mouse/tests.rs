use super::*;

#[test]
#[cfg(windows)]
fn gamepad_cursor_hides_only_over_foreground_client_area() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    assert!(should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, true));
    assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCAPTION as isize, true));
    assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTLEFT as isize, true));
    assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, false));
    assert!(!should_hide_pad_cursor(wm::WM_MOUSEMOVE, wm::HTCLIENT as isize, true));
}

fn ks(vk: u8) -> KeyState {
    KeyState {
        virtual_key: vk,
        ..Default::default()
    }
}

#[test]
fn ini_parses_with_utf8_bom_comments_and_sections() {
    let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
    let map = parse_ini_text(raw);
    assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
    assert_eq!(map.get("jump").map(String::as_str), Some("E"));
    assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
}

/// A controls.ini in UTF-16 (PowerShell 5's `>` and `Out-File`, Notepad's
/// "Unicode") or in a code page (an accented comment saved as ANSI) is
/// read, not skipped as if there were none.
#[test]
fn a_controls_ini_that_is_not_utf8_is_read() {
    let dir = std::env::temp_dir().join(format!("larp-controls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    let text = "jump = E\r\nsensitivity = 2\r\n";
    let mut le = vec![0xFF, 0xFE];
    le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
    let mut be = vec![0xFE, 0xFF];
    be.extend(text.encode_utf16().flat_map(u16::to_be_bytes));
    let ansi = b"; touche \xE9\r\njump = E\r\nsensitivity = 2\r\n".to_vec();
    for (name, bytes) in [("le.ini", le), ("be.ini", be), ("ansi.ini", ansi)] {
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("the file written");
        let map = parse_ini_text(&read_controls(&path).unwrap_or_default());
        let value = |key: &str| map.get(key).cloned();
        assert_eq!(value("jump").as_deref(), Some("E"), "{name}");
        assert_eq!(value("sensitivity").as_deref(), Some("2"), "{name}");
    }
    assert_eq!(read_controls(&dir.join("missing.ini")), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reset_controls_text_preserves_keyboard_driving_on_and_off() {
    for (enabled, expected) in [(false, "0"), (true, "1")] {
        let parsed = parse_ini_text(&default_controls_ini_text(enabled));
        assert_eq!(
            parsed.get("keyboard_driving").map(String::as_str),
            Some(expected)
        );
    }
}

#[test]
fn walk_key_is_unbound_by_default_and_read_from_controls_ini() {
    let none = build_bindings(&parse_ini_text("sprint = SHIFT\n"));
    if std::env::var("LARP_WALK_KEY").is_err() {
        assert!(none.walk_vks.is_empty());
    }
    let cfg = build_bindings(&parse_ini_text("walk = G, Mouse4\n"));
    assert_eq!(cfg.walk_vks, vec![b'G', 0x05]);
    let off = build_bindings(&parse_ini_text("walk = none\n"));
    assert!(off.walk_vks.is_empty());
}

fn preset_map(p: Profile) -> HashMap<String, String> {
    p.preset().iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect()
}

#[test]
fn profile_of_a_file_without_the_key_keeps_existing_files_working() {
    // No file / no binding keys: the built-in Modern PC default.
    assert_eq!(infer_profile(&parse_ini_text("sensitivity = 2.0\n")), Profile::Modern);
    // Bindings from before profiles: Custom, nothing is rewritten.
    assert_eq!(infer_profile(&parse_ini_text("sprint = Ctrl\n")), Profile::Custom);
    // A file that holds exactly the Classic PC layout is recognised as it.
    assert_eq!(infer_profile(&preset_map(Profile::Classic)), Profile::Classic);
}

#[test]
fn profile_key_is_believed_only_while_bindings_match() {
    let mut classic = preset_map(Profile::Classic);
    classic.insert("profile".to_owned(), "classic".to_owned());
    assert_eq!(infer_profile(&classic), Profile::Classic);
    classic.insert("jump".to_owned(), "J".to_owned());
    assert_eq!(infer_profile(&classic), Profile::Custom, "one edited binding");
    let mut modern = HashMap::new();
    modern.insert("profile".to_owned(), "modern".to_owned());
    assert_eq!(infer_profile(&modern), Profile::Modern);
    modern.insert("sprint".to_owned(), "Ctrl".to_owned());
    assert_eq!(infer_profile(&modern), Profile::Custom);
    // Custom stays Custom even if the bindings equal a preset.
    let mut custom = preset_map(Profile::Classic);
    custom.insert("profile".to_owned(), "custom".to_owned());
    assert_eq!(infer_profile(&custom), Profile::Custom);
}

#[test]
fn switching_profile_replaces_bindings_and_keeps_options() {
    let mut text = "# my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n".to_owned();
    let mut entries = parse_ini_text(&text);
    apply_profile_to(&mut text, &mut entries, Profile::Classic);
    let parsed = parse_ini_text(&text);
    assert_eq!(parsed, entries, "text and entries agree");
    assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
    assert_eq!(parsed.get("sprint").map(String::as_str), Some("SPACE"));
    assert_eq!(parsed.get("crouch").map(String::as_str), Some("SHIFT"));
    assert!(!parsed.contains_key("a") && !parsed.contains_key("lb"));
    assert_eq!(parsed.get("profile").map(String::as_str), Some("classic"));
    assert!(text.contains("# my file"));
    assert_eq!(infer_profile(&parsed), Profile::Classic);

    apply_profile_to(&mut text, &mut entries, Profile::Modern);
    let parsed = parse_ini_text(&text);
    assert_eq!(parsed.get("profile").map(String::as_str), Some("modern"));
    assert!(!parsed.contains_key("jump") && !parsed.contains_key("horn"));
    assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
    assert_eq!(infer_profile(&parsed), Profile::Modern);
    // Modern PC is exactly the default bindings.
    assert_eq!(build_bindings(&parsed), build_bindings(&HashMap::new()));

    // Custom keeps the bindings, only names them.
    let mut text = "jump = J\n".to_owned();
    let mut entries = parse_ini_text(&text);
    apply_profile_to(&mut text, &mut entries, Profile::Custom);
    assert_eq!(parse_ini_text(&text).get("jump").map(String::as_str), Some("J"));
    assert_eq!(infer_profile(&parse_ini_text(&text)), Profile::Custom);
}

#[test]
fn classic_preset_only_uses_known_binding_keys_and_valid_keys() {
    let names = binding_key_names();
    for &(k, v) in CLASSIC_PRESET {
        assert!(names.contains(&k), "{k} is not a binding key");
        if !v.eq_ignore_ascii_case("none") {
            for part in v.split(',') {
                assert!(parse_vk(part.trim()).is_some(), "{k} = {v}: bad key {part}");
            }
        }
    }
    assert_ne!(build_bindings(&preset_map(Profile::Classic)), build_bindings(&HashMap::new()));
}

#[test]
fn horn_and_radio_keys_act_only_in_a_vehicle() {
    let mut b = default_bindings();
    b.horn_vks = vec![b'G'];
    b.radio_vks = vec![b'Q'];
    // On foot: Q is cover (RB), G does nothing.
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, false, false, false), RIGHT_SHOULDER);
    assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, false, false, false), 0);
    // Driving: G is the horn (LS), Q is D-pad Left (radio / vehicle menu), not cover (RB).
    assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, true, false, false), LEFT_STICK);
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
    b.headlights_vks = vec![b'H'];
    // On foot H does nothing; driving, H is headlights (B).
    assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, false, false, false), 0);
    assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), B);
}

#[test]
fn classic_preset_keys_emit_the_games_default_pad_actions() {
    let b = build_bindings(&preset_map(Profile::Classic));
    let press = |vk: u8| eval_buttons(&b, &[ks(vk)], 0, false, false, false);
    // Shift runs (L3), it does not jump (A).
    assert_eq!(press(0x10), LEFT_STICK);
    // Space jumps (A), it does not melee (X).
    assert_eq!(press(0x20), A);
    // Ctrl crouches (B).
    assert_eq!(press(0x11), B);
    // F / E interact or enter (Y), not D-pad Right.
    assert_eq!(press(b'F'), Y);
    assert_eq!(press(b'E'), Y);
    // R is unbound (no reload button); Q is cover (RB); C looks behind (R3).
    assert_eq!(press(b'R'), 0);
    assert_eq!(press(b'Q'), RIGHT_SHOULDER);
    assert_eq!(press(b'C'), RIGHT_STICK);
    // Tab is the loadout / holster (LB); CapsLock is focus (LS+RS).
    assert_eq!(press(0x09), LEFT_SHOULDER);
    assert_eq!(press(0x14), LEFT_STICK | RIGHT_STICK);
    // Keyboard B and Mouse3 are melee (X).
    assert_eq!(press(b'B'), X);
    assert_eq!(eval_buttons(&b, &[], MB_MIDDLE, false, false, false), X);
    // In a vehicle: Space handbrake is A (same button), G horn, Q D-pad Left, H headlights.
    assert_eq!(eval_buttons(&b, &[ks(0x20)], 0, true, false, false), A);
    assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, true, false, false), LEFT_STICK);
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
    assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), B);
    // On foot G walks (no pad button) and H is only headlights in a vehicle.
    assert_eq!(press(b'G'), 0);
    assert_eq!(press(b'H'), 0);
}

#[test]
fn walk_stick_keeps_direction_and_shortens() {
    let (x, y) = walk_stick(1.0, 1.0, 0.4);
    assert!((x.hypot(y) - 0.4).abs() < 1e-5);
    assert!((x - y).abs() < 1e-6);
    let (x, y) = walk_stick(0.0, -1.0, 0.4);
    assert!(x.abs() < 1e-6 && (y + 0.4).abs() < 1e-6);
    assert_eq!(walk_stick(0.0, 0.0, 0.4), (0.0, 0.0));
}

#[test]
fn ads_sensitivity_scales_only_while_aiming_armed() {
    assert!((effective_look_sensitivity(0.8, 0.5, false) - 0.8).abs() < 1e-6);
    assert!((effective_look_sensitivity(0.8, 0.5, true) - 0.4).abs() < 1e-6);
}

#[cfg(windows)]
#[test]
fn on_the_map_the_wheel_mode_keeps_the_mouse_and_gives_the_map_the_wheel_alone() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let buttons = [
        wm::WM_LBUTTONDOWN,
        wm::WM_LBUTTONUP,
        wm::WM_RBUTTONDOWN,
        wm::WM_RBUTTONUP,
        wm::WM_MBUTTONDOWN,
        wm::WM_MBUTTONUP,
        wm::WM_XBUTTONDOWN,
        wm::WM_XBUTTONUP,
    ];
    // `LARP_MAP_MOUSE=wheel`: the wheel goes to the map and only there
    // (the play handling, which makes D-pad presses of it, never sees it).
    assert_eq!(map_route(true, wm::WM_MOUSEWHEEL), MapRoute { let_go: false, to_map: true });
    // Moves, raw input, the buttons and the focus stay on the captured
    // path, as in play. The mouse is never let go, so nothing is taken
    // back when the map closes.
    for m in [wm::WM_MOUSEMOVE, wm::WM_INPUT, wm::WM_KILLFOCUS, wm::WM_SETFOCUS, wm::WM_ACTIVATE]
        .into_iter()
        .chain(buttons)
    {
        assert_eq!(map_route(true, m), MapRoute { let_go: false, to_map: false }, "message {m:#x}");
    }
    // The full map mouse, as before: let go, and the map takes the moves,
    // the buttons (not an X button's up) and the wheel.
    for m in [wm::WM_MOUSEMOVE, wm::WM_MOUSEWHEEL].into_iter().chain(buttons) {
        let to_map = m != wm::WM_XBUTTONUP;
        assert_eq!(map_route(false, m), MapRoute { let_go: true, to_map }, "message {m:#x}");
    }
    assert_eq!(map_route(false, wm::WM_INPUT), MapRoute { let_go: true, to_map: false });
}

#[test]
fn discard_motion_clears_armed_aiming_so_look_sensitivity_stays_at_the_base() {
    ARMED_AIMING.store(true, Ordering::Relaxed);
    discard_motion();
    assert!(!ARMED_AIMING.load(Ordering::Relaxed));
}


#[test]
fn lmb_melee_only_on_foot_unarmed_and_when_on() {
    let run = |on_foot, wheel, mb, enabled, unarmed| {
        let mut b = 0;
        apply_lmb_melee(on_foot, wheel, mb, enabled, unarmed, &mut b);
        b & X != 0
    };
    assert!(run(true, false, MB_LEFT, true, Some(true)));
    assert!(!run(true, false, MB_LEFT, false, Some(true)));
    assert!(!run(true, false, MB_LEFT, true, Some(false)));
    assert!(!run(true, false, MB_LEFT, true, None));
    assert!(!run(false, false, MB_LEFT, true, Some(true)));
    assert!(!run(true, true, MB_LEFT, true, Some(true)));
    assert!(!run(true, false, MB_RIGHT, true, Some(true)));
}

#[test]
fn reset_text_leaves_walk_to_the_environment() {
    assert!(!parse_ini_text(&default_controls_ini_text(false)).contains_key("walk"));
}

#[test]
fn modifier_vks_match_left_and_right_host_keys() {
    // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
    let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
    assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
    assert!(key_held(&keys, 0xA0), "explicit LSHIFT must match VK_LSHIFT");
    assert!(!key_held(&keys, 0xA1), "explicit RSHIFT must not match VK_LSHIFT");
    assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
    assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
}

fn default_bindings() -> Bindings {
    Bindings {
        buttons: vec![
            (0x1B, MENU),
            (b'V', VIEW),
            (0x10, A),
            (0x0D, A),
            (0x20, X),
            (b'R', B),
            (0x08, B),
            (b'F', Y),
            (b'E', RIGHT),
            (0x27, RIGHT),
            (0x09, LEFT_SHOULDER),
            (b'Q', RIGHT_SHOULDER),
            (0x11, LEFT_STICK),
            (b'C', RIGHT_STICK),
        ],
        focus_vks: vec![0x14],
        left_trigger_vk: b'Z',
        right_trigger_vk: b'X',
        move_up: b'W',
        move_down: b'S',
        move_left: b'A',
        move_right: b'D',
        handbrake_vk: 0x20,
        right_stick_mouse_vk: 0x12,
        walk_vks: Vec::new(),
        horn_vks: Vec::new(),
        radio_vks: Vec::new(),
        headlights_vks: Vec::new(),
        left_drag_vks: Vec::new(),
        right_drag_vks: Vec::new(),
        flight: FlightBinds::default(),
    }
}

fn keys_of(
    bound: &[(larp_core::pad::PadControl, Vec<u8>)],
    control: larp_core::pad::PadControl,
) -> Vec<u8> {
    bound
        .iter()
        .find(|(c, _)| *c == control)
        .map(|(_, keys)| keys.clone())
        .unwrap_or_default()
}

#[test]
fn prompts_get_the_keys_that_drive_each_control() {
    use larp_core::pad::PadControl as C;
    let bound = bound_keys_of(&default_bindings());
    // Issue #62: the prompts named the stand-in pad's keys (Y, X, C, F, ...)
    // while mouse & keyboard reads these.
    assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
    assert_eq!(keys_of(&bound, C::X), vec![0x20]);
    assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
    assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27]);
    assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
    assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
    assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
    assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
    assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
    assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
    // The mouse is the right stick: no keys, so its prompts stay a stick.
    assert!(keys_of(&bound, C::RightStickUp).is_empty());
}

#[test]
fn a_key_bound_twice_to_one_control_is_listed_once() {
    use larp_core::pad::PadControl as C;
    let mut cfg = default_bindings();
    cfg.buttons.push((b'F', Y));
    cfg.right_trigger_vk = 0x01;
    let bound = bound_keys_of(&cfg);
    assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
    assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
}

#[test]
fn parse_vk_supports_extended_keys() {
    assert_eq!(parse_vk("SHIFT"), Some(0x10));
    assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
    assert_eq!(parse_vk("RCTRL"), Some(0xA3));
    assert_eq!(parse_vk("F5"), Some(0x74));
    assert_eq!(parse_vk("NUM0"), Some(0x60));
    assert_eq!(parse_vk("0x45"), Some(0x45));
}

#[test]
fn vk_name_round_trips_with_parse_vk() {
    for vk in [
        b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26,
        0x27, 0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0x6A, 0x6B, 0x6D, 0x6E, 0x6F, 0xBD,
        0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
    ] {
        let name = vk_name(vk);
        assert_eq!(parse_vk(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
    }
}

#[test]
fn upsert_ini_key_preserves_comments_and_deduplicates_aliases() {
    let raw = "# User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
    let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
    assert!(updated.contains("# User comment"));
    assert!(updated.contains("[Controls]"));
    assert!(updated.contains("sprint = Ctrl"));
    assert!(!updated.contains("a = Shift"));
    assert!(updated.contains("sensitivity = 1.5"));
    let parsed = parse_ini_text(&updated);
    assert_eq!(parsed.get("sprint").map(String::as_str), Some("Ctrl"));
    assert!(!parsed.contains_key("a"));
}

#[test]
fn unbound_value_clears_control_binding() {
    let map = parse_ini_text("jump = none\nsprint = unbound\nshoot_key = none\n");
    let b = build_bindings(&map);
    assert!(!b.buttons.iter().any(|&(_, bit)| bit == X));
    assert!(!b.buttons.iter().any(|&(vk, bit)| bit == A && vk == 0x10));
    assert_eq!(b.right_trigger_vk, 0);
}

#[test]
fn focus_presses_ls_and_rs_and_mouse4_override_suppresses_default_lb() {
    // Default: CapsLock presses LS + RS, while Mouse4 keeps default LB.
    let def = build_bindings(&HashMap::new());
    assert_eq!(eval_buttons(&def, &[ks(0x14)], 0, false, false, false), LEFT_STICK | RIGHT_STICK);
    assert_eq!(eval_buttons(&def, &[], MB_X1, false, false, false), LEFT_SHOULDER);

    // Rebound to Mouse4: Mouse4 presses LS + RS only (does not also trigger LB).
    let map = parse_ini_text("focus = Mouse4\n");
    let b = build_bindings(&map);
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), LEFT_STICK | RIGHT_STICK);
    assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, false), RIGHT_SHOULDER);
    assert_eq!(parse_vk("Mouse4"), Some(0x05));
    assert_eq!(parse_vk("Mouse5"), Some(0x06));
    assert_eq!(vk_name(0x05), "Mouse4");
    assert_eq!(vk_name(0x06), "Mouse5");
}

#[test]
fn melee_alias_and_mouse_button_trigger_binds() {
    assert_eq!(parse_vk("Mouse1"), Some(0x01));
    assert_eq!(parse_vk("LMB"), Some(0x01));
    assert_eq!(parse_vk("Mouse2"), Some(0x02));
    assert_eq!(vk_name(0x01), "Mouse1");
    assert_eq!(vk_name(0x02), "Mouse2");
    // `melee = Mouse4`: Mouse4 presses X (melee), not the LB fallback.
    let map = parse_ini_text("melee = Mouse4\n");
    let b = build_bindings(&map);
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), X);
    // `rt = Mouse4`: Mouse4 is claimed by the trigger, no LB fallback.
    let map = parse_ini_text("rt = Mouse4\n");
    let b = build_bindings(&map);
    assert_eq!(b.right_trigger_vk, 0x05);
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), 0);
}

#[test]
fn melee_adds_a_key_for_x_beside_jump() {
    let mouse4 = |b: &Bindings| eval_buttons(b, &[], MB_X1, false, false, false);
    let space = |b: &Bindings| eval_buttons(b, &[ks(0x20)], 0, false, false, false);
    // controls.example.ini has `jump = SPACE` and suggests `melee = Mouse4`.
    let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = Mouse4\n"));
    assert_eq!(mouse4(&b), X, "Mouse4 presses X, not LB");
    assert_eq!(space(&b), X, "Space still jumps");
    // Melee alone keeps jump's default key.
    let b = build_bindings(&parse_ini_text("melee = Mouse4\n"));
    assert_eq!(space(&b), X, "Space still jumps");
    // Each is cleared on its own.
    let b = build_bindings(&parse_ini_text("jump = none\nmelee = Mouse4\n"));
    assert_eq!(mouse4(&b), X);
    assert_eq!(space(&b), 0);
    let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = none\n"));
    assert_eq!(space(&b), X);
}

#[test]
fn driving_space_maps_to_a_handbrake_without_on_foot_binding() {
    let cfg = default_bindings();
    let buttons = eval_buttons(&cfg, &[ks(0x20)], 0, true, false, false);
    assert_ne!(buttons & A, 0, "Space should press A handbrake while driving");
    assert_eq!(buttons & X, 0, "Space must not also trigger on-foot X binding");
}

#[test]
fn driving_rmb_does_not_strobe_lb_while_lmb_fires_rb() {
    let cfg = default_bindings();
    let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
    apply_driving_overrides(&cfg, &[], MB_RIGHT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
    assert_eq!(buttons & LEFT_SHOULDER, 0, "RMB must not press LB while driving");
    assert_eq!(lt, 0.0, "RMB must not apply brake trigger in keyboard driving");

    apply_driving_overrides(&cfg, &[], MB_LEFT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
    assert_ne!(buttons & RIGHT_SHOULDER, 0, "LMB should press RB while driving");

    let mut wheel_buttons = 0u32;
    apply_driving_overrides(&cfg, &[], MB_LEFT, true, false, &mut wheel_buttons, &mut lt, &mut rt, &mut ly);
    assert_eq!(
        wheel_buttons & RIGHT_SHOULDER,
        0,
        "LMB must not press RB while the radial wheel is open"
    );

    // In Cinematic Camera, RMB / LMB stay LT / RT for Auto Drive speed controls.
    let (mut cin_buttons, mut cin_lt, mut cin_rt, mut cin_ly) = (0u32, 1.0, 1.0, 0.0);
    apply_driving_overrides(&cfg, &[], MB_LEFT | MB_RIGHT, false, true, &mut cin_buttons, &mut cin_lt, &mut cin_rt, &mut cin_ly);
    assert_eq!((cin_buttons, cin_lt, cin_rt), (0, 1.0, 1.0));
}

#[test]
fn driving_preserves_gas_brake_and_motorcycle_lean() {
    let cfg = default_bindings();
    let keys = [ks(b'W'), ks(0xA0)];
    let mut buttons = eval_buttons(&cfg, &keys, 0, true, false, false);
    let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
    apply_driving_overrides(&cfg, &keys, 0, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
    assert_eq!((lt, rt, ly), (0.0, 1.0, 1.0));
    assert_eq!(buttons & A, 0, "Shift lean should suppress on-foot A binding");
}

#[test]
fn driving_handbrake_sends_a_normally_and_yields_to_x_in_cinematic_mode() {
    let mut cfg = default_bindings();
    cfg.buttons.push((b'G', X));
    let space = [ks(0x20)];
    // On foot: Space remains X.
    assert_eq!(eval_buttons(&cfg, &space, 0, false, false, false), X);
    // Normal driving: Space becomes A (Handbrake) and suppresses X.
    assert_eq!(eval_buttons(&cfg, &space, 0, true, false, false), A);
    // Normal driving with secondary X key held simultaneously: keeps both A and X.
    let space_and_g = [ks(0x20), ks(b'G')];
    assert_eq!(eval_buttons(&cfg, &space_and_g, 0, true, false, false), A | X);
    // Cinematic camera in vehicle: Space yields back to X (Enable Auto Drive).
    assert_eq!(eval_buttons(&cfg, &space, 0, true, true, false), X);
    // Mouse4 bound to handbrake: stays LB on foot, pulls pure handbrake (A) while driving.
    let mut mb_cfg = default_bindings();
    mb_cfg.handbrake_vk = 0x05;
    assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, false, false, false), LEFT_SHOULDER);
    assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, true, false, false), A);
}

#[test]
fn auto_center_mode_parses_all_aliases_and_normalizes_right_stick() {
    assert_eq!(AutoCenterMode::parse("auto"), Some(AutoCenterMode::Auto));
    assert_eq!(AutoCenterMode::parse("pc"), Some(AutoCenterMode::Auto));
    assert_eq!(AutoCenterMode::parse("0"), Some(AutoCenterMode::Off));
    assert_eq!(AutoCenterMode::parse("off"), Some(AutoCenterMode::Off));
    assert_eq!(AutoCenterMode::parse("1"), Some(AutoCenterMode::On));
    assert_eq!(AutoCenterMode::parse("true"), Some(AutoCenterMode::On));
    assert_eq!(AutoCenterMode::parse("invalid"), None);

    assert_eq!(normalize_unit_circle(1.0, 0.0), (1.0, 0.0));
    let (dx, dy) = normalize_unit_circle(1.0, 1.0);
    assert!((dx.hypot(dy) - 1.0).abs() < 1e-5);
}
#[test]
fn modern_default_binds_no_flight_or_drag_keys() {
    let b = build_bindings(&HashMap::new());
    assert!(!b.flight.any());
    assert!(b.left_drag_vks.is_empty() && b.right_drag_vks.is_empty());
    // The Modern PC profile is still a file that binds nothing.
    assert_eq!(infer_profile(&HashMap::new()), Profile::Modern);
    let mut modern = HashMap::new();
    modern.insert("profile".to_owned(), "modern".to_owned());
    assert_eq!(with_preset_additions(&modern, Profile::Modern), modern);
}

#[test]
fn classic_preset_flies_with_upstream_gta_vi_keys_and_the_numpad() {
    let b = build_bindings(&preset_map(Profile::Classic));
    let f = &b.flight;
    // Throttle: Num+ / Num- (LMB / RMB are the throttle triggers themselves).
    assert_eq!(f.throttle_up, vec![0x6B]);
    assert_eq!(f.throttle_down, vec![0x6D]);
    // #482's keys first, the numpad as the alternate.
    assert_eq!(f.yaw_left, vec![b'Q', 0x67]);
    assert_eq!(f.yaw_right, vec![b'E', 0x69]);
    assert_eq!(f.pitch_down, vec![b'W', 0x68], "W / Num8: nose down");
    assert_eq!(f.pitch_up, vec![b'S', 0x65], "S / Num5: nose up");
    assert_eq!(f.roll_left, vec![b'A', 0x64]);
    assert_eq!(f.roll_right, vec![b'D', 0x66]);
    assert_eq!(f.fire, vec![0x20, 0x60]);
    assert_eq!(f.gear, vec![b'G']);
    // No key does two flight actions.
    let all: Vec<u8> = f.all().collect();
    let mut unique = all.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(all.len(), unique.len(), "a key is bound to two flight actions: {all:?}");
    assert_eq!(b.left_drag_vks, vec![0x05]);
    assert_eq!(b.right_drag_vks, vec![0x06]);
    for k in PRESET_ADDITIONS {
        assert!(CLASSIC_PRESET.iter().any(|&(n, _)| n == *k), "{k} is not in the preset");
        assert!(CONTROLS.iter().any(|m| m.key == *k && m.default_text == "none"), "{k}: unbound by default");
    }
}

#[test]
fn a_classic_file_from_before_the_flight_keys_stays_classic_and_takes_them() {
    // The user's file: profile = classic with the layout as it shipped.
    let mut old = preset_map(Profile::Classic);
    for k in PRESET_ADDITIONS {
        old.remove(*k);
    }
    old.insert("profile".to_owned(), "classic".to_owned());
    assert_eq!(infer_profile(&old), Profile::Classic);
    let filled = with_preset_additions(&old, Profile::Classic);
    assert_eq!(filled.get("flight_pitch_down").map(String::as_str), Some("W, NUM8"));
    assert_eq!(filled.get("left_stick_drag").map(String::as_str), Some("MOUSE4"));
    // Without the profile line, the old exact layout is Classic PC too.
    old.remove("profile");
    assert_eq!(infer_profile(&old), Profile::Classic);
    // An edited old binding is still Custom; additions are not forced on Custom.
    old.insert("jump".to_owned(), "J".to_owned());
    assert_eq!(infer_profile(&old), Profile::Custom);
    assert!(!build_bindings(&with_preset_additions(&old, Profile::Custom)).flight.any());
    // A flight key the user cleared is respected (not refilled): Custom.
    let mut cleared = preset_map(Profile::Classic);
    cleared.insert("profile".to_owned(), "classic".to_owned());
    cleared.insert("flight_pitch_down".to_owned(), "none".to_owned());
    assert_eq!(infer_profile(&cleared), Profile::Custom);
}

#[test]
fn switching_to_modern_removes_flight_and_drag_keys() {
    let mut text = "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n".to_owned();
    let mut entries = parse_ini_text(&text);
    apply_profile_to(&mut text, &mut entries, Profile::Modern);
    let parsed = parse_ini_text(&text);
    assert!(!parsed.contains_key("flight_pitch_down"));
    assert!(!parsed.contains_key("left_stick_drag"));
    assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.0"));
    apply_profile_to(&mut text, &mut entries, Profile::Classic);
    let parsed = parse_ini_text(&text);
    assert_eq!(parsed.get("flight_roll_right").map(String::as_str), Some("D, NUM6"));
    assert_eq!(infer_profile(&parsed), Profile::Classic);
}

fn fly(b: &Bindings, keys: &[KeyState], mb: u32) -> (u32, f32, f32, f32, f32) {
    let mut buttons = eval_flight_buttons(b, keys, mb, true);
    let (mut lt, mut rt) = (0.0, 0.0);
    let mut lx = 0.0;
    let mut ly = 0.0;
    apply_flight_overrides(b, keys, mb, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
    (buttons, lt, rt, lx, ly)
}

#[test]
fn pilot_seat_keys_map_to_gta_vi_pad_flight_controls() {
    let b = build_bindings(&preset_map(Profile::Classic));
    // Each action by its upstream key and by its numpad key: the same pad input.
    // W / Num8 nose down (stick forward), S / Num5 nose up (stick back): no throttle.
    for vk in [b'W', 0x68] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, 1.0));
    }
    for vk in [b'S', 0x65] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, -1.0));
    }
    // A / Num4 roll left, D / Num6 roll right (left stick), not yaw.
    for vk in [b'A', 0x64] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, -1.0, 0.0));
    }
    for vk in [b'D', 0x66] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 1.0, 0.0));
    }
    // Q / Num7 yaw left (X), E / Num9 yaw right (B): not cover (RB), not LB / RB.
    for vk in [b'Q', 0x67] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (X, 0.0, 0.0, 0.0, 0.0));
    }
    for vk in [b'E', 0x69] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (B, 0.0, 0.0, 0.0, 0.0));
    }
    // Num+ throttle up (RT), Num- throttle down (LT).
    assert_eq!(fly(&b, &[ks(0x6B)], 0), (0, 0.0, 1.0, 0.0, 0.0));
    assert_eq!(fly(&b, &[ks(0x6D)], 0), (0, 1.0, 0.0, 0.0, 0.0));
    // Space / Num0 fire (RB), it does not jump / handbrake (A).
    for vk in [0x20, 0x60] {
        assert_eq!(fly(&b, &[ks(vk)], 0).0, RIGHT_SHOULDER);
    }
    // G landing gear (L3), not walk.
    assert_eq!(fly(&b, &[ks(b'G')], 0).0, LEFT_STICK);
    // LMB / RMB keep RT / LT (the triggers mnk_pad sets are not cleared).
    let (mut buttons, mut lt, mut rt, mut lx, mut ly) = (0, 1.0, 1.0, 0.0, 0.0);
    apply_flight_overrides(&b, &[], MB_LEFT | MB_RIGHT, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
    assert_eq!((lt, rt), (1.0, 1.0));
    // Diagonals: nose up + roll right together.
    let (_, _, _, lx, ly) = fly(&b, &[ks(0x65), ks(0x66)], 0);
    assert_eq!((lx, ly), (1.0, -1.0));
    // The key and its numpad twin together do not double the stick.
    assert_eq!(fly(&b, &[ks(b'W'), ks(0x68)], 0).4, 1.0);
}

#[test]
fn flight_keys_win_over_their_on_foot_button_and_free_move_keys_still_steer() {
    // Custom: Num8 also bound to D-pad Up, W left as a move key only.
    let b = build_bindings(&parse_ini_text(
        "dpad_up = NUM8\nflight_pitch_down = NUM8\nflight_yaw_left = Q\n",
    ));
    let (buttons, _, rt, _, ly) = fly(&b, &[ks(0x68)], 0);
    assert_eq!(buttons & UP, 0, "Num8 flies, it does not press D-pad Up");
    assert_eq!(ly, 1.0);
    assert_eq!(rt, 0.0);
    // Q is yaw (X), not cover (RB); W still pushes the left stick.
    assert_eq!(fly(&b, &[ks(b'Q')], 0).0, X);
    assert_eq!(fly(&b, &[ks(b'W')], 0).4, 1.0);
    // Off the pilot seat nothing changes: Num8 is D-pad Up, Q is cover.
    assert_eq!(eval_buttons(&b, &[ks(0x68)], 0, false, false, false), UP);
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, false, false, false), RIGHT_SHOULDER);
}

#[test]
fn flight_keys_accept_the_compact_spelling_of_upstream_pr_794() {
    let b = build_bindings(&parse_ini_text("FlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n"));
    assert_eq!(b.flight.pitch_down, vec![0x68]);
    assert_eq!(b.flight.yaw_left, vec![b'Q']);
    assert_eq!(parse_vk("NumAdd"), Some(0x6B));
    assert_eq!(vk_name(0x6D), "NumSubtract");
    assert_eq!(b.flight.fire, vec![0x05, 0x20]);
    assert_eq!(b.flight.gear, vec![b'G']);
    // Flying with a fire key: Space does not also jump, and Mouse4 is not LB.
    assert_eq!(fly(&b, &[ks(0x20)], 0).0, RIGHT_SHOULDER);
    assert_eq!(fly(&b, &[], MB_X1).0, RIGHT_SHOULDER);
}

#[test]
fn puzzle_drag_holds_its_place_and_turns_round_the_rim() {
    let range = 400.0;
    // 200 counts right: half a stick, held while the mouse rests.
    let p = drag_step((0.0, 0.0), 200.0, 0.0, range, false);
    assert!((p.0 - 0.5).abs() < 1e-6 && p.1 == 0.0);
    assert_eq!(drag_step(p, 0.0, 0.0, range, false), p);
    // Mouse up (negative counts) is stick up; invert_y flips it.
    assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, false).1 > 0.99);
    assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, true).1 < -0.99);
    // Pushed past the rim it stays on the unit circle and turns with the mouse.
    let rim = drag_step((0.0, 0.0), 4000.0, 0.0, range, false);
    assert!((rim.0 - 1.0).abs() < 1e-6);
    let turned = drag_step(rim, 0.0, -400.0, range, false);
    assert!((turned.0.hypot(turned.1) - 1.0).abs() < 1e-5);
    assert!(turned.1 > 0.5, "moving up at the right rim turns it upward");
    // Output: tiny drags rest, others clear the dead zone keeping the angle.
    assert_eq!(drag_output((0.01, 0.0)), (0.0, 0.0));
    let o = drag_output((0.1, 0.1));
    assert!((o.0 - o.1).abs() < 1e-6 && o.0.hypot(o.1) > DRAG_DEAD_ZONE);
    let full = drag_output((1.0, 0.0));
    assert!((full.0 - 1.0).abs() < 1e-6);
}

#[test]
fn puzzle_drag_recenters_on_release_and_starts_from_the_center() {
    let mut slot = None;
    assert!(advance_drag(&mut slot, true, 400.0, 0.0, 400.0, false).is_some());
    let held = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false).unwrap();
    assert!((held.0 - 1.0).abs() < 1e-5 && held.1 == 0.0, "held where the mouse left it");
    assert_eq!(advance_drag(&mut slot, false, 50.0, 0.0, 400.0, false), None);
    assert_eq!(slot, None);
    let again = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false);
    assert_eq!(again, Some((0.0, 0.0)), "a new hold starts centered");
}

#[test]
fn side_buttons_bound_to_a_drag_do_not_press_lb_rb_or_show_in_prompts() {
    let b = build_bindings(&preset_map(Profile::Classic));
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, true), 0);
    assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, true), 0);
    use larp_core::pad::PadControl as C;
    let bound = bound_keys_of(&b);
    assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
    assert!(!keys_of(&bound, C::RightShoulder).contains(&0x06));
    // Modern PC default: the side buttons are still LB / RB.
    let d = default_bindings();
    assert_eq!(eval_buttons(&d, &[], MB_X1, false, false, true), LEFT_SHOULDER);
    assert_eq!(eval_buttons(&d, &[], MB_X2, false, false, true), RIGHT_SHOULDER);
}

