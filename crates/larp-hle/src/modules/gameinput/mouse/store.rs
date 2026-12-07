use super::*;

pub(super) fn default_controls_save_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            if bin
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                && let Some(root) = bin.parent()
            {
                return root.join("controls.ini");
            }
            return bin.join("controls.ini");
        }
    }
    PathBuf::from("controls.ini")
}

/// The walk keys: `walk` in controls.ini, else `LARP_WALK_KEY`, else none.
pub(super) fn walk_keys(custom: &HashMap<String, String>) -> Vec<u8> {
    let raw = custom
        .get("walk")
        .cloned()
        .or_else(|| std::env::var("LARP_WALK_KEY").ok())
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("unbound")
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        if let Some(vk) = parse_vk(part.trim())
            && !out.contains(&vk)
        {
            out.push(vk);
        }
    }
    out
}

pub(super) fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    let key_for = |names: &[&str], default: u8| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return Vec::new();
                }
                let parsed: Vec<u8> = trimmed
                    .split(',')
                    .filter_map(|part| parse_vk(part.trim()))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        vec![default]
    };

    // Supports both larp controls.ini names (sprint, jump, enter_vehicle, ...)
    // and Darner bindings.ini names (A, X, Y, B, LB, RB, LS, RS, Menu, View, DpadUp, MoveUp, ...),
    // including comma-separated multi-key binds (e.g. `A = Shift, Enter`).
    let mut buttons: Vec<(u8, u32)> = Vec::new();
    let mut push_bind = |names: &[&str], default: u8, bit: u32| {
        for vk in key_for(names, default) {
            buttons.push((vk, bit));
        }
    };
    push_bind(&["menu", "start"], 0x1B, MENU);
    push_bind(&["pause"], b'P', MENU);
    push_bind(&["view", "back", "select"], b'V', VIEW);
    push_bind(&["map"], b'M', MENU);
    push_bind(&["a", "sprint"], 0x10, A);
    push_bind(&["confirm"], 0x0D, A);
    push_bind(&["x", "jump"], 0x20, X);
    push_bind(&["b", "reload"], b'R', B);
    push_bind(&["cancel"], 0x08, B);
    push_bind(&["y", "enter_vehicle"], b'F', Y);
    push_bind(&["interact"], b'E', RIGHT);
    push_bind(&["lb", "weapon_wheel"], 0x09, LEFT_SHOULDER);
    push_bind(&["rb", "cover"], b'Q', RIGHT_SHOULDER);
    push_bind(&["ls", "crouch"], 0x11, LEFT_STICK);
    push_bind(&["rs", "look_behind"], b'C', RIGHT_STICK);
    push_bind(&["dpadup", "dpad_up"], 0x26, UP);
    push_bind(&["dpaddown", "dpad_down"], 0x28, DOWN);
    push_bind(&["dpadleft", "dpad_left"], 0x25, LEFT);
    push_bind(&["dpadright", "dpad_right"], 0x27, RIGHT);
    // `melee`: more keys for X beside jump's, none by default.
    for vk in key_for(&["melee"], 0) {
        if vk != 0 {
            buttons.push((vk, X));
        }
    }
    buttons.push((b'1', UP));
    buttons.push((b'2', DOWN));
    buttons.push((b'3', LEFT));
    buttons.push((b'4', RIGHT));

    let single_key = |names: &[&str], default: u8| -> u8 {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return 0;
                }
                if let Some(vk) = trimmed.split(',').find_map(|part| parse_vk(part.trim())) {
                    return vk;
                }
            }
        }
        default
    };

    // Keys that are unbound unless the file names them.
    let optional_keys = |names: &[&str]| -> Vec<u8> {
        key_for(names, 0).into_iter().filter(|&vk| vk != 0).collect()
    };

    Bindings {
        buttons,
        focus_vks: key_for(&["focus"], 0x14),
        left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
        right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
        move_up: single_key(&["moveup", "move_up"], b'W'),
        move_down: single_key(&["movedown", "move_down"], b'S'),
        move_left: single_key(&["moveleft", "move_left"], b'A'),
        move_right: single_key(&["moveright", "move_right"], b'D'),
        handbrake_vk: single_key(&["handbrake"], 0x20),
        right_stick_mouse_vk: single_key(&["rightstickmouse", "right_stick_mouse"], 0x12),
        walk_vks: walk_keys(custom),
        horn_vks: optional_keys(&["horn"]),
        radio_vks: optional_keys(&["radio_wheel"]),
        headlights_vks: optional_keys(&["headlights"]),
        left_drag_vks: optional_keys(&["left_stick_drag"]),
        right_drag_vks: optional_keys(&["right_stick_drag"]),
        flight: FlightBinds {
            throttle_up: optional_keys(&["flight_throttle_up", "flightthrottleup"]),
            throttle_down: optional_keys(&["flight_throttle_down", "flightthrottledown"]),
            yaw_left: optional_keys(&["flight_yaw_left", "flightyawleft"]),
            yaw_right: optional_keys(&["flight_yaw_right", "flightyawright"]),
            pitch_down: optional_keys(&["flight_pitch_down", "flightpitchdown"]),
            pitch_up: optional_keys(&["flight_pitch_up", "flightpitchup"]),
            roll_left: optional_keys(&["flight_roll_left", "flightrollleft"]),
            roll_right: optional_keys(&["flight_roll_right", "flightrollright"]),
            fire: optional_keys(&["flight_fire", "flightfire"]),
            gear: optional_keys(&["flight_gear", "flightgear"]),
        },
    }
}

/// Updates `key = value` inside an INI text in place while preserving comments,
/// sections, and unrelated lines. Removes duplicate `aliases` so old alias keys
/// cannot shadow a newly edited value.
pub(super) fn upsert_ini_key(text: &str, key: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| -> bool {
        k.eq_ignore_ascii_case(key) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = raw_line.trim();
        let code = trimmed.split([';', '#']).next().unwrap_or("").trim();
        if !code.is_empty()
            && !code.starts_with('[')
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        if out_lines.is_empty() {
            out_lines.push("# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned());
        }
        out_lines.push(format!("{key} = {value}"));
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    joined
}

pub(super) fn save_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.new");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

pub(super) fn sync_atomics(s: &LiveStore) {
    SENS_BITS.store(s.sens.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(s.invert_y, Ordering::Relaxed);
    WHEEL_INVERT.store(s.wheel_invert, Ordering::Relaxed);
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(s.keyboard_driving, Ordering::Relaxed);
    MNK_LIVE_ENABLED.store(s.enabled, Ordering::Relaxed);
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

pub(super) fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut sens = std::env::var("LARP_MOUSE_SENS")
            .or_else(|_| std::env::var("DARNER_MOUSE_SENS"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.05)
            .unwrap_or(1.0);
        let mut invert_y = std::env::var("LARP_MOUSE_INVERT_Y")
            .or_else(|_| std::env::var("DARNER_MOUSE_INVERT_Y"))
            .is_ok_and(|v| v.trim() == "1");
        let mut wheel_inv = std::env::var("LARP_WHEEL_SCROLL_INVERT")
            .or_else(|_| std::env::var("DARNER_WHEEL_SCROLL_INVERT"))
            .is_ok_and(|v| v.trim() == "1");
        let mut auto_center = std::env::var("LARP_VEHICLE_AUTO_CENTER")
            .or_else(|_| std::env::var("DARNER_VEHICLE_AUTO_CENTER"))
            .ok()
            .and_then(|v| AutoCenterMode::parse(&v))
            .unwrap_or(AutoCenterMode::On);
        let mut keyboard_driving =
            std::env::var("LARP_KEYBOARD_DRIVING").is_ok_and(|v| v.trim() == "1");
        let mut enabled = controls_mode() != ControlsMode::Pad;

        let mut custom: HashMap<String, String> = HashMap::new();
        let mut raw_text = String::new();
        let mut loaded_path: Option<PathBuf> = None;
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("controls.ini"));
                candidates.push(root.join("data").join("7952987A").join("controls.ini"));
            }
            if let Some(bin) = exe.parent() {
                candidates.push(bin.join("controls.ini"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("controls.ini"));
        }
        let mut tried: Vec<String> = Vec::new();
        for path in &candidates {
            tried.push(path.display().to_string());
            if let Some(text) = read_controls(path) {
                custom = parse_ini_text(&text);
                raw_text = text;
                loaded_path = Some(path.clone());
                tracing::info!(
                    path = %path.display(),
                    entries = custom.len(),
                    "loaded custom controls.ini"
                );
                break;
            }
        }
        if custom.is_empty() {
            tracing::warn!(
                searched = %tried.join("; "),
                "no controls.ini found (default keybinds in use). To customise keys, copy controls.example.ini to controls.ini in your Larp folder (next to options.ini), or set LARP_CONTROLS_INI to its full path"
            );
        }

        if let Some(v) = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
        {
            if v.is_finite() && v >= 0.01 {
                sens = v;
            }
        }
        if let Some(v) = custom.get("invert_y") {
            invert_y = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = custom.get("wheel_invert") {
            wheel_inv = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }
        if let Some(v) = custom.get("vehicle_auto_center")
            && let Some(mode) = AutoCenterMode::parse(v)
        {
            auto_center = mode;
        }
        if controls_mode() == ControlsMode::Auto
            && let Some(v) = custom.get("enabled")
        {
            enabled = !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"));
        }
        if let Some(v) = custom.get("keyboard_driving") {
            keyboard_driving = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        }

        let on_off = |v: &str| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        let env_f32 = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
        };
        let lmb_melee = custom
            .get("lmb_melee")
            .map(|v| on_off(v))
            .unwrap_or_else(|| std::env::var("LARP_LMB_MELEE").is_ok_and(|v| on_off(v.trim())));
        let ads_sens = custom
            .get("ads_sensitivity")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_ADS_SENS"))
            .unwrap_or(1.0)
            .clamp(0.1, 2.0);
        let walk_scale = custom
            .get("walk_scale")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_WALK_SCALE"))
            .unwrap_or(DEFAULT_WALK_SCALE)
            .clamp(0.1, 0.95);
        let flight_mouse = custom
            .get("flight_mouse")
            .map(|v| on_off(v))
            .unwrap_or_else(|| std::env::var("LARP_FLIGHT_MOUSE").is_ok_and(|v| on_off(v.trim())));
        let drag_range = custom
            .get("stick_drag_range")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_STICK_DRAG_RANGE"))
            .unwrap_or(DEFAULT_DRAG_RANGE)
            .clamp(50.0, 5000.0);
        FLIGHT_MOUSE.store(flight_mouse, Ordering::Relaxed);
        DRAG_RANGE_BITS.store(drag_range.to_bits(), Ordering::Relaxed);
        LMB_MELEE.store(lmb_melee, Ordering::Relaxed);
        ADS_SENS_BITS.store(ads_sens.to_bits(), Ordering::Relaxed);
        WALK_SCALE_BITS.store(walk_scale.to_bits(), Ordering::Relaxed);

        let profile = infer_profile(&custom);
        // A profile file from before a preset gained keys: take the new ones
        // (in memory, and in the text written on the next save).
        let filled = with_preset_additions(&custom, profile);
        if filled.len() != custom.len() {
            for &k in PRESET_ADDITIONS {
                if !custom.contains_key(k)
                    && let Some(v) = filled.get(k)
                {
                    raw_text = upsert_ini_key(&raw_text, k, &[], v);
                }
            }
            tracing::info!(
                profile = profile.as_str(),
                added = filled.len() - custom.len(),
                "controls profile: new preset bindings taken (puzzle drag, flight keys)"
            );
            custom = filled;
        }
        let bindings = Arc::new(build_bindings(&custom));
        if lmb_melee || ads_sens != 1.0 || !bindings.walk_vks.is_empty() {
            tracing::info!(
                lmb_melee,
                ads_sensitivity = ads_sens,
                walk_keys = ?bindings.walk_vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>(),
                walk_scale,
                "mouse & keyboard extras on"
            );
        }
        if bindings.flight.any() || !bindings.left_drag_vks.is_empty() || !bindings.right_drag_vks.is_empty() {
            let names = |vks: &[u8]| vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>();
            tracing::info!(
                left_stick_drag = ?names(&bindings.left_drag_vks),
                right_stick_drag = ?names(&bindings.right_drag_vks),
                stick_drag_range = drag_range,
                flight_keys = bindings.flight.any(),
                flight_mouse,
                "mouse & keyboard: puzzle drag / pilot-seat flight keys"
            );
        }
        tracing::info!(
            sensitivity = sens,
            invert_y,
            wheel_invert = wheel_inv,
            binds = bindings.buttons.len(),
            profile = profile.as_str(),
            "mouse & keyboard config ready"
        );

        let live = LiveStore {
            path: loaded_path.unwrap_or_else(default_controls_save_path),
            raw_text,
            entries: custom,
            bindings,
            sens,
            invert_y,
            wheel_invert: wheel_inv,
            vehicle_auto_center: auto_center,
            keyboard_driving,
            enabled,
            profile,
        };
        sync_atomics(&live);
        Mutex::new(live)
    })
}

/// Returns the active bindings snapshot (cached per thread via `CONFIG_REV` so
/// the 8 ms poll never contends on `store()` unless settings were edited).
pub(super) fn load_config() -> Arc<Bindings> {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Arc::clone(b);
        }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard.bindings);
        let cur_rev = CONFIG_REV.load(Ordering::Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        b
    })
}

pub(super) fn mutate_and_save(f: impl FnOnce(&mut LiveStore)) -> Result<PathBuf, String> {
    let (path, text) = {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard);
        guard.bindings = Arc::new(build_bindings(&guard.entries));
        sync_atomics(&guard);
        (guard.path.clone(), guard.raw_text.clone())
    };
    save_atomic(&path, &text)
        .map(|()| path)
        .map_err(|e| e.to_string())
}
