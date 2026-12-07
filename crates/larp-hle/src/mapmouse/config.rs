use super::*;

pub(super) const PREFERRED: usize = 0x1_4000_0000;

pub(super) const MAP_MGR: usize = 0x074f_c260;
pub(super) const MAP_INPUT_HANDLER_VTABLE: usize = 0x061b_ae50;
pub(super) const MAP_UPDATE_ENTRY: usize = 0x0232_2ea0;
pub(super) const MAP_UPDATE_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
pub(super) const MAP_BIND_INPUT: usize = 0x0232_3df0;
pub(super) const MAP_BIND_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];
pub(super) const MAP_UNBIND_INPUT: usize = 0x0232_2a20;
pub(super) const MAP_UNBIND_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
pub(super) const MAP_UNBIND_CHECK: [u8; 10] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0x79, 0x48, 0x00];
pub(super) const MAP_DTOR_ENTRY: usize = 0x0232_2dc0;
pub(super) const MAP_DTOR_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
pub(super) const MAP_GET_CAM_SITE: usize = 0x0232_2ec3;
pub(super) const MAP_GET_CAM_TARGET: usize = 0x0232_4020;
pub(super) const MAP_CENTER_CURSOR_SITE: usize = 0x0232_3392;
pub(super) const MAP_ADD_TARGET_DELTA: usize = 0x022d_aac0;
pub(super) const MAP_ADD_TARGET_DELTA_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x60];
pub(super) const MAP_ZOOM_STEP_PIVOT: usize = 0x022d_af20;
pub(super) const MAP_ZOOM_STEP_PIVOT_PROLOGUE: [u8; 12] = [0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xc0, 0x01, 0x00, 0x00, 0x00];
pub(super) const MAP_SCREEN_NORM_TO_WORLD: usize = 0x022d_a8c0;
pub(super) const MAP_SCREEN_NORM_TO_WORLD_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce];
pub(super) const MAP_SET_INTERIOR_MODE: usize = 0x022d_a980;
pub(super) const MAP_SET_INTERIOR_MODE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48];
pub(super) const MAP_ON_DRAG_POST: usize = 0x022c_9be0;
pub(super) const MAP_ON_DRAG_POST_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x40, 0xc4, 0xe2, 0x79];
pub(super) const MAP_SET_CURSOR_NORM: usize = 0x0232_46d0;
pub(super) const MAP_SET_CURSOR_NORM_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5];
pub(super) const MAP_INIT_CURSOR: usize = 0x0232_4060;
pub(super) const MAP_INIT_CURSOR_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89];
pub(super) const MAP_SET_CURSOR_ACTIVE: usize = 0x0232_40c0;
pub(super) const MAP_SET_CURSOR_ACTIVE_PROLOGUE: [u8; 8] = [0x48, 0x81, 0xc1, 0x59, 0x01, 0x00, 0x00, 0x45];
pub(super) const MAP_MARK_PANNED: usize = 0x0232_4120;
pub(super) const MAP_MARK_PANNED_PROLOGUE: [u8; 8] = [0x38, 0x91, 0x5b, 0x01, 0x00, 0x00, 0x75, 0x01];
pub(super) const MAP_MGR_RESET_IDLE: usize = 0x022d_dfc0;
pub(super) const MAP_MGR_RESET_IDLE_PROLOGUE: [u8; 8] = [0xc7, 0x81, 0xb8, 0x04, 0x00, 0x00, 0x00, 0x00];
/// The map counts as open while its handler updated this recently.
pub(super) const MAP_UPDATE_STALE_US: u64 = 250_000;

pub(super) const DEFAULT_MAP_DRAG_SENS: f32 = 2.5;
pub(super) const MIN_MAP_DRAG_SENS: f32 = 0.05;
pub(super) const MAX_MAP_DRAG_SENS: f32 = 50.0;
/// A press moves this far (squared, client pixels) before it is a drag.
pub(super) const MAP_DRAG_THRESHOLD_SQ: i32 = 16;
/// A pulsed button is held at least this long and for this many polls of the pad.
pub(super) const PULSE_MIN_US: u64 = 60_000;
pub(super) const PULSE_MIN_POLLS: u32 = 2;
pub(super) const PULSE_MAX_US: u64 = 150_000;

pub(super) fn var_is(name: &str, value: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == value)
}

/// What the mouse does on the world map (`LARP_MAP_MOUSE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MapMouse {
    /// `0`: nothing; the map is left to the keys.
    Off,
    /// `wheel`: only the wheel, which zooms as the triggers do. The mouse stays
    /// captured (no cursor), its buttons press what they press in play, and
    /// the map is moved with the keys.
    Wheel,
    /// Anything else: cursor, click, drag and wheel.
    Full,
}

pub(super) fn map_mouse(value: Option<&str>) -> MapMouse {
    match value.map(str::trim) {
        Some("0") => MapMouse::Off,
        Some(v) if v.eq_ignore_ascii_case("wheel") => MapMouse::Wheel,
        _ => MapMouse::Full,
    }
}

pub(super) static MODE: LazyLock<MapMouse> =
    LazyLock::new(|| map_mouse(std::env::var("LARP_MAP_MOUSE").ok().as_deref()));
pub(super) static ON: LazyLock<bool> =
    LazyLock::new(|| crate::modules::gameinput::mouse::mnk_enabled() && *MODE != MapMouse::Off);

/// Whether the map takes only the wheel (`LARP_MAP_MOUSE=wheel`): the mouse
/// is not let go when the map opens.
pub(crate) fn wheel_only() -> bool {
    *ON && *MODE == MapMouse::Wheel
}
pub(super) static WHEEL_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_WHEEL_INVERT", "1"));
pub(super) static DRAG_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_DRAG_INVERT", "1"));
pub(super) static DRAG_SENS: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_MAP_DRAG_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_MAP_DRAG_SENS)
        .clamp(MIN_MAP_DRAG_SENS, MAX_MAP_DRAG_SENS)
});
