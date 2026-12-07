use std::time::{Duration, Instant};

use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
};
use windows_sys::Win32::UI::Input::XboxController::{
    XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
    XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
    XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
    XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
    XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
    XInputSetState,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowThreadProcessId,
};

use super::*;

/// Asking XInput about an empty slot is slow (up to 67 ms),
/// so a thread of its own does it, this often
/// ([`empty_slots`]); the poll thread asks only about slots with a pad.
const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);
/// Per host slot: a pad was there when it was last asked about.
static CONNECTED: [std::sync::atomic::AtomicBool; PADS] = [const { std::sync::atomic::AtomicBool::new(false) }; PADS];
/// A trigger pressed past this counts as down in the edge lines.
const TRIGGER_DOWN: u8 = 128;

/// Asks XInput about every slot that had no pad when last asked.
fn empty_slots() {
    for (slot, connected) in CONNECTED.iter().enumerate() {
        if connected.load(Ordering::Relaxed) {
            continue;
        }
        let mut state = XINPUT_STATE::default();
        let asked = Instant::now();
        // SAFETY: room for the state.
        let found = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
        stats::get_state(asked.elapsed(), false);
        connected.store(found, Ordering::Relaxed);
    }
}

const BUTTONS: [(u16, u32); 14] = [
    (XINPUT_GAMEPAD_START, MENU),
    (XINPUT_GAMEPAD_BACK, VIEW),
    (XINPUT_GAMEPAD_A, A),
    (XINPUT_GAMEPAD_B, B),
    (XINPUT_GAMEPAD_X, X),
    (XINPUT_GAMEPAD_Y, Y),
    (XINPUT_GAMEPAD_DPAD_UP, UP),
    (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
    (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
    (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
    (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
    (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
    (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
    (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
];

/// Raw values, no dead zone: titles apply their own.
pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
    let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
    PadState {
        buttons: BUTTONS
            .iter()
            .filter(|(host, _)| pad.wButtons & host != 0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
        right_trigger: f32::from(pad.bRightTrigger) / 255.0,
        left_x: stick(pad.sThumbLX),
        left_y: stick(pad.sThumbLY),
        right_x: stick(pad.sThumbRX),
        right_y: stick(pad.sThumbRY),
    }
}

/// Our button bits as XInput's.
pub(super) fn xinput_buttons(buttons: u32) -> u16 {
    BUTTONS.iter().filter(|(_, bit)| buttons & bit != 0).fold(0, |all, (host, _)| all | host)
}

/// Native PlayStation HID pad IDs currently assigned to each slot.
static PS_SLOT_IDS: [AtomicU64; PADS] = [const { AtomicU64::new(u64::MAX) }; PADS];

fn ps_slot(slot: usize, id: u64) {
    if PS_SLOT_IDS[slot].load(Ordering::Relaxed) != id {
        ACTIVITY.gone(slot);
        PS_SLOT_IDS[slot].store(id, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(super) struct Host {
    packets: Packets,
    ps_cache: Vec<(u64, PadState)>,
}

impl Source for Host {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        // The slots are asked about once here, so that the first poll
        // sees the pads there are, then by a thread of their own.
        static EMPTY: std::sync::Once = std::sync::Once::new();
        EMPTY.call_once(|| {
            empty_slots();
            std::thread::spawn(|| {
                larp_tracy::thread_name("gameinput: empty slots");
                loop {
                    std::thread::sleep(EMPTY_SLOT_RECHECK);
                    empty_slots();
                }
            });
        });
        if slot == 0 {
            self.ps_cache = if super::playstation::mode() == super::playstation::Mode::Off {
                Vec::new()
            } else {
                super::playstation::pads()
            };
        }
        if CONNECTED[slot].load(Ordering::Relaxed) {
            let mut state = XINPUT_STATE::default();
            let asked = Instant::now();
            // SAFETY: room for the state.
            let failed = unsafe { XInputGetState(slot as u32, &mut state) } != 0;
            stats::get_state(asked.elapsed(), !failed);
            if !failed {
                ps_slot(slot, u64::MAX);
                let down = u32::from(state.Gamepad.wButtons)
                    | (u32::from(state.Gamepad.bLeftTrigger >= TRIGGER_DOWN) << 16)
                    | (u32::from(state.Gamepad.bRightTrigger >= TRIGGER_DOWN) << 17);
                let pad = convert(&state.Gamepad);
                self.packets.read(slot, state.dwPacketNumber, down, &pad);
                return Some(pad);
            }
            CONNECTED[slot].store(false, Ordering::Relaxed);
            self.packets.gone(slot);
        }
        // Fall back to native PlayStation HID pads (DualSense / DualShock 4) in empty slots.
        let empty_before = (0..slot)
            .filter(|&i| !CONNECTED[i].load(Ordering::Relaxed))
            .count();
        if let Some(&(ps_id, ps_pad)) = self.ps_cache.get(empty_before) {
            ps_slot(slot, ps_id);
            ACTIVITY.observe(slot, &ps_pad, now());
            return Some(ps_pad);
        }
        ps_slot(slot, u64::MAX);
        None
    }

    fn keys(&mut self) -> Vec<KeyState> {
        keys()
    }

    fn rumbler(&self) -> Rumbler {
        Box::new(|slot, low, high| {
            let ps_id = PS_SLOT_IDS[slot].load(Ordering::Relaxed);
            if ps_id != u64::MAX {
                super::playstation::rumble(ps_id, low, high);
                return;
            }
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            let asked = Instant::now();
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
            stats::set_state(asked.elapsed());
        })
    }
}

/// Stops motors on any connected XInput pad on exit (idempotent; no-op when
/// no XInput slot was marked connected).
pub(super) fn stop_xinput_rumble() {
    let zero = XINPUT_VIBRATION {
        wLeftMotorSpeed: 0,
        wRightMotorSpeed: 0,
    };
    for (slot, connected) in CONNECTED.iter().enumerate() {
        if connected.swap(false, Ordering::AcqRel) {
            // SAFETY: plain struct; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &zero) };
        }
    }
}

/// Keys held down while our process has focus, none without it.
pub(super) fn keys() -> Vec<KeyState> {
    let mut down = Vec::new();
    if focused() {
        // Left/right modifier keys only, as devices report them; no
        // mouse buttons (below 0x08).
        let held: Vec<u8> = (0x08..=0xFE_u8)
            .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
            // SAFETY: plain queries.
            .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
            .collect();
        down.extend(held);
    }
    down.into_iter()
        .map(|vk| KeyState {
            // SAFETY: plain query.
            scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
            virtual_key: vk,
            // shortcut: no characters (code point 0);
            // the title reads scan codes and virtual keys only.
            ..Default::default()
        })
        .collect()
}

/// The foreground window is one of ours (the title's or our fallback).
fn focused() -> bool {
    let mut process = 0;
    // SAFETY: plain queries; a null window gives process 0.
    unsafe {
        GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
        process == GetCurrentProcessId()
    }
}

