/// An effect the title keeps on one trigger leaves the other trigger
/// to `SetRumble`'s level; a trigger with an effect of its own keeps it.
#[test]
fn an_effect_on_one_trigger_leaves_the_other_to_its_level() {
    use super::{Triggers, per_trigger};
    let mut weapon = [0u8; 11];
    weapon[..4].copy_from_slice(&[0x25, 0x44, 0x00, 0x07]);
    let mut level = [0u8; 11];
    level[0] = 0x26;
    level[9] = 40;
    let built = Triggers { left: [0; 11], right: weapon };
    let levels = Triggers { left: level, right: level };
    assert_eq!(per_trigger(built, levels), Triggers { left: level, right: weapon });
    assert_eq!(per_trigger(Triggers::default(), levels), levels, "no effect: the levels");
    assert_eq!(per_trigger(built, Triggers::default()), built, "no level: the effects");
}

#[test]
fn a_playstation_pad_is_found_by_its_device_path() {
    #![cfg_attr(not(windows), allow(dead_code))]

use super::{Sony, in_path};
    let usb = r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let bluetooth = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&2b3c4d&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let edge = r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let ds4 = r"\\?\HID#VID_054C&PID_09CC#7&bb&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let xbox = r"\\?\HID#VID_045E&PID_0B13&IG_00#7&cc&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let sony_other = r"\\?\HID#VID_054C&PID_1234#7&dd&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    assert_eq!(in_path(usb), Some(Sony::DualSense));
    assert_eq!(in_path(bluetooth), Some(Sony::DualSense));
    assert_eq!(in_path(edge), Some(Sony::DualSense));
    assert_eq!(in_path(ds4), Some(Sony::DualShock4));
    assert_eq!(in_path(xbox), None);
    assert_eq!(in_path(sony_other), None);
    // Sony headphones share the vendor id: not a pad.
    let headphones = r"\\?\hid#{0000111e-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0d58#a&2&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    assert_eq!(in_path(headphones), None);
    assert_eq!(in_path("no ids here"), None);
}

use super::*;

#[test]
fn automatic_input_prefers_the_remapper_in_any_slot_and_falls_back_to_hid() {
    let physical = PadState {
        buttons: A,
        ..PadState::default()
    };
    let remapped = PadState {
        buttons: Y,
        ..PadState::default()
    };
    let mut assigned = [None; super::super::PADS];
    let none = [None; super::super::PADS];
    let xinput = [None, None, Some(remapped), None];

    assert_eq!(
        slots(Mode::Auto, none, &mut assigned, || vec![(1, physical)])[0],
        Some(physical)
    );
    assert_eq!(
        slots(Mode::Auto, xinput, &mut assigned, || panic!(
            "HID not needed"
        )),
        xinput
    );
    assert_eq!(
        slots(Mode::Off, none, &mut assigned, || panic!("HID disabled")),
        none
    );
    assert_eq!(
        slots(Mode::Auto, none, &mut assigned, || vec![(2, physical)])[0],
        Some(physical)
    );
}

#[test]
fn a_surviving_hid_pad_keeps_its_slot_through_disconnect_and_reconnect() {
    let a = PadState {
        buttons: A,
        ..PadState::default()
    };
    let b = PadState {
        buttons: B,
        ..PadState::default()
    };
    let x = PadState {
        buttons: X,
        ..PadState::default()
    };
    let xinput = [None, Some(x), None, None];
    let mut assigned = [None; super::super::PADS];
    assert_eq!(
        slots(Mode::Both, xinput, &mut assigned, || vec![(7, a), (8, b)]),
        [Some(a), Some(x), Some(b), None]
    );
    assert_eq!(
        slots(Mode::Both, xinput, &mut assigned, || vec![(8, b)]),
        [None, Some(x), Some(b), None]
    );
    assert_eq!(
        slots(Mode::Both, xinput, &mut assigned, || vec![(8, b), (9, a)]),
        [Some(a), Some(x), Some(b), None]
    );
}

#[test]
fn the_pairing_report_holds_the_address() {
    let mut pairing = [0u8; 20];
    pairing[0] = 0x09;
    pairing[1..7].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(mac(&pairing), Some([1, 2, 3, 4, 5, 6]));
    // a pad that answered with nothing cannot be told apart
    assert_eq!(mac(&[0x09; 1]), None);
    assert_eq!(mac(&[0x09, 0, 0, 0, 0, 0, 0]), None);
}

#[test]
fn a_usb_report_reads_as_a_pad() {
    let mut report = [0u8; 64];
    report[0] = 0x01;
    report[1..5].copy_from_slice(&[0, 255, 128, 128]); // left stick: left, down
    report[5] = 255; // L2
    report[8] = 0x20 | 2; // cross, D-pad right
    report[9] = 0x20 | 0x01; // options, L1
    let pad = parse(Sony::DualSense, &report, false).unwrap();
    assert_eq!(pad.buttons, A | RIGHT | MENU | LEFT_SHOULDER);
    assert_eq!(
        (pad.left_x, pad.left_y, pad.left_trigger),
        (-1.0, -1.0, 1.0)
    );
    assert!(pad.right_x.abs() < 0.01 && pad.right_y.abs() < 0.01);
}

#[test]
fn bluetooth_reports_read_one_byte_further_in() {
    let mut report = [0u8; 78];
    report[0] = 0x31;
    report[2..6].copy_from_slice(&[128, 0, 255, 128]); // left up, right right
    report[7] = 255; // R2
    report[9] = 0x80 | 8; // triangle, D-pad centred
    let pad = parse(Sony::DualSense, &report, true).unwrap();
    assert_eq!(pad.buttons, Y);
    assert_eq!(
        (pad.left_y, pad.right_x, pad.right_trigger),
        (1.0, 1.0, 1.0)
    );
    // the same bytes over USB are not a pad report
    assert_eq!(parse(Sony::DualSense, &report, false), None);
}

#[test]
fn the_short_bluetooth_report_reads_too() {
    let mut report = [0u8; 78];
    report[0] = 0x01;
    report[1..5].copy_from_slice(&[128; 4]);
    report[5] = 0x40 | 4; // circle, D-pad down
    report[7] = 0x02; // touchpad click
    report[8] = 128; // L2 halfway
    let pad = parse(Sony::DualSense, &report, true).unwrap();
    assert_eq!(pad.buttons, B | DOWN | VIEW);
    assert!((pad.left_trigger - 0.5).abs() < 0.01);
}

// Ported from VIscosity's hid.rs tests (commit d8db7a0), adapted to
// this reader: sticks centre at 127.5 here, so 128 reads as nearly 0.

/// A DualSense USB report: sticks, triggers, counter, three button
/// bytes, the rest zero.
fn dualsense_usb(sticks: [u8; 4], triggers: [u8; 2], buttons: [u8; 3]) -> Vec<u8> {
    let mut r = vec![0u8; 64];
    r[0] = 0x01;
    r[1..5].copy_from_slice(&sticks);
    r[5..7].copy_from_slice(&triggers);
    r[8..11].copy_from_slice(&buttons);
    r
}

fn at_rest(v: f32) -> bool {
    v.abs() < 0.01
}

#[test]
fn a_dualsense_on_usb_reads_as_a_console_pad() {
    // Cross, R1, Options, D-pad down-left; left stick fully up and
    // left, right stick at rest, L2 full.
    let r = dualsense_usb([0, 0, 128, 128], [255, 0], [0x20 | 5, 0x02 | 0x20, 0]);
    let pad = parse(Sony::DualSense, &r, false).unwrap();
    assert_eq!(pad.buttons, A | RIGHT_SHOULDER | MENU | DOWN | LEFT);
    assert_eq!((pad.left_x, pad.left_y), (-1.0, 1.0));
    assert!(at_rest(pad.right_x) && at_rest(pad.right_y));
    assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 0.0));
}

#[test]
fn a_dualsense_on_bluetooth_reads_in_both_report_forms() {
    // The full report: the USB layout one byte later.
    let usb = dualsense_usb([255, 255, 0, 255], [0, 128], [0x80 | 8, 0x40, 0x02]);
    let mut full = vec![0x31, 0x00];
    full.extend(&usb[1..]);
    full.resize(78, 0);
    let pad = parse(Sony::DualSense, &full, true).unwrap();
    assert_eq!(pad, parse(Sony::DualSense, &usb, false).unwrap());
    assert_eq!(pad.buttons, Y | LEFT_STICK | VIEW);
    assert_eq!(
        (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
        (1.0, -1.0, -1.0, -1.0)
    );
    // The short report before the full ones are asked for: buttons
    // before triggers.
    let short = [0x01, 128, 128, 128, 128, 0x10, 0x01, 0, 0, 255];
    let pad = parse(Sony::DualSense, &short, true).unwrap();
    assert_eq!(pad.buttons, X | UP | LEFT_SHOULDER);
    assert_eq!(pad.right_trigger, 1.0);
}

#[test]
fn a_dualshock_4_reads_on_usb_and_bluetooth() {
    let mut usb = vec![0u8; 64];
    usb[0] = 0x01;
    usb[1..5].copy_from_slice(&[128, 128, 255, 0]);
    usb[5] = 0x40 | 2; // circle, D-pad right
    usb[6] = 0x10 | 0x80; // share, R3
    usb[7] = 0x02; // touchpad click
    usb[8] = 0;
    usb[9] = 255;
    let pad = parse(Sony::DualShock4, &usb, false).unwrap();
    assert_eq!(pad.buttons, B | RIGHT | VIEW | RIGHT_STICK);
    assert_eq!(
        (pad.right_x, pad.right_y, pad.right_trigger),
        (1.0, 1.0, 1.0)
    );
    assert!(at_rest(pad.left_x) && at_rest(pad.left_y) && pad.left_trigger == 0.0);
    // The same 0x01 report on Bluetooth, before the full ones: the 10
    // bytes the pad sends then.
    assert_eq!(parse(Sony::DualShock4, &usb[..10], true), Some(pad));
    // The full Bluetooth report: two bytes further in.
    let mut bt = vec![0x11, 0xC0, 0x00];
    bt.extend(&usb[1..]);
    bt.resize(547, 0);
    assert_eq!(parse(Sony::DualShock4, &bt, true), Some(pad));
    // Reports that are not input state, or too short.
    assert_eq!(parse(Sony::DualShock4, &[0x05, 0, 0], false), None);
    assert_eq!(parse(Sony::DualShock4, &usb[..9], false), None);
    assert_eq!(parse(Sony::DualSense, &[], false), None);
    // A DualShock 4 report is not a DualSense's, nor the other way.
    assert_eq!(parse(Sony::DualSense, &bt, true), None);
    assert_eq!(parse(Sony::DualShock4, &[0x31; 78], true), None);
}

#[test]
fn the_adapter_without_a_pad_reads_as_no_pad() {
    let mut report = [0u8; 64];
    report[0] = 0x01;
    assert!(!dongle_empty(&report));
    report[31] = 0x04;
    assert!(dongle_empty(&report));
    // only the 64-byte USB report says so
    assert!(!dongle_empty(&report[..32]));
}

#[test]
fn a_bluetooth_serial_number_holds_the_address_last_byte_first() {
    let pairing = Some([0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB]);
    assert_eq!(serial_mac("abcdef123456"), pairing);
    assert_eq!(serial_mac("AB:CD:EF:12:34:56"), pairing);
    assert_eq!(serial_mac("ab-cd-ef-12-34-56"), pairing);
    assert_eq!(serial_mac("000000000000"), None);
    assert_eq!(serial_mac("abcdef12345"), None);
    assert_eq!(serial_mac("abcdef1234567"), None);
    assert_eq!(serial_mac("Wireless Controller"), None);
    assert_eq!(serial_mac(""), None);
}

#[test]
fn the_crc_is_ieee_crc_32() {
    assert_eq!(crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
}

#[test]
fn rumble_reports_put_the_motors_where_sony_reads_them() {
    let r = rumble_report(Sony::DualSense, false, 48, 0xFF00, 0x8000, Triggers::default());
    assert_eq!(r.len(), 48);
    assert_eq!(&r[..5], &[0x02, 0x03, 0x00, 0x80, 0xFF]);
    let r = rumble_report(Sony::DualShock4, false, 32, 0x1000, 0x2000, Triggers::default());
    assert_eq!(r.len(), 32);
    assert_eq!(&r[..6], &[0x05, 0x01, 0x00, 0x00, 0x20, 0x10]);
    // Over Bluetooth the CRC ends the 78-byte report however long the
    // write is.
    for pad in [Sony::DualSense, Sony::DualShock4] {
        for length in [78, 547] {
            let r = rumble_report(pad, true, length, 0xFFFF, 0, Triggers::default());
            assert_eq!(r.len(), length);
            let crc = crc32(&[&[0xA2], &r[..74]]);
            assert_eq!(&r[74..78], &crc.to_le_bytes());
            assert!(r[78..].iter().all(|&b| b == 0));
        }
    }
    let r = rumble_report(Sony::DualSense, true, 547, 0xFFFF, 0, Triggers::default());
    assert_eq!(&r[..7], &[0x31, 0x00, 0x10, 0x03, 0x00, 0x00, 0xFF]);
    let r = rumble_report(Sony::DualShock4, true, 547, 0xFFFF, 0, Triggers::default());
    assert_eq!(&r[..8], &[0x11, 0xC0, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF]);
}

#[test]
fn dualsense_reports_carry_trigger_effects() {
    let triggers = Triggers {
        right: [0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        left: [0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    };
    let r = rumble_report(Sony::DualSense, false, 48, 0, 0, triggers);
    assert_eq!(r[1], 0x03 | 0x04 | 0x08);
    assert_eq!(&r[11..22], &triggers.right);
    assert_eq!(&r[22..33], &triggers.left);

    // Bluetooth moves the shared part three bytes in, so the effects do
    // too.
    let r = rumble_report(Sony::DualSense, true, 547, 0, 0, triggers);
    assert_eq!(r[3], 0x03 | 0x04 | 0x08);
    assert_eq!(&r[13..24], &triggers.right);
    assert_eq!(&r[24..35], &triggers.left);

    // The DualShock 4 has no adaptive triggers; only the motors.
    let r = rumble_report(Sony::DualShock4, false, 32, 0, 0, triggers);
    assert_eq!(r[1], 0x01);
    assert!(r[2..].iter().all(|&b| b == 0));
}

#[test]
fn trigger_levels_use_the_vibration_form_and_release_cleanly() {
    let eff = vibration(1.0);
    assert_eq!(eff[0], 0x26);
    assert_eq!(&eff[1..3], &[0xFF, 0x03]);
    assert_eq!(&eff[3..7], &[0xFF, 0xFF, 0xFF, 0x3F]);
    assert_eq!(eff[9], 80);
    assert_eq!(vibration(0.0), [0u8; 11]);

    let active = Triggers {
        left: eff,
        right: [0u8; 11],
    };
    let released = resolve_trigger_transition(active, Triggers::default());
    assert_eq!(released.left, effect_off());
    assert_eq!(released.right, [0u8; 11]);
}

#[test]
fn title_presets_encode_multi_position_and_lightbar() {
    let pistol = title_presets::resistance([1, 1, 1, 1, 1, 1, 1, 1, 2, 1]);
    assert_eq!(pistol[0], 0x21);
    assert_eq!(&pistol[1..3], &[0xFF, 0x03]);
    // Zone 8 has strength 2 (encoded 1), others have strength 1 (encoded 0).
    let packed = u32::from_le_bytes(pistol[3..7].try_into().unwrap());
    assert_eq!((packed >> (3 * 8)) & 0x7, 1);
    assert_eq!((packed >> (3 * 7)) & 0x7, 0);

    let brake = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
    assert_eq!(brake[0], 0x21);
    // Zones 0..=2 disabled (0), zones 3..=9 enabled -> 0b11_1111_1000 = 0x03F8.
    assert_eq!(&brake[1..3], &[0xF8, 0x03]);

    let usb = rumble_report_with_lightbar(
        Sony::DualSense,
        false,
        48,
        0,
        0,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_MAGENTA),
    );
    assert_eq!(usb[2] & 0x04, 0x04);
    assert_eq!(&usb[45..48], &[0xF3, 0x30, 0xD9]);

    let bt = rumble_report_with_lightbar(
        Sony::DualSense,
        true,
        547,
        0,
        0,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_RED),
    );
    assert_eq!(bt[4] & 0x04, 0x04);
    assert_eq!(&bt[47..50], &[0xFF, 0x00, 0x00]);
}

#[test]
fn dualshock4_lightbar_report_sets_rgb_over_usb_and_bluetooth_and_resets_on_exit() {
    // USB report 0x05: flags at [1] (0x01 rumble | 0x02 LED = 0x03), RGB at [6..9].
    let usb = rumble_report_with_lightbar(
        Sony::DualShock4,
        false,
        32,
        0x8000,
        0x4000,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_MAGENTA),
    );
    assert_eq!(usb[0], 0x05);
    assert_eq!(usb[1], 0x03);
    assert_eq!((usb[4], usb[5]), (0x40, 0x80));
    assert_eq!(&usb[6..9], &title_presets::LIGHTBAR_MAGENTA);

    // Bluetooth report 0x11: flags at [3] (0x03), RGB at [8..11], valid CRC-32 at [74..78].
    let bt = rumble_report_with_lightbar(
        Sony::DualShock4,
        true,
        547,
        0x2000,
        0x1000,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_RED),
    );
    assert_eq!(bt[0], 0x11);
    assert_eq!(bt[1], 0xC0);
    assert_eq!(bt[3], 0x03);
    assert_eq!((bt[6], bt[7]), (0x10, 0x20));
    assert_eq!(&bt[8..11], &title_presets::LIGHTBAR_RED);
    let crc = crc32(&[&[0xA2], &bt[..74]]);
    assert_eq!(&bt[74..78], &crc.to_le_bytes());

    // Exit release with reset_lightbar = true restores default PlayStation blue.
    let reset_usb = release_report(Sony::DualShock4, false, 32, true);
    assert_eq!(reset_usb[1], 0x03);
    assert_eq!((reset_usb[4], reset_usb[5]), (0, 0));
    assert_eq!(&reset_usb[6..9], &LIGHTBAR_DEFAULT);

    // Without a lightbar colour, LED flag stays clear (0x01).
    let no_led = rumble_report(Sony::DualShock4, false, 32, 0x8000, 0, Triggers::default());
    assert_eq!(no_led[1], 0x01);
    assert_eq!(&no_led[6..9], &[0, 0, 0]);
}

#[test]
fn sony_pads_are_known_by_vendor_and_product() {
    assert_eq!(Sony::of(0x054C, 0x0CE6), Some(Sony::DualSense));
    assert_eq!(Sony::of(0x054C, 0x0DF2), Some(Sony::DualSense));
    assert_eq!(Sony::of(0x054C, 0x05C4), Some(Sony::DualShock4));
    assert_eq!(Sony::of(0x054C, 0x09CC), Some(Sony::DualShock4));
    assert_eq!(Sony::of(0x054C, 0x0BA0), Some(Sony::DualShock4));
    assert_eq!(Sony::of(0x054C, 0x0268), None); // DualShock 3
    assert_eq!(Sony::of(0x045E, 0x0B12), None);
}

#[test]
fn env_parsers_trim_cmd_trailing_spaces() {
    // Windows cmd `set VAR=0 && ...` leaves a trailing space on the value.
    assert_eq!(parse_trigger_setting(None), TriggerSetting::Auto);
    assert_eq!(parse_trigger_setting(Some("")), TriggerSetting::Auto);
    assert_eq!(parse_trigger_setting(Some("   ")), TriggerSetting::Auto);
    assert_eq!(parse_trigger_setting(Some("0")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some("0 ")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some(" off ")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some("FALSE")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some("1 ")), TriggerSetting::ForceOn);
    assert_eq!(parse_trigger_setting(Some(" true ")), TriggerSetting::ForceOn);
    assert_eq!(parse_trigger_setting(Some("2 ")), TriggerSetting::Test);
    assert_eq!(parse_trigger_setting(Some(" 3 ")), TriggerSetting::Demo);

    assert_eq!(parse_dualsense_mode(None), Mode::Auto);
    assert_eq!(parse_dualsense_mode(Some("0 ")), Mode::Off);
    assert_eq!(parse_dualsense_mode(Some(" off ")), Mode::Off);
    assert_eq!(parse_dualsense_mode(Some("1 ")), Mode::Both);

    assert!(parse_flag(Some("1")));
    assert!(parse_flag(Some("1 ")));
    assert!(parse_flag(Some(" true ")));
    assert!(!parse_flag(Some("0 ")));
    assert!(!parse_flag(None));

    assert!(parse_wall_mode(Some("wall")));
    assert!(parse_wall_mode(Some("wall ")));
    assert!(parse_wall_mode(Some(" WALL ")));
    assert!(!parse_wall_mode(Some("0 ")));
    assert!(!parse_wall_mode(None));

    let wall = vibration_for_mode(1.0, true);
    assert_eq!(wall[0], 0x21);
    assert_eq!(wall[9], 0);
    let vib = vibration_for_mode(1.0, false);
    assert_eq!(vib[0], 0x26);
    assert_eq!(vib[9], 80);
}

#[test]
fn exit_release_report_releases_both_triggers_and_stops_motors() {
    let usb = release_report(Sony::DualSense, false, 48, false);
    assert_eq!(usb[0], 0x02);
    assert_eq!(usb[1], 0x03 | 0x04 | 0x08);
    assert_eq!(usb[2] & 0x04, 0); // lightbar untouched
    assert_eq!((usb[3], usb[4]), (0, 0)); // motors off
    assert_eq!(&usb[11..22], &effect_off()); // R2 off (0x05)
    assert_eq!(&usb[22..33], &effect_off()); // L2 off (0x05)

    let bt = release_report(Sony::DualSense, true, 547, true);
    assert_eq!(bt[0], 0x31);
    assert_eq!(bt[3], 0x03 | 0x04 | 0x08);
    assert_eq!(bt[4] & 0x04, 0x04); // lightbar reset requested
    assert_eq!((bt[5], bt[6]), (0, 0));
    assert_eq!(&bt[13..24], &effect_off());
    assert_eq!(&bt[24..35], &effect_off());
    assert_eq!(&bt[47..50], &LIGHTBAR_DEFAULT);
    let crc = crc32(&[&[0xA2], &bt[..74]]);
    assert_eq!(&bt[74..78], &crc.to_le_bytes());

    let ds4 = release_report(Sony::DualShock4, false, 32, false);
    assert_eq!(&ds4[..6], &[0x05, 0x01, 0x00, 0x00, 0x00, 0x00]);
}

/// With a pad connected: sends the fixed test effect (feedback on the
/// right trigger, a weapon stop on the left) for a few seconds. A pad that
/// takes it is easy to tell from one that does not.
#[cfg(windows)]
#[test]
#[ignore = "needs a pad: cargo test -p larp-hle connected_playstation_triggers -- --ignored --nocapture"]
fn connected_playstation_triggers() {
    use std::time::{Duration, Instant};
    // `test_mode` is read once, and nothing else has asked yet.
    // SAFETY: this test runs by itself; no other thread reads the environment.
    unsafe { std::env::set_var("LARP_DS_TRIGGERS", "2") };
    let found = Instant::now();
    while pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("sending the fixed trigger effect for 8 seconds");
    std::thread::sleep(Duration::from_secs(8));
}

#[test]
fn zero_strength_vibration_releases_trigger_off() {
    // #875: mode 0x26 with strength 0 must emit effect_off (0x05), not an
    // all-zones-enabled payload with force=0 (which DualSense latches stiff).
    let zero_vib = super::super::ps5_trigger::encode(super::super::ps5_trigger::Trigger::Vibration {
        position: 0,
        amplitude: 0,
        frequency: 40,
    });
    assert_eq!(zero_vib, effect_off());
    // Sub-threshold scalar rumble rounding to force=0 must not emit mode 0x26/0x21.
    assert_eq!(vibration_for_mode(0.05, false), [0u8; 11]);
    assert_eq!(vibration_for_mode(0.05, true), [0u8; 11]);
    let active = Triggers {
        left: [0; 11],
        right: vibration(0.5),
    };
    let released = resolve_trigger_transition(active, Triggers::default());
    assert_eq!(released.right, effect_off());
}

#[test]
fn lightbar_color_parser_supports_off_and_named_presets() {
    assert_eq!(parse_lightbar_color("off"), Some([0, 0, 0]));
    assert_eq!(parse_lightbar_color(" OFF "), Some([0, 0, 0]));
    assert_eq!(parse_lightbar_color("#FF0080"), Some([0xFF, 0x00, 0x80]));
    assert_eq!(parse_lightbar_color("red "), Some(title_presets::LIGHTBAR_RED));
    assert_eq!(parse_lightbar_color("invalid"), None);
}

#[cfg(windows)]
#[test]
fn shutdown_is_idempotent_uninitialized_and_through_disconnect_with_active_trigger() {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    static LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = LIFECYCLE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RELEASING.store(false, Ordering::Release);
            CONNECTED_NOW.store(false, Ordering::Release);
            sync_active_hooks();
            clear_effects();
            super::super::haptics::reset_for_test();
        }
    }
    let _reset = Reset;

    // 1. Repeated shutdown when the PS5 backend was never initialized:
    //    idempotent, returns false, and never spawns the haptics thread.
    super::super::shutdown();
    super::super::shutdown();
    assert!(!super::super::stop_playstation_rumble());
    assert!(!super::super::haptics::player_started_for_test());
    assert_eq!(triggers(), Triggers::default());

    // Reset releasing flag for the active-trigger disconnect & shutdown scenarios.
    RELEASING.store(false, Ordering::Release);
    super::super::haptics::reset_for_test();

    // 2. Pad connects (partial init: state = None) while an adaptive trigger
    //    and dynamic lightbar are active, then disconnects mid-effect.
    let weapon = super::super::ps5_trigger::encode(super::super::ps5_trigger::Trigger::Weapon {
        start: 2,
        end: 6,
        strength: 8,
    });
    let active = Triggers {
        left: [0; 11],
        right: weapon,
    };
    host::insert_test_pad(9001, true);
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = active;
    *TITLE_LIGHTBAR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) =
        Some(title_presets::LIGHTBAR_RED);
    assert_eq!(triggers(), active);
    assert_eq!(lightbar(), Some(title_presets::LIGHTBAR_RED));

    host::on_pad_disconnected(9001);
    assert!(!CONNECTED_NOW.load(Ordering::Acquire));
    assert_eq!(triggers(), Triggers::default());
    assert_eq!(lightbar(), None);
    // Any active trigger transitions cleanly to DualSense mode 0x05 (off).
    let transition = resolve_trigger_transition(active, triggers());
    assert_eq!(transition.right, effect_off());

    // Repeated shutdown after disconnect must remain a fast no-op.
    super::super::shutdown();
    super::super::shutdown();
    assert!(!super::super::stop_playstation_rumble());

    // 3. Concurrent disconnect during shutdown while a trigger is active
    //    (e.g. host_gpu_failed + PadReleaseGuard unwinding simultaneously):
    //    first shutdown wakes promptly on disconnect, second is a no-op.
    RELEASING.store(false, Ordering::Release);
    super::super::haptics::reset_for_test();
    host::insert_test_pad(9002, true);
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = active;
    let disconnector = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(15));
        let rel = release_report(Sony::DualSense, false, 48, true);
        assert_eq!(&rel[11..22], &effect_off());
        assert_eq!(&rel[22..33], &effect_off());
        host::on_pad_disconnected(9002);
    });
    let started = Instant::now();
    assert!(stop_rumble());
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "shutdown should wake promptly when the pad finishes releasing"
    );
    disconnector.join().unwrap();
    // Second and third shutdown calls (e.g. PadReleaseGuard drop) are idempotent.
    super::super::shutdown();
    assert!(!stop_rumble());
    // Late `set_levels` during shutdown must not repopulate trigger state.
    set_levels(1.0, 1.0);
    assert_eq!(triggers(), Triggers::default());
}

/// With a pad connected: rumbles each PlayStation pad for a second, then
/// prints every change of state for `LARP_PAD_SECONDS` (default 20).
#[cfg(windows)]
#[test]
#[ignore = "needs a pad: cargo test -p larp-hle connected_playstation_pads -- --ignored --nocapture"]
fn connected_playstation_pads() {
    use std::time::{Duration, Instant};
    let found = Instant::now();
    while pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let ids: Vec<u64> = pads().iter().map(|&(id, _)| id).collect();
    eprintln!("PlayStation pads: {ids:?}");
    for &id in &ids {
        rumble(id, 0xFFFF, 0x8000);
    }
    std::thread::sleep(Duration::from_secs(1));
    for &id in &ids {
        rumble(id, 0, 0);
    }
    let seconds = std::env::var("LARP_PAD_SECONDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(20);
    let end = Instant::now() + Duration::from_secs(seconds);
    let mut last = Vec::new();
    while Instant::now() < end {
        let now = pads();
        if now != last {
            for (id, pad) in &now {
                eprintln!(
                    "pad {id}: buttons {:#06x} lt {:.2} rt {:.2} left ({:.2}, {:.2}) right ({:.2}, {:.2})",
                    pad.buttons,
                    pad.left_trigger,
                    pad.right_trigger,
                    pad.left_x,
                    pad.left_y,
                    pad.right_x,
                    pad.right_y
                );
            }
            last = now;
        }
        std::thread::sleep(Duration::from_millis(8));
    }
}
