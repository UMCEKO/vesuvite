use super::*;

#[test]
fn map_mouse_is_full_unless_set_to_0_or_wheel() {
    assert_eq!(map_mouse(None), MapMouse::Full);
    assert_eq!(map_mouse(Some("")), MapMouse::Full);
    assert_eq!(map_mouse(Some("1")), MapMouse::Full);
    assert_eq!(map_mouse(Some(" 0 ")), MapMouse::Off);
    assert_eq!(map_mouse(Some("wheel")), MapMouse::Wheel);
    assert_eq!(map_mouse(Some("Wheel ")), MapMouse::Wheel);
}

#[test]
fn a_wheel_message_presses_one_trigger_by_the_way_it_turns() {
    // A `WM_MOUSEWHEEL`'s wparam: the turn in the high word, the keys and
    // buttons held in the low one.
    let wparam = |delta: i16| usize::from(delta as u16) << 16;
    assert_eq!(wheel_delta(wparam(120), false), 120);
    assert_eq!(wheel_delta(wparam(-120), false), -120);
    assert_eq!(wheel_delta(wparam(120) | 0x0001, false), 120); // MK_LBUTTON held
    // Several notches in one message, and part of one (a fine wheel).
    assert_eq!(wheel_delta(wparam(360), false), 360);
    assert_eq!(wheel_delta(wparam(-30), false), -30);
    // `LARP_MAP_WHEEL_INVERT=1` turns them round.
    assert_eq!(wheel_delta(wparam(120), true), -120);
    assert_eq!(wheel_delta(wparam(-240), true), 240);
    // Up presses the right trigger (in), down the left one (out; in an
    // interior's view that takes the map back out, as on a pad); one
    // press a message, whatever its size; no turn, no press.
    assert_eq!(wheel_press(120), Some(Press::RightTrigger));
    assert_eq!(wheel_press(360), Some(Press::RightTrigger));
    assert_eq!(wheel_press(30), Some(Press::RightTrigger));
    assert_eq!(wheel_press(-120), Some(Press::LeftTrigger));
    assert_eq!(wheel_press(-240), Some(Press::LeftTrigger));
    assert_eq!(wheel_press(0), None);
    // A press pushed again while its pulse runs starts that pulse again:
    // quick turns hold the trigger, they do not queue presses.
    let mut ui = Ui::new();
    ui.push(Press::RightTrigger, 0);
    ui.push(Press::RightTrigger, 10);
    assert_eq!(ui.pulses.len(), 1);
    assert_eq!(ui.pulses[0].start_us, 10);
}

#[test]
fn virtual_hud_map_hover_uses_output_coordinates() {
    assert_eq!(map_stage_to_output([1920.0, 1080.0], (5160, 2160), (3440, 1440)), [1720.0, 720.0]);
    assert_eq!(map_stage_to_output([0.0, 0.0], (5160, 2160), (3440, 1440)), [440.0, 0.0]);
    assert_eq!(map_stage_to_output([3840.0, 2160.0], (5160, 2160), (3440, 1440)), [3000.0, 1440.0]);
    assert_eq!(map_stage_to_output([1920.0, 1080.0], (7680, 2160), (5120, 1440)), [2560.0, 720.0]);
    assert_eq!(map_stage_to_output([0.0, 0.0], (7680, 2160), (5120, 1440)), [1280.0, 0.0]);
    assert_eq!(map_stage_to_output([3840.0, 2160.0], (7680, 2160), (5120, 1440)), [3840.0, 1440.0]);
}

#[test]
fn a_short_press_is_no_drag() {
    let mut ui = Ui::new();
    ui.lmb = Some(Held {
        origin: (100, 100),
        last: (100, 100),
        last_norm: [0.5, 0.5],
        dragged: false,
    });
    assert_eq!(ui.moved(102, 102, [0.5, 0.5]), None);
    assert!(!ui.lmb.unwrap().dragged);
}

#[test]
fn a_long_move_drags_from_the_origin_then_steps() {
    let mut ui = Ui::new();
    ui.lmb = Some(Held {
        origin: (100, 100),
        last: (100, 100),
        last_norm: [0.1, 0.1],
        dragged: false,
    });
    assert_eq!(ui.moved(105, 100, [0.2, 0.1]), Some((5, 0, [0.1, 0.1])));
    assert_eq!(ui.moved(107, 103, [0.3, 0.2]), Some((2, 3, [0.2, 0.1])));
}

#[test]
fn the_drag_turns_with_the_map() {
    let d = map_drag_world_delta(10, 0, 0.0, 1.0, 1.0, false);
    assert!((d[0] + 10.0).abs() < 1e-4 && d[1].abs() < 1e-4);
    let d = map_drag_world_delta(10, 0, 90.0, 1.0, 1.0, false);
    assert!(d[0].abs() < 1e-3 && (d[1] - 10.0).abs() < 1e-3);
}
