use super::*;

const SRGB: u32 = 0; // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709

fn plane(colour_space: u32, resource: &This) -> Plane {
    Plane {
        token: 0,
        count: 1,
        resources: resource,
        _source: std::ptr::null(),
        _placement: std::ptr::null(),
        colour_space,
        _rest: [0; 7],
    }
}

#[test]
fn the_first_plane_is_the_base_in_sdr() {
    let resource: This = std::ptr::null();
    // The scene, then the interface: both sRGB.
    assert_eq!(
        base_plane(&[plane(SRGB, &resource), plane(SRGB, &resource)]),
        0
    );
    assert_eq!(base_plane(&[plane(SRGB, &resource)]), 0);
}

#[test]
fn the_hdr10_scene_is_the_base_when_the_interface_comes_first() {
    let resource: This = std::ptr::null();
    let planes = [plane(SRGB, &resource), plane(HDR10_COLOUR_SPACE, &resource)];
    assert_eq!(base_plane(&planes), 1);
}

#[test]
fn an_hdr10_scene_given_first_stays_the_base() {
    let resource: This = std::ptr::null();
    let planes = [plane(HDR10_COLOUR_SPACE, &resource), plane(SRGB, &resource)];
    assert_eq!(base_plane(&planes), 0);
    assert_eq!(base_plane(&[plane(HDR10_COLOUR_SPACE, &resource)]), 0);
}

#[test]
fn an_hdr10_plane_without_a_resource_is_not_the_base() {
    let resource: This = std::ptr::null();
    let mut empty = plane(HDR10_COLOUR_SPACE, &resource);
    empty.count = 0;
    assert_eq!(base_plane(&[plane(SRGB, &resource), empty]), 0);
    let mut unlisted = plane(HDR10_COLOUR_SPACE, &resource);
    unlisted.resources = std::ptr::null();
    assert_eq!(base_plane(&[plane(SRGB, &resource), unlisted]), 0);
}

#[test]
fn no_plane_gives_the_first() {
    assert_eq!(base_plane(&[]), 0);
}

/// Suspend and resume answer where the title calls them in newer
/// queues (0xb8, 0xc0), and are a success.
#[test]
fn suspend_and_resume_are_in_the_newer_table() {
    let newer = queue_table(true);
    assert_eq!(newer[0xb8 / 8], suspend as *const ());
    assert_eq!(newer[0xc0 / 8], resume as *const ());
    assert_eq!(resume(std::ptr::null_mut()), S_OK);
}

/// Suspend returns only once what was sent to the card has landed: with
/// a flight being landed, it waits for the landing to end.
#[test]
#[ignore = "requires a D3D12 adapter"]
fn suspend_returns_once_the_flights_in_the_air_have_landed() {
    use std::time::{Duration, Instant};
    const LANDING: Duration = Duration::from_millis(150);
    crate::host::host().expect("a D3D12 device");
    assert!(crate::host::late(), "flights are settled only with late submission (LARP_GPU_TIMING unset)");
    crate::host::set_line_landing(true);
    let landed = std::thread::spawn(|| {
        std::thread::sleep(LANDING);
        crate::host::set_line_landing(false);
    });
    let asked = Instant::now();
    assert_eq!(suspend(std::ptr::null_mut()), S_OK);
    assert!(asked.elapsed() >= LANDING, "suspend returned while a flight was still landing");
    landed.join().unwrap();
    // Nothing in the air: it does not wait (a wait with nothing to land
    // would never end, so a loose bound tells; a tight one could fail
    // on a busy machine).
    let asked = Instant::now();
    assert_eq!(suspend(std::ptr::null_mut()), S_OK);
    assert!(asked.elapsed() < Duration::from_secs(2));
}
