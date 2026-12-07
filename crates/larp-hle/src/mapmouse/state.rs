use super::*;

/// The image, once the map hooks are in (0: not hooked).
pub(super) static BASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static MAP_CAM_AFTER: AtomicUsize = AtomicUsize::new(0);
pub(super) static LIVE_MAP_HANDLER: AtomicUsize = AtomicUsize::new(0);
pub(super) static LIVE_MAP_CAM: AtomicUsize = AtomicUsize::new(0);
pub(super) static LAST_MAP_UPDATE_US: AtomicU64 = AtomicU64::new(0);
pub(super) static ZOOM_OK: AtomicBool = AtomicBool::new(false);
pub(super) static HELPERS_OK: AtomicBool = AtomicBool::new(false);
pub(super) static RAYCAST_OK: AtomicBool = AtomicBool::new(false);
pub(super) static LOGGED_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static LOGGED_DRAG: AtomicBool = AtomicBool::new(false);
pub(super) static LOGGED_ZOOM: AtomicBool = AtomicBool::new(false);

/// The Windows cursor over the window, as a share of its client area.
pub(super) static CURSOR_NX: AtomicU32 = AtomicU32::new(0x3f00_0000);
pub(super) static CURSOR_NY: AtomicU32 = AtomicU32::new(0x3f00_0000);
/// The mouse has moved on the open map: the map's cursor follows it.
pub(super) static CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);
pub(super) static DRAG_STEP: Mutex<Option<DragStep>> = Mutex::new(None);
pub(super) static UI: Mutex<Ui> = Mutex::new(Ui::new());

thread_local! {
    /// Calls of the `MapCam` getter under way on this thread: their real return.
    pub(super) static MAP_CAM_CALLS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn now_us() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as u64
}

pub(super) fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// Convert the centered authored stage into the map camera's output pixels.
pub(super) fn map_stage_to_output(point: [f32; 2], stage: (u32, u32), output: (u32, u32)) -> [f32; 2] {
    let (sw, sh) = (stage.0 as f32, stage.1 as f32);
    let scale = sw.min(sh * 16.0 / 9.0) / 3840.0;
    let ox = ((sw - sh * 16.0 / 9.0) * 0.5).max(0.0);
    let oy = ((sh - sw * 9.0 / 16.0) * 0.5).max(0.0);
    [
        (point[0] * scale + ox) * output.0 as f32 / sw,
        (point[1] * scale + oy) * output.1 as f32 / sh,
    ]
}

pub(super) unsafe extern "C" fn map_hover_coordinates(regs: *mut Regs) {
    // The title passes a temporary stack copy in r8, leaving the cursor's
    // stored coordinates and its drawing unchanged.
    let at = unsafe { (*regs).r8 };
    let Some(&output) = larp_core::NATIVE_OUTPUT.get() else { return };
    let Some(stage) = larp_gpu::hud_layout::active_virtual_size()
        .or_else(|| crate::modules::d3d12x::selected_virtual_size(output)) else { return };
    if !ptr_ok(at) { return; }
    let point = at as *mut f32;
    let converted = map_stage_to_output(unsafe { [point.read(), point.add(1).read()] }, stage, output);
    unsafe { point.write(converted[0]); point.add(1).write(converted[1]); }
}

pub(super) fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

pub(super) fn bytes_match(base: usize, rva: usize, expected: &[u8]) -> bool {
    if rva.saturating_add(expected.len()) > image_size(base) {
        return false;
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(super) struct AlignedVec4(pub(super) [f32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct DragStep {
    pub(super) prev_norm: [f32; 2],
    pub(super) cur_norm: [f32; 2],
    pub(super) dx_px: i32,
    pub(super) dy_px: i32,
}

pub(super) fn cursor_norm() -> [f32; 2] {
    [
        f32::from_bits(CURSOR_NX.load(Ordering::Relaxed)),
        f32::from_bits(CURSOR_NY.load(Ordering::Relaxed)),
    ]
}
