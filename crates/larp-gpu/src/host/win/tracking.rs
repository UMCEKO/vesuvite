#[allow(unused_imports)]
use super::*;

/// A retired object, dropped on whatever thread finishes the submission.
pub(super) struct Retired(#[allow(dead_code)] pub(super) Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission, at
/// every frame begun and every 100 ms by the thread that watches for stalls
/// (`crate::stall`). 0: not moved yet. A host object is noted as used at
/// every bind that names it (a run's profile: the clock was 4% of the
/// recording threads' samples), for an idle time of seconds.
pub(super) static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (loose
/// shadows), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// The least free physical RAM, in MiB, for making new host copies
/// (`LARP_HOST_RAM_FLOOR_MB`, default 768; `0` turns the gate off).
/// Ported from Kelvaroq's 0091 host RAM floor: a run there died
/// `E_OUTOFMEMORY` with commit still showing 1,682 MB free but only
/// 147 MB of RAM resident — commit charge is not the resource that ran
/// out.
pub(super) fn host_ram_floor_mb() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| host_ram_floor_from(std::env::var("LARP_HOST_RAM_FLOOR_MB").ok().as_deref()))
}

/// `LARP_HOST_RAM_FLOOR_MB`'s value: the megabyte count it parses to
/// (default 768, junk reads as the default).
pub(super) fn host_ram_floor_from(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(768)
        .min(1 << 26)
}

/// Whether new host copies may be made with `avail` bytes of free
/// physical RAM: always when the floor is off or RAM could not be asked
/// (an unanswerable host counts as room, as in Kelvaroq's gate).
pub(super) fn host_ram_ok_for(avail: Option<u64>, floor_mb: u64) -> bool {
    floor_mb == 0 || avail.map_or(true, |a| (a >> 20) >= floor_mb)
}

/// Whether a new host copy may be made now: [`host_ram_ok_for`] at the
/// run's floor and the RAM available at this moment. Consulted only
/// where a copy is *optional* (a card-side shadow copy): paths that
/// return host memory (uploads) are never gated on it.
pub(crate) fn host_ram_ok() -> bool {
    host_ram_ok_for(available_physical_ram(), host_ram_floor_mb())
}

#[cfg(test)]
pub(super) mod host_ram_floor_tests {
    use super::*;

    #[test]
    fn the_ram_floor_is_a_megabyte_count_with_a_sane_default() {
        assert_eq!(host_ram_floor_from(None), 768);
        assert_eq!(host_ram_floor_from(Some("512")), 512);
        assert_eq!(host_ram_floor_from(Some(" 0 ")), 0);
        assert_eq!(host_ram_floor_from(Some("soon")), 768);
    }

    #[test]
    fn the_measured_death_state_is_not_room() {
        // 147 MiB resident free with a 768 MiB floor: no new host copies.
        assert!(!host_ram_ok_for(Some(147 << 20), 768));
        assert!(host_ram_ok_for(Some(768 << 20), 768));
        assert!(!host_ram_ok_for(Some((768 << 20) - (1 << 20)), 768));
    }

    #[test]
    fn unknown_ram_and_a_zero_floor_count_as_room() {
        assert!(host_ram_ok_for(None, 768));
        assert!(host_ram_ok_for(Some(0), 0));
        assert!(host_ram_ok_for(None, 0));
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "win64" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
pub(super) fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    crate::shadow::let_go_idle();
    let finished = finished();
    crate::shadow::trim_uploads(finished, now);
    crate::heapfeed::trim_uploads(finished, now);
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// `LARP_D3D12_DEBUG`: whether the D3D12 debug layer is asked for. Read once
/// per run, so device creation and the pipeline watchdog see one answer.
pub(crate) fn d3d12_debug_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_D3D12_DEBUG"))
}

/// `LARP_D3D12_GBV`: whether GPU-based validation is asked for, which acts
/// only with the debug layer on ([`d3d12_debug_on`]). Read once per run.
pub(crate) fn d3d12_gbv_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| d3d12_debug_on() && larp_core::switch::on("LARP_D3D12_GBV"))
}

/// `LARP_NOTE_BUFFERS=1`: whether host objects of 1 MiB or more are
/// logged as they are made and as they go ([`note_buffer`], [`note_texture`]).
pub(super) fn notes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_NOTE_BUFFERS").is_some_and(|v| v == "1"))
}

/// `LARP_NOTE_BUFFERS=1`: a log line for each host buffer of 1 MiB or
/// more as it is made (what it is for, its size, its address on the card),
/// and one as the host destroys it ([`Gone`]), to name the objects whose
/// memory a fault report's address lay in: the report lists every range
/// that ever held the address, with the times it was bound and unbound.
pub(crate) fn note_buffer(what: &'static str, buffer: &ID3D12Resource, size: u64) {
    if size < (1 << 20) || !notes_on() {
        return;
    }
    // SAFETY: a plain query of a buffer.
    let at = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(what, size, at = format_args!("{at:#x}"), "noted host objects: a buffer made");
    Gone::attach(buffer, what, format!("size={size} at={at:#x}"));
}

/// `LARP_NOTE_BUFFERS=1`: as [`note_buffer`], for a host texture of 1 MiB
/// or more (by the host's allocation size). D3D12 gives a texture no address
/// on the card: the fault report names its range by the image's size, levels
/// and format, so its line gives those.
pub(crate) fn note_texture(what: &'static str, texture: &ID3D12Resource) {
    if !notes_on() {
        return;
    }
    let Some(host) = host() else { return };
    // SAFETY: plain queries of a live texture and the device.
    let (desc, size) = unsafe {
        let desc = texture.GetDesc();
        (desc, host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes)
    };
    if size < (1 << 20) {
        return;
    }
    let shape = format!(
        "size={size} {}x{}x{} levels={} format={} flags={:#x}",
        desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0, desc.Flags.0
    );
    tracing::debug!(what, "noted host objects: a texture made, {shape}");
    Gone::attach(texture, what, shape);
}

/// What a noted host object was, logged when the host destroys the object:
/// kept as private data of the object, which the host releases when it
/// destroys it, after it gave back the object's memory (vkd3d-proton
/// `d3d12_resource_destroy`, as D3D12 does). A minimal COM object: its first
/// field is the table of `IUnknown`'s three methods.
#[repr(C)]
pub(super) struct Gone {
    pub(super) methods: &'static GoneMethods,
    pub(super) refs: AtomicU32,
    pub(super) what: &'static str,
    pub(super) shape: String,
    /// The object, as [`LET_GO`] has it.
    #[cfg(feature = "diagnostics")]
    pub(super) object: usize,
}

#[repr(C)]
pub(super) struct GoneMethods {
    pub(super) query: unsafe extern "win64" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    pub(super) add_ref: unsafe extern "win64" fn(*mut std::ffi::c_void) -> u32,
    pub(super) release: unsafe extern "win64" fn(*mut std::ffi::c_void) -> u32,
}

/// The key of [`Gone`] in an object's private data.
pub(super) const GONE_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);

pub(super) static GONE_METHODS: GoneMethods = GoneMethods { query: Gone::query, add_ref: Gone::add_ref, release: Gone::release };

impl Gone {
    /// Gives `object` a [`Gone`] that logs `what` and `shape` when the host
    /// destroys it.
    pub(super) fn attach(object: &ID3D12Resource, what: &'static str, shape: String) {
        Gone::attach_as(object, &GONE_KEY, what, shape);
    }

    /// [`Gone::attach`] under `key`: an object has one `Gone` for each key.
    pub(super) fn attach_as(object: &ID3D12Resource, key: &windows::core::GUID, what: &'static str, shape: String) {
        let gone = Box::into_raw(Box::new(Gone {
            methods: &GONE_METHODS,
            refs: AtomicU32::new(1),
            what,
            shape,
            #[cfg(feature = "diagnostics")]
            object: object.as_raw() as usize,
        }));
        // SAFETY: a COM object of ours, its first field its method table;
        // the `IUnknown` made here owns the reference it was made with.
        let unknown = unsafe { windows::core::IUnknown::from_raw(gone.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own.
        if let Err(e) = unsafe { object.SetPrivateDataInterface(key, &unknown) } {
            tracing::warn!(error = %e, what, "noted host objects: one takes no private data; its end is not said");
        }
    }

    pub(super) unsafe extern "win64" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller passes an interface id and a place for the answer.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Gone::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    pub(super) unsafe extern "win64" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        unsafe { &*this.cast::<Gone>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) unsafe extern "win64" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        let left = unsafe { &*this.cast::<Gone>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let gone = unsafe { Box::from_raw(this.cast::<Gone>()) };
            #[cfg(feature = "diagnostics")]
            if gone.what == crate::shows::WHAT {
                crate::shows::gone(gone.object, &gone.shape);
                return left;
            }
            tracing::debug!(what = gone.what, "noted host objects: one gone, {}", gone.shape);
            #[cfg(feature = "diagnostics")]
            if gone.what == LET_GO_WHAT {
                let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(map) = let_go.as_mut() {
                    map.remove(&gone.object);
                    LET_GO_N.store(map.len(), Ordering::Relaxed);
                }
            }
        }
        left
    }
}

/// The key of `crate::shows`'s [`Gone`] in an object's private data.
#[cfg(feature = "diagnostics")]
pub(super) const SHOWN_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// Diagnostics (`crate::shows`): `object`, written into a descriptor for
/// the first time, tells that record its end, with `shape`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(object: &ID3D12Resource, shape: String) {
    Gone::attach_as(object, &SHOWN_KEY, crate::shows::WHAT, shape);
}

/// Diagnostics: the host textures a freed slot's host slot showed when it
/// was made null with the slot still held back from the title's pool
/// (`crate::descriptor::host`, `HostHeap::make_from`; `crate::slotfree`),
/// by the object's address with what was said of it, from that null until
/// the host destroys the texture ([`Gone`] under [`LET_GO_KEY`]). A card
/// fault's dump has named destroyed textures of the sizes such nulls let
/// go, read by a program half a minute after: the lines say whether the
/// null is what ends the texture (who else holds it then), when the host
/// destroys it, and whether a slot is made of it again in between
/// ([`shown_after_let_go`]); named objects carry the null in their name,
/// so a dump says whether its texture is one of these.
#[cfg(feature = "diagnostics")]
pub(super) static LET_GO: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
pub(super) static LET_GO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
pub(super) const LET_GO_WHAT: &str = "a texture let go at a held slot's null";
/// The key of [`LET_GO`]'s [`Gone`] in a texture's private data.
#[cfg(feature = "diagnostics")]
pub(super) const LET_GO_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);

/// Diagnostics ([`LET_GO`]): the host slot `slot` of the title slot at
/// `handle` is made null while the title's pool has not the slot back, and
/// lets go of `texture`, which it showed (the caller holds `texture` by a
/// reference of its own beside the slot's). `others`: the other slots of
/// the heap that keep the texture, how many and the first of them; asked
/// only when something beside the slot holds it, and at most
/// [`LET_GO_LOOKS`] times a frame (it walks the heap's slots).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go_at_null(texture: &ID3D12Resource, slot: u32, handle: u64, showed: &str, others: impl FnOnce() -> (usize, Vec<u32>)) {
    /// The walks of the heap a frame, and the lines since the start.
    const LET_GO_LOOKS: u64 = 8;
    const LET_GO_SAID: u64 = 4000;
    static LOOKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = texture.as_raw() as usize;
    let frame = crate::frame::current();
    // (The slot's reference and the caller's.)
    let beside = references(texture).saturating_sub(2);
    // SAFETY: a plain query of a live texture.
    let d = unsafe { texture.GetDesc() };
    let shape = format!(
        "{}x{}x{} levels={} format={} flags={:#x}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    );
    let slots = if beside == 0 {
        "none looked for".to_string()
    } else {
        let look = {
            let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
            if looks.0 != frame {
                *looks = (frame, 0);
            }
            looks.1 += 1;
            looks.1 <= LET_GO_LOOKS
        };
        if look {
            let (n, first) = others();
            format!("{n} {first:?}")
        } else {
            "not looked for (the frame's walks are spent)".to_string()
        }
    };
    let said = format!(
        "slot {slot} at {handle:#x}, frame {frame}, {shape}, object {raw:#x}; it showed {showed}; references beside the slot's {beside} (other slots of the heap, lists, staged views, the texture's owner); other slots that keep it: {slots}"
    );
    let first = {
        let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
        let map = let_go.get_or_insert_with(Default::default);
        let first = map.insert(raw, said.clone()).is_none();
        LET_GO_N.store(map.len(), Ordering::Relaxed);
        first
    };
    if SAID.fetch_add(1, Ordering::Relaxed) < LET_GO_SAID {
        tracing::trace!("freed view slots: a held slot's null lets go of a host texture{}: {said}", if first { "" } else { " (let go by another such null before)" });
    }
    if first {
        name(texture, || format!("let go at null: slot {slot} frame {frame} {shape}"));
        Gone::attach_as(texture, &LET_GO_KEY, LET_GO_WHAT, said);
    }
}

/// Diagnostics ([`LET_GO`]): host slot `slot` is made of `texture`; said
/// if a held slot's null let go of that texture and the host has not
/// destroyed it since.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_after_let_go(texture: &ID3D12Resource, slot: u32, by: &str) {
    if LET_GO_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = let_go.as_ref().and_then(|map| map.get(&(texture.as_raw() as usize)))
        && SAID.fetch_add(1, Ordering::Relaxed) < 400
    {
        tracing::debug!(
            "freed view slots: slot {slot} is made ({by}) of a host texture a held slot's null let go of (frame {}): {said}",
            crate::frame::current()
        );
    }
}
