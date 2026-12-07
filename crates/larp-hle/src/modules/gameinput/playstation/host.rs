use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA,
    SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList,
    SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
};
use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
    HidD_GetAttributes, HidD_GetFeature, HidD_GetHidGuid, HidD_GetPreparsedData,
    HidD_GetSerialNumberString, HidP_GetCaps,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE,
    INVALID_HANDLE_VALUE, WAIT_TIMEOUT,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    ReadFile, WriteFile,
};
use windows_sys::Win32::System::IO::{
    CancelIoEx, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
};
use windows_sys::Win32::System::Threading::CreateEventW;

use super::{
    CONNECTED_NOW, DONGLE, PadState, RELEASING, SONY, Sony, Triggers, clear_effects,
    dongle_empty, effect_off, enabled, lightbar, mac, parse, release_report,
    resolve_trigger_transition, rumble_report_with_lightbar, serial_mac, sync_active_hooks,
    triggers,
};

/// How often to look for newly connected pads.
const SCAN: Duration = Duration::from_secs(2);

/// A pad in full-report mode sends reports all the time (hundreds a
/// second); this long without one and we ask it whether it is still
/// there. Over Bluetooth Windows can keep the device after the pad is
/// switched off or out of range, and a read then waits for ever.
const QUIET_MS: u32 = 500;

/// The longest a reader waits for a rumble report to go out before it
/// gives up on it and reads on.
const WRITE_MS: u32 = 100;

struct Pad {
    /// This connection's: a pad that reconnects gets a new one.
    id: u64,
    /// The open HID handle (`HANDLE` as `usize`); valid while listed in [`PADS`].
    handle: usize,
    path: Vec<u16>,
    /// The pad's Bluetooth address, the same over USB and Bluetooth:
    /// one pad seen through both is opened once.
    mac: Option<[u8; 6]>,
    /// `None` until the first report, and while the pad is silent.
    state: Option<PadState>,
    /// The motor speeds (low, high) the title asked for last; the
    /// reader sends them when they change.
    rumble: (u16, u16),
    /// Set by the reader once it leaves the read loop to send its final
    /// exit release report, so a retry cancel cannot abort that write.
    releasing: bool,
}

/// The open pads, in the order they were found.
static PADS: Mutex<Vec<Pad>> = Mutex::new(Vec::new());
/// Notified whenever a pad reader finishes releasing and leaves [`PADS`].
static RELEASED: Condvar = Condvar::new();

fn lock() -> std::sync::MutexGuard<'static, Vec<Pad>> {
    PADS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Paths found to be a pad already open over its other transport, with
/// its address: not opened again on every scan (two feature reports
/// and a log line each time) while that pad stays open.
static TWINS: Mutex<Vec<(Vec<u16>, [u8; 6])>> = Mutex::new(Vec::new());

/// The open pads' latest states with their connection ids, oldest
/// connection first, without the pads that are silent or yet to report;
/// the first call starts looking for them.
pub(in super::super) fn pads() -> Vec<(u64, PadState)> {
    static STARTED: LazyLock<()> = LazyLock::new(|| {
        std::thread::spawn(|| {
            while !RELEASING.load(Ordering::Acquire) {
                scan();
                std::thread::sleep(SCAN);
            }
        });
    });
    LazyLock::force(&STARTED);
    lock()
        .iter()
        .filter_map(|pad| Some((pad.id, pad.state?)))
        .collect()
}

/// Asks pad `id` (a connection id from [`pads`]) to run its motors at
/// these speeds; its reader sends them with the next report. A pad that
/// went away is ignored.
pub(in super::super) fn rumble(id: u64, low: u16, high: u16) {
    if let Some(pad) = lock().iter_mut().find(|pad| pad.id == id) {
        pad.rumble = (low, high);
    }
}

/// Stops rumble motors and releases DualSense adaptive triggers (`0x05`) on
/// every open PlayStation pad before the process exits (#718, #875). Safe
/// and idempotent when called repeatedly or before the PlayStation HID
/// backend was ever initialized (does not start the scan thread). Cancels
/// pending HID reads so each reader writes its release report immediately,
/// and waits up to 250 ms for the writes to finish.
pub(in super::super) fn stop_rumble() -> bool {
    RELEASING.store(true, Ordering::Release);
    CONNECTED_NOW.store(false, Ordering::Release);
    sync_active_hooks();
    clear_effects();
    let deadline = Instant::now() + Duration::from_millis(250);
    let mut pads = lock();
    if pads.is_empty() {
        return false;
    }
    let cancel_waiting = |pads: &mut Vec<Pad>| {
        for pad in pads.iter_mut() {
            pad.rumble = (0, 0);
            if !pad.releasing {
                // SAFETY: `pad.handle` stays open until `read` removes it from `PADS`.
                unsafe { CancelIoEx(pad.handle as HANDLE, std::ptr::null()) };
            }
        }
    };
    cancel_waiting(&mut pads);
    while !pads.is_empty() {
        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        let step = left.min(Duration::from_millis(50));
        let (guard, wait_result) = RELEASED
            .wait_timeout(pads, step)
            .unwrap_or_else(PoisonError::into_inner);
        pads = guard;
        if wait_result.timed_out() && !pads.is_empty() {
            // Covers a reader that entered `ReadFile` just after the first cancel.
            cancel_waiting(&mut pads);
        }
    }
    true
}

/// Removes pad `id` from [`PADS`], updates [`CONNECTED_NOW`], wakes any
/// waiting [`stop_rumble`] call, and deactivates PS5-only hooks when no
/// PlayStation pad remains connected.
pub(super) fn on_pad_disconnected(id: u64) {
    let any_open = {
        let mut pads = lock();
        pads.retain(|pad| pad.id != id);
        let any = !pads.is_empty();
        CONNECTED_NOW.store(any, Ordering::Release);
        RELEASED.notify_all();
        any
    };
    if !any_open {
        sync_active_hooks();
        if !enabled() {
            clear_effects();
        }
    }
}

#[cfg(test)]
pub(super) fn insert_test_pad(id: u64, releasing: bool) {
    lock().push(Pad {
        id,
        handle: 0,
        path: Vec::new(),
        mac: None,
        state: None,
        rumble: (0x8000, 0x4000),
        releasing,
    });
    CONNECTED_NOW.store(true, Ordering::Release);
    sync_active_hooks();
}

/// Windows sizes each report buffer for its top-level HID collection.
/// The calibration and pairing reports use the same feature buffer; an
/// output report is written as long as `output`, 0 when the pad
/// declares none (then it does not rumble).
struct Reports {
    input: Vec<u8>,
    feature: Vec<u8>,
    output: usize,
}

impl Reports {
    fn for_device(handle: HANDLE) -> Option<Self> {
        let mut data = 0;
        // SAFETY: the device is open and the output is writable.
        if !unsafe { HidD_GetPreparsedData(handle, &mut data) } {
            return None;
        }
        let mut caps = HIDP_CAPS::default();
        // SAFETY: `data` was obtained above and is released after its last use.
        let status = unsafe { HidP_GetCaps(data, &mut caps) };
        unsafe { HidD_FreePreparsedData(data) };
        if status != HIDP_STATUS_SUCCESS
            || caps.InputReportByteLength == 0
            || caps.FeatureReportByteLength == 0
        {
            return None;
        }
        Some(Self {
            input: vec![0; usize::from(caps.InputReportByteLength)],
            feature: vec![0; usize::from(caps.FeatureReportByteLength)],
            output: usize::from(caps.OutputReportByteLength),
        })
    }
}

/// Feature report `id` into `buffer` (its first byte), `false` when the
/// pad did not answer. A round trip to the pad, so over Bluetooth it also
/// tells whether the pad is still there.
fn feature(handle: HANDLE, id: u8, buffer: &mut [u8]) -> bool {
    buffer.fill(0);
    buffer[0] = id;
    // SAFETY: the buffer is as long as we say.
    unsafe { HidD_GetFeature(handle, buffer.as_mut_ptr().cast(), buffer.len() as u32) }
}

/// Asks for the calibration report: it switches a pad on Bluetooth to
/// full reports (DualSense 0x31, DualShock 4 0x11), again after it
/// reconnected; over USB it changes nothing. `false` when the pad did
/// not answer.
fn full_reports(handle: HANDLE, pad: Sony, buffer: &mut [u8]) -> bool {
    feature(handle, pad.full_reports_feature(), buffer)
}

/// The pad's Bluetooth address, `None` when it does not tell: from its
/// pairing report, or for a DualShock 4 on Bluetooth (no pairing report
/// there) from the serial number Windows gives the device.
fn address(handle: HANDLE, pad: Sony, bluetooth: bool, buffer: &mut [u8]) -> Option<[u8; 6]> {
    if pad == Sony::DualShock4 && bluetooth {
        let mut serial = [0u16; 128];
        // SAFETY: the buffer is as long as we say, in bytes.
        let ok = unsafe {
            HidD_GetSerialNumberString(
                handle,
                serial.as_mut_ptr().cast(),
                size_of_val(&serial) as u32,
            )
        };
        let end = serial.iter().position(|&c| c == 0).unwrap_or(serial.len());
        return ok
            .then(|| serial_mac(&String::from_utf16_lossy(&serial[..end])))
            .flatten();
    }
    feature(handle, pad.pairing_feature(), buffer)
        .then(|| mac(buffer))
        .flatten()
}

/// Writes one output report, waiting at most [`WRITE_MS`] for it;
/// `false` when it did not go out (the reader then notices a pad that
/// went away on its own).
fn write(handle: HANDLE, event: HANDLE, report: &[u8]) -> bool {
    // SAFETY: plain data; only the event is set.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    overlapped.hEvent = event;
    let mut put = 0;
    // SAFETY: the report and `overlapped` outlive the write: every way
    // out below waits for it to end first.
    let started = unsafe {
        WriteFile(
            handle,
            report.as_ptr(),
            report.len() as u32,
            std::ptr::null_mut(),
            &mut overlapped,
        )
    };
    // SAFETY: plain query.
    if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
        return false;
    }
    // SAFETY: the write started above.
    if unsafe { GetOverlappedResultEx(handle, &overlapped, &mut put, WRITE_MS, 0) } != 0 {
        return true;
    }
    // SAFETY: cancel the write and wait for it to end, so nothing reads
    // the report once we return.
    unsafe {
        CancelIoEx(handle, &overlapped);
        GetOverlappedResult(handle, &overlapped, &mut put, 1);
    }
    false
}

/// Opens the pads not open yet, each with a reader thread.
fn scan() {
    if RELEASING.load(Ordering::Acquire) {
        return;
    }
    let paths = hid_paths();
    {
        let pads = lock();
        // A twin whose pad went away is opened again: over USB, say,
        // after the Bluetooth link dropped with the cable still in.
        TWINS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(path, mac)| {
                paths.contains(path) && pads.iter().any(|pad| pad.mac == Some(*mac))
            });
    }
    for path in paths {
        if RELEASING.load(Ordering::Acquire) {
            return;
        }
        // Cheap filter before opening anything: Sony's vendor id is in
        // the path, as `vid_054c` (USB) or `vid&0002054c` (Bluetooth).
        let lower = String::from_utf16_lossy(&path).to_ascii_lowercase();
        if !lower.contains("054c") {
            continue;
        }
        if lock().iter().any(|pad| pad.path == path)
            || TWINS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .any(|(twin, _)| *twin == path)
        {
            continue;
        }
        let Some((handle, mut reports, pad, dongle)) = open(&path) else {
            continue;
        };
        // The Bluetooth HID service in the path; reports longer than USB's
        // 64 bytes are Bluetooth's too.
        let bluetooth = lower.contains("{00001124-") || reports.input.len() > 64;
        let link = Link {
            pad,
            dongle,
            bluetooth,
        };
        let name = pad.name();
        // A paired pad that is switched off can still be listed over
        // Bluetooth, and the DualShock 4 adapter without a pad: it does
        // not answer.
        if !full_reports(handle, pad, &mut reports.feature) {
            tracing::debug!(path = %lower, pad = name, "PlayStation pad listed but not answering");
            // SAFETY: just opened, nothing else has it.
            unsafe { CloseHandle(handle) };
            continue;
        }
        let mac = address(handle, pad, bluetooth, &mut reports.feature);
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let raw = handle as usize;
        let id = {
            let mut pads = lock();
            if RELEASING.load(Ordering::Acquire) {
                None
            } else {
                let twin = mac.is_some() && pads.iter().any(|pad| pad.mac == mac);
                (!twin).then(|| {
                    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                    pads.push(Pad {
                        id,
                        handle: raw,
                        path: path.clone(),
                        mac,
                        state: None,
                        rumble: (0, 0),
                        releasing: false,
                    });
                    id
                })
            }
        };
        let Some(id) = id else {
            if !RELEASING.load(Ordering::Acquire) {
                tracing::info!(path = %lower, pad = name, bluetooth, "PlayStation pad already open over the other transport");
                if let Some(mac) = mac {
                    TWINS
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push((path, mac));
                }
            }
            // SAFETY: just opened, nothing else has it.
            unsafe { CloseHandle(handle) };
            continue;
        };
        tracing::info!(path = %lower, pad = name, bluetooth, "PlayStation pad connected");
        let was_connected = CONNECTED_NOW.swap(true, Ordering::AcqRel);
        sync_active_hooks();
        super::super::haptics::on_playstation_connected();
        if !was_connected && enabled() {
            tracing::info!(
                "PlayStation pad active: DualSense adaptive triggers, light bar, R2 notch, and PS5 rumble curve enabled"
            );
        }
        if let Err(error) = std::thread::Builder::new()
            .name("PlayStation pad reader".into())
            .spawn(move || read(raw as HANDLE, id, link, reports))
        {
            on_pad_disconnected(id);
            // SAFETY: just opened, and no reader has it.
            unsafe { CloseHandle(handle) };
            tracing::warn!(%error, "could not start a PlayStation pad reader");
        }
    }
    // If a paired-but-asleep Bluetooth pad was listed at startup without
    // answering, keep `CONNECTED_NOW` synced to actually open pads so Xbox
    // controllers keep their stock rumble curve while no PS pad is awake.
    let any_open = !lock().is_empty();
    if CONNECTED_NOW.swap(any_open, Ordering::AcqRel) != any_open {
        sync_active_hooks();
    }
}

/// What a reader needs to know about its pad.
#[derive(Clone, Copy)]
struct Link {
    pad: Sony,
    /// The DualShock 4 adapter, which reports while no pad is paired.
    dongle: bool,
    bluetooth: bool,
}

/// Reads reports until the pad goes away, then forgets it. Between
/// reports it sends the pad the motor speeds the title asked for, when
/// they changed: here rather than on the title's thread, which a write
/// to a pad that went quiet would hold up.
fn read(handle: HANDLE, id: u64, link: Link, mut reports: Reports) {
    let Link {
        pad: kind,
        dongle,
        bluetooth,
    } = link;
    // Sets the state, and tells the motor speeds the title wants.
    let set = |state: Option<PadState>| {
        lock().iter_mut().find(|pad| pad.id == id).map(|pad| {
            pad.state = state;
            pad.rumble
        })
    };
    // SAFETY: unnamed manual-reset events; no security attributes.
    let (event, wrote) = unsafe {
        (
            CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
            CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
        )
    };
    // The speeds and effects the pad was sent last (a new connection's
    // motors are still) and the ones the title wants.
    let (mut sent, mut wanted) = ((0, 0), (0, 0));
    // A pad keeps the last trigger effect it was sent (a run that ended,
    // or crashed, with one set leaves it stiff); as if one were set, so
    // the first report releases both triggers.
    let mut sent_triggers = Triggers {
        left: [0xFF; 11],
        right: [0xFF; 11],
    };
    let mut sent_lightbar: Option<[u8; 3]> = None;
    let mut write_failed = false;
    // Clear any leftover adaptive-trigger resistance from a previous
    // session before the title sets new effects (#1285).
    release_adaptive_triggers(handle, wrote, kind, bluetooth, reports.output);
    let why = 'pad: loop {
        if RELEASING.load(Ordering::Acquire) {
            break 'pad "exiting";
        }
        if event.is_null() {
            break 'pad "no event";
        }
        let wanted_triggers = triggers();
        let lightbar = lightbar();
        let need_lightbar = lightbar.is_some() && lightbar != sent_lightbar;
        if (wanted != sent || wanted_triggers != sent_triggers || need_lightbar)
            && reports.output > 0
            && !wrote.is_null()
        {
            let outgoing_triggers = resolve_trigger_transition(sent_triggers, wanted_triggers);
            sent = wanted;
            sent_triggers = wanted_triggers;
            sent_lightbar = lightbar;
            let report = rumble_report_with_lightbar(
                kind,
                bluetooth,
                reports.output,
                wanted.0,
                wanted.1,
                outgoing_triggers,
                lightbar,
            );
            if !write(handle, wrote, &report) && !write_failed && !RELEASING.load(Ordering::Acquire)
            {
                write_failed = true;
                tracing::info!(
                    pad = kind.name(),
                    bluetooth,
                    "a PlayStation pad rumble report did not go out"
                );
            }
        }
        if RELEASING.load(Ordering::Acquire) {
            break 'pad "exiting";
        }
        // SAFETY: plain data; only the event is set.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        overlapped.hEvent = event;
        let mut got = 0;
        // SAFETY: the buffer and `overlapped` outlive the read: every way
        // out below waits for it to end first.
        let started = unsafe {
            ReadFile(
                handle,
                reports.input.as_mut_ptr(),
                reports.input.len() as u32,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        };
        // SAFETY: plain query.
        if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
            break 'pad if RELEASING.load(Ordering::Acquire) {
                "exiting"
            } else {
                "read failed"
            };
        }
        loop {
            // SAFETY: the read started above.
            let done =
                unsafe { GetOverlappedResultEx(handle, &overlapped, &mut got, QUIET_MS, 0) };
            if done != 0 {
                if got == 0 {
                    break 'pad "read nothing";
                }
                break;
            }
            // SAFETY: plain query.
            if unsafe { GetLastError() } != WAIT_TIMEOUT {
                break 'pad if RELEASING.load(Ordering::Acquire) {
                    "exiting"
                } else {
                    "read failed"
                };
            }
            if RELEASING.load(Ordering::Acquire) {
                // SAFETY: cancel the read and wait for it to end before leaving.
                unsafe {
                    CancelIoEx(handle, &overlapped);
                    GetOverlappedResult(handle, &overlapped, &mut got, 1);
                }
                break 'pad "exiting";
            }
            // Silent: whatever was held is not held any more, and the
            // pad may be gone without the read failing.
            set(None);
            if !full_reports(handle, kind, &mut reports.feature) {
                // SAFETY: cancel the read and wait for it to end, so
                // nothing writes into the input buffer once we return.
                unsafe {
                    CancelIoEx(handle, &overlapped);
                    GetOverlappedResult(handle, &overlapped, &mut got, 1);
                }
                break 'pad "not answering";
            }
        }
        let report = &reports.input[..got as usize];
        // The adapter without a pad: nothing held, and no pad listed.
        let state = if dongle && dongle_empty(report) {
            Some(None)
        } else {
            parse(kind, report, bluetooth).map(Some)
        };
        if let Some(state) = state
            && let Some(asked) = set(state)
        {
            wanted = asked;
        }
    };
    if RELEASING.load(Ordering::Acquire) {
        if let Some(pad) = lock().iter_mut().find(|pad| pad.id == id) {
            pad.releasing = true;
        }
        if reports.output > 0 && !wrote.is_null() {
            let report =
                release_report(kind, bluetooth, reports.output, sent_lightbar.is_some());
            let _ = write(handle, wrote, &report);
        }
    }
    tracing::info!(
        why,
        pad = kind.name(),
        bluetooth,
        "PlayStation pad disconnected"
    );
    // Release adaptive triggers before closing the HID handle so resistance
    // does not stick until the pad is power-cycled (#1285).
    release_adaptive_triggers(handle, wrote, kind, bluetooth, reports.output);
    on_pad_disconnected(id);
    // SAFETY: ours, and nothing uses them any more.
    unsafe {
        for event in [event, wrote] {
            if !event.is_null() {
                CloseHandle(event);
            }
        }
        CloseHandle(handle);
    }
}

/// Writes DualSense `effect_off` (mode `0x05`) on both triggers. No-op for
/// DualShock 4 or when output reports / write event are unavailable.
fn release_adaptive_triggers(
    handle: HANDLE,
    wrote: HANDLE,
    kind: Sony,
    bluetooth: bool,
    output_len: usize,
) {
    if kind != Sony::DualSense || output_len == 0 || wrote.is_null() {
        return;
    }
    let off = Triggers {
        left: effect_off(),
        right: effect_off(),
    };
    let report = rumble_report_with_lightbar(kind, bluetooth, output_len, 0, 0, off, None);
    if !write(handle, wrote, &report) {
        tracing::debug!(
            pad = kind.name(),
            bluetooth,
            "DualSense adaptive-trigger release report did not go out"
        );
    }
}

/// The pad at `path` opened for reading and writing, which pad it is and
/// whether it is the DualShock 4 adapter; `None` when it is something
/// else or cannot be opened.
fn open(path: &[u16]) -> Option<(HANDLE, Reports, Sony, bool)> {
    let mut name = path.to_vec();
    name.push(0);
    // SAFETY: a terminated path; no security attributes or template.
    let handle = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut attributes = HIDD_ATTRIBUTES {
        Size: size_of::<HIDD_ATTRIBUTES>() as u32,
        ..Default::default()
    };
    // SAFETY: an open device and room for its attributes.
    let ours = unsafe { HidD_GetAttributes(handle, &mut attributes) }
        .then(|| Sony::of(attributes.VendorID, attributes.ProductID))
        .flatten();
    if let Some(pad) = ours
        && let Some(reports) = Reports::for_device(handle)
    {
        let dongle = attributes.VendorID == SONY && attributes.ProductID == DONGLE;
        return Some((handle, reports, pad, dongle));
    }
    // SAFETY: just opened.
    unsafe { CloseHandle(handle) };
    None
}

/// The device paths of the HID devices present, without terminators
/// (also [`super::super::generic`]'s scan).
pub(in super::super) fn hid_paths() -> Vec<Vec<u16>> {
    let mut paths = Vec::new();
    // SAFETY: plain queries into buffers we own; the list is destroyed
    // before returning.
    unsafe {
        let mut guid = std::mem::zeroed();
        HidD_GetHidGuid(&mut guid);
        let set = SetupDiGetClassDevsW(
            &guid,
            std::ptr::null(),
            std::ptr::null_mut(),
            DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
        );
        if set == INVALID_HANDLE_VALUE as isize {
            return paths;
        }
        for index in 0.. {
            let mut interface = SP_DEVICE_INTERFACE_DATA {
                cbSize: size_of::<SP_DEVICE_INTERFACE_DATA>() as u32,
                ..std::mem::zeroed()
            };
            if SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &guid, index, &mut interface)
                == 0
            {
                break;
            }
            let mut size = 0;
            SetupDiGetDeviceInterfaceDetailW(
                set,
                &interface,
                std::ptr::null_mut(),
                0,
                &mut size,
                std::ptr::null_mut(),
            );
            if size == 0 {
                continue;
            }
            // u64s keep the detail's alignment.
            let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
            let detail = buffer
                .as_mut_ptr()
                .cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
            (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
            if SetupDiGetDeviceInterfaceDetailW(
                set,
                &interface,
                detail,
                size,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ) == 0
            {
                continue;
            }
            let start = std::ptr::addr_of!((*detail).DevicePath).cast::<u16>();
            let room = (size as usize
                - std::mem::offset_of!(SP_DEVICE_INTERFACE_DETAIL_DATA_W, DevicePath))
                / 2;
            let wide = std::slice::from_raw_parts(start, room);
            let end = wide.iter().position(|&c| c == 0).unwrap_or(room);
            paths.push(wide[..end].to_vec());
        }
        SetupDiDestroyDeviceInfoList(set);
    }
    paths
}
