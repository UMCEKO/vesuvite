use super::*;

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "win64" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    if path.is_null() {
        return E_INVALIDARG;
    }
    let slice = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        std::slice::from_raw_parts(path, len)
    };
    let name = String::from_utf16_lossy(slice);
    #[cfg(windows)]
    let file = {
        use std::os::windows::io::FromRawHandle;
        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_SHARE_READ: u32 = 1;
        const OPEN_EXISTING: u32 = 3;
        let handle = super::super::files::CreateFileW(
            path,
            GENERIC_READ,
            FILE_SHARE_READ,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        );
        if handle as isize == -1 {
            let error = std::io::Error::last_os_error();
            tracing::warn!(path = name, %error, "dstorage: opening a file failed");
            return from_win32(&error);
        }
        unsafe { std::fs::File::from_raw_handle(handle) }
    };
    #[cfg(not(windows))]
    let file = {
        let raw_path = match super::super::files::translate(slice) {
            Some(translated) => {
                String::from_utf16_lossy(&translated[..translated.len().saturating_sub(1)])
            }
            None => name.replace('\\', "/"),
        };
        #[cfg(target_os = "linux")]
        let host_path =
            larp_win32_linux::kernel_fs::resolve_case_insensitive(std::path::Path::new(&raw_path));
        #[cfg(not(target_os = "linux"))]
        let host_path = std::path::PathBuf::from(raw_path);
        match std::fs::File::open(&host_path) {
            Ok(file) => file,
            Err(error) => {
                tracing::warn!(
                    path = name,
                    host_path = %host_path.display(),
                    %error,
                    "dstorage: opening a file failed"
                );
                return from_win32(&error);
            }
        }
    };
    tracing::debug!(path = name, iid = iid_text(iid), "dstorage: file opened");
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File { file, id });
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "win64" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

pub(super) extern "win64" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

pub(super) fn staging_override() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("LARP_DSTORAGE_STAGING_MB")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_STAGING_MB"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(16, 512) << 20)
    })
}

/// The title asks for 32 MiB and stops if this fails.
extern "win64" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let effective = staging_override().unwrap_or_else(|| u64::from(size));
    tracing::debug!(requested = size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = effective;
    }
    S_OK
}

pub(super) fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

pub(super) static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);
