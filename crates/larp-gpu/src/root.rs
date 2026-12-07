//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
#[cfg(windows)]
use std::ffi::CStr;
#[cfg(windows)]
use std::sync::OnceLock;

use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid,
};
#[cfg(windows)]
use crate::object::E_NOTIMPL;
use crate::resource::PAGEABLE_IIDS;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    parameter_count: u32,
    parameters: *const c_void,
    sampler_count: u32,
    samplers: *const c_void,
    flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

#[cfg(windows)]
type Serialize =
    unsafe extern "win64" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
#[cfg(windows)]
type SerializeVersioned =
    unsafe extern "win64" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
#[cfg(windows)]
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let dll: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; System32 only.
        let module = unsafe {
            LoadLibraryExW(
                dll.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "root signature: the console's flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
#[cfg(windows)]
pub extern "win64" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
        tracing::warn!("root signatures: no host d3d12.dll to serialize them");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe {
        std::mem::transmute::<usize, Serialize>(address)(
            &without_console_flags(desc),
            version,
            blob,
            error,
        )
    }
}

#[cfg(target_os = "linux")]
pub extern "win64" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    linux_rts0::serialize_desc(&without_console_flags(desc), version, blob, error)
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
#[cfg(windows)]
pub extern "win64" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
        tracing::warn!("root signatures: no host d3d12.dll to serialize them");
        return E_NOTIMPL;
    };
    let desc = VersionedDesc {
        desc: without_console_flags(desc.desc),
        ..desc
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, SerializeVersioned>(address)(&desc, blob, error) }
}

#[cfg(target_os = "linux")]
pub extern "win64" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    linux_rts0::serialize_desc(&without_console_flags(desc.desc), desc.version, blob, error)
}

#[cfg(windows)]
type Deserialize =
    unsafe extern "win64" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
#[cfg(windows)]
pub extern "win64" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if blob.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12CreateRootSignatureDeserializer") else {
        tracing::warn!("root signatures: no host d3d12.dll to deserialize them");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
}

#[cfg(target_os = "linux")]
pub extern "win64" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    linux_rts0::create_deserializer(blob, size, iid, out)
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "win64" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature: created");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(target_os = "linux")]
mod linux_rts0 {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::{Desc, VersionedDesc};
    use crate::object::{E_INVALIDARG, E_NOINTERFACE, HRESULT, Iid, S_OK, guid};

    const VERSION_1_0: u32 = 1;
    const VERSION_1_1: u32 = 2;

    const PARAM_TABLE: u32 = 0;
    const PARAM_CONSTANTS: u32 = 1;
    const PARAM_CBV: u32 = 2;
    const PARAM_SRV: u32 = 3;
    const PARAM_UAV: u32 = 4;

    const IID_IUNKNOWN: Iid = guid(0x00000000, 0x0000, 0x0000, [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
    const IID_ID3DBLOB: Iid = guid(0x8ba5fb08, 0x5195, 0x40e2, [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02]);
    const IID_DESER: Iid = guid(0x34ab647b, 0x3cc8, 0x46ac, [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46]);
    const IID_VERSIONED_DESER: Iid =
        guid(0x7f91ce67, 0x090c, 0x4bb7, [0xb7, 0x8e, 0xed, 0x8f, 0xf2, 0xe3, 0x1d, 0xa0]);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RootParamRaw {
        param_type: u32,
        _pad0: u32,
        data: [u32; 4],
        visibility: u32,
        _pad1: u32,
    }
    const _: () = assert!(size_of::<RootParamRaw>() == 32);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Range10 {
        range_type: u32,
        num_descriptors: u32,
        base_register: u32,
        register_space: u32,
        offset_from_table_start: u32,
    }
    const _: () = assert!(size_of::<Range10>() == 20);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Range11 {
        range_type: u32,
        num_descriptors: u32,
        base_register: u32,
        register_space: u32,
        flags: u32,
        offset_from_table_start: u32,
    }
    const _: () = assert!(size_of::<Range11>() == 24);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StaticSamplerRaw([u32; 13]);
    const _: () = assert!(size_of::<StaticSamplerRaw>() == 52);

    #[repr(C)]
    struct BlobVtbl {
        query: extern "win64" fn(*mut Blob, *const Iid, *mut *mut c_void) -> HRESULT,
        add_ref: extern "win64" fn(*mut Blob) -> u32,
        release: extern "win64" fn(*mut Blob) -> u32,
        get_ptr: extern "win64" fn(*mut Blob) -> *mut c_void,
        get_size: extern "win64" fn(*mut Blob) -> usize,
    }

    #[repr(C)]
    struct Blob {
        vtbl: &'static BlobVtbl,
        refs: AtomicU32,
        data: Vec<u8>,
    }

    extern "win64" fn blob_query(this: *mut Blob, iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let ok = unsafe { iid.as_ref() }.is_some_and(|i| *i == IID_IUNKNOWN || *i == IID_ID3DBLOB);
        if ok {
            blob_add_ref(this);
            unsafe { *out = this.cast() };
            S_OK
        } else {
            unsafe { *out = null_mut() };
            E_NOINTERFACE
        }
    }

    extern "win64" fn blob_add_ref(this: *mut Blob) -> u32 {
        unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    extern "win64" fn blob_release(this: *mut Blob) -> u32 {
        let prev = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev - 1
        }
    }

    extern "win64" fn blob_ptr(this: *mut Blob) -> *mut c_void {
        unsafe { (*this).data.as_mut_ptr().cast() }
    }

    extern "win64" fn blob_size(this: *mut Blob) -> usize {
        unsafe { (*this).data.len() }
    }

    static BLOB_VTBL: BlobVtbl = BlobVtbl {
        query: blob_query,
        add_ref: blob_add_ref,
        release: blob_release,
        get_ptr: blob_ptr,
        get_size: blob_size,
    };

    fn make_blob(data: Vec<u8>) -> *mut c_void {
        Box::into_raw(Box::new(Blob {
            vtbl: &BLOB_VTBL,
            refs: AtomicU32::new(1),
            data,
        }))
        .cast()
    }

    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u32(out: &mut [u8], at: usize, v: u32) {
        out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    pub(super) fn serialize_desc(
        desc: &Desc,
        version: u32,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT {
        if !error.is_null() {
            unsafe { *error = null_mut() };
        }
        if blob.is_null() || (version != VERSION_1_0 && version != VERSION_1_1) {
            return E_INVALIDARG;
        }
        if desc.parameter_count > 0 && desc.parameters.is_null() {
            return E_INVALIDARG;
        }
        if desc.sampler_count > 0 && desc.samplers.is_null() {
            return E_INVALIDARG;
        }
        let params = if desc.parameter_count == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(desc.parameters.cast::<RootParamRaw>(), desc.parameter_count as usize) }
        };
        let samplers = if desc.sampler_count == 0 {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(desc.samplers.cast::<StaticSamplerRaw>(), desc.sampler_count as usize)
            }
        };

        let mut rts0 = Vec::with_capacity(64 + params.len() * 32 + samplers.len() * 52);
        push_u32(&mut rts0, version);
        push_u32(&mut rts0, desc.parameter_count);
        push_u32(&mut rts0, 24);
        push_u32(&mut rts0, desc.sampler_count);
        let sampler_off_pos = rts0.len();
        push_u32(&mut rts0, 0);
        push_u32(&mut rts0, desc.flags);

        let headers_start = rts0.len();
        rts0.resize(headers_start + params.len() * 12, 0);

        for (i, p) in params.iter().enumerate() {
            let payload_off = rts0.len() as u32;
            let hdr = headers_start + i * 12;
            write_u32(&mut rts0, hdr, p.param_type);
            write_u32(&mut rts0, hdr + 4, p.visibility);
            write_u32(&mut rts0, hdr + 8, payload_off);

            match p.param_type {
                PARAM_TABLE => {
                    let num_ranges = p.data[0];
                    let ranges_ptr = (u64::from(p.data[2]) | (u64::from(p.data[3]) << 32)) as usize;
                    if num_ranges > 0 && ranges_ptr == 0 {
                        return E_INVALIDARG;
                    }
                    push_u32(&mut rts0, num_ranges);
                    let ranges_off = (rts0.len() + 4) as u32;
                    push_u32(&mut rts0, ranges_off);
                    if version == VERSION_1_0 {
                        let ranges = if num_ranges == 0 {
                            &[][..]
                        } else {
                            unsafe { std::slice::from_raw_parts(ranges_ptr as *const Range10, num_ranges as usize) }
                        };
                        for r in ranges {
                            push_u32(&mut rts0, r.range_type);
                            push_u32(&mut rts0, r.num_descriptors);
                            push_u32(&mut rts0, r.base_register);
                            push_u32(&mut rts0, r.register_space);
                            push_u32(&mut rts0, r.offset_from_table_start);
                        }
                    } else {
                        let ranges = if num_ranges == 0 {
                            &[][..]
                        } else {
                            unsafe { std::slice::from_raw_parts(ranges_ptr as *const Range11, num_ranges as usize) }
                        };
                        for r in ranges {
                            push_u32(&mut rts0, r.range_type);
                            push_u32(&mut rts0, r.num_descriptors);
                            push_u32(&mut rts0, r.base_register);
                            push_u32(&mut rts0, r.register_space);
                            push_u32(&mut rts0, r.flags);
                            push_u32(&mut rts0, r.offset_from_table_start);
                        }
                    }
                }
                PARAM_CONSTANTS => {
                    push_u32(&mut rts0, p.data[0]);
                    push_u32(&mut rts0, p.data[1]);
                    push_u32(&mut rts0, p.data[2]);
                }
                PARAM_CBV | PARAM_SRV | PARAM_UAV => {
                    push_u32(&mut rts0, p.data[0]);
                    push_u32(&mut rts0, p.data[1]);
                    if version == VERSION_1_1 {
                        push_u32(&mut rts0, p.data[2]);
                    }
                }
                _ => return E_INVALIDARG,
            }
        }

        let sampler_off = rts0.len() as u32;
        write_u32(&mut rts0, sampler_off_pos, sampler_off);
        for s in samplers {
            for word in s.0 {
                push_u32(&mut rts0, word);
            }
        }

        let total_size = (32 + 4 + 8 + rts0.len()) as u32;
        let mut dxbc = Vec::with_capacity(total_size as usize);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        push_u32(&mut dxbc, 1);
        push_u32(&mut dxbc, total_size);
        push_u32(&mut dxbc, 1);
        push_u32(&mut dxbc, 36);
        dxbc.extend_from_slice(b"RTS0");
        push_u32(&mut dxbc, rts0.len() as u32);
        dxbc.extend_from_slice(&rts0);

        unsafe { *blob = make_blob(dxbc) };
        S_OK
    }

    fn read_u32(bytes: &[u8], off: usize) -> Option<u32> {
        let slice = bytes.get(off..off + 4)?;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn find_rts0(blob: &[u8]) -> Option<&[u8]> {
        if blob.len() >= 32 && &blob[..4] == b"DXBC" {
            let count = read_u32(blob, 28)? as usize;
            for i in 0..count {
                let off = read_u32(blob, 32 + i * 4)? as usize;
                let tag = blob.get(off..off + 4)?;
                let len = read_u32(blob, off + 4)? as usize;
                if tag == b"RTS0" {
                    return blob.get(off + 8..off + 8 + len);
                }
            }
            None
        } else if blob.len() >= 24 {
            Some(blob)
        } else {
            None
        }
    }

    #[repr(C)]
    struct DeserVtbl {
        query: extern "win64" fn(*mut Deserializer, *const Iid, *mut *mut c_void) -> HRESULT,
        add_ref: extern "win64" fn(*mut Deserializer) -> u32,
        release: extern "win64" fn(*mut Deserializer) -> u32,
        get_desc: extern "win64" fn(*mut Deserializer) -> *const Desc,
    }

    #[repr(C)]
    struct VersionedDeserVtbl {
        query: extern "win64" fn(*mut Deserializer, *const Iid, *mut *mut c_void) -> HRESULT,
        add_ref: extern "win64" fn(*mut Deserializer) -> u32,
        release: extern "win64" fn(*mut Deserializer) -> u32,
        get_at_version: extern "win64" fn(*mut Deserializer, u32, *mut *const VersionedDesc) -> HRESULT,
        get_unconverted: extern "win64" fn(*mut Deserializer) -> *const VersionedDesc,
    }

    #[repr(C)]
    struct Deserializer {
        vtbl: *const c_void,
        refs: AtomicU32,
        versioned_iface: bool,
        desc_1_0: Desc,
        vdesc_1_0: VersionedDesc,
        vdesc_1_1: VersionedDesc,
        orig_version: u32,
        _params_1_0: Vec<RootParamRaw>,
        _params_1_1: Vec<RootParamRaw>,
        _ranges_1_0: Vec<Vec<Range10>>,
        _ranges_1_1: Vec<Vec<Range11>>,
        _samplers: Vec<StaticSamplerRaw>,
    }

    extern "win64" fn deser_query(this: *mut Deserializer, iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let d = unsafe { &*this };
        let expected = if d.versioned_iface { IID_VERSIONED_DESER } else { IID_DESER };
        let ok = unsafe { iid.as_ref() }.is_some_and(|i| *i == IID_IUNKNOWN || *i == expected);
        if ok {
            deser_add_ref(this);
            unsafe { *out = this.cast() };
            S_OK
        } else {
            unsafe { *out = null_mut() };
            E_NOINTERFACE
        }
    }

    extern "win64" fn deser_add_ref(this: *mut Deserializer) -> u32 {
        unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    extern "win64" fn deser_release(this: *mut Deserializer) -> u32 {
        let prev = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev - 1
        }
    }

    extern "win64" fn deser_get_desc(this: *mut Deserializer) -> *const Desc {
        unsafe { &(*this).desc_1_0 }
    }

    extern "win64" fn deser_get_at_version(
        this: *mut Deserializer,
        version: u32,
        out: *mut *const VersionedDesc,
    ) -> HRESULT {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let d = unsafe { &*this };
        match version {
            VERSION_1_0 => {
                unsafe { *out = &d.vdesc_1_0 };
                S_OK
            }
            VERSION_1_1 => {
                unsafe { *out = &d.vdesc_1_1 };
                S_OK
            }
            _ => E_INVALIDARG,
        }
    }

    extern "win64" fn deser_get_unconverted(this: *mut Deserializer) -> *const VersionedDesc {
        let d = unsafe { &*this };
        if d.orig_version == VERSION_1_1 {
            &d.vdesc_1_1
        } else {
            &d.vdesc_1_0
        }
    }

    static DESER_VTBL: DeserVtbl = DeserVtbl {
        query: deser_query,
        add_ref: deser_add_ref,
        release: deser_release,
        get_desc: deser_get_desc,
    };

    static VERSIONED_DESER_VTBL: VersionedDeserVtbl = VersionedDeserVtbl {
        query: deser_query,
        add_ref: deser_add_ref,
        release: deser_release,
        get_at_version: deser_get_at_version,
        get_unconverted: deser_get_unconverted,
    };

    pub(super) fn create_deserializer(
        blob: *const u8,
        size: usize,
        iid: *const Iid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if blob.is_null() || out.is_null() || size < 24 {
            return E_INVALIDARG;
        }
        let versioned_iface = match unsafe { iid.as_ref() } {
            Some(i) if *i == IID_DESER => false,
            Some(i) if *i == IID_VERSIONED_DESER => true,
            _ => {
                unsafe { *out = null_mut() };
                return E_NOINTERFACE;
            }
        };
        let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
        let Some(rts0) = find_rts0(bytes) else {
            return E_INVALIDARG;
        };
        let Some(version) = read_u32(rts0, 0) else {
            return E_INVALIDARG;
        };
        if version != VERSION_1_0 && version != VERSION_1_1 {
            return E_INVALIDARG;
        }
        let (Some(num_params), Some(params_off), Some(num_samplers), Some(samplers_off), Some(flags)) = (
            read_u32(rts0, 4),
            read_u32(rts0, 8),
            read_u32(rts0, 12),
            read_u32(rts0, 16),
            read_u32(rts0, 20),
        ) else {
            return E_INVALIDARG;
        };

        let mut params_1_0 = Vec::with_capacity(num_params as usize);
        let mut params_1_1 = Vec::with_capacity(num_params as usize);
        let mut ranges_1_0: Vec<Vec<Range10>> = Vec::new();
        let mut ranges_1_1: Vec<Vec<Range11>> = Vec::new();

        for i in 0..num_params as usize {
            let hdr = params_off as usize + i * 12;
            let (Some(param_type), Some(visibility), Some(payload_off)) =
                (read_u32(rts0, hdr), read_u32(rts0, hdr + 4), read_u32(rts0, hdr + 8))
            else {
                return E_INVALIDARG;
            };
            let p_off = payload_off as usize;
            let (data_1_0, data_1_1) = match param_type {
                PARAM_TABLE => {
                    let (Some(num_ranges), Some(ranges_off)) = (read_u32(rts0, p_off), read_u32(rts0, p_off + 4))
                    else {
                        return E_INVALIDARG;
                    };
                    let mut r10 = Vec::with_capacity(num_ranges as usize);
                    let mut r11 = Vec::with_capacity(num_ranges as usize);
                    let stride = if version == VERSION_1_0 { 20 } else { 24 };
                    for j in 0..num_ranges as usize {
                        let ro = ranges_off as usize + j * stride;
                        let (Some(rt), Some(nd), Some(br), Some(rs)) =
                            (read_u32(rts0, ro), read_u32(rts0, ro + 4), read_u32(rts0, ro + 8), read_u32(rts0, ro + 12))
                        else {
                            return E_INVALIDARG;
                        };
                        let (rflags, roff) = if version == VERSION_1_0 {
                            let Some(o) = read_u32(rts0, ro + 16) else {
                                return E_INVALIDARG;
                            };
                            (0u32, o)
                        } else {
                            let (Some(f), Some(o)) = (read_u32(rts0, ro + 16), read_u32(rts0, ro + 20)) else {
                                return E_INVALIDARG;
                            };
                            (f, o)
                        };
                        r10.push(Range10 {
                            range_type: rt,
                            num_descriptors: nd,
                            base_register: br,
                            register_space: rs,
                            offset_from_table_start: roff,
                        });
                        r11.push(Range11 {
                            range_type: rt,
                            num_descriptors: nd,
                            base_register: br,
                            register_space: rs,
                            flags: rflags,
                            offset_from_table_start: roff,
                        });
                    }
                    let ptr10 = if r10.is_empty() { 0usize } else { r10.as_ptr() as usize };
                    let ptr11 = if r11.is_empty() { 0usize } else { r11.as_ptr() as usize };
                    ranges_1_0.push(r10);
                    ranges_1_1.push(r11);
                    (
                        [num_ranges, 0, ptr10 as u32, (ptr10 as u64 >> 32) as u32],
                        [num_ranges, 0, ptr11 as u32, (ptr11 as u64 >> 32) as u32],
                    )
                }
                PARAM_CONSTANTS => {
                    let (Some(sr), Some(sp), Some(nv)) =
                        (read_u32(rts0, p_off), read_u32(rts0, p_off + 4), read_u32(rts0, p_off + 8))
                    else {
                        return E_INVALIDARG;
                    };
                    ([sr, sp, nv, 0], [sr, sp, nv, 0])
                }
                PARAM_CBV | PARAM_SRV | PARAM_UAV => {
                    let (Some(sr), Some(sp)) = (read_u32(rts0, p_off), read_u32(rts0, p_off + 4)) else {
                        return E_INVALIDARG;
                    };
                    let dflags = if version == VERSION_1_1 {
                        let Some(f) = read_u32(rts0, p_off + 8) else {
                            return E_INVALIDARG;
                        };
                        f
                    } else {
                        0
                    };
                    ([sr, sp, 0, 0], [sr, sp, dflags, 0])
                }
                _ => return E_INVALIDARG,
            };
            params_1_0.push(RootParamRaw {
                param_type,
                _pad0: 0,
                data: data_1_0,
                visibility,
                _pad1: 0,
            });
            params_1_1.push(RootParamRaw {
                param_type,
                _pad0: 0,
                data: data_1_1,
                visibility,
                _pad1: 0,
            });
        }

        let mut samplers = Vec::with_capacity(num_samplers as usize);
        for i in 0..num_samplers as usize {
            let so = samplers_off as usize + i * 52;
            let mut words = [0u32; 13];
            for (k, slot) in words.iter_mut().enumerate() {
                let Some(w) = read_u32(rts0, so + k * 4) else {
                    return E_INVALIDARG;
                };
                *slot = w;
            }
            samplers.push(StaticSamplerRaw(words));
        }

        let samplers_ptr = if samplers.is_empty() { null() } else { samplers.as_ptr().cast() };
        let desc_1_0 = Desc {
            parameter_count: num_params,
            parameters: if params_1_0.is_empty() { null() } else { params_1_0.as_ptr().cast() },
            sampler_count: num_samplers,
            samplers: samplers_ptr,
            flags,
        };
        let desc_1_1 = Desc {
            parameter_count: num_params,
            parameters: if params_1_1.is_empty() { null() } else { params_1_1.as_ptr().cast() },
            sampler_count: num_samplers,
            samplers: samplers_ptr,
            flags,
        };
        let vtbl = if versioned_iface {
            (&raw const VERSIONED_DESER_VTBL).cast()
        } else {
            (&raw const DESER_VTBL).cast()
        };
        let deser = Box::new(Deserializer {
            vtbl,
            refs: AtomicU32::new(1),
            versioned_iface,
            desc_1_0,
            vdesc_1_0: VersionedDesc {
                version: VERSION_1_0,
                desc: desc_1_0,
            },
            vdesc_1_1: VersionedDesc {
                version: VERSION_1_1,
                desc: desc_1_1,
            },
            orig_version: version,
            _params_1_0: params_1_0,
            _params_1_1: params_1_1,
            _ranges_1_0: ranges_1_0,
            _ranges_1_1: ranges_1_1,
            _samplers: samplers,
        });
        unsafe { *out = Box::into_raw(deser).cast() };
        S_OK
    }
}
