use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::{File, Metadata, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use larp_loader::linux::teb::set_last_error;

use crate::handles::{self, INVALID_HANDLE_VALUE};

const WIN_EPOCH_DIFF_SECS: i64 = 11_644_473_600;
const TICKS_PER_SEC: i64 = 10_000_000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_SHARING_VIOLATION: u32 = 32;
const ERROR_HANDLE_EOF: u32 = 38;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_BROKEN_PIPE: u32 = 109;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_DIR_NOT_EMPTY: u32 = 145;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_MORE_DATA: u32 = 234;

const GENERIC_WRITE: u32 = 0x4000_0000;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_ALL: u32 = 0x1000_0000;
const FILE_APPEND_DATA: u32 = 0x0000_0004;
const FILE_WRITE_DATA: u32 = 0x0000_0002;
const FILE_READ_DATA: u32 = 0x0000_0001;

const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;

const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
const FILE_ATTRIBUTE_HIDDEN: u32 = 0x0000_0002;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x0000_0020;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;

const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

const FILE_BEGIN: u32 = 0;
const FILE_CURRENT: u32 = 1;
const FILE_END: u32 = 2;

const FILE_TYPE_UNKNOWN: u32 = 0x0000;
const FILE_TYPE_DISK: u32 = 0x0001;
const FILE_TYPE_CHAR: u32 = 0x0002;
const FILE_TYPE_PIPE: u32 = 0x0003;

const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
const STD_ERROR_HANDLE: u32 = (-12i32) as u32;

const STDIN_SENTINEL: usize = 0x10;
const STDOUT_SENTINEL: usize = 0x14;
const STDERR_SENTINEL: usize = 0x18;

const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FileTime {
    pub low_date_time: u32,
    pub high_date_time: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FileAttributeData {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    file_size_high: u32,
    file_size_low: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FindDataW {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u16; 260],
    alternate_file_name: [u16; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FindDataA {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u8; 260],
    alternate_file_name: [u8; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: *mut c_void,
}

#[repr(C)]
struct CreateFile2ExtendedParameters {
    size: u32,
    file_attributes: u32,
    file_flags: u32,
    security_qos_flags: u32,
    security_attributes: *mut c_void,
    template_file: *mut c_void,
}

struct FileObject {
    file: File,
    path: PathBuf,
    is_dir: bool,
    is_pipe: bool,
    delete_on_close: bool,
}

impl Drop for FileObject {
    fn drop(&mut self) {
        if self.delete_on_close && !self.path.as_os_str().is_empty() {
            let _ = if self.is_dir {
                std::fs::remove_dir(&self.path)
            } else {
                std::fs::remove_file(&self.path)
            };
        }
    }
}

pub(crate) fn dup_file_fd_and_size(handle: usize) -> Option<(libc::c_int, u64)> {
    let arc = handles::get_custom::<Mutex<FileObject>>(handle)?;
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let size = obj.file.metadata().ok()?.len();
    let dup = unsafe { libc::fcntl(obj.file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if dup < 0 {
        return None;
    }
    Some((dup, size))
}

struct FindEntry {
    name: String,
    meta: Metadata,
}

struct FindState {
    entries: Vec<FindEntry>,
    index: usize,
}

pub fn unix_to_filetime(secs: i64, nanos: i64) -> FileTime {
    let total = (secs.saturating_add(WIN_EPOCH_DIFF_SECS) as i128)
        .saturating_mul(TICKS_PER_SEC as i128)
        .saturating_add((nanos / 100) as i128);
    let ticks = total.max(0) as u64;
    FileTime {
        low_date_time: ticks as u32,
        high_date_time: (ticks >> 32) as u32,
    }
}

pub fn filetime_to_u64(ft: FileTime) -> u64 {
    ((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)
}

pub fn u64_to_filetime(ticks: u64) -> FileTime {
    FileTime {
        low_date_time: ticks as u32,
        high_date_time: (ticks >> 32) as u32,
    }
}

pub fn filetime_to_unix(ft: FileTime) -> (i64, i64) {
    let ticks = filetime_to_u64(ft) as i128;
    let unix_ticks = ticks - (WIN_EPOCH_DIFF_SECS as i128) * (TICKS_PER_SEC as i128);
    let secs = unix_ticks.div_euclid(TICKS_PER_SEC as i128) as i64;
    let rem = unix_ticks.rem_euclid(TICKS_PER_SEC as i128) as i64;
    (secs, rem * 100)
}

fn local_tz_offset_secs() -> i64 {
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            0
        } else {
            tm.tm_gmtoff
        }
    }
}

pub fn io_err_to_win32(err: &std::io::Error) -> u32 {
    match err.raw_os_error() {
        Some(libc::ENOENT) => ERROR_FILE_NOT_FOUND,
        Some(libc::ENOTDIR) => ERROR_PATH_NOT_FOUND,
        Some(libc::EACCES | libc::EPERM | libc::EROFS) => ERROR_ACCESS_DENIED,
        Some(libc::EEXIST) => ERROR_ALREADY_EXISTS,
        Some(libc::EINVAL) => ERROR_INVALID_PARAMETER,
        Some(libc::ENOTEMPTY) => ERROR_DIR_NOT_EMPTY,
        Some(libc::EPIPE) => ERROR_BROKEN_PIPE,
        Some(libc::EBADF) => ERROR_INVALID_HANDLE,
        Some(libc::ETXTBSY) => ERROR_SHARING_VIOLATION,
        _ => match err.kind() {
            std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
            std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
            std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
            std::io::ErrorKind::InvalidInput => ERROR_INVALID_PARAMETER,
            std::io::ErrorKind::BrokenPipe => ERROR_BROKEN_PIPE,
            _ => ERROR_ACCESS_DENIED,
        },
    }
}

fn set_io_err(err: &std::io::Error) {
    set_last_error(io_err_to_win32(err));
}

unsafe fn utf16_to_string(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        Some(String::from_utf16_lossy(slice))
    }
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}

fn normalize_raw_path(raw: &str) -> PathBuf {
    let mut s = raw.replace('\\', "/");
    if let Some(rest) = s.strip_prefix("//?/UNC/") {
        s = format!("//{rest}");
    } else if let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_owned();
    } else if let Some(rest) = s.strip_prefix("/??/") {
        s = rest.to_owned();
    }
    if s.len() >= 2 && s.as_bytes()[1] == b':' && s.as_bytes()[0].is_ascii_alphabetic() {
        let rest = &s[2..];
        if rest.is_empty() {
            s = "/".to_owned();
        } else if rest.starts_with('/') {
            s = rest.to_owned();
        } else {
            s = format!("/{rest}");
        }
    }
    PathBuf::from(s)
}

pub fn resolve_case_insensitive(path: &Path) -> PathBuf {
    if path.exists() {
        return path.to_path_buf();
    }
    let mut current = PathBuf::new();
    let mut components = path.components().peekable();
    while let Some(comp) = components.next() {
        match comp {
            Component::RootDir => current.push("/"),
            Component::CurDir => {
                if current.as_os_str().is_empty() {
                    current.push(".");
                }
            }
            Component::ParentDir => current.push(".."),
            Component::Prefix(p) => current.push(p.as_os_str()),
            Component::Normal(part) => {
                let candidate = current.join(part);
                if candidate.exists() {
                    current = candidate;
                    continue;
                }
                let dir_to_read = if current.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    current.as_path()
                };
                let target_lower = part.to_string_lossy().to_ascii_lowercase();
                let mut matched = None;
                if let Ok(rd) = std::fs::read_dir(dir_to_read) {
                    for entry in rd.flatten() {
                        if entry.file_name().to_string_lossy().to_ascii_lowercase() == target_lower
                        {
                            matched = Some(entry.path());
                            break;
                        }
                    }
                }
                if let Some(found) = matched {
                    current = found;
                } else {
                    current = candidate;
                    for rem in components {
                        current.push(rem.as_os_str());
                    }
                    break;
                }
            }
        }
    }
    current
}

fn resolve_path_for_open(raw: &str, must_exist: bool) -> PathBuf {
    let norm = normalize_raw_path(raw);
    if norm.exists() {
        return norm;
    }
    if must_exist {
        return resolve_case_insensitive(&norm);
    }
    if let (Some(parent), Some(name)) = (norm.parent(), norm.file_name()) {
        let resolved_parent = if parent.as_os_str().is_empty() {
            PathBuf::new()
        } else {
            resolve_case_insensitive(parent)
        };
        let exact = resolved_parent.join(name);
        if exact.exists() {
            return exact;
        }
        let target_lower = name.to_string_lossy().to_ascii_lowercase();
        if let Ok(rd) = std::fs::read_dir(if resolved_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            resolved_parent.as_path()
        }) {
            for entry in rd.flatten() {
                if entry.file_name().to_string_lossy().to_ascii_lowercase() == target_lower {
                    return entry.path();
                }
            }
        }
        exact
    } else {
        norm
    }
}

fn meta_to_attributes(meta: &Metadata, name: Option<&str>) -> u32 {
    let mut attrs = 0u32;
    if meta.is_dir() {
        attrs |= FILE_ATTRIBUTE_DIRECTORY;
    } else {
        attrs |= FILE_ATTRIBUTE_ARCHIVE;
    }
    if meta.permissions().readonly() {
        attrs |= FILE_ATTRIBUTE_READONLY;
    }
    if let Some(n) = name {
        if n.starts_with('.') && n != "." && n != ".." {
            attrs |= FILE_ATTRIBUTE_HIDDEN;
        }
    }
    if attrs == 0 {
        FILE_ATTRIBUTE_NORMAL
    } else {
        attrs
    }
}

fn meta_times(meta: &Metadata) -> (FileTime, FileTime, FileTime) {
    let atime = unix_to_filetime(meta.atime(), meta.atime_nsec());
    let mtime = unix_to_filetime(meta.mtime(), meta.mtime_nsec());
    let ctime = unix_to_filetime(meta.ctime(), meta.ctime_nsec());
    (ctime, atime, mtime)
}

fn win_glob_match(pattern: &str, name: &str) -> bool {
    if pattern == "*" || pattern == "*.*" {
        return true;
    }
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let s: Vec<char> = name.to_ascii_lowercase().chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_p, mut star_s) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_s = si;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_s += 1;
            si = star_s;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn write_utf16_fixed<const N: usize>(dst: &mut [u16; N], s: &str) {
    dst.fill(0);
    for (slot, unit) in dst.iter_mut().take(N - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
}

fn write_ascii_fixed<const N: usize>(dst: &mut [u8; N], s: &str) {
    dst.fill(0);
    for (slot, &b) in dst.iter_mut().take(N - 1).zip(s.as_bytes()) {
        *slot = b;
    }
}

fn fill_find_data_w(entry: &FindEntry, out: &mut Win32FindDataW) {
    let (ctime, atime, mtime) = meta_times(&entry.meta);
    let size = if entry.meta.is_dir() {
        0
    } else {
        entry.meta.len()
    };
    out.file_attributes = meta_to_attributes(&entry.meta, Some(&entry.name));
    out.creation_time = ctime;
    out.last_access_time = atime;
    out.last_write_time = mtime;
    out.file_size_high = (size >> 32) as u32;
    out.file_size_low = size as u32;
    out.reserved0 = 0;
    out.reserved1 = 0;
    write_utf16_fixed(&mut out.file_name, &entry.name);
    out.alternate_file_name.fill(0);
}

fn fill_find_data_a(entry: &FindEntry, out: &mut Win32FindDataA) {
    let (ctime, atime, mtime) = meta_times(&entry.meta);
    let size = if entry.meta.is_dir() {
        0
    } else {
        entry.meta.len()
    };
    out.file_attributes = meta_to_attributes(&entry.meta, Some(&entry.name));
    out.creation_time = ctime;
    out.last_access_time = atime;
    out.last_write_time = mtime;
    out.file_size_high = (size >> 32) as u32;
    out.file_size_low = size as u32;
    out.reserved0 = 0;
    out.reserved1 = 0;
    write_ascii_fixed(&mut out.file_name, &entry.name);
    out.alternate_file_name.fill(0);
}

fn create_file_impl(
    raw_path: &str,
    desired_access: u32,
    creation_disposition: u32,
    flags_and_attributes: u32,
) -> *mut c_void {
    let must_exist = matches!(creation_disposition, OPEN_EXISTING | TRUNCATE_EXISTING);
    let path = resolve_path_for_open(raw_path, must_exist);
    let already_exists = path.exists();

    if already_exists && path.is_dir() {
        match File::open(&path) {
            Ok(file) => {
                set_last_error(ERROR_SUCCESS);
                return handles::insert_custom(Arc::new(Mutex::new(FileObject {
                    file,
                    path,
                    is_dir: true,
                    is_pipe: false,
                    delete_on_close: (flags_and_attributes & FILE_FLAG_DELETE_ON_CLOSE) != 0,
                }))) as *mut c_void;
            }
            Err(e) => {
                set_io_err(&e);
                return INVALID_HANDLE_VALUE as *mut c_void;
            }
        }
    }

    let want_write =
        (desired_access & (GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA | FILE_APPEND_DATA)) != 0;
    let want_read =
        (desired_access & (GENERIC_READ | GENERIC_ALL | FILE_READ_DATA)) != 0 || !want_write;
    let want_append = (desired_access & FILE_APPEND_DATA) != 0
        && (desired_access & (GENERIC_WRITE | FILE_WRITE_DATA)) == 0;

    let mut opts = OpenOptions::new();
    opts.read(want_read);
    if want_append {
        opts.append(true);
    } else if want_write {
        opts.write(true);
    }

    match creation_disposition {
        CREATE_NEW => {
            opts.write(true).create_new(true);
        }
        CREATE_ALWAYS => {
            opts.write(true).create(true).truncate(true);
        }
        OPEN_EXISTING => {}
        OPEN_ALWAYS => {
            opts.create(true);
            if !want_write {
                opts.write(true);
            }
        }
        TRUNCATE_EXISTING => {
            if !already_exists {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_HANDLE_VALUE as *mut c_void;
            }
            opts.write(true).truncate(true);
        }
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE as *mut c_void;
        }
    }

    match opts.open(&path) {
        Ok(file) => {
            let err =
                if already_exists && matches!(creation_disposition, CREATE_ALWAYS | OPEN_ALWAYS) {
                    ERROR_ALREADY_EXISTS
                } else {
                    ERROR_SUCCESS
                };
            set_last_error(err);
            handles::insert_custom(Arc::new(Mutex::new(FileObject {
                file,
                path,
                is_dir: false,
                is_pipe: false,
                delete_on_close: (flags_and_attributes & FILE_FLAG_DELETE_ON_CLOSE) != 0,
            }))) as *mut c_void
        }
        Err(e) => {
            set_io_err(&e);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

fn find_first_impl(raw_pattern: &str) -> Result<FindState, u32> {
    let norm = normalize_raw_path(raw_pattern);
    let (dir_part, glob) = match (norm.parent(), norm.file_name()) {
        (Some(p), Some(f)) => (
            if p.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                resolve_case_insensitive(p)
            },
            f.to_string_lossy().into_owned(),
        ),
        _ => (PathBuf::from("."), "*".to_owned()),
    };

    let rd = std::fs::read_dir(&dir_part).map_err(|e| io_err_to_win32(&e))?;
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        if win_glob_match(&glob, &name) {
            if let Ok(meta) = item.metadata() {
                entries.push(FindEntry { name, meta });
            }
        }
    }
    if entries.is_empty() {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(FindState { entries, index: 0 })
}

fn std_fd_for_handle(h: *mut c_void) -> Option<i32> {
    match h as usize {
        STDIN_SENTINEL => Some(libc::STDIN_FILENO),
        STDOUT_SENTINEL => Some(libc::STDOUT_FILENO),
        STDERR_SENTINEL => Some(libc::STDERR_FILENO),
        _ => None,
    }
}

unsafe extern "win64" fn create_file_w(
    file_name: *const u16,
    desired_access: u32,
    _share_mode: u32,
    _security_attributes: *const c_void,
    creation_disposition: u32,
    flags_and_attributes: u32,
    _template_file: *mut c_void,
) -> *mut c_void {
    let Some(path) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    create_file_impl(
        &path,
        desired_access,
        creation_disposition,
        flags_and_attributes,
    )
}

unsafe extern "win64" fn create_file_a(
    file_name: *const c_char,
    desired_access: u32,
    _share_mode: u32,
    _security_attributes: *const c_void,
    creation_disposition: u32,
    flags_and_attributes: u32,
    _template_file: *mut c_void,
) -> *mut c_void {
    let Some(path) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    create_file_impl(
        &path,
        desired_access,
        creation_disposition,
        flags_and_attributes,
    )
}

unsafe extern "win64" fn create_file2(
    file_name: *const u16,
    desired_access: u32,
    _share_mode: u32,
    creation_disposition: u32,
    extended_params: *const CreateFile2ExtendedParameters,
) -> *mut c_void {
    let Some(path) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    let flags = if extended_params.is_null() {
        0
    } else {
        unsafe { (*extended_params).file_attributes | (*extended_params).file_flags }
    };
    create_file_impl(&path, desired_access, creation_disposition, flags)
}

unsafe extern "win64" fn read_file(
    handle: *mut c_void,
    buffer: *mut u8,
    bytes_to_read: u32,
    bytes_read: *mut u32,
    overlapped: *mut Overlapped,
) -> i32 {
    if !bytes_read.is_null() {
        unsafe { *bytes_read = 0 };
    }
    if buffer.is_null() && bytes_to_read > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let buf = if bytes_to_read == 0 {
        &mut [][..]
    } else {
        unsafe { std::slice::from_raw_parts_mut(buffer, bytes_to_read as usize) }
    };

    if let Some(fd) = std_fd_for_handle(handle) {
        let rc = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if rc < 0 {
            set_io_err(&std::io::Error::last_os_error());
            return 0;
        }
        if !bytes_read.is_null() {
            unsafe { *bytes_read = rc as u32 };
        }
        return 1;
    }

    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut total = 0usize;
    let mut io_err: Option<std::io::Error> = None;
    let base_off = if !overlapped.is_null() {
        Some(unsafe { (((*overlapped).offset_high as u64) << 32) | ((*overlapped).offset as u64) })
    } else {
        None
    };
    while total < buf.len() {
        let res = if let Some(off) = base_off {
            obj.file.read_at(&mut buf[total..], off + total as u64)
        } else {
            obj.file.read(&mut buf[total..])
        };
        match res {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                if obj.is_pipe {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                io_err = Some(e);
                break;
            }
        }
    }
    let signal_ovl = |status: usize, transferred: usize| {
        if !overlapped.is_null() {
            unsafe {
                (*overlapped).internal = status;
                (*overlapped).internal_high = transferred;
                if !(*overlapped).h_event.is_null() {
                    let ev = ((*overlapped).h_event as usize) & !1;
                    if let Some(entry) = handles::get_wait(ev) {
                        let _ = handles::set_event_entry(&entry);
                    }
                }
            }
        }
    };
    if let Some(e) = io_err {
        if total == 0 {
            signal_ovl(0xC000_0001, 0);
            set_io_err(&e);
            return 0;
        }
    }
    if !bytes_read.is_null() {
        unsafe { *bytes_read = total as u32 };
    }
    if total == 0 && bytes_to_read > 0 && !overlapped.is_null() {
        signal_ovl(0xC000_0011, 0);
        set_last_error(ERROR_HANDLE_EOF);
        return 0;
    }
    signal_ovl(0, total);
    1
}

unsafe extern "win64" fn write_file(
    handle: *mut c_void,
    buffer: *const u8,
    bytes_to_write: u32,
    bytes_written: *mut u32,
    overlapped: *mut Overlapped,
) -> i32 {
    if !bytes_written.is_null() {
        unsafe { *bytes_written = 0 };
    }
    if buffer.is_null() && bytes_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let buf = if bytes_to_write == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(buffer, bytes_to_write as usize) }
    };

    if let Some(fd) = std_fd_for_handle(handle) {
        let rc = unsafe { libc::write(fd, buf.as_ptr().cast(), buf.len()) };
        if rc < 0 {
            set_io_err(&std::io::Error::last_os_error());
            return 0;
        }
        if !bytes_written.is_null() {
            unsafe { *bytes_written = rc as u32 };
        }
        return 1;
    }

    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut total = 0usize;
    let mut io_err: Option<std::io::Error> = None;
    let base_off = if !overlapped.is_null() {
        Some(unsafe { (((*overlapped).offset_high as u64) << 32) | ((*overlapped).offset as u64) })
    } else {
        None
    };
    while total < buf.len() {
        let res = if let Some(off) = base_off {
            obj.file.write_at(&buf[total..], off + total as u64)
        } else {
            obj.file.write(&buf[total..])
        };
        match res {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                io_err = Some(e);
                break;
            }
        }
    }
    let signal_ovl = |status: usize, transferred: usize| {
        if !overlapped.is_null() {
            unsafe {
                (*overlapped).internal = status;
                (*overlapped).internal_high = transferred;
                if !(*overlapped).h_event.is_null() {
                    let ev = ((*overlapped).h_event as usize) & !1;
                    if let Some(entry) = handles::get_wait(ev) {
                        let _ = handles::set_event_entry(&entry);
                    }
                }
            }
        }
    };
    if let Some(e) = io_err {
        signal_ovl(0xC000_0001, total);
        set_io_err(&e);
        return 0;
    }
    if !bytes_written.is_null() {
        unsafe { *bytes_written = total as u32 };
    }
    signal_ovl(0, total);
    1
}

unsafe extern "win64" fn set_file_pointer(
    handle: *mut c_void,
    distance_to_move: i32,
    distance_to_move_high: *mut i32,
    move_method: u32,
) -> u32 {
    let dist = if distance_to_move_high.is_null() {
        distance_to_move as i64
    } else {
        let hi = unsafe { *distance_to_move_high } as i64;
        (hi << 32) | (distance_to_move as u32 as i64)
    };
    let mut new_pos = 0i64;
    let ok = unsafe { set_file_pointer_ex(handle, dist, &mut new_pos, move_method) };
    if ok == 0 {
        return 0xFFFF_FFFF;
    }
    if !distance_to_move_high.is_null() {
        unsafe { *distance_to_move_high = (new_pos >> 32) as i32 };
    }
    set_last_error(ERROR_SUCCESS);
    new_pos as u32
}

unsafe extern "win64" fn set_file_pointer_ex(
    handle: *mut c_void,
    distance_to_move: i64,
    new_file_pointer: *mut i64,
    move_method: u32,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let seek = match move_method {
        FILE_BEGIN => {
            if distance_to_move < 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            SeekFrom::Start(distance_to_move as u64)
        }
        FILE_CURRENT => SeekFrom::Current(distance_to_move),
        FILE_END => SeekFrom::End(distance_to_move),
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.seek(seek) {
        Ok(pos) => {
            if !new_file_pointer.is_null() {
                unsafe { *new_file_pointer = pos as i64 };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn get_file_size(handle: *mut c_void, file_size_high: *mut u32) -> u32 {
    let mut size = 0i64;
    if unsafe { get_file_size_ex(handle, &mut size) } == 0 {
        return 0xFFFF_FFFF;
    }
    if !file_size_high.is_null() {
        unsafe { *file_size_high = ((size as u64) >> 32) as u32 };
    }
    set_last_error(ERROR_SUCCESS);
    size as u32
}

unsafe extern "win64" fn get_file_size_ex(handle: *mut c_void, file_size: *mut i64) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(meta) => {
            if !file_size.is_null() {
                unsafe { *file_size = meta.len() as i64 };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn get_file_time(
    handle: *mut c_void,
    creation_time: *mut FileTime,
    last_access_time: *mut FileTime,
    last_write_time: *mut FileTime,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(meta) => {
            let (ct, at, mt) = meta_times(&meta);
            unsafe {
                if !creation_time.is_null() {
                    *creation_time = ct;
                }
                if !last_access_time.is_null() {
                    *last_access_time = at;
                }
                if !last_write_time.is_null() {
                    *last_write_time = mt;
                }
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn set_file_time(
    handle: *mut c_void,
    _creation_time: *const FileTime,
    last_access_time: *const FileTime,
    last_write_time: *const FileTime,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let to_ts = |ptr: *const FileTime| -> libc::timespec {
        if ptr.is_null() {
            return libc::timespec {
                tv_sec: 0,
                tv_nsec: libc::UTIME_OMIT,
            };
        }
        let ft = unsafe { *ptr };
        if ft.low_date_time == 0 && ft.high_date_time == 0 {
            return libc::timespec {
                tv_sec: 0,
                tv_nsec: libc::UTIME_OMIT,
            };
        }
        let (sec, nsec) = filetime_to_unix(ft);
        libc::timespec {
            tv_sec: sec,
            tv_nsec: nsec,
        }
    };
    let times = [to_ts(last_access_time), to_ts(last_write_time)];
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let rc = unsafe { libc::futimens(obj.file.as_raw_fd(), times.as_ptr()) };
    if rc == 0 {
        1
    } else {
        set_io_err(&std::io::Error::last_os_error());
        0
    }
}

unsafe extern "win64" fn file_time_to_local_file_time(
    file_time: *const FileTime,
    local_file_time: *mut FileTime,
) -> i32 {
    if file_time.is_null() || local_file_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ticks = filetime_to_u64(unsafe { *file_time }) as i128;
    let delta = (local_tz_offset_secs() as i128) * (TICKS_PER_SEC as i128);
    unsafe { *local_file_time = u64_to_filetime((ticks + delta).max(0) as u64) };
    1
}

unsafe extern "win64" fn local_file_time_to_file_time(
    local_file_time: *const FileTime,
    file_time: *mut FileTime,
) -> i32 {
    if local_file_time.is_null() || file_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ticks = filetime_to_u64(unsafe { *local_file_time }) as i128;
    let delta = (local_tz_offset_secs() as i128) * (TICKS_PER_SEC as i128);
    unsafe { *file_time = u64_to_filetime((ticks - delta).max(0) as u64) };
    1
}

unsafe extern "win64" fn get_file_information_by_handle(
    handle: *mut c_void,
    info: *mut ByHandleFileInformation,
) -> i32 {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(meta) => {
            let (ct, at, mt) = meta_times(&meta);
            let size = meta.len();
            let ino = meta.ino();
            unsafe {
                *info = ByHandleFileInformation {
                    file_attributes: meta_to_attributes(&meta, None),
                    creation_time: ct,
                    last_access_time: at,
                    last_write_time: mt,
                    volume_serial_number: meta.dev() as u32,
                    file_size_high: (size >> 32) as u32,
                    file_size_low: size as u32,
                    number_of_links: meta.nlink() as u32,
                    file_index_high: (ino >> 32) as u32,
                    file_index_low: ino as u32,
                };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn get_file_information_by_handle_ex(
    handle: *mut c_void,
    info_class: u32,
    file_info: *mut u8,
    buffer_size: u32,
) -> i32 {
    if file_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let meta = match obj.file.metadata() {
        Ok(m) => m,
        Err(e) => {
            set_io_err(&e);
            return 0;
        }
    };
    match info_class {
        0 => {
            // FileBasicInfo: 40 bytes (4x i64 times + u32 attrs + u32 pad).
            if (buffer_size as usize) < 40 {
                set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            let (ct, at, mt) = meta_times(&meta);
            let attrs = meta_to_attributes(&meta, None);
            unsafe {
                let p = file_info as *mut u64;
                *p.add(0) = filetime_to_u64(ct);
                *p.add(1) = filetime_to_u64(at);
                *p.add(2) = filetime_to_u64(mt);
                *p.add(3) = filetime_to_u64(mt);
                *(file_info.add(32) as *mut u32) = attrs;
                *(file_info.add(36) as *mut u32) = 0;
            }
            1
        }
        1 => {
            // FileStandardInfo: 24 bytes (alloc_size, eof, nlink, delete_pending, directory).
            if (buffer_size as usize) < 24 {
                set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            let len = meta.len();
            let alloc = meta.blocks().saturating_mul(512).max(len);
            unsafe {
                let p = file_info as *mut u64;
                *p.add(0) = alloc;
                *p.add(1) = len;
                *(file_info.add(16) as *mut u32) = meta.nlink() as u32;
                *file_info.add(20) = u8::from(obj.delete_on_close);
                *file_info.add(21) = u8::from(meta.is_dir());
                *file_info.add(22) = 0;
                *file_info.add(23) = 0;
            }
            1
        }
        2 => {
            // FileNameInfo: u32 byte length + UTF-16 path.
            let units: Vec<u16> = obj.path.to_string_lossy().encode_utf16().collect();
            let byte_len = units.len() * 2;
            if (buffer_size as usize) < 4 + byte_len {
                set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            unsafe {
                *(file_info as *mut u32) = byte_len as u32;
                std::ptr::copy_nonoverlapping(
                    units.as_ptr(),
                    file_info.add(4) as *mut u16,
                    units.len(),
                );
            }
            1
        }
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

unsafe extern "win64" fn get_file_attributes_w(file_name: *const u16) -> u32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => meta_to_attributes(&meta, path.file_name().and_then(|n| n.to_str())),
        Err(e) => {
            set_io_err(&e);
            INVALID_FILE_ATTRIBUTES
        }
    }
}

unsafe extern "win64" fn get_file_attributes_a(file_name: *const c_char) -> u32 {
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => meta_to_attributes(&meta, path.file_name().and_then(|n| n.to_str())),
        Err(e) => {
            set_io_err(&e);
            INVALID_FILE_ATTRIBUTES
        }
    }
}

unsafe extern "win64" fn get_file_attributes_ex_w(
    file_name: *const u16,
    info_level: i32,
    file_info: *mut Win32FileAttributeData,
) -> i32 {
    if info_level != 0 || file_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => {
            let (ct, at, mt) = meta_times(&meta);
            let size = if meta.is_dir() { 0 } else { meta.len() };
            unsafe {
                *file_info = Win32FileAttributeData {
                    file_attributes: meta_to_attributes(
                        &meta,
                        path.file_name().and_then(|n| n.to_str()),
                    ),
                    creation_time: ct,
                    last_access_time: at,
                    last_write_time: mt,
                    file_size_high: (size >> 32) as u32,
                    file_size_low: size as u32,
                };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn set_file_attributes_w(file_name: *const u16, attributes: u32) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => {
            let mut perms = meta.permissions();
            perms.set_readonly((attributes & FILE_ATTRIBUTE_READONLY) != 0);
            match std::fs::set_permissions(&path, perms) {
                Ok(()) => 1,
                Err(e) => {
                    set_io_err(&e);
                    0
                }
            }
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn find_first_file_w(
    file_name: *const u16,
    find_data: *mut Win32FindDataW,
) -> *mut c_void {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    match find_first_impl(&raw) {
        Ok(mut state) => {
            fill_find_data_w(&state.entries[0], unsafe { &mut *find_data });
            state.index = 1;
            handles::insert_custom(Arc::new(Mutex::new(state))) as *mut c_void
        }
        Err(code) => {
            set_last_error(code);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

unsafe extern "win64" fn find_first_file_ex_w(
    file_name: *const u16,
    _info_level: i32,
    find_data: *mut Win32FindDataW,
    _search_op: i32,
    _search_filter: *mut c_void,
    _additional_flags: u32,
) -> *mut c_void {
    unsafe { find_first_file_w(file_name, find_data) }
}

unsafe extern "win64" fn find_first_file_a(
    file_name: *const c_char,
    find_data: *mut Win32FindDataA,
) -> *mut c_void {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    match find_first_impl(&raw) {
        Ok(mut state) => {
            fill_find_data_a(&state.entries[0], unsafe { &mut *find_data });
            state.index = 1;
            handles::insert_custom(Arc::new(Mutex::new(state))) as *mut c_void
        }
        Err(code) => {
            set_last_error(code);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

unsafe extern "win64" fn find_next_file_w(
    handle: *mut c_void,
    find_data: *mut Win32FindDataW,
) -> i32 {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FindState>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
    if state.index >= state.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let idx = state.index;
    fill_find_data_w(&state.entries[idx], unsafe { &mut *find_data });
    state.index += 1;
    1
}

unsafe extern "win64" fn find_next_file_a(
    handle: *mut c_void,
    find_data: *mut Win32FindDataA,
) -> i32 {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FindState>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
    if state.index >= state.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let idx = state.index;
    fill_find_data_a(&state.entries[idx], unsafe { &mut *find_data });
    state.index += 1;
    1
}

unsafe extern "win64" fn find_close(handle: *mut c_void) -> i32 {
    if handles::close(handle as usize) {
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe extern "win64" fn create_directory_w(
    path_name: *const u16,
    _security: *const c_void,
) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, false);
    match std::fs::create_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn create_directory_a(
    path_name: *const c_char,
    _security: *const c_void,
) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, false);
    match std::fs::create_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn remove_directory_w(path_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn remove_directory_a(path_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn delete_file_w(file_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_file(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn delete_file_a(file_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_file(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

fn move_file_impl(src_raw: &str, dst_raw: &str, flags: u32) -> i32 {
    let src = resolve_path_for_open(src_raw, true);
    let dst = resolve_path_for_open(dst_raw, false);
    if (flags & MOVEFILE_REPLACE_EXISTING) == 0 && dst.exists() {
        set_last_error(ERROR_FILE_EXISTS);
        return 0;
    }
    match std::fs::rename(&src, &dst) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn move_file_ex_w(
    existing: *const u16,
    new_name: *const u16,
    flags: u32,
) -> i32 {
    let (Some(src), Some(dst)) = (unsafe { utf16_to_string(existing) }, unsafe {
        utf16_to_string(new_name)
    }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    move_file_impl(&src, &dst, flags)
}

unsafe extern "win64" fn move_file_w(existing: *const u16, new_name: *const u16) -> i32 {
    unsafe { move_file_ex_w(existing, new_name, 0) }
}

unsafe extern "win64" fn move_file_ex_a(
    existing: *const c_char,
    new_name: *const c_char,
    flags: u32,
) -> i32 {
    let (Some(src), Some(dst)) = (unsafe { cstr_to_string(existing) }, unsafe {
        cstr_to_string(new_name)
    }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    move_file_impl(&src, &dst, flags)
}

unsafe extern "win64" fn flush_file_buffers(handle: *mut c_void) -> i32 {
    if std_fd_for_handle(handle).is_some() {
        return 1;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.sync_all() {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn set_end_of_file(handle: *mut c_void) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let pos = match obj.file.stream_position() {
        Ok(p) => p,
        Err(e) => {
            set_io_err(&e);
            return 0;
        }
    };
    match obj.file.set_len(pos) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

fn statvfs_path(path: &Path) -> Result<libc::statvfs, u32> {
    let cpath =
        CString::new(path.to_string_lossy().as_bytes()).map_err(|_| ERROR_INVALID_PARAMETER)?;
    let mut sv: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut sv) };
    if rc == 0 {
        Ok(sv)
    } else {
        Err(io_err_to_win32(&std::io::Error::last_os_error()))
    }
}

unsafe extern "win64" fn get_disk_free_space_ex_w(
    dir_name: *const u16,
    free_bytes_available: *mut u64,
    total_bytes: *mut u64,
    total_free_bytes: *mut u64,
) -> i32 {
    let path = match unsafe { utf16_to_string(dir_name) } {
        Some(raw) if !raw.is_empty() => resolve_path_for_open(&raw, true),
        _ => PathBuf::from("."),
    };
    let sv = match statvfs_path(&path) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let frsize = if sv.f_frsize > 0 {
        sv.f_frsize
    } else {
        sv.f_bsize
    };
    unsafe {
        if !free_bytes_available.is_null() {
            *free_bytes_available = sv.f_bavail.saturating_mul(frsize);
        }
        if !total_bytes.is_null() {
            *total_bytes = sv.f_blocks.saturating_mul(frsize);
        }
        if !total_free_bytes.is_null() {
            *total_free_bytes = sv.f_bfree.saturating_mul(frsize);
        }
    }
    1
}

unsafe extern "win64" fn get_disk_free_space_w(
    root_path: *const u16,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    total_clusters: *mut u32,
) -> i32 {
    let path = match unsafe { utf16_to_string(root_path) } {
        Some(raw) if !raw.is_empty() => resolve_path_for_open(&raw, true),
        _ => PathBuf::from("."),
    };
    let sv = match statvfs_path(&path) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let frsize = if sv.f_frsize > 0 {
        sv.f_frsize
    } else {
        sv.f_bsize
    }
    .max(512);
    let spc = (frsize / 512).clamp(1, u32::MAX as u64) as u32;
    unsafe {
        if !sectors_per_cluster.is_null() {
            *sectors_per_cluster = spc;
        }
        if !bytes_per_sector.is_null() {
            *bytes_per_sector = 512;
        }
        if !free_clusters.is_null() {
            *free_clusters = sv.f_bavail.min(u32::MAX as u64) as u32;
        }
        if !total_clusters.is_null() {
            *total_clusters = sv.f_blocks.min(u32::MAX as u64) as u32;
        }
    }
    1
}

unsafe extern "win64" fn set_current_directory_w(path_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::env::set_current_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

unsafe extern "win64" fn set_current_directory_a(path_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::env::set_current_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

fn full_path_string(raw: &str) -> Result<String, u32> {
    let norm = normalize_raw_path(raw);
    let abs = if norm.is_absolute() {
        norm
    } else {
        std::env::current_dir()
            .map_err(|e| io_err_to_win32(&e))?
            .join(norm)
    };
    let mut clean = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    Ok(clean.to_string_lossy().into_owned())
}

unsafe extern "win64" fn get_full_path_name_w(
    file_name: *const u16,
    buffer_length: u32,
    buffer: *mut u16,
    file_part: *mut *mut u16,
) -> u32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let full = match full_path_string(&raw) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let units: Vec<u16> = full.encode_utf16().collect();
    if buffer.is_null() || (buffer_length as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
        if !file_part.is_null() {
            if let Some(pos) = units.iter().rposition(|&c| c == b'/' as u16) {
                if pos + 1 < units.len() {
                    *file_part = buffer.add(pos + 1);
                } else {
                    *file_part = std::ptr::null_mut();
                }
            } else {
                *file_part = buffer;
            }
        }
    }
    units.len() as u32
}

unsafe extern "win64" fn get_full_path_name_a(
    file_name: *const c_char,
    buffer_length: u32,
    buffer: *mut u8,
    file_part: *mut *mut u8,
) -> u32 {
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let full = match full_path_string(&raw) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let bytes = full.as_bytes();
    if buffer.is_null() || (buffer_length as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
        if !file_part.is_null() {
            if let Some(pos) = bytes.iter().rposition(|&b| b == b'/') {
                if pos + 1 < bytes.len() {
                    *file_part = buffer.add(pos + 1);
                } else {
                    *file_part = std::ptr::null_mut();
                }
            } else {
                *file_part = buffer;
            }
        }
    }
    bytes.len() as u32
}

unsafe extern "win64" fn get_final_path_name_by_handle_w(
    handle: *mut c_void,
    file_path: *mut u16,
    cch_file_path: u32,
    _flags: u32,
) -> u32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::fs::canonicalize(&obj.path).unwrap_or_else(|_| obj.path.clone());
    let units: Vec<u16> = path.to_string_lossy().encode_utf16().collect();
    if file_path.is_null() || (cch_file_path as usize) <= units.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), file_path, units.len());
        *file_path.add(units.len()) = 0;
    }
    units.len() as u32
}

unsafe extern "win64" fn get_temp_path_w(buffer_length: u32, buffer: *mut u16) -> u32 {
    let mut tmp = std::env::temp_dir().to_string_lossy().into_owned();
    if !tmp.ends_with('/') {
        tmp.push('/');
    }
    let units: Vec<u16> = tmp.encode_utf16().collect();
    if buffer.is_null() || (buffer_length as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

unsafe extern "win64" fn get_temp_path_a(buffer_length: u32, buffer: *mut u8) -> u32 {
    let mut tmp = std::env::temp_dir().to_string_lossy().into_owned();
    if !tmp.ends_with('/') {
        tmp.push('/');
    }
    let bytes = tmp.as_bytes();
    if buffer.is_null() || (buffer_length as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len() as u32
}

unsafe extern "win64" fn get_std_handle(std_handle: u32) -> *mut c_void {
    match std_handle {
        STD_INPUT_HANDLE => STDIN_SENTINEL as *mut c_void,
        STD_OUTPUT_HANDLE => STDOUT_SENTINEL as *mut c_void,
        STD_ERROR_HANDLE => STDERR_SENTINEL as *mut c_void,
        _ => {
            set_last_error(ERROR_INVALID_HANDLE);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

unsafe extern "win64" fn get_file_type(handle: *mut c_void) -> u32 {
    if std_fd_for_handle(handle).is_some() {
        return FILE_TYPE_CHAR;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return FILE_TYPE_UNKNOWN;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    if obj.is_pipe {
        FILE_TYPE_PIPE
    } else {
        FILE_TYPE_DISK
    }
}

unsafe extern "win64" fn write_console_w(
    console_output: *mut c_void,
    buffer: *const u16,
    chars_to_write: u32,
    chars_written: *mut u32,
    _reserved: *const c_void,
) -> i32 {
    if buffer.is_null() && chars_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let fd = std_fd_for_handle(console_output).unwrap_or(libc::STDOUT_FILENO);
    let slice = if chars_to_write == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(buffer, chars_to_write as usize) }
    };
    let text = String::from_utf16_lossy(slice);
    let bytes = text.as_bytes();
    let _ = unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) };
    if !chars_written.is_null() {
        unsafe { *chars_written = chars_to_write };
    }
    1
}

unsafe extern "win64" fn write_console_a(
    console_output: *mut c_void,
    buffer: *const u8,
    chars_to_write: u32,
    chars_written: *mut u32,
    _reserved: *const c_void,
) -> i32 {
    if buffer.is_null() && chars_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let fd = std_fd_for_handle(console_output).unwrap_or(libc::STDOUT_FILENO);
    if chars_to_write > 0 {
        let _ = unsafe { libc::write(fd, buffer.cast(), chars_to_write as usize) };
    }
    if !chars_written.is_null() {
        unsafe { *chars_written = chars_to_write };
    }
    1
}

unsafe extern "win64" fn create_pipe(
    read_pipe: *mut *mut c_void,
    write_pipe: *mut *mut c_void,
    _pipe_attributes: *const c_void,
    _size: u32,
) -> i32 {
    if read_pipe.is_null() || write_pipe.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut fds = [0i32; 2];
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        set_io_err(&std::io::Error::last_os_error());
        return 0;
    }
    let rfile = unsafe { File::from_raw_fd(fds[0]) };
    let wfile = unsafe { File::from_raw_fd(fds[1]) };
    let rh = handles::insert_custom(Arc::new(Mutex::new(FileObject {
        file: rfile,
        path: PathBuf::new(),
        is_dir: false,
        is_pipe: true,
        delete_on_close: false,
    })));
    let wh = handles::insert_custom(Arc::new(Mutex::new(FileObject {
        file: wfile,
        path: PathBuf::new(),
        is_dir: false,
        is_pipe: true,
        delete_on_close: false,
    })));
    unsafe {
        *read_pipe = rh as *mut c_void;
        *write_pipe = wh as *mut c_void;
    }
    1
}

unsafe extern "win64" fn peek_named_pipe(
    named_pipe: *mut c_void,
    _buffer: *mut u8,
    _buffer_size: u32,
    bytes_read: *mut u32,
    total_bytes_avail: *mut u32,
    bytes_left_this_message: *mut u32,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(named_pipe as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut avail: libc::c_int = 0;
    let rc = unsafe { libc::ioctl(obj.file.as_raw_fd(), libc::FIONREAD, &mut avail) };
    if rc < 0 {
        set_io_err(&std::io::Error::last_os_error());
        return 0;
    }
    let avail_u32 = avail.max(0) as u32;
    unsafe {
        if !bytes_read.is_null() {
            *bytes_read = 0;
        }
        if !total_bytes_avail.is_null() {
            *total_bytes_avail = avail_u32;
        }
        if !bytes_left_this_message.is_null() {
            *bytes_left_this_message = avail_u32;
        }
    }
    1
}

unsafe extern "win64" fn set_named_pipe_handle_state(
    named_pipe: *mut c_void,
    _mode: *const u32,
    _max_collection_count: *const u32,
    _collect_data_timeout: *const u32,
) -> i32 {
    if handles::get_custom::<Mutex<FileObject>>(named_pipe as usize).is_none() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

unsafe extern "win64" fn wait_named_pipe_w(_named_pipe_name: *const u16, _timeout: u32) -> i32 {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "CreateDirectoryW" => create_directory_w as *const () as usize,
        "CreateDirectoryA" => create_directory_a as *const () as usize,
        "CreateFile2" => create_file2 as *const () as usize,
        "CreateFileA" => create_file_a as *const () as usize,
        "CreateFileW" => create_file_w as *const () as usize,
        "CreatePipe" => create_pipe as *const () as usize,
        "DeleteFileA" => delete_file_a as *const () as usize,
        "DeleteFileW" => delete_file_w as *const () as usize,
        "FileTimeToLocalFileTime" => file_time_to_local_file_time as *const () as usize,
        "FindClose" => find_close as *const () as usize,
        "FindFirstFileA" => find_first_file_a as *const () as usize,
        "FindFirstFileExW" => find_first_file_ex_w as *const () as usize,
        "FindFirstFileW" => find_first_file_w as *const () as usize,
        "FindNextFileA" => find_next_file_a as *const () as usize,
        "FindNextFileW" => find_next_file_w as *const () as usize,
        "FlushFileBuffers" => flush_file_buffers as *const () as usize,
        "GetDiskFreeSpaceExW" => get_disk_free_space_ex_w as *const () as usize,
        "GetDiskFreeSpaceW" => get_disk_free_space_w as *const () as usize,
        "GetFileAttributesA" => get_file_attributes_a as *const () as usize,
        "GetFileAttributesExW" => get_file_attributes_ex_w as *const () as usize,
        "GetFileAttributesW" => get_file_attributes_w as *const () as usize,
        "GetFileInformationByHandle" => get_file_information_by_handle as *const () as usize,
        "GetFileInformationByHandleEx" => get_file_information_by_handle_ex as *const () as usize,
        "GetFileSize" => get_file_size as *const () as usize,
        "GetFileSizeEx" => get_file_size_ex as *const () as usize,
        "GetFileTime" => get_file_time as *const () as usize,
        "GetFileType" => get_file_type as *const () as usize,
        "GetFinalPathNameByHandleW" => get_final_path_name_by_handle_w as *const () as usize,
        "GetFullPathNameA" => get_full_path_name_a as *const () as usize,
        "GetFullPathNameW" => get_full_path_name_w as *const () as usize,
        "GetStdHandle" => get_std_handle as *const () as usize,
        "GetTempPathA" => get_temp_path_a as *const () as usize,
        "GetTempPathW" => get_temp_path_w as *const () as usize,
        "LocalFileTimeToFileTime" => local_file_time_to_file_time as *const () as usize,
        "MoveFileExA" => move_file_ex_a as *const () as usize,
        "MoveFileExW" => move_file_ex_w as *const () as usize,
        "MoveFileW" => move_file_w as *const () as usize,
        "PeekNamedPipe" => peek_named_pipe as *const () as usize,
        "ReadFile" => read_file as *const () as usize,
        "RemoveDirectoryA" => remove_directory_a as *const () as usize,
        "RemoveDirectoryW" => remove_directory_w as *const () as usize,
        "SetCurrentDirectoryA" => set_current_directory_a as *const () as usize,
        "SetCurrentDirectoryW" => set_current_directory_w as *const () as usize,
        "SetEndOfFile" => set_end_of_file as *const () as usize,
        "SetFileAttributesW" => set_file_attributes_w as *const () as usize,
        "SetFilePointer" => set_file_pointer as *const () as usize,
        "SetFilePointerEx" => set_file_pointer_ex as *const () as usize,
        "SetFileTime" => set_file_time as *const () as usize,
        "SetNamedPipeHandleState" => set_named_pipe_handle_state as *const () as usize,
        "WaitNamedPipeW" => wait_named_pipe_w as *const () as usize,
        "WriteConsoleA" => write_console_a as *const () as usize,
        "WriteConsoleW" => write_console_w as *const () as usize,
        "WriteFile" => write_file as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
