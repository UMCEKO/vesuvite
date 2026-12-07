#![allow(non_snake_case, non_camel_case_types, clippy::too_many_arguments)]

use std::cell::UnsafeCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Condvar, LazyLock, Mutex};
use std::thread::ThreadId;

use crate::crt_runtime::{linux_errno_to_ucrt, set_ucrt_errno};

const UCRT_EINVAL: i32 = 22;
const UCRT_ERANGE: i32 = 34;
const UCRT_ENOENT: i32 = 2;
const UCRT_EBADF: i32 = 9;
const UCRT_ENOMEM: i32 = 12;
const UCRT_EOF: i32 = -1;

const OPT_LEGACY_VSPRINTF_NULL_TERM: u64 = 0x0001;
const OPT_STANDARD_SNPRINTF: u64 = 0x0002;
const OPT_LEGACY_WIDE_SPECIFIERS: u64 = 0x0004;
const OPT_SCANF_SECURECRT: u64 = 0x0001;
const OPT_SCANF_LEGACY_WIDE: u64 = 0x0002;

const WIN_O_WRONLY: i32 = 0x0001;
const WIN_O_RDWR: i32 = 0x0002;
const WIN_O_APPEND: i32 = 0x0008;
const WIN_O_CREAT: i32 = 0x0100;
const WIN_O_TRUNC: i32 = 0x0200;
const WIN_O_EXCL: i32 = 0x0400;

static COMMODE: AtomicI32 = AtomicI32::new(0);
static FMODE: AtomicI32 = AtomicI32::new(0x4000);

struct ReentrantLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    cv: Condvar,
}

impl ReentrantLock {
    fn new() -> Self {
        Self {
            state: Mutex::new((None, 0)),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) {
        let me = std::thread::current().id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while let (Some(owner), _) = *guard {
            if owner == me {
                break;
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.0 = Some(me);
        guard.1 += 1;
    }

    fn unlock(&self) {
        let me = std::thread::current().id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0 == Some(me) && guard.1 > 0 {
            guard.1 -= 1;
            if guard.1 == 0 {
                guard.0 = None;
                self.cv.notify_one();
            }
        }
    }
}

#[repr(C)]
pub struct WinFile {
    pub buf_ptr: *mut u8,
    pub buf_base: *mut u8,
    pub buf_cnt: i32,
    pub fd: i32,
    pub unget_byte: i32,
    pub eof: bool,
    pub err: bool,
    pub is_std: bool,
    pub readable: bool,
    pub writable: bool,
    pub append: bool,
    lock: ReentrantLock,
}

struct SyncStdFiles(UnsafeCell<[WinFile; 3]>);

// Safety: each WinFile serializes concurrent access through its ReentrantLock.
unsafe impl Send for SyncStdFiles {}
unsafe impl Sync for SyncStdFiles {}

static STD_FILES: LazyLock<SyncStdFiles> = LazyLock::new(|| {
    SyncStdFiles(UnsafeCell::new([
        WinFile::new_std(0, true, false),
        WinFile::new_std(1, false, true),
        WinFile::new_std(2, false, true),
    ]))
});

impl WinFile {
    fn new_std(fd: i32, readable: bool, writable: bool) -> Self {
        Self {
            buf_ptr: ptr::null_mut(),
            buf_base: ptr::null_mut(),
            buf_cnt: 0,
            fd,
            unget_byte: -1,
            eof: false,
            err: false,
            is_std: true,
            readable,
            writable,
            append: false,
            lock: ReentrantLock::new(),
        }
    }

    fn new_fd(fd: i32, readable: bool, writable: bool, append: bool) -> Self {
        Self {
            buf_ptr: ptr::null_mut(),
            buf_base: ptr::null_mut(),
            buf_cnt: 0,
            fd,
            unget_byte: -1,
            eof: false,
            err: false,
            is_std: false,
            readable,
            writable,
            append,
            lock: ReentrantLock::new(),
        }
    }
}

#[repr(C)]
pub struct UcrtStat64 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub _pad1: u32,
    pub st_size: i64,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

#[repr(C)]
pub struct UcrtStat64i32 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub st_size: i32,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

#[repr(C)]
pub struct UcrtUtimbuf64 {
    pub actime: i64,
    pub modtime: i64,
}

fn last_linux_errno() -> i32 {
    unsafe { *libc::__errno_location() }
}

fn set_errno_from_linux() -> i32 {
    let e = linux_errno_to_ucrt(last_linux_errno());
    set_ucrt_errno(e);
    e
}

fn normalize_path_bytes(raw: &[u8]) -> Option<CString> {
    let stripped = raw.strip_prefix(br"\\?\").unwrap_or(raw);
    let mut out = Vec::with_capacity(stripped.len());
    for &b in stripped {
        if b == 0 {
            break;
        }
        out.push(if b == b'\\' { b'/' } else { b });
    }
    CString::new(out).ok()
}

unsafe fn narrow_path_to_cstring(path: *const c_char) -> Option<CString> {
    if path.is_null() {
        return None;
    }
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    normalize_path_bytes(bytes)
}

unsafe fn read_utf16_slice<'a>(ptr: *const u16) -> &'a [u16] {
    if ptr.is_null() {
        return &[];
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        std::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn wide_path_to_cstring(path: *const u16) -> Option<CString> {
    if path.is_null() {
        return None;
    }
    let slice = unsafe { read_utf16_slice(path) };
    let s = String::from_utf16_lossy(slice);
    normalize_path_bytes(s.as_bytes())
}

fn parse_fopen_mode(mode: &str) -> Option<(c_int, bool, bool, bool)> {
    let bytes = mode.as_bytes();
    let first = *bytes.first()?;
    let plus = bytes.contains(&b'+');
    let excl = bytes.contains(&b'x');
    let (mut flags, readable, writable, append) = match first {
        b'r' => {
            if plus {
                (libc::O_RDWR, true, true, false)
            } else {
                (libc::O_RDONLY, true, false, false)
            }
        }
        b'w' => {
            let base = if plus { libc::O_RDWR } else { libc::O_WRONLY };
            (base | libc::O_CREAT | libc::O_TRUNC, plus, true, false)
        }
        b'a' => {
            let base = if plus { libc::O_RDWR } else { libc::O_WRONLY };
            (base | libc::O_CREAT | libc::O_APPEND, plus, true, true)
        }
        _ => return None,
    };
    if excl {
        flags |= libc::O_EXCL;
    }
    Some((flags, readable, writable, append))
}

fn translate_win_open_flags(flags: i32) -> c_int {
    let mut out = match flags & 0x3 {
        WIN_O_WRONLY => libc::O_WRONLY,
        WIN_O_RDWR => libc::O_RDWR,
        _ => libc::O_RDONLY,
    };
    if flags & WIN_O_APPEND != 0 {
        out |= libc::O_APPEND;
    }
    if flags & WIN_O_CREAT != 0 {
        out |= libc::O_CREAT;
    }
    if flags & WIN_O_TRUNC != 0 {
        out |= libc::O_TRUNC;
    }
    if flags & WIN_O_EXCL != 0 {
        out |= libc::O_EXCL;
    }
    out
}

fn open_winfile_cstr(cpath: &CStr, mode: &str) -> Result<*mut WinFile, i32> {
    let Some((flags, readable, writable, append)) = parse_fopen_mode(mode) else {
        set_ucrt_errno(UCRT_EINVAL);
        return Err(UCRT_EINVAL);
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o666) };
    if fd < 0 {
        return Err(set_errno_from_linux());
    }
    let wf = Box::new(WinFile::new_fd(fd, readable, writable, append));
    Ok(Box::into_raw(wf))
}

fn fill_stat64(st: &libc::stat64, out: &mut UcrtStat64) {
    out.st_dev = st.st_dev as u32;
    out.st_ino = st.st_ino as u16;
    out.st_mode = st.st_mode as u16;
    out.st_nlink = st.st_nlink as i16;
    out.st_uid = st.st_uid as i16;
    out.st_gid = st.st_gid as i16;
    out._pad0 = 0;
    out.st_rdev = st.st_rdev as u32;
    out._pad1 = 0;
    out.st_size = st.st_size;
    out.st_atime = st.st_atime;
    out.st_mtime = st.st_mtime;
    out.st_ctime = st.st_ctime;
}

fn fill_stat64i32(st: &libc::stat64, out: &mut UcrtStat64i32) {
    out.st_dev = st.st_dev as u32;
    out.st_ino = st.st_ino as u16;
    out.st_mode = st.st_mode as u16;
    out.st_nlink = st.st_nlink as i16;
    out.st_uid = st.st_uid as i16;
    out.st_gid = st.st_gid as i16;
    out._pad0 = 0;
    out.st_rdev = st.st_rdev as u32;
    out.st_size = st.st_size as i32;
    out.st_atime = st.st_atime;
    out.st_mtime = st.st_mtime;
    out.st_ctime = st.st_ctime;
}

pub unsafe extern "win64" fn __acrt_iob_func(index: u32) -> *mut WinFile {
    if index >= 3 {
        return ptr::null_mut();
    }
    unsafe { (*STD_FILES.0.get()).as_mut_ptr().add(index as usize) }
}

pub unsafe extern "win64" fn __p__commode() -> *mut i32 {
    COMMODE.as_ptr()
}

pub unsafe extern "win64" fn _set_fmode(mode: i32) -> i32 {
    FMODE.store(mode, Ordering::Relaxed);
    0
}

pub unsafe extern "win64" fn _get_fmode(out: *mut i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = FMODE.load(Ordering::Relaxed) };
    0
}

pub unsafe extern "win64" fn _get_stream_buffer_pointers(
    stream: *mut WinFile,
    base: *mut *mut *mut u8,
    ptr_out: *mut *mut *mut u8,
    cnt: *mut *mut i32,
) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe {
        if !base.is_null() {
            *base = &raw mut (*stream).buf_base;
        }
        if !ptr_out.is_null() {
            *ptr_out = &raw mut (*stream).buf_ptr;
        }
        if !cnt.is_null() {
            *cnt = &raw mut (*stream).buf_cnt;
        }
    }
    0
}

pub unsafe extern "win64" fn _lock_file(stream: *mut WinFile) {
    if !stream.is_null() {
        unsafe { (*stream).lock.lock() };
    }
}

pub unsafe extern "win64" fn _unlock_file(stream: *mut WinFile) {
    if !stream.is_null() {
        unsafe { (*stream).lock.unlock() };
    }
}

pub unsafe extern "win64" fn fopen(path: *const c_char, mode: *const c_char) -> *mut WinFile {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();
    open_winfile_cstr(&cpath, &mode_str).unwrap_or(ptr::null_mut())
}

pub unsafe extern "win64" fn fopen_s(
    out: *mut *mut WinFile,
    path: *const c_char,
    mode: *const c_char,
) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();
    match open_winfile_cstr(&cpath, &mode_str) {
        Ok(f) => {
            unsafe { *out = f };
            0
        }
        Err(e) => e,
    }
}

pub unsafe extern "win64" fn _wfopen(path: *const u16, mode: *const u16) -> *mut WinFile {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let mode_str = String::from_utf16_lossy(unsafe { read_utf16_slice(mode) });
    open_winfile_cstr(&cpath, &mode_str).unwrap_or(ptr::null_mut())
}

pub unsafe extern "win64" fn _wfopen_s(
    out: *mut *mut WinFile,
    path: *const u16,
    mode: *const u16,
) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let mode_str = String::from_utf16_lossy(unsafe { read_utf16_slice(mode) });
    match open_winfile_cstr(&cpath, &mode_str) {
        Ok(f) => {
            unsafe { *out = f };
            0
        }
        Err(e) => e,
    }
}

pub unsafe extern "win64" fn _fsopen(
    path: *const c_char,
    mode: *const c_char,
    _shflag: i32,
) -> *mut WinFile {
    unsafe { fopen(path, mode) }
}

pub unsafe extern "win64" fn _wfsopen(
    path: *const u16,
    mode: *const u16,
    _shflag: i32,
) -> *mut WinFile {
    unsafe { _wfopen(path, mode) }
}

pub unsafe extern "win64" fn freopen_s(
    out: *mut *mut WinFile,
    path: *const c_char,
    mode: *const c_char,
    stream: *mut WinFile,
) -> i32 {
    if out.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();
    let Some((flags, readable, writable, append)) = parse_fopen_mode(&mode_str) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    let new_fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o666) };
    if new_fd < 0 {
        return set_errno_from_linux();
    }
    unsafe {
        (*stream).lock.lock();
        if (*stream).is_std {
            let _ = libc::dup2(new_fd, (*stream).fd);
            let _ = libc::close(new_fd);
        } else {
            if (*stream).fd >= 0 {
                let _ = libc::close((*stream).fd);
            }
            (*stream).fd = new_fd;
        }
        (*stream).readable = readable;
        (*stream).writable = writable;
        (*stream).append = append;
        (*stream).eof = false;
        (*stream).err = false;
        (*stream).unget_byte = -1;
        (*stream).lock.unlock();
        *out = stream;
    }
    0
}

pub unsafe extern "win64" fn fclose(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let is_std = unsafe { (*stream).is_std };
    if is_std {
        return 0;
    }
    let wf = unsafe { Box::from_raw(stream) };
    if wf.fd >= 0 {
        let rc = unsafe { libc::close(wf.fd) };
        if rc < 0 {
            let _ = set_errno_from_linux();
            return UCRT_EOF;
        }
    }
    0
}

pub unsafe extern "win64" fn fflush(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        return 0;
    }
    let _ = stream;
    0
}

fn read_bytes_locked(f: &mut WinFile, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut done = 0usize;
    if f.unget_byte >= 0 {
        dst[0] = f.unget_byte as u8;
        f.unget_byte = -1;
        done = 1;
    }
    while done < dst.len() {
        let n = unsafe { libc::read(f.fd, dst.as_mut_ptr().add(done).cast(), dst.len() - done) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            f.err = true;
            set_ucrt_errno(linux_errno_to_ucrt(e));
            break;
        }
        if n == 0 {
            f.eof = true;
            break;
        }
        done += n as usize;
    }
    done
}

fn write_bytes_locked(f: &mut WinFile, src: &[u8]) -> usize {
    let mut done = 0usize;
    while done < src.len() {
        let n = unsafe { libc::write(f.fd, src.as_ptr().add(done).cast(), src.len() - done) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            f.err = true;
            set_ucrt_errno(linux_errno_to_ucrt(e));
            break;
        }
        if n == 0 {
            break;
        }
        done += n as usize;
    }
    done
}

pub unsafe extern "win64" fn fread(
    buffer: *mut u8,
    size: usize,
    count: usize,
    stream: *mut WinFile,
) -> usize {
    if size == 0 || count == 0 {
        return 0;
    }
    if buffer.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    };
    unsafe {
        (*stream).lock.lock();
        let slice = std::slice::from_raw_parts_mut(buffer, total);
        let done = read_bytes_locked(&mut *stream, slice);
        (*stream).lock.unlock();
        done / size
    }
}

pub unsafe extern "win64" fn fwrite(
    buffer: *const u8,
    size: usize,
    count: usize,
    stream: *mut WinFile,
) -> usize {
    if size == 0 || count == 0 {
        return 0;
    }
    if buffer.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    };
    unsafe {
        (*stream).lock.lock();
        let slice = std::slice::from_raw_parts(buffer, total);
        let done = write_bytes_locked(&mut *stream, slice);
        (*stream).lock.unlock();
        done / size
    }
}

pub unsafe extern "win64" fn _fseeki64(stream: *mut WinFile, offset: i64, origin: i32) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let whence = match origin {
        0 => libc::SEEK_SET,
        1 => libc::SEEK_CUR,
        2 => libc::SEEK_END,
        _ => {
            set_ucrt_errno(UCRT_EINVAL);
            return -1;
        }
    };
    unsafe {
        (*stream).lock.lock();
        let adj_offset = if whence == libc::SEEK_CUR && (*stream).unget_byte >= 0 {
            offset.saturating_sub(1)
        } else {
            offset
        };
        let pos = libc::lseek64((*stream).fd, adj_offset, whence);
        if pos < 0 {
            let _ = set_errno_from_linux();
            (*stream).lock.unlock();
            return -1;
        }
        (*stream).unget_byte = -1;
        (*stream).eof = false;
        (*stream).lock.unlock();
    }
    0
}

pub unsafe extern "win64" fn fseek(stream: *mut WinFile, offset: i32, origin: i32) -> i32 {
    unsafe { _fseeki64(stream, offset as i64, origin) }
}

pub unsafe extern "win64" fn _ftelli64(stream: *mut WinFile) -> i64 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    unsafe {
        (*stream).lock.lock();
        let mut pos = libc::lseek64((*stream).fd, 0, libc::SEEK_CUR);
        if pos < 0 {
            let _ = set_errno_from_linux();
            (*stream).lock.unlock();
            return -1;
        }
        if (*stream).unget_byte >= 0 && pos > 0 {
            pos -= 1;
        }
        (*stream).lock.unlock();
        pos
    }
}

pub unsafe extern "win64" fn ftell(stream: *mut WinFile) -> i32 {
    let pos = unsafe { _ftelli64(stream) };
    if pos < 0 || pos > i32::MAX as i64 {
        -1
    } else {
        pos as i32
    }
}

pub unsafe extern "win64" fn fgetpos(stream: *mut WinFile, pos: *mut i64) -> i32 {
    if stream.is_null() || pos.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let cur = unsafe { _ftelli64(stream) };
    if cur < 0 {
        return -1;
    }
    unsafe { *pos = cur };
    0
}

pub unsafe extern "win64" fn fsetpos(stream: *mut WinFile, pos: *const i64) -> i32 {
    if stream.is_null() || pos.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    unsafe { _fseeki64(stream, *pos, 0) }
}

pub unsafe extern "win64" fn rewind(stream: *mut WinFile) {
    if stream.is_null() {
        return;
    }
    let _ = unsafe { _fseeki64(stream, 0, 0) };
    unsafe {
        (*stream).lock.lock();
        (*stream).err = false;
        (*stream).eof = false;
        (*stream).lock.unlock();
    }
}

pub unsafe extern "win64" fn feof(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        return 0;
    }
    unsafe { i32::from((*stream).eof) }
}

pub unsafe extern "win64" fn ferror(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        return 0;
    }
    unsafe { i32::from((*stream).err) }
}

pub unsafe extern "win64" fn clearerr(stream: *mut WinFile) {
    if stream.is_null() {
        return;
    }
    unsafe {
        (*stream).lock.lock();
        (*stream).eof = false;
        (*stream).err = false;
        (*stream).lock.unlock();
    }
}

pub unsafe extern "win64" fn fgetc(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let mut byte = [0u8; 1];
    unsafe {
        (*stream).lock.lock();
        let n = read_bytes_locked(&mut *stream, &mut byte);
        (*stream).lock.unlock();
        if n == 1 { byte[0] as i32 } else { UCRT_EOF }
    }
}

pub unsafe extern "win64" fn getc(stream: *mut WinFile) -> i32 {
    unsafe { fgetc(stream) }
}

pub unsafe extern "win64" fn fputc(ch: i32, stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let byte = [ch as u8; 1];
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, &byte);
        (*stream).lock.unlock();
        if n == 1 { byte[0] as i32 } else { UCRT_EOF }
    }
}

pub unsafe extern "win64" fn putc(ch: i32, stream: *mut WinFile) -> i32 {
    unsafe { fputc(ch, stream) }
}

pub unsafe extern "win64" fn putchar(ch: i32) -> i32 {
    unsafe { fputc(ch, __acrt_iob_func(1)) }
}

pub unsafe extern "win64" fn ungetc(ch: i32, stream: *mut WinFile) -> i32 {
    if stream.is_null() || ch == UCRT_EOF {
        return UCRT_EOF;
    }
    unsafe {
        (*stream).lock.lock();
        (*stream).unget_byte = (ch as u8) as i32;
        (*stream).eof = false;
        (*stream).lock.unlock();
    }
    (ch as u8) as i32
}

pub unsafe extern "win64" fn fgets(
    buf: *mut c_char,
    max_count: i32,
    stream: *mut WinFile,
) -> *mut c_char {
    if buf.is_null() || stream.is_null() || max_count <= 0 {
        return ptr::null_mut();
    }
    let cap = max_count as usize;
    let mut written = 0usize;
    unsafe {
        (*stream).lock.lock();
        while written + 1 < cap {
            let mut b = [0u8; 1];
            let n = read_bytes_locked(&mut *stream, &mut b);
            if n == 0 {
                break;
            }
            *buf.add(written) = b[0] as c_char;
            written += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        (*stream).lock.unlock();
        if written == 0 {
            return ptr::null_mut();
        }
        *buf.add(written) = 0;
    }
    buf
}

pub unsafe extern "win64" fn fputs(s: *const c_char, stream: *mut WinFile) -> i32 {
    if s.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let bytes = unsafe { CStr::from_ptr(s) }.to_bytes();
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, bytes);
        (*stream).lock.unlock();
        if n == bytes.len() { 0 } else { UCRT_EOF }
    }
}

pub unsafe extern "win64" fn puts(s: *const c_char) -> i32 {
    if s.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let out = unsafe { __acrt_iob_func(1) };
    let bytes = unsafe { CStr::from_ptr(s) }.to_bytes();
    unsafe {
        (*out).lock.lock();
        let n1 = write_bytes_locked(&mut *out, bytes);
        let n2 = write_bytes_locked(&mut *out, b"\n");
        (*out).lock.unlock();
        if n1 == bytes.len() && n2 == 1 {
            0
        } else {
            UCRT_EOF
        }
    }
}

pub unsafe extern "win64" fn setvbuf(
    stream: *mut WinFile,
    _buf: *mut c_char,
    _mode: i32,
    _size: usize,
) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _fileno(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    unsafe { (*stream).fd }
}

pub unsafe extern "win64" fn _open(path: *const c_char, flags: i32, pmode: i32) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let linux_flags = translate_win_open_flags(flags);
    let mode = if pmode == 0 {
        0o666
    } else {
        (pmode & 0o777) as libc::mode_t
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), linux_flags, mode) };
    if fd < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    fd
}

pub unsafe extern "win64" fn _wopen(path: *const u16, flags: i32, pmode: i32) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let linux_flags = translate_win_open_flags(flags);
    let mode = if pmode == 0 {
        0o666
    } else {
        (pmode & 0o777) as libc::mode_t
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), linux_flags, mode) };
    if fd < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    fd
}

pub unsafe extern "win64" fn _close(fd: i32) -> i32 {
    if fd < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    let rc = unsafe { libc::close(fd) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _read(fd: i32, buf: *mut c_void, count: u32) -> i32 {
    if fd < 0 || buf.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    loop {
        let n = unsafe { libc::read(fd, buf, count as usize) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            set_ucrt_errno(linux_errno_to_ucrt(e));
            return -1;
        }
        return n as i32;
    }
}

pub unsafe extern "win64" fn _write(fd: i32, buf: *const c_void, count: u32) -> i32 {
    if fd < 0 || buf.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    loop {
        let n = unsafe { libc::write(fd, buf, count as usize) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            set_ucrt_errno(linux_errno_to_ucrt(e));
            return -1;
        }
        return n as i32;
    }
}

pub unsafe extern "win64" fn _lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    if fd < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    let whence = match origin {
        0 => libc::SEEK_SET,
        1 => libc::SEEK_CUR,
        2 => libc::SEEK_END,
        _ => {
            set_ucrt_errno(UCRT_EINVAL);
            return -1;
        }
    };
    let pos = unsafe { libc::lseek64(fd, offset, whence) };
    if pos < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    pos
}

pub unsafe extern "win64" fn _open_osfhandle(osfhandle: isize, _flags: i32) -> i32 {
    if osfhandle < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    osfhandle as i32
}

pub unsafe extern "win64" fn _get_osfhandle(fd: i32) -> isize {
    if fd < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    fd as isize
}

pub unsafe extern "win64" fn _stat64(path: *const c_char, out: *mut UcrtStat64) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _wstat64(path: *const u16, out: *mut UcrtStat64) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _stat64i32(path: *const c_char, out: *mut UcrtStat64i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64i32(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _wstat64i32(path: *const u16, out: *mut UcrtStat64i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64i32(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _fstat64(fd: i32, out: *mut UcrtStat64) -> i32 {
    if fd < 0 || out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat64(fd, &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64(&st, &mut *out) };
    0
}

fn translate_access_mode(mode: i32) -> c_int {
    let mut out = libc::F_OK;
    if mode & 4 != 0 {
        out |= libc::R_OK;
    }
    if mode & 2 != 0 {
        out |= libc::W_OK;
    }
    out
}

pub unsafe extern "win64" fn _access(path: *const c_char, mode: i32) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::access(cpath.as_ptr(), translate_access_mode(mode)) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _waccess(path: *const u16, mode: i32) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::access(cpath.as_ptr(), translate_access_mode(mode)) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wchmod(path: *const u16, pmode: i32) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut mode: libc::mode_t = 0o444;
    if pmode & 0o200 != 0 {
        mode |= 0o222;
    }
    let rc = unsafe { libc::chmod(cpath.as_ptr(), mode) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wutime64(path: *const u16, times: *const UcrtUtimbuf64) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = if times.is_null() {
        unsafe { libc::utimes(cpath.as_ptr(), ptr::null()) }
    } else {
        let tv = unsafe {
            [
                libc::timeval {
                    tv_sec: (*times).actime,
                    tv_usec: 0,
                },
                libc::timeval {
                    tv_sec: (*times).modtime,
                    tv_usec: 0,
                },
            ]
        };
        unsafe { libc::utimes(cpath.as_ptr(), tv.as_ptr()) }
    };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn remove(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::remove(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wremove(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::remove(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn rename(old: *const c_char, new: *const c_char) -> i32 {
    let (Some(c_old), Some(c_new)) = (unsafe { narrow_path_to_cstring(old) }, unsafe {
        narrow_path_to_cstring(new)
    }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rename(c_old.as_ptr(), c_new.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wrename(old: *const u16, new: *const u16) -> i32 {
    let (Some(c_old), Some(c_new)) = (unsafe { wide_path_to_cstring(old) }, unsafe {
        wide_path_to_cstring(new)
    }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rename(c_old.as_ptr(), c_new.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _mkdir(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::mkdir(cpath.as_ptr(), 0o777) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wmkdir(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::mkdir(cpath.as_ptr(), 0o777) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _rmdir(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rmdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wrmdir(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rmdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _getcwd(buf: *mut c_char, maxlen: i32) -> *mut c_char {
    let Ok(cwd) = std::env::current_dir() else {
        set_ucrt_errno(UCRT_ENOENT);
        return ptr::null_mut();
    };
    let s = cwd.to_string_lossy();
    let bytes = s.as_bytes();
    if buf.is_null() {
        let alloc_len = (bytes.len() + 1).max(maxlen.max(0) as usize);
        let mem = unsafe { libc::malloc(alloc_len) }.cast::<c_char>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), mem, bytes.len());
            *mem.add(bytes.len()) = 0;
        }
        return mem;
    }
    if maxlen <= 0 || bytes.len() + 1 > maxlen as usize {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, bytes.len());
        *buf.add(bytes.len()) = 0;
    }
    buf
}

pub unsafe extern "win64" fn _wgetcwd(buf: *mut u16, maxlen: i32) -> *mut u16 {
    let Ok(cwd) = std::env::current_dir() else {
        set_ucrt_errno(UCRT_ENOENT);
        return ptr::null_mut();
    };
    let s = cwd.to_string_lossy();
    let units: Vec<u16> = s.encode_utf16().collect();
    if buf.is_null() {
        let alloc_units = (units.len() + 1).max(maxlen.max(0) as usize);
        let mem = unsafe { libc::malloc(alloc_units * 2) }.cast::<u16>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), mem, units.len());
            *mem.add(units.len()) = 0;
        }
        return mem;
    }
    if maxlen <= 0 || units.len() + 1 > maxlen as usize {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *buf.add(units.len()) = 0;
    }
    buf
}

pub unsafe extern "win64" fn _chdir(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::chdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wchdir(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::chdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

fn resolve_fullpath_str(raw: &str) -> String {
    let normalized = raw.replace('\\', "/");
    let p = std::path::Path::new(&normalized);
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    abs.to_string_lossy().into_owned()
}

pub unsafe extern "win64" fn _fullpath(
    abs_path: *mut c_char,
    rel_path: *const c_char,
    max_len: usize,
) -> *mut c_char {
    if rel_path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let rel = unsafe { CStr::from_ptr(rel_path) }.to_string_lossy();
    let full = resolve_fullpath_str(&rel);
    let bytes = full.as_bytes();
    if abs_path.is_null() {
        let mem = unsafe { libc::malloc(bytes.len() + 1) }.cast::<c_char>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), mem, bytes.len());
            *mem.add(bytes.len()) = 0;
        }
        return mem;
    }
    if bytes.len() + 1 > max_len {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), abs_path, bytes.len());
        *abs_path.add(bytes.len()) = 0;
    }
    abs_path
}

pub unsafe extern "win64" fn _wfullpath(
    abs_path: *mut u16,
    rel_path: *const u16,
    max_len: usize,
) -> *mut u16 {
    if rel_path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let rel = String::from_utf16_lossy(unsafe { read_utf16_slice(rel_path) });
    let full = resolve_fullpath_str(&rel);
    let units: Vec<u16> = full.encode_utf16().collect();
    if abs_path.is_null() {
        let mem = unsafe { libc::malloc((units.len() + 1) * 2) }.cast::<u16>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), mem, units.len());
            *mem.add(units.len()) = 0;
        }
        return mem;
    }
    if units.len() + 1 > max_len {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), abs_path, units.len());
        *abs_path.add(units.len()) = 0;
    }
    abs_path
}

fn split_path_parts(path: &str) -> (&str, &str, &str, &str) {
    let bytes = path.as_bytes();
    let (drive, rest) = if bytes.len() >= 2 && bytes[1] == b':' {
        (&path[..2], &path[2..])
    } else {
        ("", path)
    };
    let last_sep = rest.rfind(['/', '\\']);
    let (dir, file) = match last_sep {
        Some(idx) => (&rest[..=idx], &rest[idx + 1..]),
        None => ("", rest),
    };
    let (fname, ext) = match file.rfind('.') {
        Some(idx) => (&file[..idx], &file[idx..]),
        None => (file, ""),
    };
    (drive, dir, fname, ext)
}

unsafe fn write_narrow_part(dst: *mut c_char, cap: usize, src: &str) -> Result<(), i32> {
    if dst.is_null() {
        return Ok(());
    }
    let bytes = src.as_bytes();
    if cap == 0 || bytes.len() + 1 > cap {
        if cap > 0 {
            unsafe { *dst = 0 };
        }
        return Err(UCRT_ERANGE);
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), dst, bytes.len());
        *dst.add(bytes.len()) = 0;
    }
    Ok(())
}

unsafe fn write_wide_part(dst: *mut u16, cap: usize, src: &str) -> Result<(), i32> {
    if dst.is_null() {
        return Ok(());
    }
    let units: Vec<u16> = src.encode_utf16().collect();
    if cap == 0 || units.len() + 1 > cap {
        if cap > 0 {
            unsafe { *dst = 0 };
        }
        return Err(UCRT_ERANGE);
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
        *dst.add(units.len()) = 0;
    }
    Ok(())
}

pub unsafe extern "win64" fn _splitpath_s(
    path: *const c_char,
    drive: *mut c_char,
    drive_len: usize,
    dir: *mut c_char,
    dir_len: usize,
    fname: *mut c_char,
    fname_len: usize,
    ext: *mut c_char,
    ext_len: usize,
) -> i32 {
    if path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let s = unsafe { CStr::from_ptr(path) }.to_string_lossy();
    let (d, r, f, e) = split_path_parts(&s);
    if let Err(err) = unsafe {
        write_narrow_part(drive, drive_len, d)
            .and_then(|()| write_narrow_part(dir, dir_len, r))
            .and_then(|()| write_narrow_part(fname, fname_len, f))
            .and_then(|()| write_narrow_part(ext, ext_len, e))
    } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

pub unsafe extern "win64" fn _wsplitpath_s(
    path: *const u16,
    drive: *mut u16,
    drive_len: usize,
    dir: *mut u16,
    dir_len: usize,
    fname: *mut u16,
    fname_len: usize,
    ext: *mut u16,
    ext_len: usize,
) -> i32 {
    if path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let s = String::from_utf16_lossy(unsafe { read_utf16_slice(path) });
    let (d, r, f, e) = split_path_parts(&s);
    if let Err(err) = unsafe {
        write_wide_part(drive, drive_len, d)
            .and_then(|()| write_wide_part(dir, dir_len, r))
            .and_then(|()| write_wide_part(fname, fname_len, f))
            .and_then(|()| write_wide_part(ext, ext_len, e))
    } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

fn assemble_path(drive: &str, dir: &str, fname: &str, ext: &str) -> String {
    let mut out = String::new();
    if !drive.is_empty() {
        out.push_str(drive);
        if !drive.ends_with(':') {
            out.push(':');
        }
    }
    if !dir.is_empty() {
        out.push_str(dir);
        if !dir.ends_with('/') && !dir.ends_with('\\') {
            out.push('\\');
        }
    }
    out.push_str(fname);
    if !ext.is_empty() {
        if !ext.starts_with('.') {
            out.push('.');
        }
        out.push_str(ext);
    }
    out
}

pub unsafe extern "win64" fn _makepath_s(
    path: *mut c_char,
    size: usize,
    drive: *const c_char,
    dir: *const c_char,
    fname: *const c_char,
    ext: *const c_char,
) -> i32 {
    if path.is_null() || size == 0 {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let d = if drive.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(drive) }
            .to_string_lossy()
            .into_owned()
    };
    let r = if dir.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(dir) }
            .to_string_lossy()
            .into_owned()
    };
    let f = if fname.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(fname) }
            .to_string_lossy()
            .into_owned()
    };
    let e = if ext.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ext) }
            .to_string_lossy()
            .into_owned()
    };
    let joined = assemble_path(&d, &r, &f, &e);
    if let Err(err) = unsafe { write_narrow_part(path, size, &joined) } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

pub unsafe extern "win64" fn _wmakepath_s(
    path: *mut u16,
    size: usize,
    drive: *const u16,
    dir: *const u16,
    fname: *const u16,
    ext: *const u16,
) -> i32 {
    if path.is_null() || size == 0 {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let d = String::from_utf16_lossy(unsafe { read_utf16_slice(drive) });
    let r = String::from_utf16_lossy(unsafe { read_utf16_slice(dir) });
    let f = String::from_utf16_lossy(unsafe { read_utf16_slice(fname) });
    let e = String::from_utf16_lossy(unsafe { read_utf16_slice(ext) });
    let joined = assemble_path(&d, &r, &f, &e);
    if let Err(err) = unsafe { write_wide_part(path, size, &joined) } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

struct VaList {
    ptr: *const u64,
}

impl VaList {
    fn new(ptr: *const u64) -> Self {
        Self { ptr }
    }

    unsafe fn next_u64(&mut self) -> u64 {
        if self.ptr.is_null() {
            return 0;
        }
        let v = unsafe { *self.ptr };
        self.ptr = unsafe { self.ptr.add(1) };
        v
    }

    unsafe fn next_i32(&mut self) -> i32 {
        unsafe { self.next_u64() as i32 }
    }

    unsafe fn next_f64(&mut self) -> f64 {
        f64::from_bits(unsafe { self.next_u64() })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LengthMod {
    Default,
    Hh,
    H,
    L,
    Ll,
    W,
}

struct FmtSpec {
    left: bool,
    plus: bool,
    space: bool,
    alt: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
    #[allow(dead_code)]
    length: LengthMod,
    spec: u8,
}

fn format_float_value(val: f64, spec: &FmtSpec) -> String {
    let upper = matches!(spec.spec, b'F' | b'E' | b'G' | b'A');
    let neg = val.is_sign_negative();
    let abs = val.abs();
    let sign = if neg {
        "-"
    } else if spec.plus {
        "+"
    } else if spec.space {
        " "
    } else {
        ""
    };
    if val.is_nan() {
        return format!("{}{}", sign, if upper { "NAN" } else { "nan" });
    }
    if val.is_infinite() {
        return format!("{}{}", sign, if upper { "INF" } else { "inf" });
    }
    let prec = spec.precision.unwrap_or(6);
    let body = match spec.spec {
        b'f' | b'F' => {
            let mut s = format!("{abs:.prec$}");
            if spec.alt && prec == 0 && !s.contains('.') {
                s.push('.');
            }
            s
        }
        b'e' | b'E' => format_scientific(abs, prec, upper, spec.alt),
        b'g' | b'G' => {
            let sig = if prec == 0 { 1 } else { prec };
            let exp = if abs == 0.0 {
                0
            } else {
                abs.log10().floor() as i32
            };
            if exp < -4 || exp >= sig as i32 {
                let mut s = format_scientific(abs, sig.saturating_sub(1), upper, spec.alt);
                if !spec.alt {
                    s = trim_trailing_zeros_exp(&s);
                }
                s
            } else {
                let frac = (sig as i32 - 1 - exp).max(0) as usize;
                let mut s = format!("{abs:.frac$}");
                if !spec.alt && s.contains('.') {
                    while s.ends_with('0') {
                        s.pop();
                    }
                    if s.ends_with('.') {
                        s.pop();
                    }
                } else if spec.alt && !s.contains('.') {
                    s.push('.');
                }
                s
            }
        }
        b'a' | b'A' => format_hex_float(abs, spec.precision, upper, spec.alt),
        _ => String::new(),
    };
    format!("{sign}{body}")
}

fn format_scientific(abs: f64, prec: usize, upper: bool, alt: bool) -> String {
    let raw = if upper {
        format!("{abs:.prec$E}")
    } else {
        format!("{abs:.prec$e}")
    };
    let sep = if upper { 'E' } else { 'e' };
    if let Some((mant, exp_str)) = raw.split_once(sep) {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        let exp_abs = exp.unsigned_abs();
        let mut m = mant.to_string();
        if alt && prec == 0 && !m.contains('.') {
            m.push('.');
        }
        format!("{m}{sep}{sign}{exp_abs:02}")
    } else {
        raw
    }
}

fn trim_trailing_zeros_exp(s: &str) -> String {
    let sep = if s.contains('E') { 'E' } else { 'e' };
    if let Some((mant, exp)) = s.split_once(sep) {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        format!("{m}{sep}{exp}")
    } else {
        s.to_string()
    }
}

fn format_hex_float(abs: f64, prec: Option<usize>, upper: bool, alt: bool) -> String {
    let prefix = if upper { "0X" } else { "0x" };
    let p_ch = if upper { 'P' } else { 'p' };
    if abs == 0.0 {
        let frac = match prec {
            Some(0) if !alt => String::new(),
            Some(n) => format!(".{}", "0".repeat(n)),
            None if alt => ".".to_string(),
            None => String::new(),
        };
        return format!("{prefix}0{frac}{p_ch}+0");
    }
    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    let (lead, exp) = if exp_bits == 0 {
        (0u8, -1022)
    } else {
        (1u8, exp_bits - 1023)
    };
    let mut hex = if upper {
        format!("{mant:013X}")
    } else {
        format!("{mant:013x}")
    };
    if let Some(p) = prec {
        if p < hex.len() {
            hex.truncate(p);
        } else {
            hex.push_str(&"0".repeat(p - hex.len()));
        }
    } else {
        while hex.ends_with('0') {
            hex.pop();
        }
    }
    let sign = if exp < 0 { '-' } else { '+' };
    let exp_abs = exp.unsigned_abs();
    if hex.is_empty() && !alt {
        format!("{prefix}{lead}{p_ch}{sign}{exp_abs}")
    } else {
        format!("{prefix}{lead}.{hex}{p_ch}{sign}{exp_abs}")
    }
}

fn apply_padding(out: &mut String, prefix: &str, body: &str, spec: &FmtSpec) {
    let total = prefix.len() + body.len();
    let pad = spec.width.saturating_sub(total);
    if spec.left {
        out.push_str(prefix);
        out.push_str(body);
        for _ in 0..pad {
            out.push(' ');
        }
    } else if spec.zero {
        out.push_str(prefix);
        for _ in 0..pad {
            out.push('0');
        }
        out.push_str(body);
    } else {
        for _ in 0..pad {
            out.push(' ');
        }
        out.push_str(prefix);
        out.push_str(body);
    }
}

fn format_signed_int(val: i64, spec: &FmtSpec) -> String {
    let neg = val < 0;
    let mag: u64 = val.unsigned_abs();
    let prefix = if neg {
        "-"
    } else if spec.plus {
        "+"
    } else if spec.space {
        " "
    } else {
        ""
    };
    let mut digits = if spec.precision == Some(0) && mag == 0 {
        String::new()
    } else {
        mag.to_string()
    };
    if let Some(p) = spec.precision {
        if digits.len() < p {
            digits = format!("{}{digits}", "0".repeat(p - digits.len()));
        }
    }
    let effective = FmtSpec {
        zero: spec.zero && spec.precision.is_none(),
        ..*spec
    };
    let mut out = String::new();
    apply_padding(&mut out, prefix, &digits, &effective);
    out
}

fn format_unsigned_int(val: u64, spec: &FmtSpec) -> String {
    let mut digits = if spec.precision == Some(0) && val == 0 {
        String::new()
    } else {
        match spec.spec {
            b'o' => format!("{val:o}"),
            b'x' => format!("{val:x}"),
            b'X' => format!("{val:X}"),
            _ => val.to_string(),
        }
    };
    let mut prefix = "";
    if spec.alt {
        match spec.spec {
            b'o' => {
                if !digits.starts_with('0') {
                    digits.insert(0, '0');
                }
            }
            b'x' if val != 0 => prefix = "0x",
            b'X' if val != 0 => prefix = "0X",
            _ => {}
        }
    }
    if let Some(p) = spec.precision {
        if digits.len() < p {
            digits = format!("{}{digits}", "0".repeat(p - digits.len()));
        }
    }
    let effective = FmtSpec {
        zero: spec.zero && spec.precision.is_none(),
        ..*spec
    };
    let mut out = String::new();
    apply_padding(&mut out, prefix, &digits, &effective);
    out
}

unsafe fn format_printf_core(
    fmt: &str,
    options: u64,
    is_wide_fmt: bool,
    arglist: *const u64,
) -> String {
    let mut va = VaList::new(arglist);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut out = String::new();
    let legacy_wide = options & OPT_LEGACY_WIDE_SPECIFIERS != 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&fmt[start..i]);
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut left = false;
        let mut plus = false;
        let mut space = false;
        let mut alt = false;
        let mut zero = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alt = true,
                b'0' => zero = true,
                _ => break,
            }
            i += 1;
        }

        let width = if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let w = unsafe { va.next_i32() };
            if w < 0 {
                left = true;
                w.unsigned_abs() as usize
            } else {
                w as usize
            }
        } else {
            let mut w = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                w = w
                    .saturating_mul(10)
                    .saturating_add((bytes[i] - b'0') as usize);
                i += 1;
            }
            w
        };

        let precision = if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let p = unsafe { va.next_i32() };
                if p < 0 { None } else { Some(p as usize) }
            } else {
                let mut p = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add((bytes[i] - b'0') as usize);
                    i += 1;
                }
                Some(p)
            }
        } else {
            None
        };

        let mut length = LengthMod::Default;
        if i < bytes.len() {
            if bytes[i] == b'h' {
                i += 1;
                if i < bytes.len() && bytes[i] == b'h' {
                    i += 1;
                    length = LengthMod::Hh;
                } else {
                    length = LengthMod::H;
                }
            } else if bytes[i] == b'l' {
                i += 1;
                if i < bytes.len() && bytes[i] == b'l' {
                    i += 1;
                    length = LengthMod::Ll;
                } else {
                    length = LengthMod::L;
                }
            } else if bytes[i] == b'I' {
                i += 1;
                if i + 1 < bytes.len() && bytes[i] == b'6' && bytes[i + 1] == b'4' {
                    i += 2;
                    length = LengthMod::Ll;
                } else if i + 1 < bytes.len() && bytes[i] == b'3' && bytes[i + 1] == b'2' {
                    i += 2;
                    length = LengthMod::Default;
                } else {
                    length = LengthMod::Ll;
                }
            } else if matches!(bytes[i], b'z' | b't' | b'j') {
                i += 1;
                length = LengthMod::Ll;
            } else if bytes[i] == b'w' {
                i += 1;
                length = LengthMod::W;
            } else if bytes[i] == b'L' {
                i += 1;
            }
        }

        if i >= bytes.len() {
            break;
        }
        let spec_ch = bytes[i];
        i += 1;

        let spec = FmtSpec {
            left,
            plus,
            space,
            alt,
            zero: zero && !left,
            width,
            precision,
            length,
            spec: spec_ch,
        };

        match spec_ch {
            b'd' | b'i' => {
                let raw = unsafe { va.next_u64() };
                let val: i64 = match length {
                    LengthMod::Hh => raw as i8 as i64,
                    LengthMod::H => raw as i16 as i64,
                    LengthMod::Ll => raw as i64,
                    _ => raw as i32 as i64,
                };
                out.push_str(&format_signed_int(val, &spec));
            }
            b'u' | b'o' | b'x' | b'X' => {
                let raw = unsafe { va.next_u64() };
                let val: u64 = match length {
                    LengthMod::Hh => raw as u8 as u64,
                    LengthMod::H => raw as u16 as u64,
                    LengthMod::Ll => raw,
                    _ => raw as u32 as u64,
                };
                out.push_str(&format_unsigned_int(val, &spec));
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let val = unsafe { va.next_f64() };
                let rendered = format_float_value(val, &spec);
                let (prefix, body) = if rendered.starts_with(['-', '+', ' ']) {
                    (&rendered[..1], &rendered[1..])
                } else {
                    ("", rendered.as_str())
                };
                let effective = FmtSpec {
                    zero: spec.zero && !val.is_nan() && !val.is_infinite(),
                    ..spec
                };
                apply_padding(&mut out, prefix, body, &effective);
            }
            b'c' | b'C' => {
                let raw = unsafe { va.next_u64() };
                let is_wide_arg = match (spec_ch, length) {
                    (_, LengthMod::L | LengthMod::W) => true,
                    (_, LengthMod::H) => false,
                    (b'C', _) => !is_wide_fmt || !legacy_wide,
                    (b'c', _) => is_wide_fmt && legacy_wide,
                    _ => false,
                };
                let ch = if is_wide_arg {
                    char::from_u32(raw as u16 as u32).unwrap_or('\u{FFFD}')
                } else {
                    (raw as u8) as char
                };
                let mut s = String::new();
                s.push(ch);
                apply_padding(
                    &mut out,
                    "",
                    &s,
                    &FmtSpec {
                        zero: false,
                        ..spec
                    },
                );
            }
            b's' | b'S' => {
                let ptr_val = unsafe { va.next_u64() as usize };
                let is_wide_arg = match (spec_ch, length) {
                    (_, LengthMod::L | LengthMod::W) => true,
                    (_, LengthMod::H) => false,
                    (b'S', _) => !is_wide_fmt || !legacy_wide,
                    (b's', _) => is_wide_fmt && legacy_wide,
                    _ => false,
                };
                let text = if ptr_val == 0 {
                    let s = "(null)";
                    if let Some(p) = precision {
                        s[..p.min(s.len())].to_string()
                    } else {
                        s.to_string()
                    }
                } else if is_wide_arg {
                    let p = ptr_val as *const u16;
                    let max_units = precision.unwrap_or(usize::MAX);
                    let mut units = Vec::new();
                    unsafe {
                        let mut k = 0usize;
                        while k < max_units {
                            let u = *p.add(k);
                            if u == 0 {
                                break;
                            }
                            units.push(u);
                            k += 1;
                        }
                    }
                    String::from_utf16_lossy(&units)
                } else {
                    let p = ptr_val as *const u8;
                    let max_bytes = precision.unwrap_or(usize::MAX);
                    let mut buf = Vec::new();
                    unsafe {
                        let mut k = 0usize;
                        while k < max_bytes {
                            let b = *p.add(k);
                            if b == 0 {
                                break;
                            }
                            buf.push(b);
                            k += 1;
                        }
                    }
                    String::from_utf8_lossy(&buf).into_owned()
                };
                apply_padding(
                    &mut out,
                    "",
                    &text,
                    &FmtSpec {
                        zero: false,
                        ..spec
                    },
                );
            }
            b'p' => {
                let val = unsafe { va.next_u64() };
                let body = format!("{val:016X}");
                apply_padding(
                    &mut out,
                    "",
                    &body,
                    &FmtSpec {
                        zero: false,
                        ..spec
                    },
                );
            }
            b'n' => {
                let dst = unsafe { va.next_u64() as usize };
                let count = if is_wide_fmt {
                    out.encode_utf16().count()
                } else {
                    out.len()
                };
                if dst != 0 {
                    unsafe {
                        match length {
                            LengthMod::Hh => *(dst as *mut i8) = count as i8,
                            LengthMod::H => *(dst as *mut i16) = count as i16,
                            LengthMod::Ll => *(dst as *mut i64) = count as i64,
                            _ => *(dst as *mut i32) = count as i32,
                        }
                    }
                }
            }
            _ => {
                out.push('%');
                out.push(spec_ch as char);
            }
        }
    }
    out
}

unsafe fn write_narrow_printf_result(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    max_count: Option<usize>,
    rendered: &str,
) -> i32 {
    let bytes = rendered.as_bytes();
    let total = bytes.len();
    if buf.is_null() || buf_count == 0 {
        return total as i32;
    }
    let limit = match max_count {
        Some(usize::MAX) => buf_count - 1,
        Some(m) => m.min(buf_count - 1),
        None => buf_count - 1,
    };
    let copy_len = total.min(limit);
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
        }
        if copy_len < buf_count {
            *buf.add(copy_len) = 0;
        }
    }
    if total <= limit {
        total as i32
    } else if options & OPT_STANDARD_SNPRINTF != 0 {
        total as i32
    } else if options & OPT_LEGACY_VSPRINTF_NULL_TERM != 0 && total == buf_count {
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, buf_count);
        }
        total as i32
    } else {
        -1
    }
}

unsafe fn write_wide_printf_result(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    max_count: Option<usize>,
    rendered: &str,
) -> i32 {
    let units: Vec<u16> = rendered.encode_utf16().collect();
    let total = units.len();
    if buf.is_null() || buf_count == 0 {
        return total as i32;
    }
    let limit = match max_count {
        Some(usize::MAX) => buf_count - 1,
        Some(m) => m.min(buf_count - 1),
        None => buf_count - 1,
    };
    let copy_len = total.min(limit);
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), buf, copy_len);
        }
        if copy_len < buf_count {
            *buf.add(copy_len) = 0;
        }
    }
    if total <= limit {
        total as i32
    } else if options & OPT_STANDARD_SNPRINTF != 0 {
        total as i32
    } else {
        -1
    }
}

pub unsafe extern "win64" fn __stdio_common_vsprintf(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    unsafe { write_narrow_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vsprintf_s(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    if rendered.len() >= buf_count {
        unsafe { *buf = 0 };
        set_ucrt_errno(UCRT_ERANGE);
        return -1;
    }
    unsafe { write_narrow_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vsnprintf_s(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    max_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    unsafe { write_narrow_printf_result(options, buf, buf_count, Some(max_count), &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vfprintf(
    options: u64,
    stream: *mut WinFile,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    let bytes = rendered.as_bytes();
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, bytes);
        (*stream).lock.unlock();
        if n == bytes.len() { n as i32 } else { -1 }
    }
}

pub unsafe extern "win64" fn __stdio_common_vswprintf(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    unsafe { write_wide_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vswprintf_s(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    if rendered.encode_utf16().count() >= buf_count {
        unsafe { *buf = 0 };
        set_ucrt_errno(UCRT_ERANGE);
        return -1;
    }
    unsafe { write_wide_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vsnwprintf_s(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    max_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    unsafe { write_wide_printf_result(options, buf, buf_count, Some(max_count), &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vfwprintf(
    options: u64,
    stream: *mut WinFile,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    let bytes = rendered.as_bytes();
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, bytes);
        (*stream).lock.unlock();
        if n == bytes.len() {
            rendered.encode_utf16().count() as i32
        } else {
            -1
        }
    }
}

unsafe fn scan_core(
    input: &str,
    fmt: &str,
    options: u64,
    is_wide_fmt: bool,
    arglist: *const u64,
) -> i32 {
    let mut va = VaList::new(arglist);
    let inp = input.as_bytes();
    let f = fmt.as_bytes();
    let mut ii = 0usize;
    let mut fi = 0usize;
    let mut assigned = 0i32;
    let secure = options & OPT_SCANF_SECURECRT != 0;
    let legacy_wide = options & OPT_SCANF_LEGACY_WIDE != 0;

    while fi < f.len() {
        if f[fi].is_ascii_whitespace() {
            while fi < f.len() && f[fi].is_ascii_whitespace() {
                fi += 1;
            }
            while ii < inp.len() && inp[ii].is_ascii_whitespace() {
                ii += 1;
            }
            continue;
        }
        if f[fi] != b'%' {
            if ii >= inp.len() || inp[ii] != f[fi] {
                break;
            }
            ii += 1;
            fi += 1;
            continue;
        }
        fi += 1;
        if fi >= f.len() {
            break;
        }
        if f[fi] == b'%' {
            if ii >= inp.len() || inp[ii] != b'%' {
                break;
            }
            ii += 1;
            fi += 1;
            continue;
        }

        let suppress = if f[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };

        let mut width: Option<usize> = None;
        while fi < f.len() && f[fi].is_ascii_digit() {
            let d = (f[fi] - b'0') as usize;
            width = Some(width.unwrap_or(0).saturating_mul(10).saturating_add(d));
            fi += 1;
        }

        let mut length = LengthMod::Default;
        if fi < f.len() {
            if f[fi] == b'h' {
                fi += 1;
                if fi < f.len() && f[fi] == b'h' {
                    fi += 1;
                    length = LengthMod::Hh;
                } else {
                    length = LengthMod::H;
                }
            } else if f[fi] == b'l' {
                fi += 1;
                if fi < f.len() && f[fi] == b'l' {
                    fi += 1;
                    length = LengthMod::Ll;
                } else {
                    length = LengthMod::L;
                }
            } else if f[fi] == b'I' {
                fi += 1;
                if fi + 1 < f.len() && f[fi] == b'6' && f[fi + 1] == b'4' {
                    fi += 2;
                    length = LengthMod::Ll;
                } else if fi + 1 < f.len() && f[fi] == b'3' && f[fi + 1] == b'2' {
                    fi += 2;
                } else {
                    length = LengthMod::Ll;
                }
            } else if matches!(f[fi], b'z' | b't' | b'j') {
                fi += 1;
                length = LengthMod::Ll;
            } else if f[fi] == b'w' {
                fi += 1;
                length = LengthMod::W;
            } else if f[fi] == b'L' {
                fi += 1;
                length = LengthMod::L;
            }
        }

        if fi >= f.len() {
            break;
        }
        let spec = f[fi];
        fi += 1;

        if spec == b'n' {
            if !suppress {
                let dst = unsafe { va.next_u64() as usize };
                if dst != 0 {
                    unsafe {
                        match length {
                            LengthMod::Hh => *(dst as *mut i8) = ii as i8,
                            LengthMod::H => *(dst as *mut i16) = ii as i16,
                            LengthMod::Ll => *(dst as *mut i64) = ii as i64,
                            _ => *(dst as *mut i32) = ii as i32,
                        }
                    }
                }
            }
            continue;
        }

        if !matches!(spec, b'c' | b'C' | b'[') {
            while ii < inp.len() && inp[ii].is_ascii_whitespace() {
                ii += 1;
            }
        }

        if ii >= inp.len() {
            if assigned == 0 {
                return UCRT_EOF;
            }
            break;
        }

        let max_w = width.unwrap_or(usize::MAX);
        match spec {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                let mut neg = false;
                if ii < end_lim && (inp[ii] == b'-' || inp[ii] == b'+') {
                    neg = inp[ii] == b'-';
                    ii += 1;
                }
                let radix: u32 = match spec {
                    b'o' => 8,
                    b'x' | b'X' | b'p' => {
                        if ii + 1 < end_lim
                            && inp[ii] == b'0'
                            && (inp[ii + 1] == b'x' || inp[ii + 1] == b'X')
                        {
                            ii += 2;
                        }
                        16
                    }
                    b'i' => {
                        if ii + 1 < end_lim
                            && inp[ii] == b'0'
                            && (inp[ii + 1] == b'x' || inp[ii + 1] == b'X')
                        {
                            ii += 2;
                            16
                        } else if ii < end_lim && inp[ii] == b'0' {
                            8
                        } else {
                            10
                        }
                    }
                    _ => 10,
                };
                let digit_start = ii;
                let mut acc: u64 = 0;
                while ii < end_lim {
                    let Some(d) = (inp[ii] as char).to_digit(radix) else {
                        break;
                    };
                    acc = acc.wrapping_mul(radix as u64).wrapping_add(d as u64);
                    ii += 1;
                }
                if ii == digit_start {
                    break;
                }
                let final_u64 = if neg { acc.wrapping_neg() } else { acc };
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    if dst != 0 {
                        unsafe {
                            if spec == b'p' {
                                *(dst as *mut usize) = final_u64 as usize;
                            } else {
                                match length {
                                    LengthMod::Hh => *(dst as *mut u8) = final_u64 as u8,
                                    LengthMod::H => *(dst as *mut u16) = final_u64 as u16,
                                    LengthMod::Ll => *(dst as *mut u64) = final_u64,
                                    _ => *(dst as *mut u32) = final_u64 as u32,
                                }
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let start = ii;
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                if ii < end_lim && (inp[ii] == b'-' || inp[ii] == b'+') {
                    ii += 1;
                }
                let mut saw_digit = false;
                while ii < end_lim && inp[ii].is_ascii_digit() {
                    saw_digit = true;
                    ii += 1;
                }
                if ii < end_lim && inp[ii] == b'.' {
                    ii += 1;
                    while ii < end_lim && inp[ii].is_ascii_digit() {
                        saw_digit = true;
                        ii += 1;
                    }
                }
                if saw_digit && ii < end_lim && (inp[ii] == b'e' || inp[ii] == b'E') {
                    let exp_pos = ii;
                    ii += 1;
                    if ii < end_lim && (inp[ii] == b'-' || inp[ii] == b'+') {
                        ii += 1;
                    }
                    let exp_digits = ii;
                    while ii < end_lim && inp[ii].is_ascii_digit() {
                        ii += 1;
                    }
                    if ii == exp_digits {
                        ii = exp_pos;
                    }
                }
                if !saw_digit {
                    break;
                }
                let Ok(val) = input[start..ii].parse::<f64>() else {
                    break;
                };
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    if dst != 0 {
                        unsafe {
                            if matches!(length, LengthMod::L | LengthMod::Ll) {
                                *(dst as *mut f64) = val;
                            } else {
                                *(dst as *mut f32) = val as f32;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b's' | b'S' => {
                let start = ii;
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                while ii < end_lim && !inp[ii].is_ascii_whitespace() {
                    ii += 1;
                }
                if ii == start {
                    break;
                }
                let token = &input[start..ii];
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    let cap = if secure {
                        unsafe { va.next_u64() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    let is_wide_arg = match (spec, length) {
                        (_, LengthMod::L | LengthMod::W) => true,
                        (_, LengthMod::H) => false,
                        (b'S', _) => !is_wide_fmt || !legacy_wide,
                        (b's', _) => is_wide_fmt && legacy_wide,
                        _ => false,
                    };
                    if dst != 0 && cap > 0 {
                        if is_wide_arg {
                            let units: Vec<u16> = token.encode_utf16().collect();
                            let n = units.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(units.as_ptr(), dst as *mut u16, n);
                                *(dst as *mut u16).add(n) = 0;
                            }
                        } else {
                            let b = token.as_bytes();
                            let n = b.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, n);
                                *(dst as *mut u8).add(n) = 0;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'c' | b'C' => {
                let count = width.unwrap_or(1);
                if ii + count > inp.len() {
                    break;
                }
                let slice = &inp[ii..ii + count];
                ii += count;
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    let cap = if secure {
                        unsafe { va.next_u64() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    let is_wide_arg = match (spec, length) {
                        (_, LengthMod::L | LengthMod::W) => true,
                        (_, LengthMod::H) => false,
                        (b'C', _) => !is_wide_fmt || !legacy_wide,
                        (b'c', _) => is_wide_fmt && legacy_wide,
                        _ => false,
                    };
                    if dst != 0 {
                        let n = slice.len().min(cap);
                        unsafe {
                            if is_wide_arg {
                                for (k, &b) in slice[..n].iter().enumerate() {
                                    *(dst as *mut u16).add(k) = b as u16;
                                }
                            } else {
                                ptr::copy_nonoverlapping(slice.as_ptr(), dst as *mut u8, n);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'[' => {
                let mut negate = false;
                if fi < f.len() && f[fi] == b'^' {
                    negate = true;
                    fi += 1;
                }
                let mut set = [false; 256];
                let mut first_in_set = true;
                while fi < f.len() {
                    if f[fi] == b']' && !first_in_set {
                        fi += 1;
                        break;
                    }
                    first_in_set = false;
                    if fi + 2 < f.len() && f[fi + 1] == b'-' && f[fi + 2] != b']' {
                        let lo = f[fi];
                        let hi = f[fi + 2];
                        for c in lo..=hi {
                            set[c as usize] = true;
                        }
                        fi += 3;
                    } else {
                        set[f[fi] as usize] = true;
                        fi += 1;
                    }
                }
                let start = ii;
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                while ii < end_lim {
                    let m = set[inp[ii] as usize];
                    if m == negate {
                        break;
                    }
                    ii += 1;
                }
                if ii == start {
                    break;
                }
                let token = &input[start..ii];
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    let cap = if secure {
                        unsafe { va.next_u64() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    let is_wide_arg = matches!(length, LengthMod::L | LengthMod::W)
                        || (is_wide_fmt && legacy_wide && length != LengthMod::H);
                    if dst != 0 && cap > 0 {
                        if is_wide_arg {
                            let units: Vec<u16> = token.encode_utf16().collect();
                            let n = units.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(units.as_ptr(), dst as *mut u16, n);
                                *(dst as *mut u16).add(n) = 0;
                            }
                        } else {
                            let b = token.as_bytes();
                            let n = b.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, n);
                                *(dst as *mut u8).add(n) = 0;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            _ => break,
        }
    }
    assigned
}

pub unsafe extern "win64" fn __stdio_common_vsscanf(
    options: u64,
    buf: *const u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let input_bytes = unsafe {
        let mut n = 0usize;
        while n < buf_count && *buf.add(n) != 0 {
            n += 1;
        }
        std::slice::from_raw_parts(buf, n)
    };
    let input_str = String::from_utf8_lossy(input_bytes);
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    unsafe { scan_core(&input_str, &fmt_str, options, false, arglist) }
}

pub unsafe extern "win64" fn __stdio_common_vswscanf(
    options: u64,
    buf: *const u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let input_units = unsafe {
        let mut n = 0usize;
        while n < buf_count && *buf.add(n) != 0 {
            n += 1;
        }
        std::slice::from_raw_parts(buf, n)
    };
    let input_str = String::from_utf16_lossy(input_units);
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    unsafe { scan_core(&input_str, &fmt_str, options, true, arglist) }
}

pub unsafe extern "win64" fn __stdio_common_vfscanf(
    options: u64,
    stream: *mut WinFile,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let mut line = Vec::new();
    unsafe {
        (*stream).lock.lock();
        let mut b = [0u8; 1];
        while line.len() < 4096 {
            if read_bytes_locked(&mut *stream, &mut b) == 0 {
                break;
            }
            line.push(b[0]);
            if b[0] == b'\n' {
                break;
            }
        }
        (*stream).lock.unlock();
    }
    if line.is_empty() {
        return UCRT_EOF;
    }
    let input_str = String::from_utf8_lossy(&line);
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    unsafe { scan_core(&input_str, &fmt_str, options, false, arglist) }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "__acrt_iob_func" => __acrt_iob_func as *const () as usize,
        "__p__commode" => __p__commode as *const () as usize,
        "__stdio_common_vfprintf" => __stdio_common_vfprintf as *const () as usize,
        "__stdio_common_vfwprintf" => __stdio_common_vfwprintf as *const () as usize,
        "__stdio_common_vsnprintf_s" => __stdio_common_vsnprintf_s as *const () as usize,
        "__stdio_common_vsnwprintf_s" => __stdio_common_vsnwprintf_s as *const () as usize,
        "__stdio_common_vsprintf" => __stdio_common_vsprintf as *const () as usize,
        "__stdio_common_vsprintf_s" => __stdio_common_vsprintf_s as *const () as usize,
        "__stdio_common_vsscanf" => __stdio_common_vsscanf as *const () as usize,
        "__stdio_common_vswprintf" => __stdio_common_vswprintf as *const () as usize,
        "__stdio_common_vswprintf_s" => __stdio_common_vswprintf_s as *const () as usize,
        "__stdio_common_vswscanf" => __stdio_common_vswscanf as *const () as usize,
        "__stdio_common_vfscanf" => __stdio_common_vfscanf as *const () as usize,
        "_close" => _close as *const () as usize,
        "_fseeki64" => _fseeki64 as *const () as usize,
        "_ftelli64" => _ftelli64 as *const () as usize,
        "_get_stream_buffer_pointers" => _get_stream_buffer_pointers as *const () as usize,
        "_lock_file" => _lock_file as *const () as usize,
        "_lseeki64" => _lseeki64 as *const () as usize,
        "_open" => _open as *const () as usize,
        "_read" => _read as *const () as usize,
        "_set_fmode" => _set_fmode as *const () as usize,
        "_get_fmode" => _get_fmode as *const () as usize,
        "_unlock_file" => _unlock_file as *const () as usize,
        "_wfopen" => _wfopen as *const () as usize,
        "_wfopen_s" => _wfopen_s as *const () as usize,
        "_wfsopen" => _wfsopen as *const () as usize,
        "_wopen" => _wopen as *const () as usize,
        "_write" => _write as *const () as usize,
        "_wstat64" => _wstat64 as *const () as usize,
        "_wstat64i32" => _wstat64i32 as *const () as usize,
        "_stat64" => _stat64 as *const () as usize,
        "_stat64i32" => _stat64i32 as *const () as usize,
        "_fstat64" => _fstat64 as *const () as usize,
        "_wchmod" => _wchmod as *const () as usize,
        "_wutime64" => _wutime64 as *const () as usize,
        "_wremove" => _wremove as *const () as usize,
        "_fsopen" => _fsopen as *const () as usize,
        "freopen_s" => freopen_s as *const () as usize,
        "fclose" => fclose as *const () as usize,
        "feof" => feof as *const () as usize,
        "ferror" => ferror as *const () as usize,
        "clearerr" => clearerr as *const () as usize,
        "fflush" => fflush as *const () as usize,
        "fgetc" => fgetc as *const () as usize,
        "getc" => getc as *const () as usize,
        "fgetpos" => fgetpos as *const () as usize,
        "fopen" => fopen as *const () as usize,
        "fopen_s" => fopen_s as *const () as usize,
        "fputc" => fputc as *const () as usize,
        "putc" => putc as *const () as usize,
        "puts" => puts as *const () as usize,
        "putchar" => putchar as *const () as usize,
        "fgets" => fgets as *const () as usize,
        "fputs" => fputs as *const () as usize,
        "fread" => fread as *const () as usize,
        "fseek" => fseek as *const () as usize,
        "fsetpos" => fsetpos as *const () as usize,
        "ftell" => ftell as *const () as usize,
        "fwrite" => fwrite as *const () as usize,
        "remove" => remove as *const () as usize,
        "rename" => rename as *const () as usize,
        "_wrename" => _wrename as *const () as usize,
        "rewind" => rewind as *const () as usize,
        "setvbuf" => setvbuf as *const () as usize,
        "ungetc" => ungetc as *const () as usize,
        "_fileno" => _fileno as *const () as usize,
        "_open_osfhandle" => _open_osfhandle as *const () as usize,
        "_get_osfhandle" => _get_osfhandle as *const () as usize,
        "_access" => _access as *const () as usize,
        "_waccess" => _waccess as *const () as usize,
        "_mkdir" => _mkdir as *const () as usize,
        "_wmkdir" => _wmkdir as *const () as usize,
        "_rmdir" => _rmdir as *const () as usize,
        "_wrmdir" => _wrmdir as *const () as usize,
        "_getcwd" => _getcwd as *const () as usize,
        "_wgetcwd" => _wgetcwd as *const () as usize,
        "_chdir" => _chdir as *const () as usize,
        "_wchdir" => _wchdir as *const () as usize,
        "_fullpath" => _fullpath as *const () as usize,
        "_wfullpath" => _wfullpath as *const () as usize,
        "_splitpath_s" => _splitpath_s as *const () as usize,
        "_wsplitpath_s" => _wsplitpath_s as *const () as usize,
        "_makepath_s" => _makepath_s as *const () as usize,
        "_wmakepath_s" => _wmakepath_s as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
