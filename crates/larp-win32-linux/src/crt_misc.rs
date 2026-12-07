use std::cell::{Cell, UnsafeCell};
use std::cmp::Ordering;
use std::ffi::c_void;
use std::ptr;

use crate::crt_runtime::{linux_errno_to_ucrt, set_ucrt_errno};

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const _TRUNCATE: usize = usize::MAX;

#[repr(transparent)]
struct SyncCell<T>(UnsafeCell<T>);

unsafe impl<T> Sync for SyncCell<T> {}

impl<T> SyncCell<T> {
    const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    fn get(&self) -> *mut T {
        self.0.get()
    }
}

// MSVC struct tm is 36 bytes (9 i32s), smaller than Linux 56-byte libc::tm.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinTm {
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    tm_mday: i32,
    tm_mon: i32,
    tm_year: i32,
    tm_wday: i32,
    tm_yday: i32,
    tm_isdst: i32,
}

#[repr(C)]
struct Timeb64 {
    time: i64,
    millitm: u16,
    timezone: i16,
    dstflag: i16,
    _pad: u16,
}

#[repr(C)]
struct WinDivT {
    quot: i32,
    rem: i32,
}

#[repr(C)]
struct WinLlDivT {
    quot: i64,
    rem: i64,
}

#[repr(C)]
struct WinLconv {
    decimal_point: *const u8,
    thousands_sep: *const u8,
    grouping: *const u8,
    int_curr_symbol: *const u8,
    currency_symbol: *const u8,
    mon_decimal_point: *const u8,
    mon_thousands_sep: *const u8,
    mon_grouping: *const u8,
    positive_sign: *const u8,
    negative_sign: *const u8,
    int_frac_digits: i8,
    frac_digits: i8,
    p_cs_precedes: i8,
    p_sep_by_space: i8,
    n_cs_precedes: i8,
    n_sep_by_space: i8,
    p_sign_posn: i8,
    n_sign_posn: i8,
    _w_decimal_point: *const u16,
    _w_thousands_sep: *const u16,
    _w_int_curr_symbol: *const u16,
    _w_currency_symbol: *const u16,
    _w_mon_decimal_point: *const u16,
    _w_mon_thousands_sep: *const u16,
    _w_positive_sign: *const u16,
    _w_negative_sign: *const u16,
}

static DOT_A: &[u8] = b".\0";
static EMPTY_A: &[u8] = b"\0";
static C_LOCALE_A: &[u8] = b"C\0";
static DOT_W: [u16; 2] = [b'.' as u16, 0];
static EMPTY_W: [u16; 1] = [0];

static C_LCONV: SyncCell<WinLconv> = SyncCell::new(WinLconv {
    decimal_point: DOT_A.as_ptr(),
    thousands_sep: EMPTY_A.as_ptr(),
    grouping: EMPTY_A.as_ptr(),
    int_curr_symbol: EMPTY_A.as_ptr(),
    currency_symbol: EMPTY_A.as_ptr(),
    mon_decimal_point: EMPTY_A.as_ptr(),
    mon_thousands_sep: EMPTY_A.as_ptr(),
    mon_grouping: EMPTY_A.as_ptr(),
    positive_sign: EMPTY_A.as_ptr(),
    negative_sign: EMPTY_A.as_ptr(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    _w_decimal_point: DOT_W.as_ptr(),
    _w_thousands_sep: EMPTY_W.as_ptr(),
    _w_int_curr_symbol: EMPTY_W.as_ptr(),
    _w_currency_symbol: EMPTY_W.as_ptr(),
    _w_mon_decimal_point: EMPTY_W.as_ptr(),
    _w_mon_thousands_sep: EMPTY_W.as_ptr(),
    _w_positive_sign: EMPTY_W.as_ptr(),
    _w_negative_sign: EMPTY_W.as_ptr(),
});

const fn build_pctype_table() -> [u16; 257] {
    let mut t = [0u16; 257];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut flags = 0u16;
        if b >= b'A' && b <= b'Z' {
            flags |= 0x0001;
        }
        if b >= b'a' && b <= b'z' {
            flags |= 0x0002;
        }
        if b >= b'0' && b <= b'9' {
            flags |= 0x0004;
        }
        if b == b' ' || (b >= 0x09 && b <= 0x0D) {
            flags |= 0x0008;
        }
        if (b >= 0x21 && b <= 0x2F)
            || (b >= 0x3A && b <= 0x40)
            || (b >= 0x5B && b <= 0x60)
            || (b >= 0x7B && b <= 0x7E)
        {
            flags |= 0x0010;
        }
        if b < 0x20 || b == 0x7F {
            flags |= 0x0020;
        }
        if b == b' ' || b == b'\t' {
            flags |= 0x0040;
        }
        if (b >= b'0' && b <= b'9') || (b >= b'A' && b <= b'F') || (b >= b'a' && b <= b'f') {
            flags |= 0x0080;
        }
        t[i + 1] = flags;
        i += 1;
    }
    t
}

static PCTYPE_TABLE: [u16; 257] = build_pctype_table();

thread_local! {
    static RAND_STATE: Cell<u32> = const { Cell::new(1) };
    static THREAD_LOCALE_MODE: Cell<i32> = const { Cell::new(2) };
    static TLS_GMTIME: UnsafeCell<WinTm> = const { UnsafeCell::new(WinTm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    }) };
    static TLS_LOCALTIME: UnsafeCell<WinTm> = const { UnsafeCell::new(WinTm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    }) };
}

unsafe extern "C" {
    static timezone: libc::c_long;
    static daylight: libc::c_int;
    fn tzset();
    fn timegm(tm: *mut libc::tm) -> libc::time_t;
}

fn digit_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'z' => Some((b - b'a' + 10) as u32),
        b'A'..=b'Z' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

struct ParsedInt {
    mag: u64,
    neg: bool,
    overflow: bool,
    consumed: usize,
}

fn parse_int_from<F: Fn(usize) -> Option<u8>>(get: F, base: i32) -> ParsedInt {
    if base != 0 && !(2..=36).contains(&base) {
        set_ucrt_errno(EINVAL);
        return ParsedInt {
            mag: 0,
            neg: false,
            overflow: false,
            consumed: 0,
        };
    }
    let mut i = 0usize;
    while let Some(b) = get(i) {
        if !is_c_space(b) {
            break;
        }
        i += 1;
    }
    let mut neg = false;
    if let Some(b) = get(i) {
        if b == b'-' {
            neg = true;
            i += 1;
        } else if b == b'+' {
            i += 1;
        }
    }
    let radix: u32 = if base == 0 {
        if get(i) == Some(b'0') {
            if matches!(get(i + 1), Some(b'x' | b'X'))
                && get(i + 2).and_then(digit_val).is_some_and(|d| d < 16)
            {
                i += 2;
                16
            } else {
                8
            }
        } else {
            10
        }
    } else if base == 16 {
        if get(i) == Some(b'0')
            && matches!(get(i + 1), Some(b'x' | b'X'))
            && get(i + 2).and_then(digit_val).is_some_and(|d| d < 16)
        {
            i += 2;
        }
        16
    } else {
        base as u32
    };

    let mut mag = 0u64;
    let mut overflow = false;
    let mut any = false;
    while let Some(b) = get(i) {
        let Some(d) = digit_val(b) else { break };
        if d >= radix {
            break;
        }
        any = true;
        match mag
            .checked_mul(radix as u64)
            .and_then(|v| v.checked_add(d as u64))
        {
            Some(v) => mag = v,
            None => overflow = true,
        }
        i += 1;
    }
    ParsedInt {
        mag,
        neg,
        overflow,
        consumed: if any { i } else { 0 },
    }
}

fn finish_i32(p: ParsedInt) -> i32 {
    if p.neg {
        if p.overflow || p.mag > (i32::MAX as u64 + 1) {
            set_ucrt_errno(ERANGE);
            i32::MIN
        } else {
            (0u64.wrapping_sub(p.mag)) as i64 as i32
        }
    } else if p.overflow || p.mag > i32::MAX as u64 {
        set_ucrt_errno(ERANGE);
        i32::MAX
    } else {
        p.mag as i32
    }
}

fn finish_u32(p: ParsedInt) -> u32 {
    if p.overflow || p.mag > u32::MAX as u64 {
        set_ucrt_errno(ERANGE);
        u32::MAX
    } else if p.neg {
        (p.mag as u32).wrapping_neg()
    } else {
        p.mag as u32
    }
}

fn finish_i64(p: ParsedInt) -> i64 {
    if p.neg {
        if p.overflow || p.mag > (i64::MAX as u64 + 1) {
            set_ucrt_errno(ERANGE);
            i64::MIN
        } else {
            0u64.wrapping_sub(p.mag) as i64
        }
    } else if p.overflow || p.mag > i64::MAX as u64 {
        set_ucrt_errno(ERANGE);
        i64::MAX
    } else {
        p.mag as i64
    }
}

fn finish_u64(p: ParsedInt) -> u64 {
    if p.overflow {
        set_ucrt_errno(ERANGE);
        u64::MAX
    } else if p.neg {
        p.mag.wrapping_neg()
    } else {
        p.mag
    }
}

fn parse_narrow_int(s: *const u8, endptr: *mut *mut u8, base: i32) -> ParsedInt {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return ParsedInt {
            mag: 0,
            neg: false,
            overflow: false,
            consumed: 0,
        };
    }
    let p = parse_int_from(
        |idx| {
            let b = unsafe { *s.add(idx) };
            if b == 0 { None } else { Some(b) }
        },
        base,
    );
    if !endptr.is_null() {
        unsafe { *endptr = s.add(p.consumed) as *mut u8 };
    }
    p
}

fn parse_wide_int(s: *const u16, endptr: *mut *mut u16, base: i32) -> ParsedInt {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return ParsedInt {
            mag: 0,
            neg: false,
            overflow: false,
            consumed: 0,
        };
    }
    let p = parse_int_from(
        |idx| {
            let c = unsafe { *s.add(idx) };
            if c == 0 || c > 0x7F {
                None
            } else {
                Some(c as u8)
            }
        },
        base,
    );
    if !endptr.is_null() {
        unsafe { *endptr = s.add(p.consumed) as *mut u16 };
    }
    p
}

unsafe extern "win64" fn win_strtol(s: *const u8, endptr: *mut *mut u8, base: i32) -> i32 {
    finish_i32(parse_narrow_int(s, endptr, base))
}

unsafe extern "win64" fn win_strtoul(s: *const u8, endptr: *mut *mut u8, base: i32) -> u32 {
    finish_u32(parse_narrow_int(s, endptr, base))
}

unsafe extern "win64" fn win_strtoll(s: *const u8, endptr: *mut *mut u8, base: i32) -> i64 {
    finish_i64(parse_narrow_int(s, endptr, base))
}

unsafe extern "win64" fn win_strtoull(s: *const u8, endptr: *mut *mut u8, base: i32) -> u64 {
    finish_u64(parse_narrow_int(s, endptr, base))
}

unsafe extern "win64" fn win_atoi(s: *const u8) -> i32 {
    finish_i32(parse_narrow_int(s, ptr::null_mut(), 10))
}

unsafe extern "win64" fn win_atoll(s: *const u8) -> i64 {
    finish_i64(parse_narrow_int(s, ptr::null_mut(), 10))
}

unsafe extern "win64" fn win_strtod(s: *const u8, endptr: *mut *mut u8) -> f64 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let err_ptr = unsafe { libc::__errno_location() };
    let saved = unsafe { *err_ptr };
    unsafe { *err_ptr = 0 };
    let mut end: *mut libc::c_char = ptr::null_mut();
    let val = unsafe { libc::strtod(s.cast(), &mut end) };
    let err = unsafe { *err_ptr };
    unsafe { *err_ptr = saved };
    if err != 0 {
        set_ucrt_errno(linux_errno_to_ucrt(err));
    }
    if !endptr.is_null() {
        unsafe { *endptr = end.cast() };
    }
    val
}

unsafe extern "win64" fn win_strtof(s: *const u8, endptr: *mut *mut u8) -> f32 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let err_ptr = unsafe { libc::__errno_location() };
    let saved = unsafe { *err_ptr };
    unsafe { *err_ptr = 0 };
    let mut end: *mut libc::c_char = ptr::null_mut();
    let val = unsafe { libc::strtof(s.cast(), &mut end) };
    let err = unsafe { *err_ptr };
    unsafe { *err_ptr = saved };
    if err != 0 {
        set_ucrt_errno(linux_errno_to_ucrt(err));
    }
    if !endptr.is_null() {
        unsafe { *endptr = end.cast() };
    }
    val
}

unsafe extern "win64" fn win_atof(s: *const u8) -> f64 {
    unsafe { win_strtod(s, ptr::null_mut()) }
}

unsafe extern "win64" fn win_wcstol(s: *const u16, endptr: *mut *mut u16, base: i32) -> i32 {
    finish_i32(parse_wide_int(s, endptr, base))
}

unsafe extern "win64" fn win_wcstoul(s: *const u16, endptr: *mut *mut u16, base: i32) -> u32 {
    finish_u32(parse_wide_int(s, endptr, base))
}

unsafe extern "win64" fn win_wcstoll(s: *const u16, endptr: *mut *mut u16, base: i32) -> i64 {
    finish_i64(parse_wide_int(s, endptr, base))
}

unsafe extern "win64" fn win_wcstoull(s: *const u16, endptr: *mut *mut u16, base: i32) -> u64 {
    finish_u64(parse_wide_int(s, endptr, base))
}

unsafe extern "win64" fn win_wtoi(s: *const u16) -> i32 {
    finish_i32(parse_wide_int(s, ptr::null_mut(), 10))
}

fn copy_wide_ascii_prefix(s: *const u16) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || c > 0x7F {
            break;
        }
        buf.push(c as u8);
        i += 1;
    }
    buf.push(0);
    buf
}

unsafe extern "win64" fn win_wcstod(s: *const u16, endptr: *mut *mut u16) -> f64 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let buf = copy_wide_ascii_prefix(s);
    let mut end_narrow: *mut u8 = ptr::null_mut();
    let val = unsafe { win_strtod(buf.as_ptr(), &mut end_narrow) };
    if !endptr.is_null() {
        let off = unsafe { end_narrow.offset_from(buf.as_ptr()) } as usize;
        unsafe { *endptr = s.add(off) as *mut u16 };
    }
    val
}

unsafe extern "win64" fn win_wcstof(s: *const u16, endptr: *mut *mut u16) -> f32 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let buf = copy_wide_ascii_prefix(s);
    let mut end_narrow: *mut u8 = ptr::null_mut();
    let val = unsafe { win_strtof(buf.as_ptr(), &mut end_narrow) };
    if !endptr.is_null() {
        let off = unsafe { end_narrow.offset_from(buf.as_ptr()) } as usize;
        unsafe { *endptr = s.add(off) as *mut u16 };
    }
    val
}

fn format_uint_radix(mut val: u64, neg: bool, radix: i32, out: &mut Vec<u8>) {
    let r = radix as u64;
    let mut tmp = [0u8; 65];
    let mut n = 0usize;
    loop {
        let d = (val % r) as u8;
        tmp[n] = if d < 10 { b'0' + d } else { b'a' + (d - 10) };
        n += 1;
        val /= r;
        if val == 0 {
            break;
        }
    }
    if neg {
        out.push(b'-');
    }
    while n > 0 {
        n -= 1;
        out.push(tmp[n]);
    }
    out.push(0);
}

unsafe extern "win64" fn win_itoa(val: i32, buf: *mut u8, radix: i32) -> *mut u8 {
    if buf.is_null() || !(2..=36).contains(&radix) {
        set_ucrt_errno(EINVAL);
        return buf;
    }
    let mut out = Vec::with_capacity(34);
    if radix == 10 && val < 0 {
        format_uint_radix(val.unsigned_abs() as u64, true, radix, &mut out);
    } else {
        format_uint_radix(val as u32 as u64, false, radix, &mut out);
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    buf
}

unsafe extern "win64" fn win_itoa_s(val: i32, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if buf.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        unsafe { *buf = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut out = Vec::with_capacity(34);
    if radix == 10 && val < 0 {
        format_uint_radix(val.unsigned_abs() as u64, true, radix, &mut out);
    } else {
        format_uint_radix(val as u32 as u64, false, radix, &mut out);
    }
    if out.len() > size {
        unsafe { *buf = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    0
}

unsafe extern "win64" fn win_i64toa_s(val: i64, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if buf.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        unsafe { *buf = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut out = Vec::with_capacity(66);
    if radix == 10 && val < 0 {
        format_uint_radix(val.unsigned_abs(), true, radix, &mut out);
    } else {
        format_uint_radix(val as u64, false, radix, &mut out);
    }
    if out.len() > size {
        unsafe { *buf = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    0
}

unsafe extern "win64" fn win_ui64toa_s(val: u64, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if buf.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        unsafe { *buf = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut out = Vec::with_capacity(66);
    format_uint_radix(val, false, radix, &mut out);
    if out.len() > size {
        unsafe { *buf = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    0
}

unsafe fn utf16_to_utf8_string(src: *const u16) -> String {
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let slice = unsafe { std::slice::from_raw_parts(src, len) };
    String::from_utf16_lossy(slice)
}

unsafe extern "win64" fn win_wcstombs(dst: *mut u8, src: *const u16, count: usize) -> usize {
    if src.is_null() {
        set_ucrt_errno(EINVAL);
        return usize::MAX;
    }
    let s = unsafe { utf16_to_utf8_string(src) };
    let bytes = s.as_bytes();
    if dst.is_null() {
        return bytes.len();
    }
    let copy = bytes.len().min(count);
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy) };
    if copy < count {
        unsafe { *dst.add(copy) = 0 };
    }
    copy
}

unsafe extern "win64" fn win_wcstombs_s(
    ret_val: *mut usize,
    dst: *mut u8,
    dst_size: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if !ret_val.is_null() {
        unsafe { *ret_val = 0 };
    }
    if src.is_null() || (dst.is_null() && dst_size > 0) || (!dst.is_null() && dst_size == 0) {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let s = unsafe { utf16_to_utf8_string(src) };
    let bytes = s.as_bytes();
    if dst.is_null() {
        if !ret_val.is_null() {
            unsafe { *ret_val = bytes.len() + 1 };
        }
        return 0;
    }
    let avail = dst_size - 1;
    let max_copy = if count == _TRUNCATE {
        avail
    } else {
        count.min(bytes.len())
    };
    if count != _TRUNCATE && max_copy > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    let copy = bytes.len().min(max_copy);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy);
        *dst.add(copy) = 0;
    }
    if !ret_val.is_null() {
        unsafe { *ret_val = copy + 1 };
    }
    if count == _TRUNCATE && bytes.len() > avail {
        STRUNCATE
    } else {
        0
    }
}

unsafe extern "win64" fn win_mbstowcs(dst: *mut u16, src: *const u8, count: usize) -> usize {
    if src.is_null() {
        set_ucrt_errno(EINVAL);
        return usize::MAX;
    }
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(src, len) };
    let utf16: Vec<u16> = String::from_utf8_lossy(bytes).encode_utf16().collect();
    if dst.is_null() {
        return utf16.len();
    }
    let copy = utf16.len().min(count);
    unsafe { ptr::copy_nonoverlapping(utf16.as_ptr(), dst, copy) };
    if copy < count {
        unsafe { *dst.add(copy) = 0 };
    }
    copy
}

unsafe extern "win64" fn win_mbstowcs_s(
    ret_val: *mut usize,
    dst: *mut u16,
    dst_size: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if !ret_val.is_null() {
        unsafe { *ret_val = 0 };
    }
    if src.is_null() || (dst.is_null() && dst_size > 0) || (!dst.is_null() && dst_size == 0) {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(src, len) };
    let utf16: Vec<u16> = String::from_utf8_lossy(bytes).encode_utf16().collect();
    if dst.is_null() {
        if !ret_val.is_null() {
            unsafe { *ret_val = utf16.len() + 1 };
        }
        return 0;
    }
    let avail = dst_size - 1;
    let max_copy = if count == _TRUNCATE {
        avail
    } else {
        count.min(utf16.len())
    };
    if count != _TRUNCATE && max_copy > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    let copy = utf16.len().min(max_copy);
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), dst, copy);
        *dst.add(copy) = 0;
    }
    if !ret_val.is_null() {
        unsafe { *ret_val = copy + 1 };
    }
    if count == _TRUNCATE && utf16.len() > avail {
        STRUNCATE
    } else {
        0
    }
}

unsafe extern "win64" fn win_mbtowc(pwc: *mut u16, s: *const u8, n: usize) -> i32 {
    if s.is_null() {
        return 0;
    }
    if n == 0 {
        return -1;
    }
    let b = unsafe { *s };
    if b == 0 {
        if !pwc.is_null() {
            unsafe { *pwc = 0 };
        }
        return 0;
    }
    if !pwc.is_null() {
        unsafe { *pwc = b as u16 };
    }
    1
}

unsafe extern "win64" fn win_wctomb(s: *mut u8, wc: u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    if wc > 0xFF {
        set_ucrt_errno(42);
        return -1;
    }
    unsafe { *s = wc as u8 };
    1
}

fn c_tm_to_win(c: &libc::tm) -> WinTm {
    WinTm {
        tm_sec: c.tm_sec,
        tm_min: c.tm_min,
        tm_hour: c.tm_hour,
        tm_mday: c.tm_mday,
        tm_mon: c.tm_mon,
        tm_year: c.tm_year,
        tm_wday: c.tm_wday,
        tm_yday: c.tm_yday,
        tm_isdst: c.tm_isdst,
    }
}

fn win_tm_to_c(w: &WinTm) -> libc::tm {
    let mut c: libc::tm = unsafe { std::mem::zeroed() };
    c.tm_sec = w.tm_sec;
    c.tm_min = w.tm_min;
    c.tm_hour = w.tm_hour;
    c.tm_mday = w.tm_mday;
    c.tm_mon = w.tm_mon;
    c.tm_year = w.tm_year;
    c.tm_wday = w.tm_wday;
    c.tm_yday = w.tm_yday;
    c.tm_isdst = w.tm_isdst;
    c
}

unsafe extern "win64" fn win_time64(out: *mut i64) -> i64 {
    let t = unsafe { libc::time(ptr::null_mut()) };
    if !out.is_null() {
        unsafe { *out = t };
    }
    t
}

unsafe extern "win64" fn win_difftime64(t1: i64, t0: i64) -> f64 {
    (t1 - t0) as f64
}

unsafe extern "win64" fn win_ftime64_s(tb: *mut Timeb64) -> i32 {
    if tb.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
    let (tz_mins, dst) = unsafe {
        tzset();
        ((timezone / 60) as i16, daylight as i16)
    };
    unsafe {
        (*tb).time = ts.tv_sec;
        (*tb).millitm = (ts.tv_nsec / 1_000_000) as u16;
        (*tb).timezone = tz_mins;
        (*tb).dstflag = dst;
        (*tb)._pad = 0;
    }
    0
}

unsafe extern "win64" fn win_ftime64(tb: *mut Timeb64) {
    let _ = unsafe { win_ftime64_s(tb) };
}

unsafe extern "win64" fn win_gmtime64_s(out: *mut WinTm, timer: *const i64) -> i32 {
    if out.is_null() || timer.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let t = unsafe { *timer };
    if t < 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut c_tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::gmtime_r(&t, &mut c_tm) };
    if res.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = c_tm_to_win(&c_tm) };
    0
}

unsafe extern "win64" fn win_gmtime64(timer: *const i64) -> *mut WinTm {
    TLS_GMTIME.with(|cell| {
        let ptr = cell.get();
        if unsafe { win_gmtime64_s(ptr, timer) } == 0 {
            ptr
        } else {
            ptr::null_mut()
        }
    })
}

unsafe extern "win64" fn win_localtime64_s(out: *mut WinTm, timer: *const i64) -> i32 {
    if out.is_null() || timer.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let t = unsafe { *timer };
    if t < 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut c_tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::localtime_r(&t, &mut c_tm) };
    if res.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = c_tm_to_win(&c_tm) };
    0
}

unsafe extern "win64" fn win_localtime64(timer: *const i64) -> *mut WinTm {
    TLS_LOCALTIME.with(|cell| {
        let ptr = cell.get();
        if unsafe { win_localtime64_s(ptr, timer) } == 0 {
            ptr
        } else {
            ptr::null_mut()
        }
    })
}

unsafe extern "win64" fn win_mktime64(tm: *mut WinTm) -> i64 {
    if tm.is_null() {
        set_ucrt_errno(EINVAL);
        return -1;
    }
    let mut c_tm = win_tm_to_c(unsafe { &*tm });
    let t = unsafe { libc::mktime(&mut c_tm) };
    if t != -1 {
        unsafe { *tm = c_tm_to_win(&c_tm) };
    }
    t
}

unsafe extern "win64" fn win_mkgmtime64(tm: *mut WinTm) -> i64 {
    if tm.is_null() {
        set_ucrt_errno(EINVAL);
        return -1;
    }
    let mut c_tm = win_tm_to_c(unsafe { &*tm });
    let t = unsafe { timegm(&mut c_tm) };
    if t != -1 {
        unsafe { *tm = c_tm_to_win(&c_tm) };
    }
    t
}

unsafe extern "win64" fn win_strftime(
    buf: *mut u8,
    maxsize: usize,
    fmt: *const u8,
    tm: *const WinTm,
) -> usize {
    if buf.is_null() || maxsize == 0 || fmt.is_null() || tm.is_null() {
        set_ucrt_errno(EINVAL);
        return 0;
    }
    let c_tm = win_tm_to_c(unsafe { &*tm });
    unsafe { libc::strftime(buf.cast(), maxsize, fmt.cast(), &c_tm) }
}

unsafe extern "win64" fn win_wcsftime(
    buf: *mut u16,
    maxsize: usize,
    fmt: *const u16,
    tm: *const WinTm,
) -> usize {
    if buf.is_null() || maxsize == 0 || fmt.is_null() || tm.is_null() {
        set_ucrt_errno(EINVAL);
        return 0;
    }
    let mut fmt_utf8 = unsafe { utf16_to_utf8_string(fmt) }.into_bytes();
    fmt_utf8.push(0);
    let mut tmp = vec![0u8; maxsize.saturating_mul(4).max(64)];
    let c_tm = win_tm_to_c(unsafe { &*tm });
    let n = unsafe {
        libc::strftime(
            tmp.as_mut_ptr().cast(),
            tmp.len(),
            fmt_utf8.as_ptr().cast(),
            &c_tm,
        )
    };
    if n == 0 {
        unsafe { *buf = 0 };
        return 0;
    }
    let utf16: Vec<u16> = String::from_utf8_lossy(&tmp[..n]).encode_utf16().collect();
    if utf16.len() >= maxsize {
        unsafe { *buf = 0 };
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), buf, utf16.len());
        *buf.add(utf16.len()) = 0;
    }
    utf16.len()
}

unsafe extern "win64" fn win_tzset() {
    unsafe { tzset() };
}

unsafe extern "win64" fn win_get_timezone(seconds: *mut i32) -> i32 {
    if seconds.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        tzset();
        *seconds = timezone as i32;
    }
    0
}

unsafe extern "win64" fn win_get_daylight(hours: *mut i32) -> i32 {
    if hours.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        tzset();
        *hours = daylight;
    }
    0
}

unsafe extern "win64" fn win_setlocale(_category: i32, _locale: *const u8) -> *const u8 {
    C_LOCALE_A.as_ptr()
}

unsafe extern "win64" fn win_create_locale(_category: i32, _locale: *const u8) -> *mut c_void {
    Box::into_raw(Box::new(0usize)).cast()
}

unsafe extern "win64" fn win_free_locale(locale: *mut c_void) {
    if !locale.is_null() {
        unsafe { drop(Box::from_raw(locale as *mut usize)) };
    }
}

unsafe extern "win64" fn win_configthreadlocale(flag: i32) -> i32 {
    THREAD_LOCALE_MODE.with(|cell| {
        let prev = cell.get();
        if flag == 1 || flag == 2 {
            cell.set(flag);
        }
        prev
    })
}

unsafe extern "win64" fn win_localeconv() -> *mut WinLconv {
    C_LCONV.get()
}

unsafe extern "win64" fn win_pctype_func() -> *const u16 {
    unsafe { PCTYPE_TABLE.as_ptr().add(1) }
}

unsafe extern "win64" fn win_mb_cur_max_func() -> i32 {
    1
}

unsafe extern "win64" fn win_putenv_s(name: *const u8, value: *const u8) -> i32 {
    if name.is_null() || value.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let rc = if unsafe { *value } == 0 {
        unsafe { libc::unsetenv(name.cast()) }
    } else {
        unsafe { libc::setenv(name.cast(), value.cast(), 1) }
    };
    if rc == 0 {
        0
    } else {
        let err = linux_errno_to_ucrt(unsafe { *libc::__errno_location() });
        set_ucrt_errno(err);
        err
    }
}

unsafe extern "win64" fn win_qsort(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*const c_void, *const c_void) -> i32>,
) {
    let Some(cmp) = compare else { return };
    if base.is_null() || num <= 1 || width == 0 {
        return;
    }
    let base_u8 = base as *mut u8;
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { base_u8.add(a * width) } as *const c_void;
        let pb = unsafe { base_u8.add(b * width) } as *const c_void;
        unsafe { cmp(pa, pb) }.cmp(&0)
    });
    let mut tmp = vec![0u8; num * width];
    for (dst_idx, &src_idx) in indices.iter().enumerate() {
        unsafe {
            ptr::copy_nonoverlapping(
                base_u8.add(src_idx * width),
                tmp.as_mut_ptr().add(dst_idx * width),
                width,
            );
        }
    }
    unsafe { ptr::copy_nonoverlapping(tmp.as_ptr(), base_u8, num * width) };
}

unsafe extern "win64" fn win_qsort_s(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32>,
    context: *mut c_void,
) {
    let Some(cmp) = compare else { return };
    if base.is_null() || num <= 1 || width == 0 {
        return;
    }
    let base_u8 = base as *mut u8;
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { base_u8.add(a * width) } as *const c_void;
        let pb = unsafe { base_u8.add(b * width) } as *const c_void;
        unsafe { cmp(context, pa, pb) }.cmp(&0)
    });
    let mut tmp = vec![0u8; num * width];
    for (dst_idx, &src_idx) in indices.iter().enumerate() {
        unsafe {
            ptr::copy_nonoverlapping(
                base_u8.add(src_idx * width),
                tmp.as_mut_ptr().add(dst_idx * width),
                width,
            );
        }
    }
    unsafe { ptr::copy_nonoverlapping(tmp.as_ptr(), base_u8, num * width) };
}

unsafe extern "win64" fn win_bsearch(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*const c_void, *const c_void) -> i32>,
) -> *mut c_void {
    let Some(cmp) = compare else {
        return ptr::null_mut();
    };
    if base.is_null() || num == 0 || width == 0 {
        return ptr::null_mut();
    }
    let base_u8 = base as *const u8;
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base_u8.add(mid * width) } as *const c_void;
        match unsafe { cmp(key, elem) }.cmp(&0) {
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
            Ordering::Equal => return elem as *mut c_void,
        }
    }
    ptr::null_mut()
}

unsafe extern "win64" fn win_bsearch_s(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32>,
    context: *mut c_void,
) -> *mut c_void {
    let Some(cmp) = compare else {
        return ptr::null_mut();
    };
    if base.is_null() || num == 0 || width == 0 {
        return ptr::null_mut();
    }
    let base_u8 = base as *const u8;
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base_u8.add(mid * width) } as *const c_void;
        match unsafe { cmp(context, key, elem) }.cmp(&0) {
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
            Ordering::Equal => return elem as *mut c_void,
        }
    }
    ptr::null_mut()
}

unsafe extern "win64" fn win_srand(seed: u32) {
    RAND_STATE.with(|cell| cell.set(seed));
}

unsafe extern "win64" fn win_rand() -> i32 {
    RAND_STATE.with(|cell| {
        let next = cell.get().wrapping_mul(214_013).wrapping_add(2_531_011);
        cell.set(next);
        ((next >> 16) & 0x7FFF) as i32
    })
}

unsafe extern "win64" fn win_rand_s(out: *mut u32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut val = 0u32;
    let n = unsafe { libc::getrandom((&mut val as *mut u32).cast(), 4, 0) };
    if n != 4 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = val };
    0
}

unsafe extern "win64" fn win_byteswap_ushort(val: u16) -> u16 {
    val.swap_bytes()
}

unsafe extern "win64" fn win_byteswap_ulong(val: u32) -> u32 {
    val.swap_bytes()
}

unsafe extern "win64" fn win_byteswap_uint64(val: u64) -> u64 {
    val.swap_bytes()
}

unsafe extern "win64" fn win_rotl(val: u32, shift: i32) -> u32 {
    val.rotate_left((shift as u32) & 31)
}

unsafe extern "win64" fn win_rotl64(val: u64, shift: i32) -> u64 {
    val.rotate_left((shift as u32) & 63)
}

unsafe extern "win64" fn win_rotr(val: u32, shift: i32) -> u32 {
    val.rotate_right((shift as u32) & 31)
}

unsafe extern "win64" fn win_rotr64(val: u64, shift: i32) -> u64 {
    val.rotate_right((shift as u32) & 63)
}

unsafe extern "win64" fn win_div(numer: i32, denom: i32) -> WinDivT {
    WinDivT {
        quot: numer / denom,
        rem: numer % denom,
    }
}

unsafe extern "win64" fn win_lldiv(numer: i64, denom: i64) -> WinLlDivT {
    WinLlDivT {
        quot: numer / denom,
        rem: numer % denom,
    }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "atoi" | "atol" => win_atoi as *const () as usize,
        "atoll" | "_atoi64" => win_atoll as *const () as usize,
        "atof" => win_atof as *const () as usize,
        "strtol" => win_strtol as *const () as usize,
        "strtoul" => win_strtoul as *const () as usize,
        "strtoll" | "_strtoi64" => win_strtoll as *const () as usize,
        "strtoull" | "_strtoui64" => win_strtoull as *const () as usize,
        "strtod" => win_strtod as *const () as usize,
        "strtof" => win_strtof as *const () as usize,
        "_itoa" => win_itoa as *const () as usize,
        "_itoa_s" => win_itoa_s as *const () as usize,
        "_i64toa_s" => win_i64toa_s as *const () as usize,
        "_ui64toa_s" => win_ui64toa_s as *const () as usize,
        "_wtoi" | "_wtol" => win_wtoi as *const () as usize,
        "wcstol" => win_wcstol as *const () as usize,
        "wcstoul" => win_wcstoul as *const () as usize,
        "wcstoll" | "_wcstoi64" => win_wcstoll as *const () as usize,
        "wcstoull" | "_wcstoui64" => win_wcstoull as *const () as usize,
        "wcstod" => win_wcstod as *const () as usize,
        "wcstof" => win_wcstof as *const () as usize,
        "wcstombs" => win_wcstombs as *const () as usize,
        "wcstombs_s" => win_wcstombs_s as *const () as usize,
        "mbstowcs" => win_mbstowcs as *const () as usize,
        "mbstowcs_s" => win_mbstowcs_s as *const () as usize,
        "mbtowc" => win_mbtowc as *const () as usize,
        "wctomb" => win_wctomb as *const () as usize,
        "_time64" => win_time64 as *const () as usize,
        "_difftime64" => win_difftime64 as *const () as usize,
        "_ftime64" => win_ftime64 as *const () as usize,
        "_ftime64_s" => win_ftime64_s as *const () as usize,
        "_gmtime64" => win_gmtime64 as *const () as usize,
        "_gmtime64_s" => win_gmtime64_s as *const () as usize,
        "_localtime64" => win_localtime64 as *const () as usize,
        "_localtime64_s" => win_localtime64_s as *const () as usize,
        "_mktime64" => win_mktime64 as *const () as usize,
        "_mkgmtime64" => win_mkgmtime64 as *const () as usize,
        "strftime" => win_strftime as *const () as usize,
        "wcsftime" => win_wcsftime as *const () as usize,
        "_tzset" => win_tzset as *const () as usize,
        "_get_timezone" => win_get_timezone as *const () as usize,
        "_get_daylight" => win_get_daylight as *const () as usize,
        "setlocale" => win_setlocale as *const () as usize,
        "_create_locale" => win_create_locale as *const () as usize,
        "_free_locale" => win_free_locale as *const () as usize,
        "_configthreadlocale" => win_configthreadlocale as *const () as usize,
        "localeconv" => win_localeconv as *const () as usize,
        "__pctype_func" => win_pctype_func as *const () as usize,
        "___mb_cur_max_func" => win_mb_cur_max_func as *const () as usize,
        "_putenv_s" => win_putenv_s as *const () as usize,
        "qsort" => win_qsort as *const () as usize,
        "qsort_s" => win_qsort_s as *const () as usize,
        "bsearch" => win_bsearch as *const () as usize,
        "bsearch_s" => win_bsearch_s as *const () as usize,
        "rand" => win_rand as *const () as usize,
        "srand" => win_srand as *const () as usize,
        "rand_s" => win_rand_s as *const () as usize,
        "_byteswap_ushort" => win_byteswap_ushort as *const () as usize,
        "_byteswap_ulong" => win_byteswap_ulong as *const () as usize,
        "_byteswap_uint64" => win_byteswap_uint64 as *const () as usize,
        "_rotl" => win_rotl as *const () as usize,
        "_rotl64" => win_rotl64 as *const () as usize,
        "_rotr" => win_rotr as *const () as usize,
        "_rotr64" => win_rotr64 as *const () as usize,
        "div" | "ldiv" => win_div as *const () as usize,
        "lldiv" => win_lldiv as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
