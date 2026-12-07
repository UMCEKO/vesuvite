use std::cell::Cell;
use std::ptr;

use crate::crt_runtime::set_ucrt_errno;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const _TRUNCATE: usize = usize::MAX;

const CP_UTF8: u32 = 65001;
const MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;
const WC_ERR_INVALID_CHARS: u32 = 0x0000_0080;

const CSTR_LESS_THAN: i32 = 1;
const CSTR_EQUAL: i32 = 2;
const CSTR_GREATER_THAN: i32 = 3;

thread_local! {
    static STRTOK_CTX: Cell<*mut u8> = const { Cell::new(ptr::null_mut()) };
    static WCSTOK_CTX: Cell<*mut u16> = const { Cell::new(ptr::null_mut()) };
}

unsafe fn cstr_len(s: *const u8) -> usize {
    let mut n = 0usize;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe fn wcstr_len(s: *const u16) -> usize {
    let mut n = 0usize;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

fn fold_u16_lower(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) {
        c + 32
    } else {
        c
    }
}

fn fold_u16_upper(c: u16) -> u16 {
    if (b'a' as u16..=b'z' as u16).contains(&c) {
        c - 32
    } else {
        c
    }
}

unsafe extern "win64" fn win_strlen(s: *const u8) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { cstr_len(s) }
}

unsafe extern "win64" fn win_strnlen(s: *const u8, maxlen: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while n < maxlen && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe extern "win64" fn win_strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    let len = unsafe { cstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    dst
}

unsafe extern "win64" fn win_strcpy_s(dst: *mut u8, dst_size: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { cstr_len(src) };
    if len >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}

unsafe extern "win64" fn win_strncpy(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    let mut i = 0usize;
    while i < count {
        let b = unsafe { *src.add(i) };
        unsafe { *dst.add(i) = b };
        i += 1;
        if b == 0 {
            break;
        }
    }
    while i < count {
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
    dst
}

unsafe extern "win64" fn win_strncpy_s(
    dst: *mut u8,
    dst_size: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        unsafe { *dst = 0 };
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == _TRUNCATE {
        let mut i = 0usize;
        while i + 1 < dst_size {
            let b = unsafe { *src.add(i) };
            unsafe { *dst.add(i) = b };
            if b == 0 {
                return 0;
            }
            i += 1;
        }
        unsafe { *dst.add(i) = 0 };
        return if unsafe { *src.add(i) } == 0 {
            0
        } else {
            STRUNCATE
        };
    }
    let src_len = unsafe { win_strnlen(src, count) };
    if src_len >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst, src_len);
        *dst.add(src_len) = 0;
    }
    0
}

unsafe extern "win64" fn win_strcat(dst: *mut u8, src: *const u8) -> *mut u8 {
    let dlen = unsafe { cstr_len(dst) };
    let slen = unsafe { cstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}

unsafe extern "win64" fn win_strcat_s(dst: *mut u8, dst_size: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_strnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let slen = unsafe { cstr_len(src) };
    if dlen + slen >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

unsafe extern "win64" fn win_strncat(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    let dlen = unsafe { cstr_len(dst) };
    let slen = unsafe { win_strnlen(src, count) };
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    dst
}

unsafe extern "win64" fn win_strncat_s(
    dst: *mut u8,
    dst_size: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_strnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let avail = dst_size - dlen - 1;
    if count == _TRUNCATE {
        let slen = unsafe { win_strnlen(src, avail + 1) };
        let copy = slen.min(avail);
        unsafe {
            ptr::copy_nonoverlapping(src, dst.add(dlen), copy);
            *dst.add(dlen + copy) = 0;
        }
        return if slen > avail { STRUNCATE } else { 0 };
    }
    let slen = unsafe { win_strnlen(src, count) };
    if slen > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    0
}

unsafe extern "win64" fn win_strcmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_strncmp(a: *const u8, b: *const u8, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

unsafe extern "win64" fn win_stricmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) }.to_ascii_lowercase();
        let cb = unsafe { *b.add(i) }.to_ascii_lowercase();
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_strnicmp(a: *const u8, b: *const u8, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = unsafe { *a.add(i) }.to_ascii_lowercase();
        let cb = unsafe { *b.add(i) }.to_ascii_lowercase();
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

unsafe extern "win64" fn win_strchr(s: *const u8, ch: i32) -> *mut u8 {
    let target = ch as u8;
    let mut i = 0usize;
    loop {
        let b = unsafe { *s.add(i) };
        if b == target {
            return unsafe { s.add(i) as *mut u8 };
        }
        if b == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_strrchr(s: *const u8, ch: i32) -> *mut u8 {
    let target = ch as u8;
    let mut last = ptr::null_mut();
    let mut i = 0usize;
    loop {
        let b = unsafe { *s.add(i) };
        if b == target {
            last = unsafe { s.add(i) as *mut u8 };
        }
        if b == 0 {
            return last;
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_strstr(haystack: *const u8, needle: *const u8) -> *mut u8 {
    let nlen = unsafe { cstr_len(needle) };
    if nlen == 0 {
        return haystack as *mut u8;
    }
    let hlen = unsafe { cstr_len(haystack) };
    if nlen > hlen {
        return ptr::null_mut();
    }
    let h = unsafe { std::slice::from_raw_parts(haystack, hlen) };
    let n = unsafe { std::slice::from_raw_parts(needle, nlen) };
    for i in 0..=(hlen - nlen) {
        if &h[i..i + nlen] == n {
            return unsafe { haystack.add(i) as *mut u8 };
        }
    }
    ptr::null_mut()
}

unsafe extern "win64" fn win_strpbrk(s: *const u8, accept: *const u8) -> *mut u8 {
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *accept.add(i) } != 0 {
        table[unsafe { *accept.add(i) } as usize] = true;
        i += 1;
    }
    let mut j = 0usize;
    loop {
        let b = unsafe { *s.add(j) };
        if b == 0 {
            return ptr::null_mut();
        }
        if table[b as usize] {
            return unsafe { s.add(j) as *mut u8 };
        }
        j += 1;
    }
}

unsafe extern "win64" fn win_strspn(s: *const u8, accept: *const u8) -> usize {
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *accept.add(i) } != 0 {
        table[unsafe { *accept.add(i) } as usize] = true;
        i += 1;
    }
    let mut j = 0usize;
    loop {
        let b = unsafe { *s.add(j) };
        if b == 0 || !table[b as usize] {
            return j;
        }
        j += 1;
    }
}

unsafe extern "win64" fn win_strcspn(s: *const u8, reject: *const u8) -> usize {
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *reject.add(i) } != 0 {
        table[unsafe { *reject.add(i) } as usize] = true;
        i += 1;
    }
    let mut j = 0usize;
    loop {
        let b = unsafe { *s.add(j) };
        if b == 0 || table[b as usize] {
            return j;
        }
        j += 1;
    }
}

unsafe extern "win64" fn win_strtok_s(s: *mut u8, delim: *const u8, ctx: *mut *mut u8) -> *mut u8 {
    if delim.is_null() || ctx.is_null() {
        set_ucrt_errno(EINVAL);
        return ptr::null_mut();
    }
    let mut cur = if !s.is_null() { s } else { unsafe { *ctx } };
    if cur.is_null() {
        return ptr::null_mut();
    }
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *delim.add(i) } != 0 {
        table[unsafe { *delim.add(i) } as usize] = true;
        i += 1;
    }
    while unsafe { *cur } != 0 && table[unsafe { *cur } as usize] {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } == 0 {
        unsafe { *ctx = cur };
        return ptr::null_mut();
    }
    let token = cur;
    while unsafe { *cur } != 0 && !table[unsafe { *cur } as usize] {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } != 0 {
        unsafe {
            *cur = 0;
            *ctx = cur.add(1);
        }
    } else {
        unsafe { *ctx = cur };
    }
    token
}

unsafe extern "win64" fn win_strtok(s: *mut u8, delim: *const u8) -> *mut u8 {
    STRTOK_CTX.with(|cell| {
        let mut ctx = cell.get();
        let res = unsafe { win_strtok_s(s, delim, &mut ctx) };
        cell.set(ctx);
        res
    })
}

unsafe extern "win64" fn win_strdup(s: *const u8) -> *mut u8 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let len = unsafe { cstr_len(s) };
    let buf = unsafe { libc::malloc(len + 1) as *mut u8 };
    if !buf.is_null() {
        unsafe { ptr::copy_nonoverlapping(s, buf, len + 1) };
    }
    buf
}

unsafe extern "win64" fn win_strlwr_s(s: *mut u8, size: usize) -> i32 {
    if s.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { win_strnlen(s, size) };
    if len == size {
        unsafe { *s = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    for i in 0..len {
        let b = unsafe { *s.add(i) };
        unsafe { *s.add(i) = b.to_ascii_lowercase() };
    }
    0
}

unsafe extern "win64" fn win_strupr_s(s: *mut u8, size: usize) -> i32 {
    if s.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { win_strnlen(s, size) };
    if len == size {
        unsafe { *s = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    for i in 0..len {
        let b = unsafe { *s.add(i) };
        unsafe { *s.add(i) = b.to_ascii_uppercase() };
    }
    0
}

unsafe extern "win64" fn win_tolower(c: i32) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    }
}

unsafe extern "win64" fn win_toupper(c: i32) -> i32 {
    if (b'a' as i32..=b'z' as i32).contains(&c) {
        c - 32
    } else {
        c
    }
}

fn as_ascii_byte(c: i32) -> Option<u8> {
    if (0..=255).contains(&c) {
        Some(c as u8)
    } else {
        None
    }
}

unsafe extern "win64" fn win_isalnum(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_alphanumeric()))
}

unsafe extern "win64" fn win_isalpha(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_alphabetic()))
}

unsafe extern "win64" fn win_isdigit(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_digit()))
}

unsafe extern "win64" fn win_islower(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_lowercase()))
}

unsafe extern "win64" fn win_isupper(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_uppercase()))
}

unsafe extern "win64" fn win_isspace(c: i32) -> i32 {
    i32::from(
        as_ascii_byte(c).is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')),
    )
}

unsafe extern "win64" fn win_isxdigit(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_hexdigit()))
}

unsafe extern "win64" fn win_iscntrl(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_control()))
}

unsafe extern "win64" fn win_isgraph(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_graphic()))
}

unsafe extern "win64" fn win_isprint(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| (0x20..=0x7E).contains(&b)))
}

unsafe extern "win64" fn win_ispunct(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_punctuation()))
}

unsafe extern "win64" fn win_isblank(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| matches!(b, b' ' | b'\t')))
}

unsafe extern "win64" fn win_isascii(c: i32) -> i32 {
    i32::from((0..=0x7F).contains(&c))
}

unsafe extern "win64" fn win_wcslen(s: *const u16) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { wcstr_len(s) }
}

unsafe extern "win64" fn win_wcsnlen(s: *const u16, maxlen: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while n < maxlen && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe extern "win64" fn win_wcscpy(dst: *mut u16, src: *const u16) -> *mut u16 {
    let len = unsafe { wcstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    dst
}

unsafe extern "win64" fn win_wcscpy_s(dst: *mut u16, dst_size: usize, src: *const u16) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { wcstr_len(src) };
    if len >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}

unsafe extern "win64" fn win_wcsncpy(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    let mut i = 0usize;
    while i < count {
        let c = unsafe { *src.add(i) };
        unsafe { *dst.add(i) = c };
        i += 1;
        if c == 0 {
            break;
        }
    }
    while i < count {
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
    dst
}

unsafe extern "win64" fn win_wcsncpy_s(
    dst: *mut u16,
    dst_size: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        unsafe { *dst = 0 };
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == _TRUNCATE {
        let mut i = 0usize;
        while i + 1 < dst_size {
            let c = unsafe { *src.add(i) };
            unsafe { *dst.add(i) = c };
            if c == 0 {
                return 0;
            }
            i += 1;
        }
        unsafe { *dst.add(i) = 0 };
        return if unsafe { *src.add(i) } == 0 {
            0
        } else {
            STRUNCATE
        };
    }
    let slen = unsafe { win_wcsnlen(src, count) };
    if slen >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst, slen);
        *dst.add(slen) = 0;
    }
    0
}

unsafe extern "win64" fn win_wcscat(dst: *mut u16, src: *const u16) -> *mut u16 {
    let dlen = unsafe { wcstr_len(dst) };
    let slen = unsafe { wcstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}

unsafe extern "win64" fn win_wcscat_s(dst: *mut u16, dst_size: usize, src: *const u16) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_wcsnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let slen = unsafe { wcstr_len(src) };
    if dlen + slen >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

unsafe extern "win64" fn win_wcsncat(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    let dlen = unsafe { wcstr_len(dst) };
    let slen = unsafe { win_wcsnlen(src, count) };
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    dst
}

unsafe extern "win64" fn win_wcsncat_s(
    dst: *mut u16,
    dst_size: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_wcsnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let avail = dst_size - dlen - 1;
    if count == _TRUNCATE {
        let slen = unsafe { win_wcsnlen(src, avail + 1) };
        let copy = slen.min(avail);
        unsafe {
            ptr::copy_nonoverlapping(src, dst.add(dlen), copy);
            *dst.add(dlen + copy) = 0;
        }
        return if slen > avail { STRUNCATE } else { 0 };
    }
    let slen = unsafe { win_wcsnlen(src, count) };
    if slen > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    0
}

unsafe extern "win64" fn win_wcscmp(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcsncmp(a: *const u16, b: *const u16, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

unsafe extern "win64" fn win_wcsicmp(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = fold_u16_lower(unsafe { *a.add(i) });
        let cb = fold_u16_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcsnicmp(a: *const u16, b: *const u16, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = fold_u16_lower(unsafe { *a.add(i) });
        let cb = fold_u16_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

unsafe extern "win64" fn win_wcschr(s: *const u16, ch: u16) -> *mut u16 {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == ch {
            return unsafe { s.add(i) as *mut u16 };
        }
        if c == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcsrchr(s: *const u16, ch: u16) -> *mut u16 {
    let mut last = ptr::null_mut();
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == ch {
            last = unsafe { s.add(i) as *mut u16 };
        }
        if c == 0 {
            return last;
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcsstr(haystack: *const u16, needle: *const u16) -> *mut u16 {
    let nlen = unsafe { wcstr_len(needle) };
    if nlen == 0 {
        return haystack as *mut u16;
    }
    let hlen = unsafe { wcstr_len(haystack) };
    if nlen > hlen {
        return ptr::null_mut();
    }
    let h = unsafe { std::slice::from_raw_parts(haystack, hlen) };
    let n = unsafe { std::slice::from_raw_parts(needle, nlen) };
    for i in 0..=(hlen - nlen) {
        if &h[i..i + nlen] == n {
            return unsafe { haystack.add(i) as *mut u16 };
        }
    }
    ptr::null_mut()
}

unsafe fn wcs_contains(set: *const u16, ch: u16) -> bool {
    let mut i = 0usize;
    loop {
        let c = unsafe { *set.add(i) };
        if c == 0 {
            return false;
        }
        if c == ch {
            return true;
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcspbrk(s: *const u16, accept: *const u16) -> *mut u16 {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 {
            return ptr::null_mut();
        }
        if unsafe { wcs_contains(accept, c) } {
            return unsafe { s.add(i) as *mut u16 };
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcsspn(s: *const u16, accept: *const u16) -> usize {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || !unsafe { wcs_contains(accept, c) } {
            return i;
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcscspn(s: *const u16, reject: *const u16) -> usize {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || unsafe { wcs_contains(reject, c) } {
            return i;
        }
        i += 1;
    }
}

unsafe extern "win64" fn win_wcstok_s(
    s: *mut u16,
    delim: *const u16,
    ctx: *mut *mut u16,
) -> *mut u16 {
    if delim.is_null() || ctx.is_null() {
        set_ucrt_errno(EINVAL);
        return ptr::null_mut();
    }
    let mut cur = if !s.is_null() { s } else { unsafe { *ctx } };
    if cur.is_null() {
        return ptr::null_mut();
    }
    while unsafe { *cur } != 0 && unsafe { wcs_contains(delim, *cur) } {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } == 0 {
        unsafe { *ctx = cur };
        return ptr::null_mut();
    }
    let token = cur;
    while unsafe { *cur } != 0 && !unsafe { wcs_contains(delim, *cur) } {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } != 0 {
        unsafe {
            *cur = 0;
            *ctx = cur.add(1);
        }
    } else {
        unsafe { *ctx = cur };
    }
    token
}

unsafe extern "win64" fn win_wcstok(
    s: *mut u16,
    delim: *const u16,
    ctx: *mut *mut u16,
) -> *mut u16 {
    if !ctx.is_null() {
        return unsafe { win_wcstok_s(s, delim, ctx) };
    }
    WCSTOK_CTX.with(|cell| {
        let mut saved = cell.get();
        let res = unsafe { win_wcstok_s(s, delim, &mut saved) };
        cell.set(saved);
        res
    })
}

unsafe extern "win64" fn win_wcsdup(s: *const u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let len = unsafe { wcstr_len(s) };
    let buf = unsafe { libc::malloc((len + 1) * 2) as *mut u16 };
    if !buf.is_null() {
        unsafe { ptr::copy_nonoverlapping(s, buf, len + 1) };
    }
    buf
}

unsafe extern "win64" fn win_towlower(c: u16) -> u16 {
    fold_u16_lower(c)
}

unsafe extern "win64" fn win_towupper(c: u16) -> u16 {
    fold_u16_upper(c)
}

unsafe extern "win64" fn win_iswalnum(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_alphanumeric()))
}

unsafe extern "win64" fn win_iswalpha(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_alphabetic()))
}

unsafe extern "win64" fn win_iswdigit(c: u16) -> i32 {
    i32::from((b'0' as u16..=b'9' as u16).contains(&c))
}

unsafe extern "win64" fn win_iswlower(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_lowercase()))
}

unsafe extern "win64" fn win_iswupper(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_uppercase()))
}

unsafe extern "win64" fn win_iswspace(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_whitespace()))
}

unsafe extern "win64" fn win_iswxdigit(c: u16) -> i32 {
    i32::from(c < 128 && (c as u8).is_ascii_hexdigit())
}

unsafe extern "win64" fn win_iswprint(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| !ch.is_control()))
}

unsafe extern "win64" fn win_iswpunct(c: u16) -> i32 {
    i32::from(c < 128 && (c as u8).is_ascii_punctuation())
}

unsafe extern "win64" fn win_iswcntrl(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_control()))
}

unsafe extern "win64" fn win_iswgraph(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| !ch.is_control() && !ch.is_whitespace()))
}

unsafe extern "win64" fn win_iswblank(c: u16) -> i32 {
    i32::from(c == b' ' as u16 || c == b'\t' as u16)
}

unsafe extern "win64" fn win_multi_byte_to_wide_char(
    code_page: u32,
    flags: u32,
    mb_str: *const u8,
    cb_mb: i32,
    wc_str: *mut u16,
    cch_wc: i32,
) -> i32 {
    if mb_str.is_null() || cb_mb == 0 {
        return 0;
    }
    let in_len = if cb_mb < 0 {
        unsafe { cstr_len(mb_str) + 1 }
    } else {
        cb_mb as usize
    };
    let bytes = unsafe { std::slice::from_raw_parts(mb_str, in_len) };
    let utf16: Vec<u16> = match std::str::from_utf8(bytes) {
        Ok(s) => s.encode_utf16().collect(),
        Err(_) => {
            if code_page == CP_UTF8 && (flags & MB_ERR_INVALID_CHARS) != 0 {
                return 0;
            }
            if code_page == CP_UTF8 {
                String::from_utf8_lossy(bytes).encode_utf16().collect()
            } else {
                bytes.iter().map(|&b| b as u16).collect()
            }
        }
    };
    if cch_wc == 0 {
        return utf16.len() as i32;
    }
    if wc_str.is_null() || cch_wc < 0 || utf16.len() > cch_wc as usize {
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(utf16.as_ptr(), wc_str, utf16.len()) };
    utf16.len() as i32
}

unsafe extern "win64" fn win_wide_char_to_multi_byte(
    code_page: u32,
    flags: u32,
    wc_str: *const u16,
    cch_wc: i32,
    mb_str: *mut u8,
    cb_mb: i32,
    _default_char: *const u8,
    used_default: *mut i32,
) -> i32 {
    if !used_default.is_null() {
        unsafe { *used_default = 0 };
    }
    if wc_str.is_null() || cch_wc == 0 {
        return 0;
    }
    let in_len = if cch_wc < 0 {
        unsafe { wcstr_len(wc_str) + 1 }
    } else {
        cch_wc as usize
    };
    let units = unsafe { std::slice::from_raw_parts(wc_str, in_len) };
    let mut out = String::with_capacity(in_len);
    for r in char::decode_utf16(units.iter().copied()) {
        match r {
            Ok(ch) => out.push(ch),
            Err(_) => {
                if code_page == CP_UTF8 && (flags & WC_ERR_INVALID_CHARS) != 0 {
                    return 0;
                }
                out.push('\u{FFFD}');
            }
        }
    }
    let bytes = out.as_bytes();
    if cb_mb == 0 {
        return bytes.len() as i32;
    }
    if mb_str.is_null() || cb_mb < 0 || bytes.len() > cb_mb as usize {
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), mb_str, bytes.len()) };
    bytes.len() as i32
}

unsafe extern "win64" fn win_compare_string_ordinal(
    s1: *const u16,
    cch1: i32,
    s2: *const u16,
    cch2: i32,
    ignore_case: i32,
) -> i32 {
    if s1.is_null() || s2.is_null() {
        return 0;
    }
    let l1 = if cch1 < 0 {
        unsafe { wcstr_len(s1) }
    } else {
        cch1 as usize
    };
    let l2 = if cch2 < 0 {
        unsafe { wcstr_len(s2) }
    } else {
        cch2 as usize
    };
    let a = unsafe { std::slice::from_raw_parts(s1, l1) };
    let b = unsafe { std::slice::from_raw_parts(s2, l2) };
    let common = l1.min(l2);
    for i in 0..common {
        let ca = if ignore_case != 0 {
            fold_u16_upper(a[i])
        } else {
            a[i]
        };
        let cb = if ignore_case != 0 {
            fold_u16_upper(b[i])
        } else {
            b[i]
        };
        if ca < cb {
            return CSTR_LESS_THAN;
        }
        if ca > cb {
            return CSTR_GREATER_THAN;
        }
    }
    if l1 < l2 {
        CSTR_LESS_THAN
    } else if l1 > l2 {
        CSTR_GREATER_THAN
    } else {
        CSTR_EQUAL
    }
}

unsafe extern "win64" fn win_lstrlen_w(s: *const u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    unsafe { wcstr_len(s) as i32 }
}

unsafe extern "win64" fn win_lstrlen_a(s: *const u8) -> i32 {
    if s.is_null() {
        return 0;
    }
    unsafe { cstr_len(s) as i32 }
}

unsafe extern "win64" fn win_lstrcpyn_w(dst: *mut u16, src: *const u16, max: i32) -> *mut u16 {
    if dst.is_null() || max <= 0 {
        return ptr::null_mut();
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        return dst;
    }
    let limit = (max as usize) - 1;
    let len = unsafe { win_wcsnlen(src, limit) };
    unsafe {
        ptr::copy_nonoverlapping(src, dst, len);
        *dst.add(len) = 0;
    }
    dst
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "MultiByteToWideChar" => win_multi_byte_to_wide_char as *const () as usize,
        "WideCharToMultiByte" => win_wide_char_to_multi_byte as *const () as usize,
        "CompareStringOrdinal" => win_compare_string_ordinal as *const () as usize,
        "lstrlenW" => win_lstrlen_w as *const () as usize,
        "lstrlenA" => win_lstrlen_a as *const () as usize,
        "lstrcmpW" => win_wcscmp as *const () as usize,
        "lstrcmpA" => win_strcmp as *const () as usize,
        "lstrcmpiW" => win_wcsicmp as *const () as usize,
        "lstrcmpiA" => win_stricmp as *const () as usize,
        "lstrcpyW" => win_wcscpy as *const () as usize,
        "lstrcpynW" => win_lstrcpyn_w as *const () as usize,
        "lstrcatW" => win_wcscat as *const () as usize,
        "strlen" => win_strlen as *const () as usize,
        "strnlen" => win_strnlen as *const () as usize,
        "strcpy" => win_strcpy as *const () as usize,
        "strcpy_s" => win_strcpy_s as *const () as usize,
        "strncpy" => win_strncpy as *const () as usize,
        "strncpy_s" => win_strncpy_s as *const () as usize,
        "strcat" => win_strcat as *const () as usize,
        "strcat_s" => win_strcat_s as *const () as usize,
        "strncat" => win_strncat as *const () as usize,
        "strncat_s" => win_strncat_s as *const () as usize,
        "strcmp" | "strcoll" => win_strcmp as *const () as usize,
        "strncmp" => win_strncmp as *const () as usize,
        "_stricmp" | "_stricoll" => win_stricmp as *const () as usize,
        "_strnicmp" => win_strnicmp as *const () as usize,
        "strchr" => win_strchr as *const () as usize,
        "strrchr" => win_strrchr as *const () as usize,
        "strstr" => win_strstr as *const () as usize,
        "strpbrk" => win_strpbrk as *const () as usize,
        "strspn" => win_strspn as *const () as usize,
        "strcspn" => win_strcspn as *const () as usize,
        "strtok" => win_strtok as *const () as usize,
        "strtok_s" => win_strtok_s as *const () as usize,
        "_strdup" => win_strdup as *const () as usize,
        "_strlwr_s" => win_strlwr_s as *const () as usize,
        "_strupr_s" => win_strupr_s as *const () as usize,
        "tolower" => win_tolower as *const () as usize,
        "toupper" => win_toupper as *const () as usize,
        "isalnum" => win_isalnum as *const () as usize,
        "isalpha" => win_isalpha as *const () as usize,
        "isdigit" => win_isdigit as *const () as usize,
        "islower" => win_islower as *const () as usize,
        "isupper" => win_isupper as *const () as usize,
        "isspace" => win_isspace as *const () as usize,
        "isxdigit" => win_isxdigit as *const () as usize,
        "iscntrl" => win_iscntrl as *const () as usize,
        "isgraph" => win_isgraph as *const () as usize,
        "isprint" => win_isprint as *const () as usize,
        "ispunct" => win_ispunct as *const () as usize,
        "isblank" => win_isblank as *const () as usize,
        "isascii" | "__isascii" => win_isascii as *const () as usize,
        "wcslen" => win_wcslen as *const () as usize,
        "wcsnlen" => win_wcsnlen as *const () as usize,
        "wcscpy" => win_wcscpy as *const () as usize,
        "wcscpy_s" => win_wcscpy_s as *const () as usize,
        "wcsncpy" => win_wcsncpy as *const () as usize,
        "wcsncpy_s" => win_wcsncpy_s as *const () as usize,
        "wcscat" => win_wcscat as *const () as usize,
        "wcscat_s" => win_wcscat_s as *const () as usize,
        "wcsncat" => win_wcsncat as *const () as usize,
        "wcsncat_s" => win_wcsncat_s as *const () as usize,
        "wcscmp" | "wcscoll" => win_wcscmp as *const () as usize,
        "wcsncmp" => win_wcsncmp as *const () as usize,
        "_wcsicmp" | "_wcsicoll" => win_wcsicmp as *const () as usize,
        "_wcsnicmp" => win_wcsnicmp as *const () as usize,
        "wcschr" => win_wcschr as *const () as usize,
        "wcsrchr" => win_wcsrchr as *const () as usize,
        "wcsstr" => win_wcsstr as *const () as usize,
        "wcspbrk" => win_wcspbrk as *const () as usize,
        "wcsspn" => win_wcsspn as *const () as usize,
        "wcscspn" => win_wcscspn as *const () as usize,
        "wcstok" => win_wcstok as *const () as usize,
        "wcstok_s" => win_wcstok_s as *const () as usize,
        "_wcsdup" => win_wcsdup as *const () as usize,
        "towlower" => win_towlower as *const () as usize,
        "towupper" => win_towupper as *const () as usize,
        "iswalnum" => win_iswalnum as *const () as usize,
        "iswalpha" => win_iswalpha as *const () as usize,
        "iswdigit" => win_iswdigit as *const () as usize,
        "iswlower" => win_iswlower as *const () as usize,
        "iswupper" => win_iswupper as *const () as usize,
        "iswspace" => win_iswspace as *const () as usize,
        "iswxdigit" => win_iswxdigit as *const () as usize,
        "iswprint" => win_iswprint as *const () as usize,
        "iswpunct" => win_iswpunct as *const () as usize,
        "iswcntrl" => win_iswcntrl as *const () as usize,
        "iswgraph" => win_iswgraph as *const () as usize,
        "iswblank" => win_iswblank as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
