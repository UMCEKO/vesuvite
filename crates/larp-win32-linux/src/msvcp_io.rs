use std::collections::HashSet;
use std::ffi::{c_char, c_void};
use std::fmt::Write as _;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{LazyLock, Mutex};

use crate::msvcp_misc::{StdLocale, alloc_locale_copy, locimp_decref, locimp_incref};

static OWNED_LOCALES: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

#[inline]
fn is_plausible_ptr(addr: usize) -> bool {
    addr >= 0x10000 && addr < 0x0000_8000_0000_0000 && addr.is_multiple_of(8)
}

unsafe fn alloc_owned_locale(src: *const StdLocale) -> *mut StdLocale {
    let ploc = unsafe { alloc_locale_copy(src) };
    if !ploc.is_null() {
        OWNED_LOCALES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ploc as usize);
    }
    ploc
}

fn is_owned_locale(ploc: *const StdLocale) -> bool {
    let addr = ploc as usize;
    is_plausible_ptr(addr)
        && OWNED_LOCALES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&addr)
}

unsafe fn free_owned_locale(ploc: *mut StdLocale) {
    let addr = ploc as usize;
    if !is_plausible_ptr(addr) {
        return;
    }
    let owned = OWNED_LOCALES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&addr);
    if owned {
        unsafe {
            locimp_decref((*ploc).ptr);
            drop(Box::from_raw(ploc));
        }
    }
}

const GOODBIT: i32 = 0x00;
const EOFBIT: i32 = 0x01;
const FAILBIT: i32 = 0x02;
const BADBIT: i32 = 0x04;

const SKIPWS: i32 = 0x0001;
const UNITBUF: i32 = 0x0002;
const UPPERCASE: i32 = 0x0004;
const SHOWBASE: i32 = 0x0008;
const SHOWPOS: i32 = 0x0020;
const LEFT: i32 = 0x0040;
const ADJUSTFIELD: i32 = 0x01C0;
const OCT: i32 = 0x0400;
const HEX: i32 = 0x0800;
const BASEFIELD: i32 = 0x0E00;
const SCIENTIFIC: i32 = 0x1000;
const FIXED: i32 = 0x2000;
const FLOATFIELD: i32 = 0x3000;

const CHAR_EOF: i32 = -1;
const WCHAR_EOF: u16 = 0xFFFF;

#[repr(C)]
pub struct DummyRttiLocator {
    pub signature: u32,
    pub offset: u32,
    pub cd_offset: u32,
    pub type_desc_rva: u32,
    pub class_desc_rva: u32,
    pub self_rva: u32,
}

static DUMMY_RTTI_LOCATOR: DummyRttiLocator = DummyRttiLocator {
    signature: 1,
    offset: 0,
    cd_offset: 0,
    type_desc_rva: 0,
    class_desc_rva: 0,
    self_rva: 0,
};

#[repr(C)]
struct VftableWithRtti<const N: usize> {
    rtti: *const DummyRttiLocator,
    slots: [*const c_void; N],
}

unsafe impl<const N: usize> Sync for VftableWithRtti<N> {}

#[repr(C)]
pub struct BasicStreambuf<T> {
    pub vftable: *const [*const c_void; 15],
    pub gfirst: *mut T,
    pub pfirst: *mut T,
    pub igfirst: *mut *mut T,
    pub ipfirst: *mut *mut T,
    pub gnext: *mut T,
    pub pnext: *mut T,
    pub ignext: *mut *mut T,
    pub ipnext: *mut *mut T,
    pub gcount: i32,
    pub pcount: i32,
    pub igcount: *mut i32,
    pub ipcount: *mut i32,
    pub plocale: *mut StdLocale,
}

const _: () = {
    assert!(size_of::<BasicStreambuf<u8>>() == 104);
    assert!(size_of::<BasicStreambuf<u16>>() == 104);
    assert!(offset_of!(BasicStreambuf<u8>, gfirst) == 0x08);
    assert!(offset_of!(BasicStreambuf<u8>, igfirst) == 0x18);
    assert!(offset_of!(BasicStreambuf<u8>, gnext) == 0x28);
    assert!(offset_of!(BasicStreambuf<u8>, gcount) == 0x48);
    assert!(offset_of!(BasicStreambuf<u8>, igcount) == 0x50);
    assert!(offset_of!(BasicStreambuf<u8>, plocale) == 0x60);
};

#[repr(C)]
pub struct IosBase {
    pub vftable: *const [*const c_void; 1],
    pub stdstr: usize,
    pub mystate: i32,
    pub except: i32,
    pub fmtfl: i32,
    pub _pad0: u32,
    pub prec: i64,
    pub wide: i64,
    pub arr: *mut c_void,
    pub calls: *mut c_void,
    pub ploc: *mut StdLocale,
}

const _: () = {
    assert!(size_of::<IosBase>() == 72);
    assert!(offset_of!(IosBase, mystate) == 0x10);
    assert!(offset_of!(IosBase, except) == 0x14);
    assert!(offset_of!(IosBase, fmtfl) == 0x18);
    assert!(offset_of!(IosBase, prec) == 0x20);
    assert!(offset_of!(IosBase, wide) == 0x28);
    assert!(offset_of!(IosBase, ploc) == 0x40);
};

#[repr(C)]
pub struct BasicIos<T> {
    pub base: IosBase,
    pub mystrbuf: *mut BasicStreambuf<T>,
    pub tiestr: *mut c_void,
    pub fillch: T,
}

const _: () = {
    assert!(size_of::<BasicIos<u8>>() == 96);
    assert!(size_of::<BasicIos<u16>>() == 96);
    assert!(offset_of!(BasicIos<u8>, mystrbuf) == 0x48);
    assert!(offset_of!(BasicIos<u8>, tiestr) == 0x50);
    assert!(offset_of!(BasicIos<u8>, fillch) == 0x58);
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fpos {
    pub myoff: i64,
    pub fpos: i64,
    pub mystate: u64,
}

const _: () = assert!(size_of::<Fpos>() == 24);

static ISTREAM_VBTABLE: [i32; 2] = [0, 0x18];
static OSTREAM_VBTABLE: [i32; 2] = [0, 0x10];
static IOSTREAM_ISTREAM_VBTABLE: [i32; 2] = [0, 0x20];
static IOSTREAM_OSTREAM_VBTABLE: [i32; 2] = [0, 0x10];

static IOS_BASE_VFTABLE: VftableWithRtti<1> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [ios_base_deleting_dtor as *const c_void],
};

static BASIC_IOS_CHAR_VFTABLE: VftableWithRtti<1> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [basic_ios_char_deleting_dtor as *const c_void],
};

static BASIC_IOS_WCHAR_VFTABLE: VftableWithRtti<1> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [basic_ios_wchar_deleting_dtor as *const c_void],
};

static STREAMBUF_CHAR_VFTABLE: VftableWithRtti<15> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [
        streambuf_char_deleting_dtor as *const c_void,
        streambuf_char_lock as *const c_void,
        streambuf_char_unlock as *const c_void,
        streambuf_char_overflow as *const c_void,
        streambuf_char_pbackfail as *const c_void,
        streambuf_char_showmanyc as *const c_void,
        streambuf_char_underflow as *const c_void,
        streambuf_char_uflow as *const c_void,
        streambuf_char_xsgetn as *const c_void,
        streambuf_char_xsputn as *const c_void,
        streambuf_char_seekoff as *const c_void,
        streambuf_char_seekpos as *const c_void,
        streambuf_char_setbuf as *const c_void,
        streambuf_char_sync as *const c_void,
        streambuf_char_imbue as *const c_void,
    ],
};

static STREAMBUF_WCHAR_VFTABLE: VftableWithRtti<15> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [
        streambuf_wchar_deleting_dtor as *const c_void,
        streambuf_wchar_lock as *const c_void,
        streambuf_wchar_unlock as *const c_void,
        streambuf_wchar_overflow as *const c_void,
        streambuf_wchar_pbackfail as *const c_void,
        streambuf_wchar_showmanyc as *const c_void,
        streambuf_wchar_underflow as *const c_void,
        streambuf_wchar_uflow as *const c_void,
        streambuf_wchar_xsgetn as *const c_void,
        streambuf_wchar_xsputn as *const c_void,
        streambuf_wchar_seekoff as *const c_void,
        streambuf_wchar_seekpos as *const c_void,
        streambuf_wchar_setbuf as *const c_void,
        streambuf_wchar_sync as *const c_void,
        streambuf_wchar_imbue as *const c_void,
    ],
};

#[inline]
unsafe fn stream_ios<T>(stream: *mut c_void) -> *mut BasicIos<T> {
    let vbptr = unsafe { *(stream as *const *const i32) };
    let vb_offset = unsafe { *vbptr.add(1) as isize };
    unsafe { (stream as *mut u8).offset(vb_offset) as *mut BasicIos<T> }
}

#[inline]
unsafe fn vcall_overflow_char(sb: *mut BasicStreambuf<u8>, ch: i32) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>, i32) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[3]) };
    unsafe { f(sb, ch) }
}

#[inline]
unsafe fn vcall_overflow_wchar(sb: *mut BasicStreambuf<u16>, ch: u16) -> u16 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u16>, u16) -> u16 =
        unsafe { std::mem::transmute((*(*sb).vftable)[3]) };
    unsafe { f(sb, ch) }
}

#[inline]
unsafe fn vcall_underflow_char(sb: *mut BasicStreambuf<u8>) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[6]) };
    unsafe { f(sb) }
}

#[inline]
unsafe fn vcall_underflow_wchar(sb: *mut BasicStreambuf<u16>) -> u16 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u16>) -> u16 =
        unsafe { std::mem::transmute((*(*sb).vftable)[6]) };
    unsafe { f(sb) }
}

#[inline]
unsafe fn vcall_uflow_char(sb: *mut BasicStreambuf<u8>) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[7]) };
    unsafe { f(sb) }
}

#[inline]
unsafe fn vcall_uflow_wchar(sb: *mut BasicStreambuf<u16>) -> u16 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u16>) -> u16 =
        unsafe { std::mem::transmute((*(*sb).vftable)[7]) };
    unsafe { f(sb) }
}

#[inline]
unsafe fn vcall_xsgetn_char(sb: *mut BasicStreambuf<u8>, dst: *mut u8, count: i64) -> i64 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>, *mut u8, i64) -> i64 =
        unsafe { std::mem::transmute((*(*sb).vftable)[8]) };
    unsafe { f(sb, dst, count) }
}

#[inline]
unsafe fn vcall_xsputn_char(sb: *mut BasicStreambuf<u8>, src: *const u8, count: i64) -> i64 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>, *const u8, i64) -> i64 =
        unsafe { std::mem::transmute((*(*sb).vftable)[9]) };
    unsafe { f(sb, src, count) }
}

#[inline]
unsafe fn vcall_seekoff_char(
    sb: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    off: i64,
    way: i32,
    mode: i32,
) -> *mut Fpos {
    let f: unsafe extern "win64" fn(
        *mut BasicStreambuf<u8>,
        *mut Fpos,
        i64,
        i32,
        i32,
    ) -> *mut Fpos = unsafe { std::mem::transmute((*(*sb).vftable)[10]) };
    unsafe { f(sb, sret, off, way, mode) }
}

#[inline]
unsafe fn vcall_seekpos_char(
    sb: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    pos: *const Fpos,
    mode: i32,
) -> *mut Fpos {
    let f: unsafe extern "win64" fn(
        *mut BasicStreambuf<u8>,
        *mut Fpos,
        *const Fpos,
        i32,
    ) -> *mut Fpos = unsafe { std::mem::transmute((*(*sb).vftable)[11]) };
    unsafe { f(sb, sret, pos, mode) }
}

#[inline]
unsafe fn vcall_sync<T>(sb: *mut BasicStreambuf<T>) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<T>) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[13]) };
    unsafe { f(sb) }
}

#[inline]
unsafe fn vcall_imbue<T>(sb: *mut BasicStreambuf<T>, loc: *const StdLocale) {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<T>, *const StdLocale) =
        unsafe { std::mem::transmute((*(*sb).vftable)[14]) };
    unsafe { f(sb, loc) }
}

unsafe fn init_streambuf_ptrs<T>(sb: *mut BasicStreambuf<T>) {
    unsafe {
        (*sb).gfirst = ptr::null_mut();
        (*sb).pfirst = ptr::null_mut();
        (*sb).gnext = ptr::null_mut();
        (*sb).pnext = ptr::null_mut();
        (*sb).gcount = 0;
        (*sb).pcount = 0;
        (*sb).igfirst = &raw mut (*sb).gfirst;
        (*sb).ipfirst = &raw mut (*sb).pfirst;
        (*sb).ignext = &raw mut (*sb).gnext;
        (*sb).ipnext = &raw mut (*sb).pnext;
        (*sb).igcount = &raw mut (*sb).gcount;
        (*sb).ipcount = &raw mut (*sb).pcount;
    }
}

unsafe fn init_ios_base_fields(ios: *mut IosBase) {
    unsafe {
        (*ios).stdstr = 0;
        (*ios).mystate = GOODBIT;
        (*ios).except = GOODBIT;
        (*ios).fmtfl = SKIPWS | 0x0200;
        (*ios)._pad0 = 0;
        (*ios).prec = 6;
        (*ios).wide = 0;
        (*ios).arr = ptr::null_mut();
        (*ios).calls = ptr::null_mut();
        (*ios).ploc = alloc_owned_locale(ptr::null());
    }
}

unsafe fn destroy_ios_base(ios: *mut IosBase) {
    if !is_plausible_ptr(ios as usize) {
        return;
    }
    unsafe {
        let ploc = (*ios).ploc;
        (*ios).ploc = ptr::null_mut();
        free_owned_locale(ploc);
    }
}

unsafe extern "win64" fn ios_base_ctor(this: *mut IosBase) -> *mut IosBase {
    if !this.is_null() {
        unsafe {
            (*this).vftable = &raw const IOS_BASE_VFTABLE.slots;
            init_ios_base_fields(this);
        }
    }
    this
}

unsafe extern "win64" fn ios_base_dtor(this: *mut IosBase) {
    unsafe { destroy_ios_base(this) };
}

unsafe extern "win64" fn ios_base_deleting_dtor(this: *mut IosBase, _flags: u32) -> *mut IosBase {
    unsafe { destroy_ios_base(this) };
    this
}

unsafe extern "win64" fn ios_base_dtor_static(this: *mut IosBase) {
    unsafe { destroy_ios_base(this) };
}

unsafe extern "win64" fn ios_base_good(this: *const IosBase) -> bool {
    !this.is_null() && unsafe { (*this).mystate == GOODBIT }
}

unsafe extern "win64" fn ios_base_fail(this: *const IosBase) -> bool {
    !this.is_null() && unsafe { ((*this).mystate & (FAILBIT | BADBIT)) != 0 }
}

unsafe extern "win64" fn ios_base_getloc(
    this: *const IosBase,
    sret: *mut StdLocale,
) -> *mut StdLocale {
    if is_plausible_ptr(sret as usize) {
        let ptr_imp = if is_plausible_ptr(this as usize) {
            let ploc = unsafe { (*this).ploc };
            if is_owned_locale(ploc) {
                unsafe { (*ploc).ptr }
            } else {
                crate::msvcp_misc::global_locale_ptr()
            }
        } else {
            crate::msvcp_misc::global_locale_ptr()
        };
        unsafe {
            locimp_incref(ptr_imp);
            (*sret)._pad_base = 0;
            (*sret).ptr = ptr_imp;
        }
    }
    sret
}

unsafe extern "win64" fn basic_ios_char_ctor(this: *mut BasicIos<u8>) -> *mut BasicIos<u8> {
    if !this.is_null() {
        unsafe {
            (*this).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
            init_ios_base_fields(&raw mut (*this).base);
            (*this).mystrbuf = ptr::null_mut();
            (*this).tiestr = ptr::null_mut();
            (*this).fillch = b' ';
        }
    }
    this
}

unsafe extern "win64" fn basic_ios_char_dtor(this: *mut BasicIos<u8>) {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
}

unsafe extern "win64" fn basic_ios_char_deleting_dtor(
    this: *mut BasicIos<u8>,
    _flags: u32,
) -> *mut BasicIos<u8> {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
    this
}

unsafe extern "win64" fn basic_ios_wchar_dtor(this: *mut BasicIos<u16>) {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
}

unsafe extern "win64" fn basic_ios_wchar_deleting_dtor(
    this: *mut BasicIos<u16>,
    _flags: u32,
) -> *mut BasicIos<u16> {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
    this
}

unsafe extern "win64" fn basic_ios_char_init(
    this: *mut BasicIos<u8>,
    strbuf: *mut BasicStreambuf<u8>,
    _is_std: bool,
) {
    if this.is_null() {
        return;
    }
    unsafe {
        if !is_owned_locale((*this).base.ploc) {
            init_ios_base_fields(&raw mut (*this).base);
        }
        (*this).mystrbuf = strbuf;
        (*this).tiestr = ptr::null_mut();
        (*this).fillch = b' ';
        (*this).base.mystate = if strbuf.is_null() { BADBIT } else { GOODBIT };
    }
}

unsafe fn basic_ios_wchar_init_internal(
    this: *mut BasicIos<u16>,
    strbuf: *mut BasicStreambuf<u16>,
) {
    if this.is_null() {
        return;
    }
    unsafe {
        if !is_owned_locale((*this).base.ploc) {
            init_ios_base_fields(&raw mut (*this).base);
        }
        (*this).mystrbuf = strbuf;
        (*this).tiestr = ptr::null_mut();
        (*this).fillch = b' ' as u16;
        (*this).base.mystate = if strbuf.is_null() { BADBIT } else { GOODBIT };
    }
}

unsafe extern "win64" fn basic_ios_char_clear(this: *mut BasicIos<u8>, state: i32, _reraise: bool) {
    if this.is_null() {
        return;
    }
    unsafe {
        let mut st = state & 0x17;
        if (*this).mystrbuf.is_null() {
            st |= BADBIT;
        }
        (*this).base.mystate = st;
    }
}

unsafe extern "win64" fn basic_ios_char_setstate(
    this: *mut BasicIos<u8>,
    state: i32,
    reraise: bool,
) {
    if this.is_null() {
        return;
    }
    let cur = unsafe { (*this).base.mystate };
    unsafe { basic_ios_char_clear(this, cur | state, reraise) };
}

unsafe extern "win64" fn basic_ios_wchar_setstate(
    this: *mut BasicIos<u16>,
    state: i32,
    _reraise: bool,
) {
    if this.is_null() {
        return;
    }
    unsafe {
        let mut st = ((*this).base.mystate | state) & 0x17;
        if (*this).mystrbuf.is_null() {
            st |= BADBIT;
        }
        (*this).base.mystate = st;
    }
}

unsafe extern "win64" fn basic_ios_char_imbue(
    this: *mut BasicIos<u8>,
    sret: *mut StdLocale,
    new_loc: *const StdLocale,
) -> *mut StdLocale {
    let old_ptr = if is_plausible_ptr(this as usize) {
        let ploc = unsafe { (*this).base.ploc };
        if is_owned_locale(ploc) {
            unsafe { (*ploc).ptr }
        } else {
            crate::msvcp_misc::global_locale_ptr()
        }
    } else {
        crate::msvcp_misc::global_locale_ptr()
    };
    if is_plausible_ptr(sret as usize) {
        unsafe {
            locimp_incref(old_ptr);
            (*sret)._pad_base = 0;
            (*sret).ptr = old_ptr;
        }
    }
    if is_plausible_ptr(this as usize) && is_plausible_ptr(new_loc as usize) {
        unsafe {
            let next_ptr = (*new_loc).ptr;
            let ploc = (*this).base.ploc;
            if is_owned_locale(ploc) {
                locimp_incref(next_ptr);
                let prev = (*ploc).ptr;
                (*ploc).ptr = next_ptr;
                locimp_decref(prev);
            } else {
                (*this).base.ploc = alloc_owned_locale(new_loc);
            }
            let sb = (*this).mystrbuf;
            if is_plausible_ptr(sb as usize) {
                let sb_ploc = (*sb).plocale;
                if is_owned_locale(sb_ploc) {
                    locimp_incref(next_ptr);
                    let prev_sb = (*sb_ploc).ptr;
                    (*sb_ploc).ptr = next_ptr;
                    locimp_decref(prev_sb);
                }
                vcall_imbue(sb, new_loc);
            }
        }
    }
    sret
}

unsafe extern "win64" fn streambuf_char_ctor(
    this: *mut BasicStreambuf<u8>,
) -> *mut BasicStreambuf<u8> {
    if !this.is_null() {
        unsafe {
            (*this).vftable = &raw const STREAMBUF_CHAR_VFTABLE.slots;
            (*this).plocale = alloc_owned_locale(ptr::null());
            init_streambuf_ptrs(this);
        }
    }
    this
}

unsafe extern "win64" fn streambuf_wchar_ctor(
    this: *mut BasicStreambuf<u16>,
) -> *mut BasicStreambuf<u16> {
    if !this.is_null() {
        unsafe {
            (*this).vftable = &raw const STREAMBUF_WCHAR_VFTABLE.slots;
            (*this).plocale = alloc_owned_locale(ptr::null());
            init_streambuf_ptrs(this);
        }
    }
    this
}

unsafe extern "win64" fn streambuf_char_dtor(this: *mut BasicStreambuf<u8>) {
    if is_plausible_ptr(this as usize) {
        unsafe {
            let ploc = (*this).plocale;
            (*this).plocale = ptr::null_mut();
            free_owned_locale(ploc);
        }
    }
}

unsafe extern "win64" fn streambuf_char_deleting_dtor(
    this: *mut BasicStreambuf<u8>,
    _flags: u32,
) -> *mut BasicStreambuf<u8> {
    unsafe { streambuf_char_dtor(this) };
    this
}

unsafe extern "win64" fn streambuf_wchar_dtor(this: *mut BasicStreambuf<u16>) {
    if is_plausible_ptr(this as usize) {
        unsafe {
            let ploc = (*this).plocale;
            (*this).plocale = ptr::null_mut();
            free_owned_locale(ploc);
        }
    }
}

unsafe extern "win64" fn streambuf_wchar_deleting_dtor(
    this: *mut BasicStreambuf<u16>,
    _flags: u32,
) -> *mut BasicStreambuf<u16> {
    unsafe { streambuf_wchar_dtor(this) };
    this
}

unsafe extern "win64" fn streambuf_char_init(this: *mut BasicStreambuf<u8>) {
    if !this.is_null() {
        unsafe { init_streambuf_ptrs(this) };
    }
}

unsafe extern "win64" fn streambuf_char_lock(_this: *mut BasicStreambuf<u8>) {}
unsafe extern "win64" fn streambuf_wchar_lock(_this: *mut BasicStreambuf<u16>) {}
unsafe extern "win64" fn streambuf_char_unlock(_this: *mut BasicStreambuf<u8>) {}
unsafe extern "win64" fn streambuf_wchar_unlock(_this: *mut BasicStreambuf<u16>) {}

unsafe extern "win64" fn streambuf_char_overflow(_this: *mut BasicStreambuf<u8>, _ch: i32) -> i32 {
    CHAR_EOF
}

unsafe extern "win64" fn streambuf_wchar_overflow(
    _this: *mut BasicStreambuf<u16>,
    _ch: u16,
) -> u16 {
    WCHAR_EOF
}

unsafe extern "win64" fn streambuf_char_pbackfail(_this: *mut BasicStreambuf<u8>, _ch: i32) -> i32 {
    CHAR_EOF
}

unsafe extern "win64" fn streambuf_wchar_pbackfail(
    _this: *mut BasicStreambuf<u16>,
    _ch: u16,
) -> u16 {
    WCHAR_EOF
}

unsafe extern "win64" fn streambuf_char_showmanyc(_this: *mut BasicStreambuf<u8>) -> i64 {
    0
}

unsafe extern "win64" fn streambuf_wchar_showmanyc(_this: *mut BasicStreambuf<u16>) -> i64 {
    0
}

unsafe extern "win64" fn streambuf_char_underflow(_this: *mut BasicStreambuf<u8>) -> i32 {
    CHAR_EOF
}

unsafe extern "win64" fn streambuf_wchar_underflow(_this: *mut BasicStreambuf<u16>) -> u16 {
    WCHAR_EOF
}

unsafe extern "win64" fn streambuf_char_gninc(this: *mut BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let cur = *(*this).ignext;
        *(*this).igcount -= 1;
        *(*this).ignext = cur.add(1);
        cur
    }
}

unsafe extern "win64" fn streambuf_char_pninc(this: *mut BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let cur = *(*this).ipnext;
        *(*this).ipcount -= 1;
        *(*this).ipnext = cur.add(1);
        cur
    }
}

unsafe extern "win64" fn streambuf_wchar_pninc(this: *mut BasicStreambuf<u16>) -> *mut u16 {
    unsafe {
        let cur = *(*this).ipnext;
        *(*this).ipcount -= 1;
        *(*this).ipnext = cur.add(1);
        cur
    }
}

unsafe extern "win64" fn streambuf_char_uflow(this: *mut BasicStreambuf<u8>) -> i32 {
    if unsafe { vcall_underflow_char(this) } == CHAR_EOF {
        CHAR_EOF
    } else {
        unsafe { *streambuf_char_gninc(this) as i32 }
    }
}

unsafe extern "win64" fn streambuf_wchar_uflow(this: *mut BasicStreambuf<u16>) -> u16 {
    if unsafe { vcall_underflow_wchar(this) } == WCHAR_EOF {
        WCHAR_EOF
    } else {
        unsafe {
            let cur = *(*this).ignext;
            *(*this).igcount -= 1;
            *(*this).ignext = cur.add(1);
            *cur
        }
    }
}

unsafe extern "win64" fn streambuf_char_sbumpc(this: *mut BasicStreambuf<u8>) -> i32 {
    unsafe {
        if !(*(*this).ignext).is_null() && *(*this).igcount > 0 {
            *streambuf_char_gninc(this) as i32
        } else {
            vcall_uflow_char(this)
        }
    }
}

unsafe extern "win64" fn streambuf_char_sputc(this: *mut BasicStreambuf<u8>, ch: u8) -> i32 {
    unsafe {
        if !(*(*this).ipnext).is_null() && *(*this).ipcount > 0 {
            let p = streambuf_char_pninc(this);
            *p = ch;
            ch as i32
        } else {
            vcall_overflow_char(this, ch as i32)
        }
    }
}

unsafe extern "win64" fn streambuf_wchar_sputc(this: *mut BasicStreambuf<u16>, ch: u16) -> u16 {
    unsafe {
        if !(*(*this).ipnext).is_null() && *(*this).ipcount > 0 {
            let p = streambuf_wchar_pninc(this);
            *p = ch;
            ch
        } else {
            vcall_overflow_wchar(this, ch)
        }
    }
}

unsafe extern "win64" fn streambuf_char_xsgetn(
    this: *mut BasicStreambuf<u8>,
    mut dst: *mut u8,
    mut count: i64,
) -> i64 {
    let mut copied = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ignext).is_null() {
                0
            } else {
                (*(*this).igcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(*(*this).ignext, dst, n);
                *(*this).ignext = (*(*this).ignext).add(n);
                *(*this).igcount -= n as i32;
                dst = dst.add(n);
            }
            count -= n as i64;
            copied += n as i64;
        } else {
            let ch = unsafe { vcall_uflow_char(this) };
            if ch == CHAR_EOF {
                break;
            }
            unsafe {
                *dst = ch as u8;
                dst = dst.add(1);
            }
            count -= 1;
            copied += 1;
        }
    }
    copied
}

unsafe extern "win64" fn streambuf_wchar_xsgetn(
    this: *mut BasicStreambuf<u16>,
    mut dst: *mut u16,
    mut count: i64,
) -> i64 {
    let mut copied = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ignext).is_null() {
                0
            } else {
                (*(*this).igcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(*(*this).ignext, dst, n);
                *(*this).ignext = (*(*this).ignext).add(n);
                *(*this).igcount -= n as i32;
                dst = dst.add(n);
            }
            count -= n as i64;
            copied += n as i64;
        } else {
            let ch = unsafe { vcall_uflow_wchar(this) };
            if ch == WCHAR_EOF {
                break;
            }
            unsafe {
                *dst = ch;
                dst = dst.add(1);
            }
            count -= 1;
            copied += 1;
        }
    }
    copied
}

unsafe extern "win64" fn streambuf_char_xsputn(
    this: *mut BasicStreambuf<u8>,
    mut src: *const u8,
    mut count: i64,
) -> i64 {
    let mut written = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ipnext).is_null() {
                0
            } else {
                (*(*this).ipcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(src, *(*this).ipnext, n);
                *(*this).ipnext = (*(*this).ipnext).add(n);
                *(*this).ipcount -= n as i32;
                src = src.add(n);
            }
            count -= n as i64;
            written += n as i64;
        } else {
            let ch = unsafe { *src as i32 };
            if unsafe { vcall_overflow_char(this, ch) } == CHAR_EOF {
                break;
            }
            unsafe { src = src.add(1) };
            count -= 1;
            written += 1;
        }
    }
    written
}

unsafe extern "win64" fn streambuf_wchar_xsputn(
    this: *mut BasicStreambuf<u16>,
    mut src: *const u16,
    mut count: i64,
) -> i64 {
    let mut written = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ipnext).is_null() {
                0
            } else {
                (*(*this).ipcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(src, *(*this).ipnext, n);
                *(*this).ipnext = (*(*this).ipnext).add(n);
                *(*this).ipcount -= n as i32;
                src = src.add(n);
            }
            count -= n as i64;
            written += n as i64;
        } else {
            let ch = unsafe { *src };
            if unsafe { vcall_overflow_wchar(this, ch) } == WCHAR_EOF {
                break;
            }
            unsafe { src = src.add(1) };
            count -= 1;
            written += 1;
        }
    }
    written
}

unsafe extern "win64" fn streambuf_char_seekoff(
    _this: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    _off: i64,
    _way: i32,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

unsafe extern "win64" fn streambuf_wchar_seekoff(
    _this: *mut BasicStreambuf<u16>,
    sret: *mut Fpos,
    _off: i64,
    _way: i32,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

unsafe extern "win64" fn streambuf_char_seekpos(
    _this: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    _pos: *const Fpos,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

unsafe extern "win64" fn streambuf_wchar_seekpos(
    _this: *mut BasicStreambuf<u16>,
    sret: *mut Fpos,
    _pos: *const Fpos,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

unsafe extern "win64" fn streambuf_char_setbuf(
    this: *mut BasicStreambuf<u8>,
    _buf: *mut u8,
    _count: i64,
) -> *mut BasicStreambuf<u8> {
    this
}

unsafe extern "win64" fn streambuf_wchar_setbuf(
    this: *mut BasicStreambuf<u16>,
    _buf: *mut u16,
    _count: i64,
) -> *mut BasicStreambuf<u16> {
    this
}

unsafe extern "win64" fn streambuf_char_sync(_this: *mut BasicStreambuf<u8>) -> i32 {
    0
}

unsafe extern "win64" fn streambuf_wchar_sync(_this: *mut BasicStreambuf<u16>) -> i32 {
    0
}

unsafe extern "win64" fn streambuf_char_imbue(
    _this: *mut BasicStreambuf<u8>,
    _loc: *const StdLocale,
) {
}

unsafe extern "win64" fn streambuf_wchar_imbue(
    _this: *mut BasicStreambuf<u16>,
    _loc: *const StdLocale,
) {
}

unsafe extern "win64" fn streambuf_char_getloc(
    this: *const BasicStreambuf<u8>,
    sret: *mut StdLocale,
) -> *mut StdLocale {
    if is_plausible_ptr(sret as usize) {
        let ptr_imp = if is_plausible_ptr(this as usize) {
            let ploc = unsafe { (*this).plocale };
            if is_owned_locale(ploc) {
                unsafe { (*ploc).ptr }
            } else {
                crate::msvcp_misc::global_locale_ptr()
            }
        } else {
            crate::msvcp_misc::global_locale_ptr()
        };
        unsafe {
            locimp_incref(ptr_imp);
            (*sret)._pad_base = 0;
            (*sret).ptr = ptr_imp;
        }
    }
    sret
}

unsafe extern "win64" fn streambuf_char_eback(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe { *(*this).igfirst }
}

unsafe extern "win64" fn streambuf_char_gptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe { *(*this).ignext }
}

unsafe extern "win64" fn streambuf_char_egptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let p = *(*this).ignext;
        if p.is_null() {
            ptr::null_mut()
        } else {
            p.offset(*(*this).igcount as isize)
        }
    }
}

unsafe extern "win64" fn streambuf_char_pptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe { *(*this).ipnext }
}

unsafe extern "win64" fn streambuf_char_epptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let p = *(*this).ipnext;
        if p.is_null() {
            ptr::null_mut()
        } else {
            p.offset(*(*this).ipcount as isize)
        }
    }
}

unsafe extern "win64" fn streambuf_char_gbump(this: *mut BasicStreambuf<u8>, off: i32) {
    unsafe {
        *(*this).igcount -= off;
        *(*this).ignext = (*(*this).ignext).offset(off as isize);
    }
}

unsafe extern "win64" fn streambuf_char_setg(
    this: *mut BasicStreambuf<u8>,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    unsafe {
        *(*this).igfirst = first;
        *(*this).ignext = next;
        *(*this).igcount = if next.is_null() || last.is_null() {
            0
        } else {
            last.offset_from(next) as i32
        };
    }
}

unsafe extern "win64" fn streambuf_char_setp2(
    this: *mut BasicStreambuf<u8>,
    first: *mut u8,
    last: *mut u8,
) {
    unsafe {
        *(*this).ipfirst = first;
        *(*this).ipnext = first;
        *(*this).ipcount = if first.is_null() || last.is_null() {
            0
        } else {
            last.offset_from(first) as i32
        };
    }
}

unsafe extern "win64" fn streambuf_char_setp3(
    this: *mut BasicStreambuf<u8>,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    unsafe {
        *(*this).ipfirst = first;
        *(*this).ipnext = next;
        *(*this).ipcount = if next.is_null() || last.is_null() {
            0
        } else {
            last.offset_from(next) as i32
        };
    }
}

unsafe extern "win64" fn istream_char_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u8>,
    is_std: bool,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = ISTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x18) as *mut BasicIos<u8>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
        }
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u8>(this);
        basic_ios_char_init(ios, strbuf, is_std);
    }
    this
}

unsafe extern "win64" fn ostream_char_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u8>,
    is_std: bool,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = OSTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x10) as *mut BasicIos<u8>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
        }
        let ios = stream_ios::<u8>(this);
        basic_ios_char_init(ios, strbuf, is_std);
    }
    this
}

unsafe extern "win64" fn iostream_char_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u8>,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = IOSTREAM_ISTREAM_VBTABLE.as_ptr();
            *((this as *mut u8).add(0x10) as *mut *const i32) = IOSTREAM_OSTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x20) as *mut BasicIos<u8>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
        }
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u8>(this);
        basic_ios_char_init(ios, strbuf, false);
    }
    this
}

unsafe extern "win64" fn iostream_wchar_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u16>,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = IOSTREAM_ISTREAM_VBTABLE.as_ptr();
            *((this as *mut u8).add(0x10) as *mut *const i32) = IOSTREAM_OSTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x20) as *mut BasicIos<u16>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_WCHAR_VFTABLE.slots;
        }
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u16>(this);
        basic_ios_wchar_init_internal(ios, strbuf);
    }
    this
}

unsafe extern "win64" fn istream_char_dtor(_this: *mut c_void) {}
unsafe extern "win64" fn ostream_char_dtor(_this: *mut c_void) {}
unsafe extern "win64" fn iostream_char_dtor(_this: *mut c_void) {}
unsafe extern "win64" fn iostream_wchar_dtor(_this: *mut c_void) {}

unsafe extern "win64" fn ostream_char_flush(this: *mut c_void) -> *mut c_void {
    if !this.is_null() {
        unsafe {
            let ios = stream_ios::<u8>(this);
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_char_setstate(ios, BADBIT, false);
            }
        }
    }
    this
}

unsafe extern "win64" fn ostream_wchar_flush(this: *mut c_void) -> *mut c_void {
    if !this.is_null() {
        unsafe {
            let ios = stream_ios::<u16>(this);
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_wchar_setstate(ios, BADBIT, false);
            }
        }
    }
    this
}

unsafe extern "win64" fn ostream_char_osfx(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate == GOODBIT && ((*ios).base.fmtfl & UNITBUF) != 0 {
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_char_setstate(ios, BADBIT, false);
            }
        }
    }
}

unsafe extern "win64" fn ostream_wchar_osfx(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    unsafe {
        let ios = stream_ios::<u16>(this);
        if (*ios).base.mystate == GOODBIT && ((*ios).base.fmtfl & UNITBUF) != 0 {
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_wchar_setstate(ios, BADBIT, false);
            }
        }
    }
}

unsafe fn sgetc_char(sb: *mut BasicStreambuf<u8>) -> i32 {
    unsafe {
        if !(*(*sb).ignext).is_null() && *(*sb).igcount > 0 {
            *(*(*sb).ignext) as i32
        } else {
            vcall_underflow_char(sb)
        }
    }
}

unsafe extern "win64" fn istream_char_ipfx(this: *mut c_void, noskip: bool) -> bool {
    if this.is_null() {
        return false;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate != GOODBIT {
            basic_ios_char_setstate(ios, FAILBIT, false);
            return false;
        }
        if !(*ios).tiestr.is_null() {
            ostream_char_flush((*ios).tiestr);
        }
        if !noskip && ((*ios).base.fmtfl & SKIPWS) != 0 {
            let sb = (*ios).mystrbuf;
            if sb.is_null() {
                basic_ios_char_setstate(ios, BADBIT | FAILBIT, false);
                return false;
            }
            loop {
                let ch = sgetc_char(sb);
                if ch == CHAR_EOF {
                    basic_ios_char_setstate(ios, EOFBIT | FAILBIT, false);
                    return false;
                }
                if matches!(ch as u8, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                    streambuf_char_sbumpc(sb);
                } else {
                    break;
                }
            }
        }
        (*ios).base.mystate == GOODBIT
    }
}

unsafe extern "win64" fn istream_char_read(
    this: *mut c_void,
    dst: *mut u8,
    count: i64,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u8>(this);
        if istream_char_ipfx(this, true) && count > 0 {
            let sb = (*ios).mystrbuf;
            let got = if sb.is_null() {
                0
            } else {
                vcall_xsgetn_char(sb, dst, count)
            };
            *((this as *mut u8).add(8) as *mut i64) = got;
            if got < count {
                basic_ios_char_setstate(ios, EOFBIT | FAILBIT, false);
            }
        }
    }
    this
}

unsafe extern "win64" fn ostream_char_write(
    this: *mut c_void,
    src: *const u8,
    count: i64,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate == GOODBIT && count > 0 {
            let sb = (*ios).mystrbuf;
            let written = if sb.is_null() {
                0
            } else {
                vcall_xsputn_char(sb, src, count)
            };
            if written != count {
                basic_ios_char_setstate(ios, BADBIT, false);
            }
        }
        ostream_char_osfx(this);
    }
    this
}

unsafe fn ostream_write_padded(this: *mut c_void, text: &str) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate != GOODBIT {
            basic_ios_char_setstate(ios, BADBIT, false);
            return this;
        }
        let sb = (*ios).mystrbuf;
        if sb.is_null() {
            basic_ios_char_setstate(ios, BADBIT, false);
            return this;
        }
        let bytes = text.as_bytes();
        let wide = (*ios).base.wide.max(0) as usize;
        (*ios).base.wide = 0;
        let pad = wide.saturating_sub(bytes.len());
        let left_align = ((*ios).base.fmtfl & ADJUSTFIELD) == LEFT;
        let fill = (*ios).fillch;

        let mut ok = true;
        if !left_align {
            for _ in 0..pad {
                if streambuf_char_sputc(sb, fill) == CHAR_EOF {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !bytes.is_empty() {
            let w = vcall_xsputn_char(sb, bytes.as_ptr(), bytes.len() as i64);
            if w != bytes.len() as i64 {
                ok = false;
            }
        }
        if ok && left_align {
            for _ in 0..pad {
                if streambuf_char_sputc(sb, fill) == CHAR_EOF {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            basic_ios_char_setstate(ios, BADBIT, false);
        }
        ostream_char_osfx(this);
    }
    this
}

fn format_unsigned(val: u64, fmtfl: i32) -> String {
    let mut s = String::new();
    let base = fmtfl & BASEFIELD;
    let upper = (fmtfl & UPPERCASE) != 0;
    let showbase = (fmtfl & SHOWBASE) != 0;
    if base == HEX {
        if showbase && val != 0 {
            s.push_str(if upper { "0X" } else { "0x" });
        }
        if upper {
            let _ = write!(s, "{val:X}");
        } else {
            let _ = write!(s, "{val:x}");
        }
    } else if base == OCT {
        if showbase && val != 0 {
            s.push('0');
        }
        let _ = write!(s, "{val:o}");
    } else {
        let _ = write!(s, "{val}");
    }
    s
}

fn format_signed(val: i64, fmtfl: i32) -> String {
    let base = fmtfl & BASEFIELD;
    if base == HEX || base == OCT {
        return format_unsigned(val as u32 as u64, fmtfl);
    }
    if val >= 0 && (fmtfl & SHOWPOS) != 0 {
        format!("+{val}")
    } else {
        format!("{val}")
    }
}

unsafe extern "win64" fn ostream_char_shl_i32(this: *mut c_void, val: i32) -> *mut c_void {
    let fmtfl = if this.is_null() {
        0
    } else {
        unsafe { (*stream_ios::<u8>(this)).base.fmtfl }
    };
    let s = format_signed(val as i64, fmtfl);
    unsafe { ostream_write_padded(this, &s) }
}

unsafe extern "win64" fn ostream_char_shl_u32(this: *mut c_void, val: u32) -> *mut c_void {
    let fmtfl = if this.is_null() {
        0
    } else {
        unsafe { (*stream_ios::<u8>(this)).base.fmtfl }
    };
    let s = format_unsigned(val as u64, fmtfl);
    unsafe { ostream_write_padded(this, &s) }
}

unsafe extern "win64" fn ostream_char_shl_u64(this: *mut c_void, val: u64) -> *mut c_void {
    let fmtfl = if this.is_null() {
        0
    } else {
        unsafe { (*stream_ios::<u8>(this)).base.fmtfl }
    };
    let s = format_unsigned(val, fmtfl);
    unsafe { ostream_write_padded(this, &s) }
}

unsafe extern "win64" fn ostream_char_shl_f32(this: *mut c_void, val: f32) -> *mut c_void {
    let (fmtfl, prec) = if this.is_null() {
        (0, 6usize)
    } else {
        let base = unsafe { &(*stream_ios::<u8>(this)).base };
        (base.fmtfl, base.prec.clamp(0, 64) as usize)
    };
    let ff = fmtfl & FLOATFIELD;
    let s = if ff == FIXED {
        format!("{val:.prec$}")
    } else if ff == SCIENTIFIC {
        if (fmtfl & UPPERCASE) != 0 {
            format!("{val:.prec$E}")
        } else {
            format!("{val:.prec$e}")
        }
    } else {
        format!("{val}")
    };
    unsafe { ostream_write_padded(this, &s) }
}

unsafe extern "win64" fn ostream_char_shl_ptr(
    this: *mut c_void,
    val: *const c_void,
) -> *mut c_void {
    let s = format!("{:016X}", val as usize);
    unsafe { ostream_write_padded(this, &s) }
}

unsafe extern "win64" fn istream_char_shr_i32(this: *mut c_void, out: *mut i32) -> *mut c_void {
    if this.is_null() || out.is_null() {
        return this;
    }
    unsafe {
        if !istream_char_ipfx(this, false) {
            return this;
        }
        let ios = stream_ios::<u8>(this);
        let sb = (*ios).mystrbuf;
        let base_flag = (*ios).base.fmtfl & BASEFIELD;
        let radix: u32 = match base_flag {
            HEX => 16,
            OCT => 8,
            _ => 10,
        };
        let mut neg = false;
        let first = sgetc_char(sb);
        if first == b'-' as i32 {
            neg = true;
            streambuf_char_sbumpc(sb);
        } else if first == b'+' as i32 {
            streambuf_char_sbumpc(sb);
        }
        let mut val: i64 = 0;
        let mut any = false;
        let mut eof = false;
        loop {
            let ch = sgetc_char(sb);
            if ch == CHAR_EOF {
                eof = true;
                break;
            }
            let Some(d) = (ch as u8 as char).to_digit(radix) else {
                break;
            };
            any = true;
            val = val.saturating_mul(radix as i64).saturating_add(d as i64);
            streambuf_char_sbumpc(sb);
        }
        if any {
            let signed = if neg { val.saturating_neg() } else { val };
            *out = signed.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            if eof {
                basic_ios_char_setstate(ios, EOFBIT, false);
            }
        } else {
            let mut st = FAILBIT;
            if eof {
                st |= EOFBIT;
            }
            basic_ios_char_setstate(ios, st, false);
        }
    }
    this
}

unsafe extern "win64" fn istream_char_seekg_pos(
    this: *mut c_void,
    pos: *const Fpos,
) -> *mut c_void {
    if this.is_null() || pos.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        (*ios).base.mystate &= !EOFBIT;
        if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
            let mut res = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
            vcall_seekpos_char((*ios).mystrbuf, &raw mut res, pos, 1);
            if res.myoff == -1 && res.fpos == 0 {
                basic_ios_char_setstate(ios, FAILBIT, false);
            }
        }
    }
    this
}

unsafe extern "win64" fn istream_char_seekg_off(
    this: *mut c_void,
    off: i64,
    way: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        (*ios).base.mystate &= !EOFBIT;
        if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
            let mut res = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
            vcall_seekoff_char((*ios).mystrbuf, &raw mut res, off, way, 1);
            if res.myoff == -1 && res.fpos == 0 {
                basic_ios_char_setstate(ios, FAILBIT, false);
            }
        }
    }
    this
}

unsafe extern "win64" fn istream_char_tellg(this: *mut c_void, sret: *mut Fpos) -> *mut Fpos {
    if sret.is_null() {
        return sret;
    }
    unsafe {
        *sret = Fpos {
            myoff: -1,
            fpos: 0,
            mystate: 0,
        };
        if !this.is_null() {
            let ios = stream_ios::<u8>(this);
            if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
                vcall_seekoff_char((*ios).mystrbuf, sret, 0, 1, 1);
            }
        }
    }
    sret
}

unsafe extern "win64" fn ostream_char_tellp(this: *mut c_void, sret: *mut Fpos) -> *mut Fpos {
    if sret.is_null() {
        return sret;
    }
    unsafe {
        *sret = Fpos {
            myoff: -1,
            fpos: 0,
            mystate: 0,
        };
        if !this.is_null() {
            let ios = stream_ios::<u8>(this);
            if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
                vcall_seekoff_char((*ios).mystrbuf, sret, 0, 1, 2);
            }
        }
    }
    sret
}

fn openmode_to_c_mode(mode: i32) -> Option<&'static [u8]> {
    let base = mode & !(0x04 | 0x40 | 0x80);
    let binary = (base & 0x20) != 0;
    let rw = base & 0x1B;
    match (rw, binary) {
        (0x01, false) => Some(b"r\0"),
        (0x01, true) => Some(b"rb\0"),
        (0x02 | 0x12, false) => Some(b"w\0"),
        (0x02 | 0x12, true) => Some(b"wb\0"),
        (0x08 | 0x0A, false) => Some(b"a\0"),
        (0x08 | 0x0A, true) => Some(b"ab\0"),
        (0x03, false) => Some(b"r+\0"),
        (0x03, true) => Some(b"r+b\0"),
        (0x13, false) => Some(b"w+\0"),
        (0x13, true) => Some(b"w+b\0"),
        (0x09 | 0x0B, false) => Some(b"a+\0"),
        (0x09 | 0x0B, true) => Some(b"a+b\0"),
        _ => None,
    }
}

unsafe extern "win64" fn fiopen_narrow(path: *const c_char, mode: i32, _prot: i32) -> *mut c_void {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Some(mode_bytes) = openmode_to_c_mode(mode) else {
        return ptr::null_mut();
    };
    let Some(fopen_addr) = crate::crt_stdio::resolve("fopen") else {
        return ptr::null_mut();
    };
    let fopen_fn: unsafe extern "win64" fn(*const c_char, *const c_char) -> *mut c_void =
        unsafe { std::mem::transmute(fopen_addr) };
    let fp = unsafe { fopen_fn(path, mode_bytes.as_ptr().cast()) };
    if !fp.is_null() && (mode & 0x04) != 0 {
        if let Some(fseek_addr) = crate::crt_stdio::resolve("_fseeki64") {
            let fseek_fn: unsafe extern "win64" fn(*mut c_void, i64, i32) -> i32 =
                unsafe { std::mem::transmute(fseek_addr) };
            unsafe { fseek_fn(fp, 0, libc::SEEK_END) };
        }
    }
    fp
}

unsafe extern "win64" fn fiopen_wide(path: *const u16, mode: i32, _prot: i32) -> *mut c_void {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Some(mode_bytes) = openmode_to_c_mode(mode) else {
        return ptr::null_mut();
    };
    let Some(wfopen_addr) = crate::crt_stdio::resolve("_wfopen") else {
        return ptr::null_mut();
    };
    let mut mode_w = [0u16; 8];
    for (i, &b) in mode_bytes.iter().enumerate() {
        mode_w[i] = b as u16;
    }
    let wfopen_fn: unsafe extern "win64" fn(*const u16, *const u16) -> *mut c_void =
        unsafe { std::mem::transmute(wfopen_addr) };
    let fp = unsafe { wfopen_fn(path, mode_w.as_ptr()) };
    if !fp.is_null() && (mode & 0x04) != 0 {
        if let Some(fseek_addr) = crate::crt_stdio::resolve("_fseeki64") {
            let fseek_fn: unsafe extern "win64" fn(*mut c_void, i64, i32) -> i32 =
                unsafe { std::mem::transmute(fseek_addr) };
            unsafe { fseek_fn(fp, 0, libc::SEEK_END) };
        }
    }
    fp
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr: *const c_void = match name {
        "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ" => {
            basic_ios_char_ctor as *const c_void
        }
        "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z" => {
            iostream_char_ctor as *const c_void
        }
        "??0?$basic_iostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@@Z" => {
            iostream_wchar_ctor as *const c_void
        }
        "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z" => {
            istream_char_ctor as *const c_void
        }
        "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z" => {
            ostream_char_ctor as *const c_void
        }
        "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ" => {
            streambuf_char_ctor as *const c_void
        }
        "??0?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAA@XZ" => {
            streambuf_wchar_ctor as *const c_void
        }
        "??0ios_base@std@@IEAA@XZ" => ios_base_ctor as *const c_void,
        "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            basic_ios_char_dtor as *const c_void
        }
        "??1?$basic_ios@_WU?$char_traits@_W@std@@@std@@UEAA@XZ" => {
            basic_ios_wchar_dtor as *const c_void
        }
        "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            iostream_char_dtor as *const c_void
        }
        "??1?$basic_iostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ" => {
            iostream_wchar_dtor as *const c_void
        }
        "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            istream_char_dtor as *const c_void
        }
        "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            ostream_char_dtor as *const c_void
        }
        "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            streambuf_char_dtor as *const c_void
        }
        "??1?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAA@XZ" => {
            streambuf_wchar_dtor as *const c_void
        }
        "??1ios_base@std@@UEAA@XZ" => ios_base_dtor as *const c_void,
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAH@Z" => {
            istream_char_shr_i32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@H@Z" => {
            ostream_char_shl_i32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z" => {
            ostream_char_shl_u32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@J@Z" => {
            ostream_char_shl_i32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z" => {
            ostream_char_shl_f32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEBX@Z" => {
            ostream_char_shl_ptr as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_K@Z" => {
            ostream_char_shl_u64 as *const c_void
        }
        "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@" => {
            (&raw const BASIC_IOS_CHAR_VFTABLE.slots).cast()
        }
        "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@" => {
            (&raw const BASIC_IOS_WCHAR_VFTABLE.slots).cast()
        }
        "??_7ios_base@std@@6B@" => (&raw const IOS_BASE_VFTABLE.slots).cast(),
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z" => fiopen_narrow as *const c_void,
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z" => fiopen_wide as *const c_void,
        "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ" => {
            streambuf_char_gninc as *const c_void
        }
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ" => {
            streambuf_char_init as *const c_void
        }
        "?_Ios_base_dtor@ios_base@std@@CAXPEAV12@@Z" => ios_base_dtor_static as *const c_void,
        "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z" => {
            istream_char_ipfx as *const c_void
        }
        "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ" => {
            streambuf_char_lock as *const c_void
        }
        "?_Lock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ" => {
            streambuf_wchar_lock as *const c_void
        }
        "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ" => {
            ostream_char_osfx as *const c_void
        }
        "?_Osfx@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAXXZ" => {
            ostream_wchar_osfx as *const c_void
        }
        "?_Pninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ" => {
            streambuf_char_pninc as *const c_void
        }
        "?_Pninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ" => {
            streambuf_wchar_pninc as *const c_void
        }
        "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ" => {
            streambuf_char_unlock as *const c_void
        }
        "?_Unlock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ" => {
            streambuf_wchar_unlock as *const c_void
        }
        "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z" => {
            basic_ios_char_clear as *const c_void
        }
        "?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_eback as *const c_void
        }
        "?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_egptr as *const c_void
        }
        "?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_epptr as *const c_void
        }
        "?fail@ios_base@std@@QEBA_NXZ" => ios_base_fail as *const c_void,
        "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ" => {
            ostream_char_flush as *const c_void
        }
        "?flush@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@XZ" => {
            ostream_wchar_flush as *const c_void
        }
        "?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z" => {
            streambuf_char_gbump as *const c_void
        }
        "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ" => {
            streambuf_char_getloc as *const c_void
        }
        "?getloc@ios_base@std@@QEBA?AVlocale@2@XZ" => ios_base_getloc as *const c_void,
        "?good@ios_base@std@@QEBA_NXZ" => ios_base_good as *const c_void,
        "?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_gptr as *const c_void
        }
        "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z" => {
            basic_ios_char_imbue as *const c_void
        }
        "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z" => {
            streambuf_char_imbue as *const c_void
        }
        "?imbue@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAXAEBVlocale@2@@Z" => {
            streambuf_wchar_imbue as *const c_void
        }
        "?init@?$basic_ios@DU?$char_traits@D@std@@@std@@IEAAXPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@_N@Z" => {
            basic_ios_char_init as *const c_void
        }
        "?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_pptr as *const c_void
        }
        "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z" => {
            istream_char_read as *const c_void
        }
        "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ" => {
            streambuf_char_sbumpc as *const c_void
        }
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z" => {
            istream_char_seekg_pos as *const c_void
        }
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z" => {
            istream_char_seekg_off as *const c_void
        }
        "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z" => {
            streambuf_char_setbuf as *const c_void
        }
        "?setbuf@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAPEAV12@PEA_W_J@Z" => {
            streambuf_wchar_setbuf as *const c_void
        }
        "?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z" => {
            streambuf_char_setg as *const c_void
        }
        "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z" => {
            streambuf_char_setp3 as *const c_void
        }
        "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z" => {
            streambuf_char_setp2 as *const c_void
        }
        "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z" => {
            basic_ios_char_setstate as *const c_void
        }
        "?setstate@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z" => {
            basic_ios_wchar_setstate as *const c_void
        }
        "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ" => {
            streambuf_char_showmanyc as *const c_void
        }
        "?showmanyc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JXZ" => {
            streambuf_wchar_showmanyc as *const c_void
        }
        "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z" => {
            streambuf_char_sputc as *const c_void
        }
        "?sputc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAG_W@Z" => {
            streambuf_wchar_sputc as *const c_void
        }
        "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ" => {
            streambuf_char_sync as *const c_void
        }
        "?sync@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAHXZ" => {
            streambuf_wchar_sync as *const c_void
        }
        "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ" => {
            istream_char_tellg as *const c_void
        }
        "?tellp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ" => {
            ostream_char_tellp as *const c_void
        }
        "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ" => {
            streambuf_char_uflow as *const c_void
        }
        "?uflow@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAGXZ" => {
            streambuf_wchar_uflow as *const c_void
        }
        "?write@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEBD_J@Z" => {
            ostream_char_write as *const c_void
        }
        "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z" => {
            streambuf_char_xsgetn as *const c_void
        }
        "?xsgetn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEA_W_J@Z" => {
            streambuf_wchar_xsgetn as *const c_void
        }
        "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z" => {
            streambuf_char_xsputn as *const c_void
        }
        "?xsputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEB_W_J@Z" => {
            streambuf_wchar_xsputn as *const c_void
        }
        _ => return None,
    };
    Some(addr as usize)
}
