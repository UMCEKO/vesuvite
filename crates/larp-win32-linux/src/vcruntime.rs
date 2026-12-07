#![allow(non_snake_case, non_camel_case_types, clippy::too_many_arguments)]

use std::arch::global_asm;
use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_loader::linux::seh::{
    DispatcherContext, ExceptionRecord, Win64Context, rtl_raise_exception, rtl_unwind_ex,
};

const EH_EXCEPTION_NUMBER: u32 = 0xE06D_7363;
const EH_MAGIC_NUMBER1: usize = 0x1993_0520;
const EXCEPTION_NONCONTINUABLE: u32 = 0x0000_0001;
const EXCEPTION_UNWINDING: u32 = 0x0000_0002;
const EXCEPTION_EXIT_UNWIND: u32 = 0x0000_0004;
const EXCEPTION_TARGET_UNWIND: u32 = 0x0000_0020;
const EXCEPTION_COLLIDED_UNWIND: u32 = 0x0000_0040;
const EXCEPTION_UNWIND_MASK: u32 = EXCEPTION_UNWINDING
    | EXCEPTION_EXIT_UNWIND
    | EXCEPTION_TARGET_UNWIND
    | EXCEPTION_COLLIDED_UNWIND;

const EXCEPTION_CONTINUE_EXECUTION: i32 = 0;
const EXCEPTION_CONTINUE_SEARCH: i32 = 1;

const HT_IS_CONST: u32 = 0x01;
const HT_IS_REFERENCE: u32 = 0x08;
const CT_IS_SIMPLE_TYPE: u32 = 0x01;
const CT_BY_REFERENCE_ONLY: u32 = 0x02;
const CT_HAS_VIRTUAL_BASE: u32 = 0x04;

static PURECALL_HANDLER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static CURRENT_EXCEPTION: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static CURRENT_EXCEPTION_CONTEXT: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static UNCAUGHT_EXCEPTIONS: Cell<i32> = const { Cell::new(0) };
}

#[repr(C)]
struct RawExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut RawExceptionRecord,
    exception_address: *mut c_void,
    number_parameters: u32,
    _pad: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct RawRuntimeFunction {
    begin_address: u32,
    end_address: u32,
    unwind_data: u32,
}

#[repr(C)]
struct RawDispatcherContext {
    control_pc: u64,
    image_base: u64,
    function_entry: *const RawRuntimeFunction,
    establisher_frame: u64,
    target_ip: u64,
    context_record: *mut Win64Context,
    language_handler: *const c_void,
    handler_data: *const c_void,
    history_table: *mut c_void,
    scope_index: u32,
    fill0: u32,
}

#[repr(C)]
struct ExceptionPointers {
    exception_record: *mut ExceptionRecord,
    context_record: *mut Win64Context,
}

#[repr(C)]
struct ScopeTable {
    count: u32,
}

#[repr(C)]
struct ScopeRecord {
    begin_address: u32,
    end_address: u32,
    handler_address: u32,
    jump_target: u32,
}

#[repr(C)]
struct PMD {
    mdisp: i32,
    pdisp: i32,
    vdisp: i32,
}

#[repr(C)]
struct TypeDescriptor {
    p_vf_table: *const c_void,
    spare: *mut c_void,
    name: [u8; 1],
}

#[repr(C)]
struct CatchableType {
    properties: u32,
    p_type: i32,
    this_displacement: PMD,
    size_or_offset: i32,
    copy_function: i32,
}

#[repr(C)]
struct CatchableTypeArray {
    n_catchable_types: i32,
    array_of_catchable_types: [i32; 1],
}

#[repr(C)]
struct ThrowInfo {
    attributes: u32,
    pmfn_unwind: i32,
    p_forward_compat: i32,
    p_catchable_type_array: i32,
}

#[repr(C)]
struct FuncInfo3 {
    magic_number: u32,
    max_state: i32,
    disp_unwind_map: i32,
    n_try_blocks: u32,
    disp_try_block_map: i32,
    n_ip_map_entries: u32,
    disp_ip_to_state_map: i32,
    disp_unwind_help: i32,
    disp_es_type_list: i32,
    eh_flags: i32,
}

#[repr(C)]
struct UnwindMapEntry3 {
    to_state: i32,
    action: i32,
}

#[repr(C)]
struct TryBlockMapEntry3 {
    try_low: i32,
    try_high: i32,
    catch_high: i32,
    n_catches: i32,
    disp_handler_array: i32,
}

#[repr(C)]
struct HandlerType3 {
    adjectives: u32,
    disp_type: i32,
    disp_catch_obj: i32,
    disp_of_handler: i32,
    disp_frame: u32,
}

#[repr(C)]
struct IpToStateMapEntry3 {
    ip: u32,
    state: i32,
}

#[repr(C)]
struct CompleteObjectLocator {
    signature: u32,
    offset: u32,
    cd_offset: u32,
    type_descriptor_rva: i32,
    class_descriptor_rva: i32,
    self_rva: i32,
}

#[repr(C)]
struct ClassHierarchyDescriptor {
    signature: u32,
    attributes: u32,
    num_base_classes: u32,
    base_class_array_rva: i32,
}

#[repr(C)]
struct BaseClassDescriptor {
    type_descriptor_rva: i32,
    num_contained_bases: u32,
    where_pmd: PMD,
    attributes: u32,
    class_descriptor_rva: i32,
}

#[repr(C)]
pub struct StdExceptionData {
    pub what: *const c_char,
    pub do_free: u8,
}

#[repr(C)]
pub struct StdTypeInfoData {
    pub undecorated_name: *const c_char,
    pub decorated_name: [c_char; 1],
}

#[repr(C)]
pub struct StdTypeInfoNode {
    pub next: *mut StdTypeInfoNode,
}

#[repr(C, align(16))]
pub struct JumpBuffer {
    pub frame: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub mx_csr: u32,
    pub fp_csr: u16,
    pub spare: u16,
    pub xmm6_to_15: [[u8; 16]; 10],
}

global_asm!(
    ".text",
    ".globl __larp_win64_setjmp",
    ".hidden __larp_win64_setjmp",
    ".type __larp_win64_setjmp, @function",
    "__larp_win64_setjmp:",
    "mov [rcx + 0x00], rdx",
    "mov [rcx + 0x08], rbx",
    "lea rax, [rsp + 8]",
    "mov [rcx + 0x10], rax",
    "mov [rcx + 0x18], rbp",
    "mov [rcx + 0x20], rsi",
    "mov [rcx + 0x28], rdi",
    "mov [rcx + 0x30], r12",
    "mov [rcx + 0x38], r13",
    "mov [rcx + 0x40], r14",
    "mov [rcx + 0x48], r15",
    "mov rax, [rsp]",
    "mov [rcx + 0x50], rax",
    "stmxcsr [rcx + 0x58]",
    "fnstcw [rcx + 0x5C]",
    "movdqu [rcx + 0x60], xmm6",
    "movdqu [rcx + 0x70], xmm7",
    "movdqu [rcx + 0x80], xmm8",
    "movdqu [rcx + 0x90], xmm9",
    "movdqu [rcx + 0xA0], xmm10",
    "movdqu [rcx + 0xB0], xmm11",
    "movdqu [rcx + 0xC0], xmm12",
    "movdqu [rcx + 0xD0], xmm13",
    "movdqu [rcx + 0xE0], xmm14",
    "movdqu [rcx + 0xF0], xmm15",
    "xor eax, eax",
    "ret",
    ".size __larp_win64_setjmp, . - __larp_win64_setjmp",
    ".globl __larp_win64_longjmp",
    ".hidden __larp_win64_longjmp",
    ".type __larp_win64_longjmp, @function",
    "__larp_win64_longjmp:",
    "mov eax, edx",
    "test eax, eax",
    "jnz 2f",
    "mov eax, 1",
    "2:",
    "mov rbx, [rcx + 0x08]",
    "mov rbp, [rcx + 0x18]",
    "mov rsi, [rcx + 0x20]",
    "mov rdi, [rcx + 0x28]",
    "mov r12, [rcx + 0x30]",
    "mov r13, [rcx + 0x38]",
    "mov r14, [rcx + 0x40]",
    "mov r15, [rcx + 0x48]",
    "ldmxcsr [rcx + 0x58]",
    "fldcw [rcx + 0x5C]",
    "movdqu xmm6, [rcx + 0x60]",
    "movdqu xmm7, [rcx + 0x70]",
    "movdqu xmm8, [rcx + 0x80]",
    "movdqu xmm9, [rcx + 0x90]",
    "movdqu xmm10, [rcx + 0xA0]",
    "movdqu xmm11, [rcx + 0xB0]",
    "movdqu xmm12, [rcx + 0xC0]",
    "movdqu xmm13, [rcx + 0xD0]",
    "movdqu xmm14, [rcx + 0xE0]",
    "movdqu xmm15, [rcx + 0xF0]",
    "mov rdx, [rcx + 0x50]",
    "mov rsp, [rcx + 0x10]",
    "jmp rdx",
    ".size __larp_win64_longjmp, . - __larp_win64_longjmp",
);

unsafe extern "win64" {
    fn __larp_win64_setjmp(buf: *mut JumpBuffer, frame: u64) -> i32;
    fn __larp_win64_longjmp(buf: *mut JumpBuffer, val: i32) -> !;
}

#[inline]
fn rva_ptr<T>(image_base: u64, rva: i32) -> *const T {
    (image_base as usize).wrapping_add(rva as isize as usize) as *const T
}

fn find_pe_image_base(addr: usize) -> usize {
    if addr == 0 {
        return 0;
    }
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return 0;
    };
    let mut regions: Vec<(usize, usize, bool)> = Vec::new();
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        let Some((s, e)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
        else {
            continue;
        };
        regions.push((start, end, perms.starts_with('r')));
    }
    let Some(mut idx) = regions.iter().position(|&(s, e, _)| addr >= s && addr < e) else {
        return 0;
    };
    while idx > 0 && regions[idx - 1].1 == regions[idx].0 {
        idx -= 1;
    }
    let (base, end, readable) = regions[idx];
    if !readable || end - base < 0x40 {
        return 0;
    }
    // Check DOS MZ signature and PE\0\0 header to confirm this mapping is a PE image.
    unsafe {
        if *(base as *const u16) != 0x5A4D {
            return 0;
        }
        let e_lfanew = *((base + 0x3C) as *const u32) as usize;
        if e_lfanew + 4 <= end - base && *((base + e_lfanew) as *const u32) == 0x0000_4550 {
            return base;
        }
    }
    0
}

unsafe fn adjust_pointer(obj: usize, pmd: &PMD) -> usize {
    let mut ptr = obj.wrapping_add(pmd.mdisp as isize as usize);
    if pmd.pdisp >= 0 {
        let vbptr_loc = obj.wrapping_add(pmd.pdisp as isize as usize);
        let vbtable = unsafe { *(vbptr_loc as *const usize) };
        let vdisp_val =
            unsafe { *(vbtable.wrapping_add(pmd.vdisp as isize as usize) as *const i32) };
        ptr = ptr
            .wrapping_add(pmd.pdisp as isize as usize)
            .wrapping_add(vdisp_val as isize as usize);
    }
    ptr
}

unsafe fn type_desc_name_bytes<'a>(td: *const TypeDescriptor) -> &'a [u8] {
    if td.is_null() {
        return &[];
    }
    let name_ptr = unsafe { (&raw const (*td).name).cast::<c_char>() };
    unsafe { CStr::from_ptr(name_ptr) }.to_bytes()
}

unsafe fn match_catch_type(
    throw_info: *const ThrowInfo,
    throw_image_base: u64,
    catch_type: *const TypeDescriptor,
    adjectives: u32,
) -> Option<*const CatchableType> {
    if catch_type.is_null() {
        return None;
    }
    if throw_info.is_null() {
        return None;
    }
    let cta_rva = unsafe { (*throw_info).p_catchable_type_array };
    if cta_rva == 0 {
        return None;
    }
    let cta = rva_ptr::<CatchableTypeArray>(throw_image_base, cta_rva);
    let count = unsafe { (*cta).n_catchable_types }.max(0) as usize;
    let catch_name = unsafe { type_desc_name_bytes(catch_type) };
    let throw_attrs = unsafe { (*throw_info).attributes };
    if (throw_attrs & 1) != 0 && (adjectives & HT_IS_CONST) == 0 {
        return None;
    }
    let arr_ptr = unsafe { (&raw const (*cta).array_of_catchable_types).cast::<i32>() };
    for i in 0..count {
        let ct_rva = unsafe { *arr_ptr.add(i) };
        if ct_rva == 0 {
            continue;
        }
        let ct = rva_ptr::<CatchableType>(throw_image_base, ct_rva);
        let ct_td_rva = unsafe { (*ct).p_type };
        if ct_td_rva == 0 {
            continue;
        }
        let ct_td = rva_ptr::<TypeDescriptor>(throw_image_base, ct_td_rva);
        if ptr::eq(ct_td, catch_type) || unsafe { type_desc_name_bytes(ct_td) } == catch_name {
            return Some(ct);
        }
    }
    None
}

unsafe fn build_catch_object(
    establisher_frame: u64,
    disp_catch_obj: i32,
    adjectives: u32,
    thrown_obj: usize,
    ct: *const CatchableType,
    throw_image_base: u64,
) {
    if disp_catch_obj == 0 || thrown_obj == 0 || ct.is_null() {
        return;
    }
    let dst = (establisher_frame as usize).wrapping_add(disp_catch_obj as isize as usize);
    let ct_ref = unsafe { &*ct };
    let adjusted = unsafe { adjust_pointer(thrown_obj, &ct_ref.this_displacement) };
    if (adjectives & HT_IS_REFERENCE) != 0 || (ct_ref.properties & CT_BY_REFERENCE_ONLY) != 0 {
        unsafe { *(dst as *mut usize) = adjusted };
        return;
    }
    if (ct_ref.properties & CT_IS_SIMPLE_TYPE) != 0 || ct_ref.copy_function == 0 {
        let size = ct_ref.size_or_offset.max(0) as usize;
        if size > 0 {
            unsafe { ptr::copy_nonoverlapping(adjusted as *const u8, dst as *mut u8, size) };
        }
        return;
    }
    let copy_fn_addr = rva_ptr::<u8>(throw_image_base, ct_ref.copy_function) as usize;
    if (ct_ref.properties & CT_HAS_VIRTUAL_BASE) != 0 {
        let f: unsafe extern "win64" fn(usize, usize, i32) =
            unsafe { std::mem::transmute(copy_fn_addr) };
        unsafe { f(dst, adjusted, 1) };
    } else {
        let f: unsafe extern "win64" fn(usize, usize) =
            unsafe { std::mem::transmute(copy_fn_addr) };
        unsafe { f(dst, adjusted) };
    }
}

pub unsafe extern "win64" fn _CxxThrowException(
    exception_object: *mut c_void,
    throw_info: *const c_void,
) -> ! {
    let img_base = find_pe_image_base(throw_info as usize);
    let mut rec = RawExceptionRecord {
        exception_code: EH_EXCEPTION_NUMBER,
        exception_flags: EXCEPTION_NONCONTINUABLE,
        exception_record: ptr::null_mut(),
        exception_address: ptr::null_mut(),
        number_parameters: 4,
        _pad: 0,
        exception_information: [0; 15],
    };
    rec.exception_information[0] = EH_MAGIC_NUMBER1;
    rec.exception_information[1] = exception_object as usize;
    rec.exception_information[2] = throw_info as usize;
    rec.exception_information[3] = img_base;
    UNCAUGHT_EXCEPTIONS.with(|c| c.set(c.get() + 1));
    unsafe { rtl_raise_exception((&raw mut rec).cast::<ExceptionRecord>()) };
    std::process::abort()
}

pub unsafe extern "win64" fn __C_specific_handler(
    exception_record: *mut ExceptionRecord,
    establisher_frame: u64,
    context_record: *mut Win64Context,
    dispatcher_context: *mut DispatcherContext,
) -> i32 {
    if exception_record.is_null() || dispatcher_context.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*exception_record.cast::<RawExceptionRecord>() };
    let dc = unsafe { &mut *dispatcher_context.cast::<RawDispatcherContext>() };
    if dc.handler_data.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let table = dc.handler_data.cast::<ScopeTable>();
    let count = unsafe { (*table).count };
    let records = unsafe { table.add(1).cast::<ScopeRecord>() };
    let image_base = dc.image_base;
    let control_rva = dc.control_pc.wrapping_sub(image_base) as u32;

    if (rec.exception_flags & EXCEPTION_UNWIND_MASK) == 0 {
        let mut ptrs = ExceptionPointers {
            exception_record,
            context_record,
        };
        let mut idx = dc.scope_index;
        while idx < count {
            let sr = unsafe { &*records.add(idx as usize) };
            if sr.begin_address <= control_rva
                && control_rva < sr.end_address
                && sr.jump_target != 0
            {
                let disp = if sr.handler_address == 1 {
                    1
                } else {
                    let filter_addr = image_base.wrapping_add(sr.handler_address as u64) as usize;
                    let filter: unsafe extern "win64" fn(*mut ExceptionPointers, u64) -> i32 =
                        unsafe { std::mem::transmute(filter_addr) };
                    unsafe { filter(&raw mut ptrs, establisher_frame) }
                };
                if disp < 0 {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                if disp > 0 {
                    let target_ip = image_base.wrapping_add(sr.jump_target as u64);
                    unsafe {
                        rtl_unwind_ex(
                            establisher_frame as *mut c_void,
                            target_ip as *mut c_void,
                            exception_record,
                            rec.exception_code as usize as *mut c_void,
                            context_record,
                            dc.history_table,
                        );
                    }
                    return EXCEPTION_CONTINUE_SEARCH;
                }
            }
            idx += 1;
        }
    } else {
        let target_rva = dc.target_ip.wrapping_sub(image_base) as u32;
        let is_target = (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0;
        let mut idx = dc.scope_index;
        while idx < count {
            let sr = unsafe { &*records.add(idx as usize) };
            if sr.begin_address <= control_rva && control_rva < sr.end_address {
                if is_target && sr.begin_address <= target_rva && target_rva < sr.end_address {
                    break;
                }
                if sr.jump_target == 0 && sr.handler_address != 0 {
                    dc.scope_index = idx + 1;
                    let finally_addr = image_base.wrapping_add(sr.handler_address as u64) as usize;
                    let finally_fn: unsafe extern "win64" fn(u8, u64) =
                        unsafe { std::mem::transmute(finally_addr) };
                    unsafe { finally_fn(1, establisher_frame) };
                }
            }
            idx += 1;
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

unsafe fn fh3_state_from_ip(func_info: &FuncInfo3, image_base: u64, control_rva: u32) -> i32 {
    if func_info.n_ip_map_entries == 0 || func_info.disp_ip_to_state_map == 0 {
        return -1;
    }
    let entries = rva_ptr::<IpToStateMapEntry3>(image_base, func_info.disp_ip_to_state_map);
    let mut state = -1;
    for i in 0..func_info.n_ip_map_entries as usize {
        let e = unsafe { &*entries.add(i) };
        if control_rva < e.ip {
            break;
        }
        state = e.state;
    }
    state
}

unsafe fn fh3_unwind_to_state(
    func_info: &FuncInfo3,
    image_base: u64,
    establisher_frame: u64,
    mut cur_state: i32,
    target_state: i32,
) {
    if func_info.disp_unwind_map == 0 || func_info.max_state <= 0 {
        return;
    }
    let map = rva_ptr::<UnwindMapEntry3>(image_base, func_info.disp_unwind_map);
    while cur_state > target_state && cur_state >= 0 && cur_state < func_info.max_state {
        let entry = unsafe { &*map.add(cur_state as usize) };
        cur_state = entry.to_state;
        if entry.action != 0 {
            let fn_addr = rva_ptr::<u8>(image_base, entry.action) as usize;
            let funclet: unsafe extern "win64" fn(u64, u64) =
                unsafe { std::mem::transmute(fn_addr) };
            unsafe { funclet(0, establisher_frame) };
        }
    }
}

#[derive(Clone, Copy)]
struct PendingFh3Catch {
    establisher_frame: u64,
    try_low: i32,
    disp_catch_obj: i32,
    adjectives: u32,
    disp_of_handler: i32,
    ct: *const CatchableType,
    thrown_obj: usize,
    throw_image_base: u64,
}

thread_local! {
    static PENDING_FH3_CATCH: std::cell::Cell<Option<PendingFh3Catch>> = const { std::cell::Cell::new(None) };
}

pub unsafe extern "win64" fn __CxxFrameHandler3(
    exception_record: *mut ExceptionRecord,
    establisher_frame: u64,
    context_record: *mut Win64Context,
    dispatcher_context: *mut DispatcherContext,
) -> i32 {
    if exception_record.is_null() || dispatcher_context.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*exception_record.cast::<RawExceptionRecord>() };
    let dc = unsafe { &mut *dispatcher_context.cast::<RawDispatcherContext>() };
    if dc.handler_data.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let image_base = dc.image_base;
    let fi_rva = unsafe { *(dc.handler_data.cast::<i32>()) };
    if fi_rva == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let func_info = unsafe { &*rva_ptr::<FuncInfo3>(image_base, fi_rva) };
    let control_rva = dc.control_pc.wrapping_sub(image_base) as u32;
    let cur_state = unsafe { fh3_state_from_ip(func_info, image_base, control_rva) };

    if (rec.exception_flags & EXCEPTION_UNWIND_MASK) != 0 {
        if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let pending = PENDING_FH3_CATCH.with(|c| {
                let p = c.get();
                if p.is_some_and(|x| x.establisher_frame == establisher_frame) {
                    c.set(None);
                    p
                } else {
                    None
                }
            });
            if let Some(p) = pending {
                unsafe {
                    fh3_unwind_to_state(
                        func_info,
                        image_base,
                        establisher_frame,
                        cur_state,
                        p.try_low - 1,
                    );
                }
                let prev_exc = CURRENT_EXCEPTION.with(|c| c.replace(exception_record.cast()));
                let prev_ctx = CURRENT_EXCEPTION_CONTEXT.with(|c| c.replace(context_record.cast()));
                UNCAUGHT_EXCEPTIONS.with(|c| c.set((c.get() - 1).max(0)));
                if !p.ct.is_null() {
                    unsafe {
                        build_catch_object(
                            establisher_frame,
                            p.disp_catch_obj,
                            p.adjectives,
                            p.thrown_obj,
                            p.ct,
                            p.throw_image_base,
                        );
                    }
                }
                let handler_addr = rva_ptr::<u8>(image_base, p.disp_of_handler) as usize;
                let catch_fn: unsafe extern "win64" fn(u64, u64) -> u64 =
                    unsafe { std::mem::transmute(handler_addr) };
                let cont_ip = unsafe { catch_fn(0, establisher_frame) };
                CURRENT_EXCEPTION.with(|c| c.set(prev_exc));
                CURRENT_EXCEPTION_CONTEXT.with(|c| c.set(prev_ctx));
                if cont_ip != 0 {
                    dc.target_ip = cont_ip;
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
        let target_state = if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let target_rva = dc.target_ip.wrapping_sub(image_base) as u32;
            unsafe { fh3_state_from_ip(func_info, image_base, target_rva) }
        } else {
            -1
        };
        unsafe {
            fh3_unwind_to_state(
                func_info,
                image_base,
                establisher_frame,
                cur_state,
                target_state,
            );
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }

    if rec.exception_code != EH_EXCEPTION_NUMBER
        || func_info.n_try_blocks == 0
        || func_info.disp_try_block_map == 0
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let thrown_obj = rec.exception_information[1];
    let throw_info = rec.exception_information[2] as *const ThrowInfo;
    let throw_image_base = rec.exception_information[3] as u64;
    let try_blocks = rva_ptr::<TryBlockMapEntry3>(image_base, func_info.disp_try_block_map);

    for tb_idx in 0..func_info.n_try_blocks as usize {
        let tb = unsafe { &*try_blocks.add(tb_idx) };
        if cur_state < tb.try_low || cur_state > tb.try_high {
            continue;
        }
        if tb.n_catches <= 0 || tb.disp_handler_array == 0 {
            continue;
        }
        let handlers = rva_ptr::<HandlerType3>(image_base, tb.disp_handler_array);
        for h_idx in 0..tb.n_catches as usize {
            let h = unsafe { &*handlers.add(h_idx) };
            let matched = if h.disp_type == 0 {
                Some(ptr::null::<CatchableType>())
            } else {
                let td = rva_ptr::<TypeDescriptor>(image_base, h.disp_type);
                unsafe { match_catch_type(throw_info, throw_image_base, td, h.adjectives) }
            };
            if let Some(ct) = matched {
                PENDING_FH3_CATCH.with(|c| {
                    c.set(Some(PendingFh3Catch {
                        establisher_frame,
                        try_low: tb.try_low,
                        disp_catch_obj: h.disp_catch_obj,
                        adjectives: h.adjectives,
                        disp_of_handler: h.disp_of_handler,
                        ct,
                        thrown_obj,
                        throw_image_base,
                    }));
                });
                unsafe {
                    rtl_unwind_ex(
                        establisher_frame as *mut c_void,
                        ptr::null_mut(),
                        exception_record,
                        ptr::null_mut(),
                        context_record,
                        dc.history_table,
                    );
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

struct Fh4Reader {
    ptr: *const u8,
}

impl Fh4Reader {
    fn new(ptr: *const u8) -> Self {
        Self { ptr }
    }

    unsafe fn read_u8(&mut self) -> u8 {
        let v = unsafe { *self.ptr };
        self.ptr = unsafe { self.ptr.add(1) };
        v
    }

    unsafe fn read_i32(&mut self) -> i32 {
        let v = unsafe { ptr::read_unaligned(self.ptr.cast::<i32>()) };
        self.ptr = unsafe { self.ptr.add(4) };
        v
    }

    unsafe fn read_unsigned(&mut self) -> u32 {
        let b0 = unsafe { *self.ptr };
        if (b0 & 0x01) == 0 {
            self.ptr = unsafe { self.ptr.add(1) };
            (b0 >> 1) as u32
        } else if (b0 & 0x03) == 1 {
            let v = unsafe { ptr::read_unaligned(self.ptr.cast::<u16>()) };
            self.ptr = unsafe { self.ptr.add(2) };
            (v >> 2) as u32
        } else if (b0 & 0x07) == 3 {
            let b1 = unsafe { *self.ptr.add(1) } as u32;
            let b2 = unsafe { *self.ptr.add(2) } as u32;
            self.ptr = unsafe { self.ptr.add(3) };
            ((b2 << 16) | (b1 << 8) | (b0 as u32)) >> 3
        } else if (b0 & 0x0F) == 7 {
            let v = unsafe { ptr::read_unaligned(self.ptr.cast::<u32>()) };
            self.ptr = unsafe { self.ptr.add(4) };
            v >> 4
        } else {
            self.ptr = unsafe { self.ptr.add(1) };
            let v = unsafe { ptr::read_unaligned(self.ptr.cast::<u32>()) };
            self.ptr = unsafe { self.ptr.add(4) };
            v
        }
    }
}

struct Fh4FuncInfo {
    is_catch: bool,
    is_separated: bool,
    disp_unwind_map: i32,
    disp_try_block_map: i32,
    disp_ip_to_state_map: i32,
    disp_frame: u32,
}

unsafe fn fh4_parse_func_info(image_base: u64, rva: i32) -> Fh4FuncInfo {
    let mut rd = Fh4Reader::new(rva_ptr::<u8>(image_base, rva));
    let header = unsafe { rd.read_u8() };
    let is_catch = (header & 0x01) != 0;
    let is_separated = (header & 0x02) != 0;
    if (header & 0x04) != 0 {
        let _ = unsafe { rd.read_unsigned() };
    }
    let disp_unwind_map = if (header & 0x08) != 0 {
        unsafe { rd.read_i32() }
    } else {
        0
    };
    let disp_try_block_map = if (header & 0x10) != 0 {
        unsafe { rd.read_i32() }
    } else {
        0
    };
    let disp_ip_to_state_map = unsafe { rd.read_i32() };
    let disp_frame = if is_catch {
        unsafe { rd.read_unsigned() }
    } else {
        0
    };
    Fh4FuncInfo {
        is_catch,
        is_separated,
        disp_unwind_map,
        disp_try_block_map,
        disp_ip_to_state_map,
        disp_frame,
    }
}

unsafe fn fh4_state_from_ip(
    fi: &Fh4FuncInfo,
    image_base: u64,
    func_begin_rva: u32,
    control_rva: u32,
) -> i32 {
    if fi.disp_ip_to_state_map == 0 {
        return -1;
    }
    let map_rva = if fi.is_separated {
        let mut sep_rd = Fh4Reader::new(rva_ptr::<u8>(image_base, fi.disp_ip_to_state_map));
        let sep_count = unsafe { sep_rd.read_unsigned() };
        let mut found = 0i32;
        for _ in 0..sep_count {
            let addr = unsafe { sep_rd.read_i32() } as u32;
            let disp = unsafe { sep_rd.read_i32() };
            if addr == func_begin_rva {
                found = disp;
                break;
            }
        }
        if found == 0 {
            return -1;
        }
        found
    } else {
        fi.disp_ip_to_state_map
    };
    let mut rd = Fh4Reader::new(rva_ptr::<u8>(image_base, map_rva));
    let count = unsafe { rd.read_unsigned() };
    let mut cur_ip = func_begin_rva;
    let mut state = -1i32;
    for _ in 0..count {
        let delta = unsafe { rd.read_unsigned() };
        let st = (unsafe { rd.read_unsigned() } as i32) - 1;
        cur_ip = cur_ip.wrapping_add(delta);
        if control_rva < cur_ip {
            break;
        }
        state = st;
    }
    state
}

struct Fh4UnwindEntry {
    next_offset: u32,
    kind: u8,
    action: i32,
    object: u32,
}

unsafe fn fh4_unwind_to_state(
    fi: &Fh4FuncInfo,
    image_base: u64,
    establisher_frame: u64,
    mut cur_state: i32,
    target_state: i32,
) {
    if fi.disp_unwind_map == 0 || cur_state <= target_state {
        return;
    }
    let mut rd = Fh4Reader::new(rva_ptr::<u8>(image_base, fi.disp_unwind_map));
    let count = unsafe { rd.read_unsigned() } as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let val = unsafe { rd.read_unsigned() };
        let kind = (val & 3) as u8;
        let next_offset = val >> 2;
        let (action, object) = match kind {
            0 => (0, 0),
            1 | 2 => {
                let a = unsafe { rd.read_i32() };
                let o = unsafe { rd.read_unsigned() };
                (a, o)
            }
            _ => {
                let a = unsafe { rd.read_i32() };
                (a, 0)
            }
        };
        entries.push(Fh4UnwindEntry {
            next_offset,
            kind,
            action,
            object,
        });
    }
    while cur_state > target_state && cur_state >= 0 && (cur_state as usize) < entries.len() {
        let idx = cur_state as usize;
        let e = &entries[idx];
        let next_state = if e.next_offset == 0 {
            -1
        } else {
            cur_state - e.next_offset as i32
        };
        cur_state = next_state;
        if e.action == 0 {
            continue;
        }
        let fn_addr = rva_ptr::<u8>(image_base, e.action) as usize;
        match e.kind {
            1 => {
                let obj = (establisher_frame as usize).wrapping_add(e.object as usize);
                let dtor: unsafe extern "win64" fn(usize) = unsafe { std::mem::transmute(fn_addr) };
                unsafe { dtor(obj) };
            }
            2 => {
                let slot = (establisher_frame as usize).wrapping_add(e.object as usize);
                let obj = unsafe { *(slot as *const usize) };
                let dtor: unsafe extern "win64" fn(usize) = unsafe { std::mem::transmute(fn_addr) };
                unsafe { dtor(obj) };
            }
            3 => {
                let funclet: unsafe extern "win64" fn(u64, u64) =
                    unsafe { std::mem::transmute(fn_addr) };
                unsafe { funclet(0, establisher_frame) };
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
struct PendingFh4Catch {
    establisher_frame: u64,
    parent_frame: u64,
    try_low: i32,
    disp_catch_obj: i32,
    adjectives: u32,
    disp_of_handler: i32,
    cont_target: u64,
    ct: *const CatchableType,
    thrown_obj: usize,
    throw_image_base: u64,
}

thread_local! {
    static PENDING_FH4_CATCH: Cell<Option<PendingFh4Catch>> = const { Cell::new(None) };
}

pub unsafe extern "win64" fn __CxxFrameHandler4(
    exception_record: *mut ExceptionRecord,
    establisher_frame: u64,
    context_record: *mut Win64Context,
    dispatcher_context: *mut DispatcherContext,
) -> i32 {
    if exception_record.is_null() || dispatcher_context.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*exception_record.cast::<RawExceptionRecord>() };
    let dc = unsafe { &mut *dispatcher_context.cast::<RawDispatcherContext>() };
    if dc.handler_data.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let image_base = dc.image_base;
    let fi_rva = unsafe { *(dc.handler_data.cast::<i32>()) };
    if fi_rva == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fi = unsafe { fh4_parse_func_info(image_base, fi_rva) };
    let func_begin_rva = if dc.function_entry.is_null() {
        0
    } else {
        unsafe { (*dc.function_entry).begin_address }
    };
    let control_rva = dc.control_pc.wrapping_sub(image_base) as u32;
    let cur_state = unsafe { fh4_state_from_ip(&fi, image_base, func_begin_rva, control_rva) };
    let parent_frame = if fi.is_catch && fi.disp_frame != 0 {
        unsafe { *((establisher_frame as usize + fi.disp_frame as usize) as *const u64) }
    } else {
        establisher_frame
    };

    if (rec.exception_flags & EXCEPTION_UNWIND_MASK) != 0 {
        if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let pending = PENDING_FH4_CATCH.with(|c| {
                let p = c.get();
                if p.is_some_and(|x| x.establisher_frame == establisher_frame) {
                    c.set(None);
                    p
                } else {
                    None
                }
            });
            if let Some(p) = pending {
                unsafe {
                    fh4_unwind_to_state(&fi, image_base, p.parent_frame, cur_state, p.try_low - 1);
                }
                let prev_exc = CURRENT_EXCEPTION.with(|c| c.replace(exception_record.cast()));
                let prev_ctx = CURRENT_EXCEPTION_CONTEXT.with(|c| c.replace(context_record.cast()));
                UNCAUGHT_EXCEPTIONS.with(|c| c.set((c.get() - 1).max(0)));
                if !p.ct.is_null() {
                    unsafe {
                        build_catch_object(
                            p.parent_frame,
                            p.disp_catch_obj,
                            p.adjectives,
                            p.thrown_obj,
                            p.ct,
                            p.throw_image_base,
                        );
                    }
                }
                let handler_addr = rva_ptr::<u8>(image_base, p.disp_of_handler) as usize;
                let catch_fn: unsafe extern "win64" fn(u64, u64) -> u64 =
                    unsafe { std::mem::transmute(handler_addr) };
                let ret_ip = unsafe { catch_fn(0, p.parent_frame) };
                CURRENT_EXCEPTION.with(|c| c.set(prev_exc));
                CURRENT_EXCEPTION_CONTEXT.with(|c| c.set(prev_ctx));
                let resume_ip = if ret_ip != 0 { ret_ip } else { p.cont_target };
                if resume_ip != 0 {
                    dc.target_ip = resume_ip;
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
        let target_state = if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let target_rva = dc.target_ip.wrapping_sub(image_base) as u32;
            unsafe { fh4_state_from_ip(&fi, image_base, func_begin_rva, target_rva) }
        } else {
            -1
        };
        unsafe {
            fh4_unwind_to_state(&fi, image_base, parent_frame, cur_state, target_state);
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }

    if rec.exception_code != EH_EXCEPTION_NUMBER || fi.disp_try_block_map == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let thrown_obj = rec.exception_information[1];
    let throw_info = rec.exception_information[2] as *const ThrowInfo;
    let throw_image_base = rec.exception_information[3] as u64;

    let mut tb_rd = Fh4Reader::new(rva_ptr::<u8>(image_base, fi.disp_try_block_map));
    let n_try = unsafe { tb_rd.read_unsigned() };
    for _ in 0..n_try {
        let try_low = unsafe { tb_rd.read_unsigned() } as i32;
        let try_high = unsafe { tb_rd.read_unsigned() } as i32;
        let _catch_high = unsafe { tb_rd.read_unsigned() } as i32;
        let disp_handlers = unsafe { tb_rd.read_i32() };
        if cur_state < try_low || cur_state > try_high || disp_handlers == 0 {
            continue;
        }
        let mut h_rd = Fh4Reader::new(rva_ptr::<u8>(image_base, disp_handlers));
        let n_handlers = unsafe { h_rd.read_unsigned() };
        for _ in 0..n_handlers {
            let hdr = unsafe { h_rd.read_u8() };
            let adjectives = if (hdr & 0x01) != 0 {
                unsafe { h_rd.read_unsigned() }
            } else {
                0
            };
            let disp_type = if (hdr & 0x02) != 0 {
                unsafe { h_rd.read_i32() }
            } else {
                0
            };
            let disp_catch_obj = if (hdr & 0x04) != 0 {
                (unsafe { h_rd.read_unsigned() }) as i32
            } else {
                0
            };
            let disp_of_handler = unsafe { h_rd.read_i32() };
            let cont_is_rva = (hdr & 0x08) != 0;
            let cont_count = (hdr >> 4) & 0x03;
            let mut cont_target = 0u64;
            for c_i in 0..cont_count {
                let raw_cont = if cont_is_rva {
                    image_base.wrapping_add(unsafe { h_rd.read_i32() } as isize as u64)
                } else {
                    image_base
                        .wrapping_add(func_begin_rva as u64)
                        .wrapping_add(unsafe { h_rd.read_unsigned() } as u64)
                };
                if c_i == 0 {
                    cont_target = raw_cont;
                }
            }
            let matched = if disp_type == 0 {
                Some(ptr::null::<CatchableType>())
            } else {
                let td = rva_ptr::<TypeDescriptor>(image_base, disp_type);
                unsafe { match_catch_type(throw_info, throw_image_base, td, adjectives) }
            };
            if let Some(ct) = matched {
                PENDING_FH4_CATCH.with(|c| {
                    c.set(Some(PendingFh4Catch {
                        establisher_frame,
                        parent_frame,
                        try_low,
                        disp_catch_obj,
                        adjectives,
                        disp_of_handler,
                        cont_target,
                        ct,
                        thrown_obj,
                        throw_image_base,
                    }));
                });
                unsafe {
                    rtl_unwind_ex(
                        establisher_frame as *mut c_void,
                        ptr::null_mut(),
                        exception_record,
                        ptr::null_mut(),
                        context_record,
                        dc.history_table,
                    );
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

unsafe fn get_complete_object_locator(
    inptr: *const c_void,
) -> Option<(*const CompleteObjectLocator, u64)> {
    if inptr.is_null() {
        return None;
    }
    let vftable = unsafe { *(inptr as *const usize) };
    if vftable < 8 {
        return None;
    }
    let col = unsafe { *((vftable - 8) as *const *const CompleteObjectLocator) };
    if col.is_null() {
        return None;
    }
    let col_ref = unsafe { &*col };
    let image_base = if col_ref.signature == 1 {
        (col as usize).wrapping_sub(col_ref.self_rva as isize as usize) as u64
    } else {
        0
    };
    Some((col, image_base))
}

pub unsafe extern "win64" fn __RTCastToVoid(inptr: *mut c_void) -> *mut c_void {
    let Some((col, _)) = (unsafe { get_complete_object_locator(inptr) }) else {
        return ptr::null_mut();
    };
    let col_ref = unsafe { &*col };
    let mut obj = (inptr as usize).wrapping_sub(col_ref.offset as usize);
    if col_ref.cd_offset != 0 {
        let disp = unsafe { *((inptr as usize - col_ref.cd_offset as usize) as *const i32) };
        obj = obj.wrapping_sub(disp as isize as usize);
    }
    obj as *mut c_void
}

pub unsafe extern "win64" fn __RTtypeid(inptr: *mut c_void) -> *mut c_void {
    let Some((col, image_base)) = (unsafe { get_complete_object_locator(inptr) }) else {
        return ptr::null_mut();
    };
    let col_ref = unsafe { &*col };
    if col_ref.signature == 1 {
        rva_ptr::<TypeDescriptor>(image_base, col_ref.type_descriptor_rva) as *mut c_void
    } else {
        col_ref.type_descriptor_rva as usize as *mut c_void
    }
}

pub unsafe extern "win64" fn __RTDynamicCast(
    inptr: *mut c_void,
    vfdelta: i32,
    _src_type: *const c_void,
    target_type: *const c_void,
    _is_reference: i32,
) -> *mut c_void {
    if inptr.is_null() || target_type.is_null() {
        return ptr::null_mut();
    }
    let Some((col, image_base)) = (unsafe { get_complete_object_locator(inptr) }) else {
        return ptr::null_mut();
    };
    let col_ref = unsafe { &*col };
    if col_ref.signature != 1 {
        return ptr::null_mut();
    }
    let mut complete_obj = (inptr as usize)
        .wrapping_sub(col_ref.offset as usize)
        .wrapping_sub(vfdelta as isize as usize);
    if col_ref.cd_offset != 0 {
        let disp = unsafe { *((inptr as usize - col_ref.cd_offset as usize) as *const i32) };
        complete_obj = complete_obj.wrapping_sub(disp as isize as usize);
    }
    let target_td = target_type.cast::<TypeDescriptor>();
    let target_name = unsafe { type_desc_name_bytes(target_td) };
    let chd = rva_ptr::<ClassHierarchyDescriptor>(image_base, col_ref.class_descriptor_rva);
    if chd.is_null() {
        return ptr::null_mut();
    }
    let chd_ref = unsafe { &*chd };
    let bca = rva_ptr::<i32>(image_base, chd_ref.base_class_array_rva);
    for i in 0..chd_ref.num_base_classes as usize {
        let bcd_rva = unsafe { *bca.add(i) };
        if bcd_rva == 0 {
            continue;
        }
        let bcd = unsafe { &*rva_ptr::<BaseClassDescriptor>(image_base, bcd_rva) };
        let bcd_td = rva_ptr::<TypeDescriptor>(image_base, bcd.type_descriptor_rva);
        if ptr::eq(bcd_td, target_td) || unsafe { type_desc_name_bytes(bcd_td) } == target_name {
            let result = unsafe { adjust_pointer(complete_obj, &bcd.where_pmd) };
            return result as *mut c_void;
        }
    }
    ptr::null_mut()
}

pub unsafe extern "win64" fn __current_exception() -> *mut *mut c_void {
    CURRENT_EXCEPTION.with(|c| c.as_ptr())
}

pub unsafe extern "win64" fn __current_exception_context() -> *mut *mut c_void {
    CURRENT_EXCEPTION_CONTEXT.with(|c| c.as_ptr())
}

pub unsafe extern "win64" fn __uncaught_exceptions() -> i32 {
    UNCAUGHT_EXCEPTIONS.with(Cell::get)
}

pub unsafe extern "win64" fn __std_exception_copy(
    from: *const StdExceptionData,
    to: *mut StdExceptionData,
) {
    if from.is_null() || to.is_null() {
        return;
    }
    let src = unsafe { &*from };
    let dst = unsafe { &mut *to };
    if src.do_free == 0 || src.what.is_null() {
        dst.what = src.what;
        dst.do_free = 0;
        return;
    }
    let bytes = unsafe { CStr::from_ptr(src.what) }.to_bytes_with_nul();
    let buf = unsafe { libc::malloc(bytes.len()) }.cast::<c_char>();
    if buf.is_null() {
        dst.what = ptr::null();
        dst.do_free = 0;
        return;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, bytes.len()) };
    dst.what = buf;
    dst.do_free = 1;
}

pub unsafe extern "win64" fn __std_exception_destroy(data: *mut StdExceptionData) {
    if data.is_null() {
        return;
    }
    let d = unsafe { &mut *data };
    if d.do_free != 0 && !d.what.is_null() {
        unsafe { libc::free(d.what.cast_mut().cast::<c_void>()) };
    }
    d.what = ptr::null();
    d.do_free = 0;
}

pub unsafe extern "win64" fn __std_terminate() -> ! {
    tracing::error!("vcruntime: __std_terminate invoked");
    std::process::abort()
}

pub unsafe extern "win64" fn __std_type_info_compare(
    lhs: *const StdTypeInfoData,
    rhs: *const StdTypeInfoData,
) -> i32 {
    if ptr::eq(lhs, rhs) {
        return 0;
    }
    if lhs.is_null() {
        return -1;
    }
    if rhs.is_null() {
        return 1;
    }
    unsafe {
        let l = (&raw const (*lhs).decorated_name).cast::<c_char>().add(1);
        let r = (&raw const (*rhs).decorated_name).cast::<c_char>().add(1);
        libc::strcmp(l, r)
    }
}

pub unsafe extern "win64" fn __std_type_info_destroy_list(root: *mut StdTypeInfoNode) {
    if root.is_null() {
        return;
    }
    let mut cur = unsafe {
        let head = (*root).next;
        (*root).next = ptr::null_mut();
        head
    };
    while !cur.is_null() {
        let next = unsafe { (*cur).next };
        unsafe { libc::free(cur.cast::<c_void>()) };
        cur = next;
    }
}

pub unsafe extern "win64" fn __std_type_info_hash(data: *const StdTypeInfoData) -> usize {
    if data.is_null() {
        return 0;
    }
    let bytes = unsafe {
        let p = (&raw const (*data).decorated_name).cast::<c_char>().add(1);
        CStr::from_ptr(p).to_bytes()
    };
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash as usize
}

pub unsafe extern "win64" fn __std_type_info_name(
    data: *mut StdTypeInfoData,
    _root: *mut StdTypeInfoNode,
) -> *const c_char {
    if data.is_null() {
        return ptr::null();
    }
    unsafe {
        if !(*data).undecorated_name.is_null() {
            return (*data).undecorated_name;
        }
        (&raw const (*data).decorated_name).cast::<c_char>().add(1)
    }
}

pub unsafe extern "win64" fn _purecall() -> i32 {
    let h = PURECALL_HANDLER.load(Ordering::Acquire);
    if h != 0 {
        let f: unsafe extern "win64" fn() = unsafe { std::mem::transmute(h) };
        unsafe { f() };
    }
    tracing::error!("vcruntime: _purecall invoked");
    std::process::abort()
}

pub unsafe extern "win64" fn _set_purecall_handler(handler: usize) -> usize {
    PURECALL_HANDLER.swap(handler, Ordering::AcqRel)
}

pub unsafe extern "win64" fn memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void {
    if s.is_null() || n == 0 {
        return ptr::null_mut();
    }
    unsafe { libc::memchr(s, c, n) }
}

pub unsafe extern "win64" fn memcmp(s1: *const c_void, s2: *const c_void, n: usize) -> c_int {
    if n == 0 {
        return 0;
    }
    unsafe { libc::memcmp(s1, s2, n) }
}

pub unsafe extern "win64" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    if n == 0 {
        return dst;
    }
    unsafe { libc::memcpy(dst, src, n) }
}

pub unsafe extern "win64" fn memmove(
    dst: *mut c_void,
    src: *const c_void,
    n: usize,
) -> *mut c_void {
    if n == 0 {
        return dst;
    }
    unsafe { libc::memmove(dst, src, n) }
}

pub unsafe extern "win64" fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void {
    if n == 0 {
        return dst;
    }
    unsafe { libc::memset(dst, c, n) }
}

pub unsafe extern "win64" fn strchr(s: *const c_char, c: c_int) -> *mut c_char {
    if s.is_null() {
        return ptr::null_mut();
    }
    unsafe { libc::strchr(s, c) }
}

pub unsafe extern "win64" fn strrchr(s: *const c_char, c: c_int) -> *mut c_char {
    if s.is_null() {
        return ptr::null_mut();
    }
    unsafe { libc::strrchr(s, c) }
}

pub unsafe extern "win64" fn strstr(haystack: *const c_char, needle: *const c_char) -> *mut c_char {
    if haystack.is_null() || needle.is_null() {
        return ptr::null_mut();
    }
    unsafe { libc::strstr(haystack, needle) }
}

pub unsafe extern "win64" fn wcschr(s: *const u16, ch: u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let mut p = s;
    unsafe {
        loop {
            let cur = *p;
            if cur == ch {
                return p.cast_mut();
            }
            if cur == 0 {
                return ptr::null_mut();
            }
            p = p.add(1);
        }
    }
}

pub unsafe extern "win64" fn wcsrchr(s: *const u16, ch: u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let mut last: *mut u16 = ptr::null_mut();
    let mut p = s;
    unsafe {
        loop {
            let cur = *p;
            if cur == ch {
                last = p.cast_mut();
            }
            if cur == 0 {
                return last;
            }
            p = p.add(1);
        }
    }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "_CxxThrowException" => _CxxThrowException as *const () as usize,
        "__C_specific_handler" => __C_specific_handler as *const () as usize,
        "__CxxFrameHandler3" => __CxxFrameHandler3 as *const () as usize,
        "__CxxFrameHandler4" => __CxxFrameHandler4 as *const () as usize,
        "__RTDynamicCast" => __RTDynamicCast as *const () as usize,
        "__RTCastToVoid" => __RTCastToVoid as *const () as usize,
        "__RTtypeid" => __RTtypeid as *const () as usize,
        "__current_exception" => __current_exception as *const () as usize,
        "__current_exception_context" => __current_exception_context as *const () as usize,
        "__uncaught_exceptions" => __uncaught_exceptions as *const () as usize,
        "setjmp" | "__intrinsic_setjmp" | "__intrinsic_setjmpex" => {
            __larp_win64_setjmp as *const () as usize
        }
        "longjmp" => __larp_win64_longjmp as *const () as usize,
        "__std_exception_copy" => __std_exception_copy as *const () as usize,
        "__std_exception_destroy" => __std_exception_destroy as *const () as usize,
        "__std_terminate" => __std_terminate as *const () as usize,
        "__std_type_info_compare" => __std_type_info_compare as *const () as usize,
        "__std_type_info_destroy_list" => __std_type_info_destroy_list as *const () as usize,
        "__std_type_info_hash" => __std_type_info_hash as *const () as usize,
        "__std_type_info_name" => __std_type_info_name as *const () as usize,
        "_purecall" => _purecall as *const () as usize,
        "_set_purecall_handler" => _set_purecall_handler as *const () as usize,
        "memchr" => memchr as *const () as usize,
        "memcmp" => memcmp as *const () as usize,
        "memcpy" => memcpy as *const () as usize,
        "memmove" => memmove as *const () as usize,
        "memset" => memset as *const () as usize,
        "strchr" => strchr as *const () as usize,
        "strrchr" => strrchr as *const () as usize,
        "strstr" => strstr as *const () as usize,
        "wcschr" => wcschr as *const () as usize,
        "wcsrchr" => wcsrchr as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
