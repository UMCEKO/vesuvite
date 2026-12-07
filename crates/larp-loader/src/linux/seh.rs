use std::arch::global_asm;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr::null_mut;
use std::sync::RwLock;

pub const UNW_FLAG_NHANDLER: u32 = 0;
pub const UNW_FLAG_EHANDLER: u32 = 1;
pub const UNW_FLAG_UHANDLER: u32 = 2;
pub const UNW_FLAG_CHAININFO: u32 = 4;

pub const EXCEPTION_NONCONTINUABLE: u32 = 0x1;
pub const EXCEPTION_UNWINDING: u32 = 0x2;
pub const EXCEPTION_EXIT_UNWIND: u32 = 0x4;
pub const EXCEPTION_TARGET_UNWIND: u32 = 0x20;
pub const EXCEPTION_COLLIDED_UNWIND: u32 = 0x40;

pub const EXCEPTION_CONTINUE_EXECUTION: i32 = 0;
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 1;
pub const EXCEPTION_NESTED_EXCEPTION: i32 = 2;
pub const EXCEPTION_COLLIDED_UNWIND_DISP: i32 = 3;

pub const CONTEXT_AMD64: u32 = 0x0010_0000;
pub const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0000_0001;
pub const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x0000_0002;
pub const CONTEXT_SEGMENTS: u32 = CONTEXT_AMD64 | 0x0000_0004;
pub const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x0000_0008;
pub const CONTEXT_FULL: u32 = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;

const STATUS_UNWIND: u32 = 0x8000_0026;
const MAX_UNWIND_FRAMES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RuntimeFunction {
    pub begin_address: u32,
    pub end_address: u32,
    pub unwind_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_record: *mut ExceptionRecord,
    pub exception_address: *mut c_void,
    pub number_parameters: u32,
    pub _pad: u32,
    pub exception_information: [usize; 15],
}

impl Default for ExceptionRecord {
    fn default() -> Self {
        Self {
            exception_code: 0,
            exception_flags: 0,
            exception_record: null_mut(),
            exception_address: null_mut(),
            number_parameters: 0,
            _pad: 0,
            exception_information: [0; 15],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct M128A {
    pub low: u64,
    pub high: i64,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Win64Context {
    pub p1_home: u64,
    pub p2_home: u64,
    pub p3_home: u64,
    pub p4_home: u64,
    pub p5_home: u64,
    pub p6_home: u64,
    pub context_flags: u32,
    pub mx_csr: u32,
    pub seg_cs: u16,
    pub seg_ds: u16,
    pub seg_es: u16,
    pub seg_fs: u16,
    pub seg_gs: u16,
    pub seg_ss: u16,
    pub eflags: u32,
    pub dr0: u64,
    pub dr1: u64,
    pub dr2: u64,
    pub dr3: u64,
    pub dr6: u64,
    pub dr7: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub flt_header: [u8; 0xA0],
    pub xmm: [M128A; 16],
    pub flt_reserved: [u8; 0x60],
    pub vector_register: [M128A; 26],
    pub vector_control: u64,
    pub debug_control: u64,
    pub last_branch_to_rip: u64,
    pub last_branch_from_rip: u64,
    pub last_exception_to_rip: u64,
    pub last_exception_from_rip: u64,
}

impl Default for Win64Context {
    fn default() -> Self {
        // SAFETY: all-zero bit pattern is valid for Win64Context.
        unsafe { std::mem::zeroed() }
    }
}

impl Win64Context {
    pub fn gpr(&self, reg: u8) -> u64 {
        match reg & 15 {
            0 => self.rax,
            1 => self.rcx,
            2 => self.rdx,
            3 => self.rbx,
            4 => self.rsp,
            5 => self.rbp,
            6 => self.rsi,
            7 => self.rdi,
            8 => self.r8,
            9 => self.r9,
            10 => self.r10,
            11 => self.r11,
            12 => self.r12,
            13 => self.r13,
            14 => self.r14,
            _ => self.r15,
        }
    }

    pub fn gpr_mut(&mut self, reg: u8) -> &mut u64 {
        match reg & 15 {
            0 => &mut self.rax,
            1 => &mut self.rcx,
            2 => &mut self.rdx,
            3 => &mut self.rbx,
            4 => &mut self.rsp,
            5 => &mut self.rbp,
            6 => &mut self.rsi,
            7 => &mut self.rdi,
            8 => &mut self.r8,
            9 => &mut self.r9,
            10 => &mut self.r10,
            11 => &mut self.r11,
            12 => &mut self.r12,
            13 => &mut self.r13,
            14 => &mut self.r14,
            _ => &mut self.r15,
        }
    }
}

const _: () = {
    assert!(size_of::<ExceptionRecord>() == 152);
    assert!(size_of::<Win64Context>() == 1232);
    assert!(offset_of!(Win64Context, context_flags) == 0x30);
    assert!(offset_of!(Win64Context, mx_csr) == 0x34);
    assert!(offset_of!(Win64Context, eflags) == 0x44);
    assert!(offset_of!(Win64Context, rax) == 0x78);
    assert!(offset_of!(Win64Context, rsp) == 0x98);
    assert!(offset_of!(Win64Context, rip) == 0xF8);
    assert!(offset_of!(Win64Context, xmm) == 0x1A0);
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExceptionPointers {
    pub exception_record: *mut ExceptionRecord,
    pub context_record: *mut Win64Context,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DispatcherContext {
    pub control_pc: u64,
    pub image_base: u64,
    pub function_entry: *const RuntimeFunction,
    pub establisher_frame: u64,
    pub target_ip: u64,
    pub context_record: *mut Win64Context,
    pub language_handler: *mut c_void,
    pub handler_data: *mut c_void,
    pub history_table: *mut c_void,
    pub scope_index: u32,
    pub fill0: u32,
}

struct PdataModule {
    base: usize,
    end: usize,
    entries_ptr: usize,
    entries_len: usize,
    _name: String,
}

struct DynamicTable {
    base: u64,
    table: usize,
    count: usize,
}

static PDATA_MODULES: RwLock<Vec<PdataModule>> = RwLock::new(Vec::new());
static DYNAMIC_TABLES: RwLock<Vec<DynamicTable>> = RwLock::new(Vec::new());

pub fn register_image(base: usize, size: usize, pdata_rva: u32, pdata_size: u32, name: String) {
    let entries_ptr = if pdata_rva != 0 && pdata_size as usize >= size_of::<RuntimeFunction>() {
        base.saturating_add(pdata_rva as usize)
    } else {
        0
    };
    let entries_len = if entries_ptr != 0 {
        pdata_size as usize / size_of::<RuntimeFunction>()
    } else {
        0
    };
    let mut modules = PDATA_MODULES.write().unwrap_or_else(|e| e.into_inner());
    modules.retain(|m| m.base != base);
    let pos = modules.partition_point(|m| m.base < base);
    modules.insert(
        pos,
        PdataModule {
            base,
            end: base.saturating_add(size),
            entries_ptr,
            entries_len,
            _name: name,
        },
    );
}

pub fn unregister_image(base: usize) {
    let mut modules = PDATA_MODULES.write().unwrap_or_else(|e| e.into_inner());
    modules.retain(|m| m.base != base);
}

fn is_in_pe_image(pc: u64) -> bool {
    let addr = pc as usize;
    PDATA_MODULES
        .try_read()
        .is_ok_and(|modules| modules.iter().any(|m| addr >= m.base && addr < m.end))
}

pub unsafe extern "win64" fn rtl_add_function_table(
    table: *const RuntimeFunction,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    if table.is_null() || entry_count == 0 {
        return 0;
    }
    let mut tables = DYNAMIC_TABLES.write().unwrap_or_else(|e| e.into_inner());
    tables.push(DynamicTable {
        base: base_address,
        table: table as usize,
        count: entry_count as usize,
    });
    1
}

pub unsafe extern "win64" fn rtl_delete_function_table(table: *const RuntimeFunction) -> u8 {
    if table.is_null() {
        return 0;
    }
    let mut tables = DYNAMIC_TABLES.write().unwrap_or_else(|e| e.into_inner());
    let before = tables.len();
    tables.retain(|t| t.table != table as usize);
    u8::from(tables.len() != before)
}

unsafe fn search_entries(
    entries_ptr: usize,
    entries_len: usize,
    rva: u32,
) -> *const RuntimeFunction {
    if entries_ptr == 0 || entries_len == 0 {
        return null_mut();
    }
    let slice =
        unsafe { std::slice::from_raw_parts(entries_ptr as *const RuntimeFunction, entries_len) };
    let idx = slice.partition_point(|e| e.begin_address <= rva);
    if idx > 0 {
        let entry = &slice[idx - 1];
        if rva >= entry.begin_address && rva < entry.end_address {
            return entry as *const RuntimeFunction;
        }
    }
    null_mut()
}

pub unsafe extern "win64" fn rtl_lookup_function_entry(
    control_pc: u64,
    image_base: *mut u64,
    _history_table: *mut c_void,
) -> *const RuntimeFunction {
    let pc = control_pc as usize;
    if let Ok(modules) = PDATA_MODULES.try_read() {
        let idx = modules.partition_point(|m| m.base <= pc);
        if idx > 0 {
            let m = &modules[idx - 1];
            if pc < m.end {
                if !image_base.is_null() {
                    unsafe { image_base.write(m.base as u64) };
                }
                let rva = (pc - m.base) as u32;
                return unsafe { search_entries(m.entries_ptr, m.entries_len, rva) };
            }
        }
    }
    if let Ok(tables) = DYNAMIC_TABLES.try_read() {
        for t in tables.iter() {
            if control_pc >= t.base {
                let delta = control_pc - t.base;
                if delta <= u32::MAX as u64 {
                    let found = unsafe { search_entries(t.table, t.count, delta as u32) };
                    if !found.is_null() {
                        if !image_base.is_null() {
                            unsafe { image_base.write(t.base) };
                        }
                        return found;
                    }
                }
            }
        }
    }
    if !image_base.is_null() {
        unsafe { image_base.write(0) };
    }
    null_mut()
}

pub unsafe extern "win64" fn rtl_pc_to_file_header(
    pc: *const c_void,
    base_of_image: *mut *mut c_void,
) -> *mut c_void {
    let addr = pc as usize;
    if let Ok(modules) = PDATA_MODULES.try_read() {
        let idx = modules.partition_point(|m| m.base <= addr);
        if idx > 0 {
            let m = &modules[idx - 1];
            if addr < m.end {
                let base = m.base as *mut c_void;
                if !base_of_image.is_null() {
                    unsafe { base_of_image.write(base) };
                }
                return base;
            }
        }
    }
    if !base_of_image.is_null() {
        unsafe { base_of_image.write(null_mut()) };
    }
    null_mut()
}

unsafe fn try_unwind_epilog(
    image_base: u64,
    entry: &RuntimeFunction,
    control_pc: u64,
    ctx: &mut Win64Context,
) -> bool {
    let mut p = control_pc as *const u8;
    let mut sim_rsp = ctx.rsp;
    let mut pops: [u8; 16] = [0; 16];
    let mut pop_count = 0usize;

    let b0 = unsafe { p.read() };
    let b1 = unsafe { p.add(1).read() };
    let b2 = unsafe { p.add(2).read() };

    if b0 == 0x48 && b1 == 0x83 && b2 == 0xC4 {
        let imm = unsafe { p.add(3).read() as i8 as i64 as u64 };
        sim_rsp = sim_rsp.wrapping_add(imm);
        p = unsafe { p.add(4) };
    } else if b0 == 0x48 && b1 == 0x81 && b2 == 0xC4 {
        let imm = unsafe { (p.add(3) as *const i32).read_unaligned() as i64 as u64 };
        sim_rsp = sim_rsp.wrapping_add(imm);
        p = unsafe { p.add(7) };
    } else if (b0 == 0x48 || b0 == 0x49) && b1 == 0x8D && (b2 & 0x38) == 0x20 {
        let mode = b2 >> 6;
        let rm = b2 & 7;
        let reg = rm | ((b0 & 1) << 3);
        if rm == 4 {
            let sib = unsafe { p.add(3).read() };
            if sib != 0x24 {
                return false;
            }
            match mode {
                1 => {
                    let disp = unsafe { p.add(4).read() as i8 as i64 as u64 };
                    sim_rsp = ctx.rsp.wrapping_add(disp);
                    p = unsafe { p.add(5) };
                }
                2 => {
                    let disp = unsafe { (p.add(4) as *const i32).read_unaligned() as i64 as u64 };
                    sim_rsp = ctx.rsp.wrapping_add(disp);
                    p = unsafe { p.add(8) };
                }
                _ => return false,
            }
        } else {
            let base_val = ctx.gpr(reg);
            match mode {
                0 if rm != 5 => {
                    sim_rsp = base_val;
                    p = unsafe { p.add(3) };
                }
                1 => {
                    let disp = unsafe { p.add(3).read() as i8 as i64 as u64 };
                    sim_rsp = base_val.wrapping_add(disp);
                    p = unsafe { p.add(4) };
                }
                2 => {
                    let disp = unsafe { (p.add(3) as *const i32).read_unaligned() as i64 as u64 };
                    sim_rsp = base_val.wrapping_add(disp);
                    p = unsafe { p.add(7) };
                }
                _ => return false,
            }
        }
    }

    loop {
        let op = unsafe { p.read() };
        if (0x58..=0x5F).contains(&op) {
            if pop_count >= pops.len() {
                return false;
            }
            pops[pop_count] = op - 0x58;
            pop_count += 1;
            p = unsafe { p.add(1) };
        } else if op == 0x41 {
            let op2 = unsafe { p.add(1).read() };
            if (0x58..=0x5F).contains(&op2) {
                if pop_count >= pops.len() {
                    return false;
                }
                pops[pop_count] = (op2 - 0x58) + 8;
                pop_count += 1;
                p = unsafe { p.add(2) };
            } else {
                break;
            }
        } else {
            break;
        }
    }

    let term = unsafe { p.read() };
    let is_epilog_end = match term {
        0xC3 | 0xC2 => true,
        0xF3 => unsafe { p.add(1).read() == 0xC3 },
        0xEB => {
            let rel = unsafe { p.add(1).read() as i8 as i64 };
            let target = (p as usize).wrapping_add(2).wrapping_add(rel as usize) as u64;
            let start = image_base + entry.begin_address as u64;
            let end = image_base + entry.end_address as u64;
            target < start || target >= end
        }
        0xE9 => {
            let rel = unsafe { (p.add(1) as *const i32).read_unaligned() as i64 };
            let target = (p as usize).wrapping_add(5).wrapping_add(rel as usize) as u64;
            let start = image_base + entry.begin_address as u64;
            let end = image_base + entry.end_address as u64;
            target < start || target >= end
        }
        0x48 | 0x41 => {
            let op2 = unsafe { p.add(1).read() };
            let op3 = unsafe { p.add(2).read() };
            op2 == 0xFF && (op3 == 0x25 || (0xE0..=0xE7).contains(&op3))
        }
        0xFF => {
            let op2 = unsafe { p.add(1).read() };
            op2 == 0x25 || (0xE0..=0xE7).contains(&op2)
        }
        _ => false,
    };

    if !is_epilog_end {
        return false;
    }

    ctx.rsp = sim_rsp;
    for &reg in &pops[..pop_count] {
        let val = unsafe { (ctx.rsp as *const u64).read_unaligned() };
        *ctx.gpr_mut(reg) = val;
        ctx.rsp = ctx.rsp.wrapping_add(8);
    }
    ctx.rip = unsafe { (ctx.rsp as *const u64).read_unaligned() };
    ctx.rsp = ctx.rsp.wrapping_add(8);
    true
}

pub unsafe extern "win64" fn rtl_virtual_unwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    function_entry: *const RuntimeFunction,
    context_record: *mut Win64Context,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    _context_pointers: *mut c_void,
) -> *mut c_void {
    if function_entry.is_null() || context_record.is_null() {
        return null_mut();
    }
    let ctx = unsafe { &mut *context_record };
    let mut cur_entry = unsafe { *function_entry };
    while cur_entry.unwind_data & 1 != 0 {
        let indirect = (image_base + (cur_entry.unwind_data & !1) as u64) as *const RuntimeFunction;
        cur_entry = unsafe { *indirect };
    }

    let first_info = (image_base + cur_entry.unwind_data as u64) as *const u8;
    let first_prolog_size = unsafe { first_info.add(1).read() as u64 };
    let mut cur_prolog_offset =
        control_pc.saturating_sub(image_base + cur_entry.begin_address as u64);

    if cur_prolog_offset >= first_prolog_size
        && unsafe { try_unwind_epilog(image_base, &cur_entry, control_pc, ctx) }
    {
        if !establisher_frame.is_null() {
            unsafe { establisher_frame.write(ctx.rsp) };
        }
        if !handler_data.is_null() {
            unsafe { handler_data.write(null_mut()) };
        }
        return null_mut();
    }

    let (stack_low, stack_high) = current_stack_bounds();
    let in_stack = |addr: u64, size: usize| -> bool {
        let a = addr as usize;
        a >= stack_low && a.checked_add(size).is_some_and(|e| e <= stack_high)
    };
    let read_u64_checked = |addr: u64| -> Option<u64> {
        in_stack(addr, 8).then(|| unsafe { (addr as *const u64).read_unaligned() })
    };
    let read_m128_checked = |addr: u64| -> Option<M128A> {
        in_stack(addr, 16).then(|| unsafe { (addr as *const M128A).read_unaligned() })
    };

    let mut est_frame: Option<u64> = None;
    let mut mach_frame = false;
    let mut stack_bad = false;
    let mut out_handler: *mut c_void = null_mut();
    let mut out_handler_data: *mut c_void = null_mut();
    let mut chain_depth = 0usize;

    loop {
        if chain_depth > 32 {
            break;
        }
        chain_depth += 1;

        let info = (image_base + cur_entry.unwind_data as u64) as *const u8;
        let byte0 = unsafe { info.read() };
        let flags = (byte0 >> 3) as u32;
        let count_of_codes = unsafe { info.add(2).read() as usize };
        let byte3 = unsafe { info.add(3).read() };
        let frame_reg = byte3 & 0x0F;
        let frame_offset = ((byte3 >> 4) as u64) * 16;

        let codes_ptr = unsafe { info.add(4) as *const u16 };
        let mut i = 0usize;

        if est_frame.is_none() {
            if frame_reg == 0 {
                est_frame = Some(ctx.rsp);
            } else {
                let mut fpreg_set = false;
                let mut scan = 0usize;
                while scan < count_of_codes {
                    let word = unsafe { codes_ptr.add(scan).read_unaligned() };
                    let code_off = (word & 0xFF) as u64;
                    let op = ((word >> 8) & 0x0F) as u8;
                    let op_info = ((word >> 12) & 0x0F) as u8;
                    if op == 3 && code_off <= cur_prolog_offset {
                        fpreg_set = true;
                        break;
                    }
                    scan += unwind_code_slots(op, op_info);
                }
                est_frame = Some(if fpreg_set {
                    ctx.gpr(frame_reg).wrapping_sub(frame_offset)
                } else {
                    ctx.rsp
                });
            }
        }

        while i < count_of_codes {
            let word = unsafe { codes_ptr.add(i).read_unaligned() };
            let code_off = (word & 0xFF) as u64;
            let op = ((word >> 8) & 0x0F) as u8;
            let op_info = ((word >> 12) & 0x0F) as u8;
            let slots = unwind_code_slots(op, op_info);
            let exec = code_off <= cur_prolog_offset;

            if exec {
                match op {
                    0 => {
                        let Some(val) = read_u64_checked(ctx.rsp) else {
                            stack_bad = true;
                            break;
                        };
                        *ctx.gpr_mut(op_info) = val;
                        ctx.rsp = ctx.rsp.wrapping_add(8);
                    }
                    1 => {
                        let alloc = if op_info == 0 {
                            (unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64) * 8
                        } else {
                            let lo = unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64;
                            let hi = unsafe { codes_ptr.add(i + 2).read_unaligned() } as u64;
                            lo | (hi << 16)
                        };
                        ctx.rsp = ctx.rsp.wrapping_add(alloc);
                    }
                    2 => {
                        ctx.rsp = ctx.rsp.wrapping_add((op_info as u64) * 8 + 8);
                    }
                    3 => {
                        let next_rsp = ctx.gpr(frame_reg).wrapping_sub(frame_offset);
                        if !in_stack(next_rsp, 8) {
                            stack_bad = true;
                            break;
                        }
                        ctx.rsp = next_rsp;
                    }
                    4 => {
                        let off = (unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64) * 8;
                        let Some(val) = read_u64_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        *ctx.gpr_mut(op_info) = val;
                    }
                    5 => {
                        let lo = unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64;
                        let hi = unsafe { codes_ptr.add(i + 2).read_unaligned() } as u64;
                        let off = lo | (hi << 16);
                        let Some(val) = read_u64_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        *ctx.gpr_mut(op_info) = val;
                    }
                    6 | 7 => {}
                    8 => {
                        let off = (unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64) * 16;
                        let Some(val) = read_m128_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        ctx.xmm[op_info as usize] = val;
                    }
                    9 => {
                        let lo = unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64;
                        let hi = unsafe { codes_ptr.add(i + 2).read_unaligned() } as u64;
                        let off = lo | (hi << 16);
                        let Some(val) = read_m128_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        ctx.xmm[op_info as usize] = val;
                    }
                    10 => {
                        mach_frame = true;
                        let base = ctx.rsp.wrapping_add(if op_info != 0 { 8 } else { 0 });
                        let (Some(rip), Some(rsp)) =
                            (read_u64_checked(base), read_u64_checked(base.wrapping_add(24)))
                        else {
                            stack_bad = true;
                            break;
                        };
                        ctx.rip = rip;
                        ctx.rsp = rsp;
                    }
                    _ => break,
                }
            }
            i += slots;
        }
        if stack_bad {
            ctx.rip = 0;
            return null_mut();
        }

        let aligned_codes = (count_of_codes + 1) & !1;
        let tail = unsafe { info.add(4 + aligned_codes * 2) };

        if (flags & UNW_FLAG_CHAININFO) != 0 {
            let chained = tail as *const RuntimeFunction;
            cur_entry = unsafe { *chained };
            while cur_entry.unwind_data & 1 != 0 {
                let indirect =
                    (image_base + (cur_entry.unwind_data & !1) as u64) as *const RuntimeFunction;
                cur_entry = unsafe { *indirect };
            }
            cur_prolog_offset = u64::MAX;
        } else {
            if (flags & handler_type) != 0 {
                let handler_rva = unsafe { (tail as *const u32).read_unaligned() };
                if handler_rva != 0 {
                    out_handler = (image_base + handler_rva as u64) as *mut c_void;
                    out_handler_data = unsafe { tail.add(4) as *mut c_void };
                }
            }
            break;
        }
    }

    if !mach_frame {
        let Some(ret_rip) = read_u64_checked(ctx.rsp) else {
            ctx.rip = 0;
            return null_mut();
        };
        ctx.rip = ret_rip;
        ctx.rsp = ctx.rsp.wrapping_add(8);
    }

    if !establisher_frame.is_null() {
        unsafe { establisher_frame.write(est_frame.unwrap_or(ctx.rsp)) };
    }
    if !handler_data.is_null() {
        unsafe { handler_data.write(out_handler_data) };
    }
    out_handler
}

fn unwind_code_slots(op: u8, op_info: u8) -> usize {
    match op {
        0 | 2 | 3 | 6 | 10 => 1,
        1 => {
            if op_info == 0 {
                2
            } else {
                3
            }
        }
        4 | 7 | 8 => 2,
        5 | 9 => 3,
        _ => 1,
    }
}

global_asm!(
    ".globl larp_rtl_capture_context",
    ".type larp_rtl_capture_context, @function",
    "larp_rtl_capture_context:",
    "mov [rcx + 0x78], rax",
    "mov [rcx + 0x80], rcx",
    "mov [rcx + 0x88], rdx",
    "mov [rcx + 0x90], rbx",
    "lea rax, [rsp + 8]",
    "mov [rcx + 0x98], rax",
    "mov [rcx + 0xA0], rbp",
    "mov [rcx + 0xA8], rsi",
    "mov [rcx + 0xB0], rdi",
    "mov [rcx + 0xB8], r8",
    "mov [rcx + 0xC0], r9",
    "mov [rcx + 0xC8], r10",
    "mov [rcx + 0xD0], r11",
    "mov [rcx + 0xD8], r12",
    "mov [rcx + 0xE0], r13",
    "mov [rcx + 0xE8], r14",
    "mov [rcx + 0xF0], r15",
    "mov rax, [rsp]",
    "mov [rcx + 0xF8], rax",
    "pushfq",
    "pop rax",
    "mov dword ptr [rcx + 0x44], eax",
    "stmxcsr [rcx + 0x34]",
    "mov dword ptr [rcx + 0x30], 0x0010000B",
    "movups [rcx + 0x1A0], xmm0",
    "movups [rcx + 0x1B0], xmm1",
    "movups [rcx + 0x1C0], xmm2",
    "movups [rcx + 0x1D0], xmm3",
    "movups [rcx + 0x1E0], xmm4",
    "movups [rcx + 0x1F0], xmm5",
    "movups [rcx + 0x200], xmm6",
    "movups [rcx + 0x210], xmm7",
    "movups [rcx + 0x220], xmm8",
    "movups [rcx + 0x230], xmm9",
    "movups [rcx + 0x240], xmm10",
    "movups [rcx + 0x250], xmm11",
    "movups [rcx + 0x260], xmm12",
    "movups [rcx + 0x270], xmm13",
    "movups [rcx + 0x280], xmm14",
    "movups [rcx + 0x290], xmm15",
    "mov rax, [rcx + 0x78]",
    "ret",
    ".size larp_rtl_capture_context, .-larp_rtl_capture_context",
    ".globl larp_rtl_restore_context",
    ".type larp_rtl_restore_context, @function",
    "larp_rtl_restore_context:",
    "movups xmm0, [rcx + 0x1A0]",
    "movups xmm1, [rcx + 0x1B0]",
    "movups xmm2, [rcx + 0x1C0]",
    "movups xmm3, [rcx + 0x1D0]",
    "movups xmm4, [rcx + 0x1E0]",
    "movups xmm5, [rcx + 0x1F0]",
    "movups xmm6, [rcx + 0x200]",
    "movups xmm7, [rcx + 0x210]",
    "movups xmm8, [rcx + 0x220]",
    "movups xmm9, [rcx + 0x230]",
    "movups xmm10, [rcx + 0x240]",
    "movups xmm11, [rcx + 0x250]",
    "movups xmm12, [rcx + 0x260]",
    "movups xmm13, [rcx + 0x270]",
    "movups xmm14, [rcx + 0x280]",
    "movups xmm15, [rcx + 0x290]",
    "ldmxcsr [rcx + 0x34]",
    "mov rdx, [rcx + 0x88]",
    "mov rbx, [rcx + 0x90]",
    "mov rbp, [rcx + 0xA0]",
    "mov rsi, [rcx + 0xA8]",
    "mov rdi, [rcx + 0xB0]",
    "mov r8, [rcx + 0xB8]",
    "mov r9, [rcx + 0xC0]",
    "mov r10, [rcx + 0xC8]",
    "mov r11, [rcx + 0xD0]",
    "mov r12, [rcx + 0xD8]",
    "mov r13, [rcx + 0xE0]",
    "mov r14, [rcx + 0xE8]",
    "mov r15, [rcx + 0xF0]",
    "mov rsp, [rcx + 0x98]",
    "mov rax, [rcx + 0xF8]",
    "push rax",
    "mov eax, dword ptr [rcx + 0x44]",
    "push rax",
    "mov rax, [rcx + 0x78]",
    "mov rcx, [rcx + 0x80]",
    "popfq",
    "ret",
    ".size larp_rtl_restore_context, .-larp_rtl_restore_context",
);

unsafe extern "win64" {
    #[link_name = "larp_rtl_capture_context"]
    pub fn rtl_capture_context(ctx: *mut Win64Context);

    #[link_name = "larp_rtl_restore_context"]
    pub fn rtl_restore_context(ctx: *const Win64Context, record: *const ExceptionRecord) -> !;
}

type LanguageHandler = unsafe extern "win64" fn(
    *mut ExceptionRecord,
    u64,
    *mut Win64Context,
    *mut DispatcherContext,
) -> i32;

pub(crate) fn current_stack_bounds() -> (usize, usize) {
    if let Some(teb) = super::teb::current_teb() {
        let (low, high) = unsafe { ((*teb).stack_limit, (*teb).stack_base) };
        if low < high {
            return (low, high);
        }
    }
    (0x1000, usize::MAX - 8)
}

unsafe fn bridge_non_pdata_frame(
    ctx: &mut Win64Context,
    rsp: usize,
    high: usize,
    history_table: *mut c_void,
) {
    let mut bridged = false;
    let rbp = ctx.rbp as usize;
    if rbp >= rsp && rbp + 16 <= high && rbp.is_multiple_of(8) {
        let next_rbp = unsafe { (rbp as *const u64).read_unaligned() };
        let ret_rip = unsafe { ((rbp + 8) as *const u64).read_unaligned() };
        if ret_rip != 0 {
            ctx.rip = ret_rip;
            ctx.rsp = (rbp + 16) as u64;
            ctx.rbp = next_rbp;
            bridged = true;
        }
    }
    if !bridged {
        let scan_end = rsp.saturating_add(8192).min(high.saturating_sub(8));
        let mut slot = (rsp + 7) & !7;
        while slot <= scan_end {
            let cand = unsafe { (slot as *const u64).read_unaligned() };
            let mut cand_base = 0u64;
            if cand != 0
                && !unsafe { rtl_lookup_function_entry(cand, &mut cand_base, history_table) }
                    .is_null()
            {
                ctx.rip = cand;
                ctx.rsp = (slot + 8) as u64;
                bridged = true;
                break;
            }
            slot += 8;
        }
    }
    if !bridged {
        ctx.rip = unsafe { (rsp as *const u64).read_unaligned() };
        ctx.rsp = ctx.rsp.wrapping_add(8);
    }
}

pub unsafe fn rtl_dispatch_exception(record: *mut ExceptionRecord, ctx: *mut Win64Context) -> bool {
    if record.is_null() || ctx.is_null() {
        return false;
    }
    let (low, high) = current_stack_bounds();
    let mut unwind_ctx = unsafe { *ctx };
    let mut history_table: *mut c_void = null_mut();

    for _ in 0..MAX_UNWIND_FRAMES {
        let rsp = unwind_ctx.rsp as usize;
        if rsp < low || rsp + 8 > high || unwind_ctx.rip == 0 {
            break;
        }
        let pc = unwind_ctx.rip;
        let mut image_base = 0u64;
        let entry = unsafe { rtl_lookup_function_entry(pc, &mut image_base, history_table) };
        if entry.is_null() {
            unsafe { bridge_non_pdata_frame(&mut unwind_ctx, rsp, high, history_table) };
            continue;
        }
        let mut handler_data = null_mut();
        let mut establisher_frame = 0u64;
        let handler = unsafe {
            rtl_virtual_unwind(
                UNW_FLAG_EHANDLER,
                image_base,
                pc,
                entry,
                &mut unwind_ctx,
                &mut handler_data,
                &mut establisher_frame,
                null_mut(),
            )
        };
        if !handler.is_null() {
            let mut dc = DispatcherContext {
                control_pc: pc,
                image_base,
                function_entry: entry,
                establisher_frame,
                target_ip: 0,
                context_record: ctx,
                language_handler: handler,
                handler_data,
                history_table,
                scope_index: 0,
                fill0: 0,
            };
            let func: LanguageHandler = unsafe { std::mem::transmute(handler) };
            let disp = unsafe { func(record, establisher_frame, ctx, &mut dc) };
            history_table = dc.history_table;
            match disp {
                EXCEPTION_CONTINUE_EXECUTION => return true,
                EXCEPTION_CONTINUE_SEARCH => {}
                EXCEPTION_COLLIDED_UNWIND_DISP => {
                    if !dc.context_record.is_null() {
                        unwind_ctx = unsafe { *dc.context_record };
                    }
                }
                _ => break,
            }
        }
    }
    false
}

pub unsafe extern "win64" fn rtl_raise_exception(record: *mut ExceptionRecord) {
    let mut ctx = Win64Context::default();
    unsafe { rtl_capture_context(&mut ctx) };
    if !record.is_null() {
        unsafe { (*record).exception_address = ctx.rip as *mut c_void };
    }
    let mut ptrs = ExceptionPointers {
        exception_record: record,
        context_record: &mut ctx,
    };
    if unsafe { super::signal::dispatch_veh(&mut ptrs) } {
        unsafe { rtl_restore_context(&ctx, record) };
    }
    if unsafe { rtl_dispatch_exception(record, &mut ctx) } {
        unsafe { rtl_restore_context(&ctx, record) };
    }
    unsafe { super::signal::dispatch_unhandled(&mut ptrs) };
    unsafe { libc::_exit(1) };
}

pub unsafe extern "win64" fn rtl_unwind_ex(
    target_frame: *mut c_void,
    target_ip: *mut c_void,
    record: *mut ExceptionRecord,
    return_value: *mut c_void,
    original_ctx: *mut Win64Context,
    history_table: *mut c_void,
) {
    let mut local_ctx = Win64Context::default();
    let ctx_ptr = if original_ctx.is_null() {
        &mut local_ctx as *mut Win64Context
    } else {
        original_ctx
    };
    unsafe { rtl_capture_context(ctx_ptr) };

    let mut local_rec = ExceptionRecord {
        exception_code: STATUS_UNWIND,
        exception_flags: EXCEPTION_UNWINDING
            | if target_frame.is_null() {
                EXCEPTION_EXIT_UNWIND
            } else {
                0
            },
        exception_address: unsafe { (*ctx_ptr).rip as *mut c_void },
        ..ExceptionRecord::default()
    };
    let rec_ptr = if record.is_null() {
        &mut local_rec as *mut ExceptionRecord
    } else {
        unsafe {
            (*record).exception_flags |= EXCEPTION_UNWINDING
                | if target_frame.is_null() {
                    EXCEPTION_EXIT_UNWIND
                } else {
                    0
                };
        }
        record
    };

    let (low, high) = current_stack_bounds();
    let ctx = unsafe { &mut *ctx_ptr };
    let target_frame_addr = target_frame as u64;
    let mut final_target_ip = target_ip as u64;

    for _ in 0..MAX_UNWIND_FRAMES {
        let rsp = ctx.rsp as usize;
        if rsp < low || rsp + 8 > high || ctx.rip == 0 {
            break;
        }
        let pc = ctx.rip;
        let mut image_base = 0u64;
        let entry = unsafe { rtl_lookup_function_entry(pc, &mut image_base, history_table) };
        if entry.is_null() {
            unsafe { bridge_non_pdata_frame(ctx, rsp, high, history_table) };
            continue;
        }
        let pre_unwind_ctx = *ctx;
        let mut handler_data = null_mut();
        let mut establisher_frame = 0u64;
        let handler = unsafe {
            rtl_virtual_unwind(
                UNW_FLAG_UHANDLER,
                image_base,
                pc,
                entry,
                ctx,
                &mut handler_data,
                &mut establisher_frame,
                null_mut(),
            )
        };
        let reached = target_frame_addr != 0 && establisher_frame >= target_frame_addr;
        if reached {
            *ctx = pre_unwind_ctx;
            unsafe { (*rec_ptr).exception_flags |= EXCEPTION_TARGET_UNWIND };
        }
        if !handler.is_null() {
            let mut dc = DispatcherContext {
                control_pc: pc,
                image_base,
                function_entry: entry,
                establisher_frame,
                target_ip: final_target_ip,
                context_record: ctx,
                language_handler: handler,
                handler_data,
                history_table,
                scope_index: 0,
                fill0: 0,
            };
            let func: LanguageHandler = unsafe { std::mem::transmute(handler) };
            let disp = unsafe { func(rec_ptr, establisher_frame, ctx, &mut dc) };
            if reached && dc.target_ip != 0 {
                final_target_ip = dc.target_ip;
            }
            if disp == EXCEPTION_COLLIDED_UNWIND_DISP && !dc.context_record.is_null() {
                *ctx = unsafe { *dc.context_record };
            }
        }
        if reached {
            break;
        }
    }

    ctx.rax = return_value as u64;
    if final_target_ip != 0 {
        ctx.rip = final_target_ip;
    }
    super::signal::unblock_fault_signals();
    unsafe { rtl_restore_context(ctx, rec_ptr) };
}

pub(crate) fn unwind_into(
    mut ctx: Win64Context,
    low: usize,
    high: usize,
    out: &mut [u64],
) -> usize {
    let mut n = 0usize;
    if n < out.len() && ctx.rip != 0 {
        out[n] = ctx.rip;
        n += 1;
    }
    if low == 0x1000 && high == usize::MAX - 8 {
        return n;
    }
    while n < out.len() {
        let rsp = ctx.rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image_base = 0u64;
        let entry = unsafe { rtl_lookup_function_entry(ctx.rip, &mut image_base, null_mut()) };
        if entry.is_null() {
            // Win64 leaf functions in PE images have no .pdata entry and leave return IP at [rsp].
            if is_in_pe_image(ctx.rip) {
                ctx.rip = unsafe { (rsp as *const u64).read_unaligned() };
                ctx.rsp = ctx.rsp.wrapping_add(8);
            } else {
                let rbp = ctx.rbp as usize;
                if rbp >= rsp && rbp.is_multiple_of(8) && rbp + 16 <= high {
                    let next_rbp = unsafe { (rbp as *const u64).read_unaligned() };
                    let ret_ip = unsafe { ((rbp + 8) as *const u64).read_unaligned() };
                    ctx.rbp = next_rbp;
                    ctx.rsp = (rbp + 16) as u64;
                    ctx.rip = ret_ip;
                } else {
                    ctx.rip = unsafe { (rsp as *const u64).read_unaligned() };
                    ctx.rsp = ctx.rsp.wrapping_add(8);
                }
            }
        } else {
            let mut data = null_mut();
            let mut frame = 0u64;
            unsafe {
                rtl_virtual_unwind(
                    UNW_FLAG_NHANDLER,
                    image_base,
                    ctx.rip,
                    entry,
                    &mut ctx,
                    &mut data,
                    &mut frame,
                    null_mut(),
                );
            }
        }
        if ctx.rip == 0 {
            break;
        }
        out[n] = ctx.rip;
        n += 1;
    }
    n
}

pub unsafe extern "win64" fn rtl_capture_stack_back_trace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    backtrace: *mut *mut c_void,
    hash: *mut u32,
) -> u16 {
    if backtrace.is_null() || frames_to_capture == 0 {
        return 0;
    }
    let mut ctx = Win64Context::default();
    unsafe { rtl_capture_context(&mut ctx) };
    let (low, high) = current_stack_bounds();
    let mut buf = [0u64; MAX_UNWIND_FRAMES];
    let total = unwind_into(ctx, low, high, &mut buf);
    let skip = (frames_to_skip as usize).saturating_add(1).min(total);
    let max_out = (frames_to_capture as usize)
        .min(total - skip)
        .min(u16::MAX as usize);
    let mut acc = 0u32;
    for i in 0..max_out {
        let addr = buf[skip + i] as usize;
        unsafe { backtrace.add(i).write(addr as *mut c_void) };
        acc = acc.wrapping_add((addr as u32) ^ ((addr >> 32) as u32));
    }
    if !hash.is_null() {
        unsafe { hash.write(acc) };
    }
    max_out as u16
}
