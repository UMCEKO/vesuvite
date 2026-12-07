use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr::null_mut;
use std::sync::RwLock;

mod capture;
mod dispatch;
mod lookup;
mod unwind;

pub use capture::*;
pub use dispatch::*;
pub use lookup::*;
pub use unwind::*;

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
