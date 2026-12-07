//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`], except scheduling-only
//! ones (`s_nop`, `s_waitcnt*`, `s_inst_prefetch`...), which are dropped.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, all read (and all written, for a destination).

use crate::ShaderError;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};

/// One register dword. Scalar codes as in [`Operand::Scalar`]: 0-105 SGPRs,
/// 106/107 VCC, 108-123 trap temporaries, 124 M0, 126/127 EXEC. Codes from
/// [`PARKED`] up are scalars the compiler parked in VGPR lanes (`unspill`):
/// no machine instruction names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reg {
    S(u8),
    Scc,
    V(u8),
}

pub const VCC: u8 = 106;
pub const M0: u8 = 124;
pub const EXEC: u8 = 126;
/// The first scalar code past the machine's (0-127): see [`Reg`].
pub const PARKED: u8 = 128;

/// An SSA value: the content of one register dword (SCC: one bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub wave64: bool,
    /// VGPRs v0 up to this exist; bounds M0-relative access.
    pub vgprs: u16,
    /// In code order, then copies made to give every loop one entry; block 0
    /// is the entry.
    pub blocks: Vec<Block>,
    /// Registers read before any write, with their value on entry: what the
    /// hardware or a called fetch routine set up (user SGPRs, system values,
    /// vertex inputs).
    pub inputs: Vec<(Reg, Value)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Byte offset of the block's first machine instruction (shared by a
    /// block and its copies).
    pub offset: usize,
    pub preds: Vec<usize>,
    pub phis: Vec<Phi>,
    pub insts: Vec<Inst>,
    pub exit: Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Jump(usize),
    /// `s_cbranch_*`, the block's last instruction.
    Branch {
        taken: usize,
        not_taken: usize,
    },
    /// `s_endpgm` and its variants.
    End,
    /// `s_setpc_b64` to an address held in registers, e.g. the handover to
    /// the next half of a merged hardware stage.
    Indirect,
}

/// Inline successor list for a basic block's [`Exit`] (0..=2 edges),
/// avoiding heap `Vec` allocations during CFG traversals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Successors {
    items: [usize; 2],
    len: u8,
}

impl Successors {
    #[inline]
    fn one(b: usize) -> Self {
        Self { items: [b, 0], len: 1 }
    }
}

impl std::ops::Deref for Successors {
    type Target = [usize];
    #[inline]
    fn deref(&self) -> &[usize] {
        &self.items[..usize::from(self.len)]
    }
}

impl IntoIterator for Successors {
    type Item = usize;
    type IntoIter = std::iter::Take<std::array::IntoIter<usize, 2>>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter().take(usize::from(self.len))
    }
}

impl Exit {
    #[inline]
    pub fn successors(&self) -> Successors {
        match *self {
            Exit::Jump(b) => Successors { items: [b, 0], len: 1 },
            Exit::Branch { taken, not_taken } => Successors { items: [taken, not_taken], len: 2 },
            Exit::End | Exit::Indirect => Successors { items: [0, 0], len: 0 },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phi {
    pub reg: Reg,
    pub value: Value,
    /// One per predecessor, in [`Block::preds`] order.
    pub args: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub machine: Instruction,
    pub fields: Fields,
    /// Every register dword read, with the value it holds.
    pub reads: Vec<(Reg, Value)>,
    /// Every register dword written, with the value it receives.
    pub writes: Vec<(Reg, Value)>,
}

impl Inst {
    pub fn name(&self) -> &'static str {
        self.machine.name().unwrap_or("")
    }

    /// The value `reg` holds when this instruction reads it.
    pub fn read(&self, reg: Reg) -> Option<Value> {
        self.reads.iter().find(|r| r.0 == reg).map(|r| r.1)
    }

    /// The value this instruction writes to `reg`.
    pub fn write(&self, reg: Reg) -> Option<Value> {
        self.writes.iter().find(|w| w.0 == reg).map(|w| w.1)
    }
}

/// The way out of a loop for a lane that has no part in it: see [`ways`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Way {
    /// The successor to take.
    pub to: usize,
    /// The header of the innermost loop around the block.
    pub header: usize,
    /// The branch tests a lane mask and this is not the way of a lane outside the mask:
    /// the only way out of the loop lies behind code for lanes in the mask (a loop kept
    /// going while "no lane has found its end", whose exit test comes after the body).
    pub against: bool,
}

/// An `s_cbranch_execz` that [`without_early_outs`] or [`without_skips`] left out: the
/// instruction is still the last of its block, which now only goes on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Left {
    /// The block the branch closed.
    pub block: usize,
    /// The blocks the console runs only when some lane of the wave is left at the branch:
    /// what is reachable from the block without passing the branch's target.
    pub region: Vec<bool>,
    /// The branch went to the end of the program (an early-out); else to where the region
    /// ends up anyway (a skip).
    pub ends: bool,
    /// The block the branch went to.
    pub to: Option<usize>,
}

/// Placeholder before renaming.
pub(crate) const NONE: Value = Value(u32::MAX);
/// Scalar codes 0-255 (from [`PARKED`] up: parked scalars), SCC, VGPRs 0-255.
const REGS: usize = 256 + 1 + 256;
type RegSet = [u64; REGS.div_ceil(64)];

/// Scheduling hints, performance counters and tracing: no effect on results.
const DROPPED: &[&str] = &[
    "s_nop",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_wait_idle",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_sleep",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "v_nop",
    "v_pipeflush",
    "v_clrexcp",
];

/// Registers read, registers written.
type Effects = (Vec<Reg>, Vec<Reg>);

mod construct;
mod early_outs;
mod regset;
mod graph;
mod dataflow;
use self::construct::*;
use self::regset::*;
use self::graph::*;
use self::dataflow::*;
pub use self::construct::build;
pub(crate) use self::construct::{rebuilt, inst_of, thread_edges};
pub(crate) use self::early_outs::{without_early_outs, gone_on, stall_guard_off, without_stall_guard, note_still_wide, with_gone, ways, without_skips, left};
pub(crate) use self::graph::{reverse_postorder, irreducible_edge, idoms};
pub(crate) use self::dataflow::operand_reads;
