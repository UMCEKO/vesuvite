//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives and quad reads.
//!
//! A pixel program's kill is the exception to "each lane can decide alone"
//! ([`live_quad_sources`]): the console clears the killed lanes from its live
//! mask, leaves when no lane of the wave is live, and otherwise goes on in
//! whole-quad mode (`s_wqm` of the live mask into EXEC), so a killed lane of a
//! quad that still has a live lane runs on and its quad reads its values. The
//! lane's condition for leaving is that no lane of its quad is live
//! ([`Atom::QuadLive`]), not that its own bit is clear.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// Some lane of the quad has its bit of this mask value set: a pixel program's live
    /// mask after a kill, which `s_wqm` widens into EXEC ([`live_quad_sources`]). The
    /// branch that leaves where SCC of the kill says no lane is live is taken by the
    /// lanes of the quads without a live lane.
    QuadLive(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// as it is read where the mask is used, (low dword, high dword); in
    /// wave32 both are the one dword. Lanes 32-63 take theirs from the high
    /// dword, whichever instruction wrote it: the halves of a mask moved
    /// apart (two `s_mov_b32`, a parked pair restored as two scalars) are
    /// still the pair the use reads.
    Opaque(Value, Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
}

impl Atom {
    /// The values the atom's lane bit is read from: one, both dwords of an
    /// opaque mask, none for a constant.
    pub fn values(self) -> impl Iterator<Item = Value> {
        let (a, b) = match self {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::QuadLive(v) => (Some(v), None),
            Atom::Opaque(lo, hi) => (Some(lo), (hi != lo).then_some(hi)),
            Atom::Constant(_) => (None, None),
        };
        a.into_iter().chain(b)
    }
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    /// Intrusive hash-chain next pointer per node (`u32::MAX` = end).
    next: Vec<u32>,
    /// Power-of-two bucket heads into [`Self::nodes`] (`u32::MAX` = empty).
    buckets: Vec<u32>,
    /// Direct-mapped CUDD-style `ite(f, g, h) -> r` cache (power-of-two length).
    ite_cache: Vec<(Bool, Bool, Bool, Bool)>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies.
#[derive(Debug, Default)]
pub struct Meets {
    none: Set<Box<[u32]>>,
}

const ITE_EMPTY: (Bool, Bool, Bool, Bool) = (Bool(u32::MAX), Bool(0), Bool(0), Bool(0));
const ITE_INIT_LEN: usize = 1 << 11; // 2048 slots (32 KiB)
const ITE_MAX_LEN: usize = 1 << 19;  // 524288 slots (8 MiB)

/// The lane booleans of a [`Bools`] in the opposite variable order, the latest atom at
/// the root: the form they are lowered to code from.
///
/// The structurisation creates a branch's condition after the conditions it is nested
/// in, and its table puts a later atom further from the root. A nested guard (its
/// parent's and one atom more) then tests that atom at the bottom of every path: it
/// shares no node with its parent's guard, and code made node by node repeats the whole
/// parent for each nested guard and each test of one. In this order the nested guard is
/// a node on the new atom whose other branch is the parent's guard itself, and its code
/// is the parent's and one instruction. A reduced ordered decision diagram is the
/// function under any variable order, so a guard imported here holds in the same lanes
/// (in diagnostics builds, [`Self::import`] imports each result back and checks that it
/// is the node it came from).
pub(crate) struct Reordered {
    b: Bools,
    /// The nodes of the structurisation's table imported so far, and theirs here.
    from: Map<Bool, Bool>,
    /// Diagnostics builds: a table with the structurisation's nodes, and the nodes of
    /// this one imported back into it.
    back: Option<(Bools, Map<Bool, Bool>)>,
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data. No split low dword, as in
    /// `masks`.
    pub active: HashSet<Value>,
    /// Incoming lane boolean per predecessor edge (in block predecessor order)
    /// for each [`Atom::Phi`] id.
    pub phi_masks: HashMap<Value, Vec<Bool>>,
    /// Blocks whose closing branch the whole wave takes together ([`structure_wide`]): its
    /// `when` is still the lane's own bit; the wave goes by all of them.
    pub wide: HashSet<usize>,
    /// Per block closed by a branch on a lane mask: whether the console takes it when some
    /// lane's `when` holds (`true`) or when every lane's does (`false`).
    pub wave_any: Vec<Option<bool>>,
    /// SCC values a mask operation sets when some lane's bit of its result is set, with that
    /// lane bit: as data such an SCC is "some lane of the wave has it".
    pub scc_some: HashMap<Value, Bool>,
    /// Per block closed by an `s_cbranch_execz` a stripped form left out
    /// ([`crate::ir::left`]): the lane's own condition for it (its EXEC bit is clear there).
    /// The console's wave takes the branch when that holds in every lane.
    pub left: HashMap<usize, Bool>,
    /// Instructions (block, index) inside the region of such a branch whose EXEC is not
    /// known to hold only lanes that were in EXEC at the branch: a wave the console takes
    /// past the region must be kept from them by more than their guard.
    pub revived: HashSet<(usize, usize)>,
    /// Such branches (by block) whose region may hand on an EXEC with lanes that were not
    /// in EXEC at the branch: after the region a wave the console took past it would have
    /// lanes it does not have on the console.
    pub leaks: HashSet<usize>,
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    derived_phis: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    phi_joins: Vec<PhiJoin>,
    phi_join_ids: HashSet<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: HashSet<Value>,
    /// See [`Structured::wide`].
    wide: HashSet<usize>,
    /// Dense O(1) lookup mirror of [`Self::wide`] for [`Self::edge`].
    wide_bits: Vec<bool>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    scc_every: HashSet<Value>,
    /// See [`Structured::wave_any`].
    wave_any: Vec<Option<bool>>,
    /// See [`Structured::left`].
    left: Vec<Option<Bool>>,
    /// [`live_quad_sources`]; empty inside [`without_live_quads`].
    quad_sources: HashSet<Value>,
    /// For branches: SCC of a kill ([`Atom::QuadLive`]), in place of [`Self::scc_lane`]'s.
    scc_quad: Map<Value, Bool>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    derived: bool,
    args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
    block: usize,
    id: Value,
    derived: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

mod bools;
mod entry;
mod build;
mod walk;
use self::entry::*;
pub use self::entry::{live_quad_sources, without_live_quads, structure, structure_wide};
