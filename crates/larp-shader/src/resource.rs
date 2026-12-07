//! Resource tracking (decision 0003): where each descriptor a program uses
//! comes from, in terms of the root signature.
//!
//! Root parameters arrive in user SGPRs ([`RootParam`]): a descriptor table
//! as the 32-bit heap address of its range (the code sets the high half to
//! 0), a root descriptor as a 64-bit buffer address, root constants as
//! themselves. A root signature with dynamic resources (SM 6.6) adds the
//! 32-bit base addresses of both heaps; a descriptor is then loaded from
//! one of them at an index the code computes (from a root constant, say). The code loads table descriptors from heap memory with
//! `s_load_dword*`, and builds a buffer descriptor around a root
//! descriptor's address itself. Each descriptor operand and each scalar
//! memory address is traced through the SSA values back to those
//! parameters, by data flow: copies, phis that agree, and additions.

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, RootParam, RootType};
use crate::structure::{Bool, LaneExit, Meets, Structured};

/// An instruction: block and index in [`crate::ir::Block::insts`].
pub type Site = (usize, usize);

/// A byte address: a root parameter's, plus a constant and at most one
/// value the program computes (an index times a stride, say).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Address {
    /// Index into the layout, or [`CODE`].
    pub param: usize,
    /// Added modulo 2^32 (with carry into the high half of a root
    /// descriptor's address).
    pub offset: u32,
    pub dynamic: Option<Value>,
}

/// [`Address::param`] of the program's own code: a constant table the
/// compiler appends after the code and reads through `s_getpc_b64`; the
/// offset is then the byte offset in the code.
pub const CODE: usize = usize::MAX;

/// [`Address::param`] of title memory at an address no root parameter
/// gives: one the code computes from root constants, reads out of a
/// descriptor or loads from other memory (compute programs only: the
/// ray-tracing structure builder and the programs that walk its
/// structures). Offset and computed term are not used: lowering takes the
/// 64-bit address from the instruction's operands.
pub const MEMORY: usize = usize::MAX - 1;

/// The reasons an address traces to no root parameter for which the
/// address is then taken as it stands ([`MEMORY`]).
const RAW: [&str; 5] = [
    "an address not from a root parameter",
    "an address from a root parameter that is no address",
    "an address in an SGPR that is no root parameter",
    "an address loaded from memory",
    "an address from a phi",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// Dwords `first..` of what the scalar load at `load` reads (see
    /// [`Resources::scalar`] for its address).
    Loaded { load: Site, first: u8 },
    /// A buffer descriptor built around an address: `bits` OR-ed into
    /// dword 1 (stride, swizzle), dwords 2 and 3 as given.
    Built {
        address: Address,
        bits: u32,
        words: [u32; 2],
    },
    /// Fixed in the code (an immediate sampler, say).
    Constant(Vec<u32>),
    /// Chosen by control flow: one source per predecessor of `block`, in
    /// [`crate::ir::Block::preds`] order.
    Phi { block: usize, args: Vec<Source> },
    /// Chosen by SCC (`scc`, the value an `s_cselect` or `s_cmov` of each
    /// dword reads): the source when it is set, then when it is clear.
    Select { scc: Value, args: Vec<Source> },
    /// Dwords `first..` of what the vector load at `load` (`global_load_*`)
    /// reads, each lane at its own address (see [`Resources::scalar`]); the
    /// dwords past that load come from loads of the bytes that follow. A
    /// descriptor that differs between lanes.
    Fetched { load: Site, first: u8 },
    /// Picked per lane by `v_cndmask_b32` reading the lane mask whose low
    /// dword is `mask`: the source where the lane's bit is set, then where it
    /// is clear.
    Lanes { mask: Value, args: Vec<Source> },
    /// Per-lane dwords chosen by control flow (VGPRs joined where lanes
    /// that took different paths meet): one source per predecessor of
    /// `block`, in [`crate::ir::Block::preds`] order, `None` on an edge no
    /// lane that accesses the descriptor takes. A descriptor that differs
    /// between lanes.
    LanePhi {
        block: usize,
        args: Vec<Option<Source>>,
    },
}

impl Source {
    /// The sources this one picks from (itself unless a phi).
    pub fn leaves(&self) -> Vec<&Source> {
        match self {
            Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
                args.iter().flat_map(Source::leaves).collect()
            }
            Source::LanePhi { args, .. } => {
                args.iter().flatten().flat_map(Source::leaves).collect()
            }
            s => vec![s],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Image, buffer or `s_buffer_load` resource.
    Resource,
    Sampler,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Descriptor {
    pub site: Site,
    pub role: Role,
    pub source: Source,
}

/// A view-heap descriptor whose byte address can be evaluated when binding
/// the draw, using a table base and a root constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootIndexedView {
    pub table_slot: u8,
    pub constant_slot: u8,
    pub constant_dword: u32,
    pub byte_offset: u32,
    pub shift: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resources {
    /// Every scalar memory access by address (`s_load_*`, `s_store_*`), and
    /// every global memory access (`global_*`, the dynamic term per lane).
    pub scalar: Vec<(Site, Address)>,
    pub descriptors: Vec<Descriptor>,
    /// Direct descriptor sources with a draw-evaluable index.
    pub root_indexed_views: Vec<RootIndexedView>,
    /// User SGPRs holding root parameters: value on entry, layout index,
    /// dword within the parameter.
    pub params: Vec<(Value, usize, u32)>,
    /// Scalar loads of one descriptor the code keeps per lane in VGPRs
    /// ([`Tracer::lane_copies`]): they read one address, so their dwords
    /// stand in for each other.
    pub lane_copied: Vec<Site>,
    pub waterfall: Waterfall,
    /// Every `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`: where
    /// its nodes are.
    pub bvh: Vec<(Site, BvhNodes)>,
}

/// Where a ray-tracing node test ([`crate::bvh`]) reads its nodes. Its
/// descriptor operand names a range of memory, not a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhNodes {
    /// A buffer of the host: the descriptor is loaded from a table (it is
    /// among [`Resources::descriptors`]), and node pointers count from the
    /// buffer's start. Its flags are not known to the shader: boxes are
    /// sorted and triangles return barycentrics, as every descriptor
    /// the title builds asks.
    Resource,
    /// Title memory by address: the code makes the descriptor from numbers
    /// (the title: the whole address space, or one structure's address in
    /// dword 0). Dwords 1 and 3, which hold its flags.
    Memory { word1: u32, word3: u32 },
}

/// Waterfall loops over descriptors that differ between lanes: each pass
/// reads the first active lane's descriptor with `v_readfirstlane_b32`,
/// compares it with every lane's own (`v_cmp_eq`), and runs the access with
/// the lanes that match. Their accesses take each lane's own descriptor
/// ([`Source::Fetched`], [`Source::Lanes`]), so the first lane's dwords are
/// each lane's own too: the compares hold in every lane and one pass serves
/// all lanes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Waterfall {
    /// The compares, true in every lane.
    pub compares: Vec<Site>,
    /// The `v_readfirstlane_b32` results they compare, each the lane's own
    /// source dword.
    pub reads: Vec<Value>,
    /// Descriptor loads at a table offset among `reads` (the console
    /// compiler's form): each lane loads its own entry.
    pub loads: Vec<Site>,
}

/// Traces every descriptor and scalar address of `p`, which runs as
/// `stage`, to the root parameters in `layout`. Fails on the first one it
/// cannot trace. `lanes`, `p` as one lane runs it, tells which paths the
/// lanes that access a per-lane descriptor took and which writes they ran;
/// without it, per-lane descriptors chosen by control flow are refused and
/// per-lane writes are taken to run in every lane.
pub fn track(
    p: &Program,
    layout: &[RootParam],
    stage: HwStage,
    lanes: Option<&Structured>,
) -> Result<Resources, ShaderError> {
    let _zone = larp_tracy::zone!("shader: resource tracking");
    let t = Tracer::new(p, layout, stage, lanes)?;
    let mut out = Resources {
        params: p
            .inputs
            .iter()
            .filter_map(|&(reg, v)| {
                let (param, dword) = t.param_of(reg)?;
                Some((v, param, dword))
            })
            .collect(),
        ..Resources::default()
    };
    // Group accesses in the same loop so a shared mask can select several
    // descriptors together.
    let mut first_lane_at = std::collections::BTreeMap::<usize, (Vec<usize>, Vec<Value>)>::new();
    // The console compiler's waterfall reads the first lane's table offset
    // and loads that entry: accesses, offset reads and loads by block.
    let mut offset_at =
        std::collections::BTreeMap::<usize, (Vec<usize>, Vec<Value>, Vec<Site>)>::new();
    for (b, block) in p.blocks.iter().enumerate() {
        t.at.set(Some(b));
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            let fail = |what| ShaderError::Unsupported {
                offset: inst.machine.offset,
                what,
            };
            let mut first_lane = Vec::new();
            let mut offset = Vec::new();
            let mut descriptor = |op: &Operand, role| -> Result<(), ShaderError> {
                let source = t.descriptor(inst, op, site).map_err(fail)?;
                // A descriptor the code keeps per lane ([`Tracer::lane_copies`])
                // is the same in every lane: its loop is lowered as it stands
                // and needs no proof.
                if !t.kept_per_lane(inst, op) {
                    first_lane.extend(t.first_lane_words(inst, op).unwrap_or_default());
                }
                if let Source::Loaded { load, .. } = source
                    && out.scalar.iter().any(|s| s.0 == load)
                    && let Some(v) = t.first_lane_offset(load)
                {
                    offset.push((v, load));
                }
                out.descriptors.push(Descriptor { site, role, source });
                Ok(())
            };
            match &inst.fields {
                Fields::Image { rsrc, .. } if inst.name().starts_with("image_bvh") => {
                    // The ray and node test names no texture. A descriptor
                    // whose flag dwords the code sets as numbers and whose
                    // type is a ray-tracing structure is a range of title
                    // memory (the title: all of it, or from one structure's
                    // address on), and the node's address is among the
                    // operands; any other descriptor must be a resource of
                    // the host.
                    let word = |k: u8| match *rsrc {
                        Operand::Scalar { code, dwords } if k < dwords => {
                            inst.read(Reg::S(code + k)).map(|v| t.origin(v))
                        }
                        _ => None,
                    };
                    match (word(1), word(3)) {
                        (Some(Term::Const(word1)), Some(Term::Const(word3)))
                            if word3 >> 28 == crate::bvh::DESCRIPTOR_TYPE =>
                        {
                            out.bvh.push((site, BvhNodes::Memory { word1, word3 }));
                        }
                        _ => {
                            descriptor(rsrc, Role::Resource)?;
                            out.bvh.push((site, BvhNodes::Resource));
                        }
                    }
                }
                Fields::Image { rsrc, sampler, .. } => {
                    descriptor(rsrc, Role::Resource)?;
                    if let Some(s) = sampler {
                        descriptor(s, Role::Sampler)?;
                    }
                }
                // Cache invalidations name a buffer's address space but do
                // not read its descriptor; the host has no cache to drop.
                Fields::Buffer { rsrc, .. } if !inst.name().ends_with("_inv") => {
                    descriptor(rsrc, Role::Resource)?
                }
                Fields::Buffer { .. } => {}
                Fields::Smem { base, .. } if inst.name().starts_with("s_buffer_") => {
                    descriptor(base, Role::Resource)?;
                }
                Fields::Smem {
                    base,
                    offset,
                    soffset,
                    ..
                } if inst.name().contains("_load_") || inst.name().contains("_store_") => {
                    let address = t
                        .smem_address(inst, base, *offset, soffset)
                        .or_else(|why| t.by_address(why))
                        .map_err(fail)?;
                    out.scalar.push((site, address));
                }
                Fields::Flat {
                    addr,
                    saddr,
                    offset,
                    ..
                } if inst.name().starts_with("global_") => {
                    let address = t
                        .flat_address(inst, addr.as_ref(), saddr.as_ref(), *offset)
                        .or_else(|why| t.by_address(why))
                        .map_err(fail)?;
                    out.scalar.push((site, address));
                }
                _ => {}
            }
            if !first_lane.is_empty() {
                let (accesses, reads) = first_lane_at.entry(b).or_default();
                accesses.push(i);
                reads.extend(first_lane);
            }
            if !offset.is_empty() {
                let (accesses, reads, loads) = offset_at.entry(b).or_default();
                accesses.push(i);
                for (v, load) in offset {
                    reads.push(v);
                    loads.push(load);
                }
            }
        }
    }
    // What follows traces no access of one block.
    t.at.set(None);
    // The proof needs the per-lane form. Without it nothing is emitted, and
    // its failure is the one to report, so the reads stay unproven here.
    if t.lanes.is_none() {
        return Ok(out);
    }
    for (block, (accesses, mut reads)) in first_lane_at {
        reads.sort_unstable();
        reads.dedup();
        let proof = t
            .waterfall(block, &accesses, &reads)
            .map_err(|what| ShaderError::Unsupported {
                offset: t.inst((block, accesses[0])).machine.offset,
                what,
            })?;
        out.waterfall.compares.extend(proof.compares);
        out.waterfall.reads.extend(proof.reads);
    }
    // Unproven, an offset read stays the first lane's (one uniform entry),
    // which is what the hardware reads outside a waterfall loop.
    for (block, (accesses, mut reads, loads)) in offset_at {
        reads.sort_unstable();
        reads.dedup();
        if let Ok(proof) = t.waterfall(block, &accesses, &reads) {
            out.waterfall.compares.extend(proof.compares);
            out.waterfall.reads.extend(proof.reads);
            out.waterfall.loads.extend(loads);
        }
    }
    out.lane_copied = t.lane_copied.take();
    out.lane_copied.sort_unstable();
    out.lane_copied.dedup();
    out.root_indexed_views = out
        .descriptors
        .iter()
        .filter_map(|d| t.root_indexed_view(d, &out.scalar))
        .collect();
    Ok(out)
}

/// A dword after copy propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Term {
    Const(u32),
    Value(Value),
}

/// A 32-bit sum: optional root parameter (as its first dword), constant,
/// optional computed term.
struct Sum {
    base: Option<Value>,
    offset: u32,
    dynamic: Option<Value>,
}

struct Tracer<'a> {
    p: &'a Program,
    layout: &'a [RootParam],
    stage: HwStage,
    /// Defining instruction per value (phis and inputs have none).
    defs: Vec<Option<Site>>,
    /// Block and index of each phi value.
    phis: Vec<Option<(usize, usize)>>,
    /// Register per input value.
    inputs: Vec<Option<Reg>>,
    origin: Vec<Term>,
    /// See [`Resources::lane_copied`].
    lane_copied: std::cell::RefCell<Vec<Site>>,
    lanes: Option<&'a Structured>,
    /// While set, [`Self::sum`] keeps the first-lane read of an index as
    /// the computed term instead of what the lanes hold.
    read_first_lane: std::cell::Cell<bool>,
    /// What the conditions asked of `lanes` so far came down to: the proofs
    /// of one program ask about the same blocks and masks again and again.
    meets: std::cell::RefCell<Meets>,
    /// Reverse-postorder index per block.
    rpo: Vec<usize>,
    /// The block of the access being traced ([`Self::live`]).
    at: std::cell::Cell<Option<usize>>,
    /// The guard of the access whose descriptor is being traced, where it has one: the lanes
    /// in EXEC there ([`Self::only_edge_in_exec`]).
    exec: std::cell::Cell<Option<Bool>>,
}

/// What lanes are known to satisfy: each [`Bool`] where its flag is set,
/// its negation where not.
type Known = Vec<(Bool, bool)>;

const MAX_ROUNDS: usize = 64;
const MAX_JOINS: usize = 8;
/// VGPR values followed for one dword of a descriptor kept per lane.
const MAX_COPIES: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Moved {
    Const(u32),
    Value(Value),
}

mod setup;
mod addressing;
mod classify;
mod per_lane;
mod spill;
mod operands;
use self::operands::*;
pub(crate) use self::operands::inline;
