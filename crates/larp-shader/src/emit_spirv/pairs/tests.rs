use super::super::tests::{minimal_osg1_dxbc, run_spirv_val, with_host_wave32, words_to_bytes};
use super::super::types::{glsl_op, group_op};
use super::super::*;
use super::{IN_REGION, JOINED, LEAVES, LOOPS, MEMORY, NOT_KNOWN, Why, pair_lanes};

const REAL_SHADER: &str = "/projects/.hz-tmp/larp-vk/spv_test/rdna/f133e35efed2a48a.dxbc";
const RDNA_DIR: &str = "/projects/.hz-tmp/larp-vk/spv_test/rdna";
const SHADOW_DIR: &str = "/projects/.hz-tmp/larp-vk/shadow7";

struct Kit {
    b: SpvBuilder,
    group: [u32; 3],
    u32_ty: SpvId,
    bool_ty: SpvId,
    sg: SpvId,
    entry: BlockId,
    lane: SpvId,
    flat: SpvId,
    buf: SpvId,
    elem_ptr: SpvId,
}

impl Kit {
    fn new(group: [u32; 3]) -> Kit {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &group);
        b.require_cap(cap::GROUP_NON_UNIFORM);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let rta = b.ty(TypeKey::RuntimeArray { elem: u32_ty, stride: Some(4) });
        let block = b.ty(TypeKey::Struct { fields: vec![rta], block: true, offsets: vec![0] });
        let buf_ptr = b.ty_ptr(storage::STORAGE_BUFFER, block);
        let buf = b.add_global_var(buf_ptr, storage::STORAGE_BUFFER);
        b.decorate(buf, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(buf, dec::BINDING, &[0]);
        let elem_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let in_ptr = b.ty_ptr(storage::INPUT, u32_ty);
        let lane_var = b.add_global_var(in_ptr, storage::INPUT);
        b.decorate(lane_var, dec::BUILTIN, &[builtin::SUBGROUP_LOCAL_INVOCATION_ID]);
        let flat_var = b.add_global_var(in_ptr, storage::INPUT);
        b.decorate(flat_var, dec::BUILTIN, &[builtin::LOCAL_INVOCATION_INDEX]);
        let entry = b.new_block();
        let lane = b.emit_res(entry, op::LOAD, u32_ty, &[lane_var]);
        let flat = b.emit_res(entry, op::LOAD, u32_ty, &[flat_var]);
        let sg = b.const_u32(scope::SUBGROUP);
        Kit { b, group, u32_ty, bool_ty, sg, entry, lane, flat, buf, elem_ptr }
    }

    fn c(&mut self, v: u32) -> SpvId {
        self.b.const_u32(v)
    }

    fn u(&mut self, blk: BlockId, opc: u16, args: &[u32]) -> SpvId {
        let ty = self.u32_ty;
        self.b.emit_res(blk, opc, ty, args)
    }

    fn bool(&mut self, blk: BlockId, opc: u16, args: &[u32]) -> SpvId {
        let ty = self.bool_ty;
        self.b.emit_res(blk, opc, ty, args)
    }

    fn below(&mut self, blk: BlockId, n: u32) -> SpvId {
        let k = self.c(n);
        let lane = self.lane;
        self.bool(blk, op::U_LESS_THAN, &[lane, k])
    }

    fn store(&mut self, blk: BlockId, index: SpvId, value: SpvId) {
        let c0 = self.c(0);
        let (ptr_ty, buf) = (self.elem_ptr, self.buf);
        let ptr = self.b.emit_res(blk, op::ACCESS_CHAIN, ptr_ty, &[buf, c0, index]);
        self.b.emit(blk, op::STORE, &[ptr, value]);
    }

    fn pair(mut self, order: &[BlockId]) -> Result<(Vec<u32>, Option<Vec<u32>>), Why> {
        let mut order = order.to_vec();
        pair_lanes(&mut self.b, &mut order, self.group)?;
        let size = self.b.exec_mode_operands(exec_mode::LOCAL_SIZE).map(<[u32]>::to_vec);
        Ok((self.b.serialize(&order).0, size))
    }
}

fn insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || i + n > words.len() {
            break;
        }
        out.push(((words[i] & 0xffff) as u16, &words[i + 1..i + n]));
        i += n;
    }
    out
}

fn count_op(words: &[u32], opc: u16) -> usize {
    insts(words).iter().filter(|(o, _)| *o == opc).count()
}

fn workgroup_vars(words: &[u32]) -> usize {
    insts(words)
        .iter()
        .filter(|(o, w)| *o == op::VARIABLE && w.get(2) == Some(&storage::WORKGROUP))
        .count()
}

fn local_size(words: &[u32]) -> Option<[u32; 3]> {
    insts(words).iter().find_map(|(o, w)| {
        (*o == op::EXECUTION_MODE && w.len() == 5 && w[1] == exec_mode::LOCAL_SIZE)
            .then(|| [w[2], w[3], w[4]])
    })
}

fn check_valid(spirv: &[u32]) {
    validate_spirv(spirv).expect("self-validate paired module");
    run_spirv_val(spirv);
}

#[test]
fn t1_hand_built_module_pairs_to_half_group() {
    let mut k = Kit::new([128, 1, 1]);
    for c in [
        cap::GROUP_NON_UNIFORM_VOTE,
        cap::GROUP_NON_UNIFORM_ARITHMETIC,
        cap::GROUP_NON_UNIFORM_BALLOT,
        cap::GROUP_NON_UNIFORM_SHUFFLE,
    ] {
        k.b.require_cap(c);
    }
    let (e, sg, lane, flat) = (k.entry, k.sg, k.lane, k.flat);
    let uvec4 = k.b.ty_vec(ScalarTy::U32, 4);
    let f32_ty = k.b.ty_f32();
    let lt40 = k.below(e, 40);
    let bal = k.b.emit_res(e, op::GROUP_NON_UNIFORM_BALLOT, uvec4, &[sg, lt40]);
    let mut parts = Vec::new();
    for gop in [group_op::REDUCE, group_op::INCLUSIVE_SCAN, group_op::EXCLUSIVE_SCAN] {
        parts.push(k.u(e, op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, &[sg, gop, bal]));
    }
    let lsb = k.u(e, op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB, &[sg, bal]);
    let msb = k.u(e, op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB, &[sg, bal]);
    let c32 = k.c(32);
    let at32 = k.u(e, op::GROUP_NON_UNIFORM_BROADCAST, &[sg, lane, c32]);
    let at_lsb = k.u(e, op::GROUP_NON_UNIFORM_BROADCAST, &[sg, lane, lsb]);
    let lane_f = k.b.emit_res(e, op::CONVERT_U_TO_F, f32_ty, &[lane]);
    let min_f = k.b.emit_res(e, op::GROUP_NON_UNIFORM_F_MIN, f32_ty, &[sg, group_op::REDUCE, lane_f]);
    let min_u = k.u(e, op::CONVERT_F_TO_U, &[min_f]);
    let first = k.u(e, op::GROUP_NON_UNIFORM_BROADCAST_FIRST, &[sg, lane]);
    let one = k.c(1);
    let other = k.u(e, op::BITWISE_XOR, &[lane, one]);
    let shuf = k.u(e, op::GROUP_NON_UNIFORM_SHUFFLE, &[sg, lane, other]);
    let c33 = k.c(33);
    let shx = k.u(e, op::GROUP_NON_UNIFORM_SHUFFLE_XOR, &[sg, lane, c33]);
    parts.extend([lsb, msb, at32, at_lsb, min_u, first, shuf, shx]);
    let all = k.bool(e, op::GROUP_NON_UNIFORM_ALL, &[sg, lt40]);
    let any = k.bool(e, op::GROUP_NON_UNIFORM_ANY, &[sg, lt40]);
    let same = k.bool(e, op::GROUP_NON_UNIFORM_ALL_EQUAL, &[sg, lane]);
    let elect = k.bool(e, op::GROUP_NON_UNIFORM_ELECT, &[sg]);
    let zero = k.c(0);
    for (bit, p) in [(1, all), (2, any), (4, same), (8, elect)] {
        let kbit = k.c(bit);
        parts.push(k.u(e, op::SELECT, &[p, kbit, zero]));
    }
    let mut sum = parts[0];
    for &x in &parts[1..] {
        sum = k.u(e, op::I_ADD, &[sum, x]);
    }
    k.store(e, flat, sum);
    let guarded = k.b.new_block();
    let join = k.b.new_block();
    k.b.terminate_selection(e, lt40, guarded, join, join);
    let c128 = k.c(128);
    let at = k.u(guarded, op::I_ADD, &[flat, c128]);
    k.store(guarded, at, lane);
    k.b.terminate_branch(guarded, join);
    k.b.terminate_return(join);
    let (spirv, size) = k.pair(&[e, guarded, join]).expect("pair hand-built module");
    assert_eq!(size.as_deref(), Some(&[64, 1, 1][..]));
    assert_eq!(local_size(&spirv), Some([64, 1, 1]));
    assert_eq!(workgroup_vars(&spirv), 0);
    assert_eq!(count_op(&spirv, op::SELECTION_MERGE), 2, "lane A's guard and lane B's");
    check_valid(&spirv);
}

fn store_v2() -> [u32; 2] {
    [(0x37 << 26) | (0x1c << 18) | (2 << 14), (4 << 16) | (2 << 8)]
}

fn fake_cs(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![
            crate::RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            crate::RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 4,
                slot: 0,
            },
        ],
        used: vec![crate::native::UsedResource {
            kind: crate::native::ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 0,
            user_data: 4,
            slot: 0,
        }],
        io: StageIo::Cs(crate::native::ComputeIo { threads: [64, 1, 1], rsrc2: 0 }),
        code: words_to_bytes(words),
    }
}

#[test]
fn t2_fake_wave64_cs_pairs_end_to_end() {
    let [st0, st1] = store_v2();
    let words: &[u32] = &[
        (0x3e << 25) | (0xc1 << 17) | 168,
        (0x17d << 23) | (2 << 16) | (0x10 << 8) | 106,
        (0x35 << 26) | (0x360 << 16) | 3,
        256 | (160 << 9),
        0x7e04_0202,
        0x4a04_0403,
        (0x17d << 23) | (6 << 16) | (0x24 << 8) | 106,
        st0,
        st1,
        0xbf81_0000,
    ];
    let dxbc = minimal_osg1_dxbc();
    let c = Container::parse(&dxbc).expect("parse minimal dxbc");
    let native = fake_cs(words);
    let p = crate::spill::build(&native).expect("build fake wave64 cs");
    let shader = with_host_wave32(true, || {
        super::super::retry::lane_pairs_spirv(&c, &native, &p, &SpirvOptions::default())
    })
    .expect("lane pairs on a fake wave64 cs");
    assert_eq!(shader.required_subgroup_size, Some(32));
    assert_eq!(shader.workgroup_size, Some([32, 1, 1]));
    assert_eq!(local_size(&shader.spirv), Some([32, 1, 1]));
    assert_eq!(workgroup_vars(&shader.spirv), 0);
    assert!(count_op(&shader.spirv, op::GROUP_NON_UNIFORM_BROADCAST) >= 1, "v_readlane_b32 lane 32");
    assert!(count_op(&shader.spirv, op::BIT_COUNT) >= 2, "s_bcnt1_i32_b64 over both halves");
    check_valid(&shader.spirv);
}

fn refused(build: impl FnOnce(&mut Kit) -> Vec<BlockId>) -> Why {
    let mut k = Kit::new([64, 1, 1]);
    let order = build(&mut k);
    match k.pair(&order) {
        Ok(_) => panic!("pairing should refuse"),
        Err(why) => why,
    }
}

#[test]
fn t3_refusals() {
    let why = refused(|k| {
        let ptr = k.b.ty_ptr(storage::WORKGROUP, k.u32_ty);
        k.b.add_global_var(ptr, storage::WORKGROUP);
        k.b.terminate_return(k.entry);
        vec![k.entry]
    });
    assert_eq!(why, MEMORY, "a Workgroup variable");
    let why = refused(|k| {
        let wg = k.c(scope::WORKGROUP);
        let sem = k.c(mem_sem::ACQUIRE_RELEASE);
        k.b.emit(k.entry, op::CONTROL_BARRIER, &[wg, wg, sem]);
        k.b.terminate_return(k.entry);
        vec![k.entry]
    });
    assert_eq!(why, MEMORY, "an OpControlBarrier");
    let why = refused(|k| {
        k.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let (e, sg, flat) = (k.entry, k.sg, k.flat);
        let cond = k.below(e, 40);
        let (inner, join) = (k.b.new_block(), k.b.new_block());
        k.b.terminate_selection(e, cond, inner, join, join);
        let uvec4 = k.b.ty_vec(ScalarTy::U32, 4);
        let t = k.b.const_bool(true);
        let bal = k.b.emit_res(inner, op::GROUP_NON_UNIFORM_BALLOT, uvec4, &[sg, t]);
        let x = k.u(inner, op::COMPOSITE_EXTRACT, &[bal, 0]);
        k.store(inner, flat, x);
        k.b.terminate_branch(inner, join);
        k.b.terminate_return(join);
        vec![e, inner, join]
    });
    assert_eq!(why, IN_REGION, "a Ballot inside a per-lane branch");
    let why = refused(|k| {
        let (e, lane, flat) = (k.entry, k.lane, k.flat);
        let (hdr, body, cont, merge) = (k.b.new_block(), k.b.new_block(), k.b.new_block(), k.b.new_block());
        k.b.terminate_branch(e, hdr);
        let i = k.b.emit_phi(hdr, k.u32_ty);
        k.b.terminate_loop_branch(hdr, merge, cont, None, Some(body));
        let more = k.bool(body, op::U_LESS_THAN, &[i, lane]);
        k.b.terminate_cond_branch(body, more, cont, merge);
        let one = k.c(1);
        let next = k.u(cont, op::I_ADD, &[i, one]);
        k.b.terminate_branch(cont, hdr);
        let zero = k.c(0);
        k.b.set_phi_operands(hdr, i, &[(zero, e), (next, cont)]);
        k.store(merge, flat, i);
        k.b.terminate_return(merge);
        vec![e, hdr, body, cont, merge]
    });
    assert_eq!(why, LOOPS, "a loop whose exit varies per lane");
    let why = refused(|k| {
        let e = k.entry;
        let cond = k.below(e, 40);
        let (gone, join) = (k.b.new_block(), k.b.new_block());
        k.b.terminate_selection(e, cond, gone, join, join);
        k.b.terminate_return(gone);
        k.b.terminate_return(join);
        vec![e, gone, join]
    });
    assert_eq!(why, LEAVES, "a return inside a per-lane branch");
    let why = refused(|k| {
        let v4 = k.b.ty_vec(ScalarTy::U32, 4);
        let ptr = k.b.ty_ptr(storage::INPUT, v4);
        let var = k.b.add_global_var(ptr, storage::INPUT);
        k.b.decorate(var, dec::BUILTIN, &[builtin::SUBGROUP_EQ_MASK]);
        k.b.emit_res(k.entry, op::LOAD, v4, &[var]);
        k.b.terminate_return(k.entry);
        vec![k.entry]
    });
    assert_eq!(why, NOT_KNOWN, "SubgroupEqMask");
    let why = refused(|k| {
        k.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let (e, sg, lane, flat) = (k.entry, k.sg, k.lane, k.flat);
        let x = k.u(e, op::GROUP_NON_UNIFORM_BROADCAST, &[sg, flat, lane]);
        k.store(e, flat, x);
        k.b.terminate_return(e);
        vec![e]
    });
    assert_eq!(why, NOT_KNOWN, "a Broadcast from a lane that varies per lane");
}

#[test]
fn t4_nested_selection_with_joined_phis() {
    let mut k = Kit::new([64, 1, 1]);
    let (e, lane, flat) = (k.entry, k.lane, k.flat);
    let c1 = k.below(e, 40);
    let (outer, inner, inner_join, join) = (k.b.new_block(), k.b.new_block(), k.b.new_block(), k.b.new_block());
    k.b.terminate_selection(e, c1, outer, join, join);
    let c2 = k.below(outer, 20);
    let three = k.c(3);
    let x1 = k.u(outer, op::I_MUL, &[lane, three]);
    k.b.terminate_selection(outer, c2, inner, inner_join, inner_join);
    let one = k.c(1);
    let x2 = k.u(inner, op::I_ADD, &[x1, one]);
    k.store(inner, flat, x2);
    k.b.terminate_branch(inner, inner_join);
    let xk = k.b.emit_phi(inner_join, k.u32_ty);
    k.b.set_phi_operands(inner_join, xk, &[(x1, outer), (x2, inner)]);
    k.b.terminate_branch(inner_join, join);
    let zero = k.c(0);
    let xj = k.b.emit_phi(join, k.u32_ty);
    k.b.set_phi_operands(join, xj, &[(zero, e), (xk, inner_join)]);
    let c64 = k.c(64);
    let at = k.u(join, op::I_ADD, &[flat, c64]);
    k.store(join, at, xj);
    k.b.terminate_return(join);
    let (spirv, size) = k.pair(&[e, outer, inner, inner_join, join]).expect("pair nested selection");
    assert_eq!(size.as_deref(), Some(&[32, 1, 1][..]));
    let merges: Vec<u32> = insts(&spirv)
        .iter()
        .filter(|(o, _)| *o == op::SELECTION_MERGE)
        .map(|(_, w)| w[0])
        .collect();
    assert_eq!(merges.len(), 4, "outer and inner selections, once per lane");
    assert!(merges.contains(&join) && merges.contains(&inner_join));
    let unique: HashSet<u32> = merges.iter().copied().collect();
    assert_eq!(unique.len(), 4, "lane B's inner selection merges at its own copy of the inner join");
    let phis = insts(&spirv).iter().filter(|(o, _)| *o == op::PHI).count();
    assert_eq!(phis, 4, "each joined phi once per lane");
    check_valid(&spirv);
}

#[test]
fn t5_function_variable_reset_for_the_wave_branches_once() {
    let mut k = Kit::new([64, 1, 1]);
    let (e, lane, flat) = (k.entry, k.lane, k.flat);
    let ptr = k.b.ty_ptr(storage::FUNCTION, k.u32_ty);
    let reg = k.b.add_local_var(ptr);
    k.b.emit(e, op::STORE, &[reg, lane]);
    let seen = k.u(e, op::LOAD, &[reg]);
    k.store(e, flat, seen);
    let five = k.c(5);
    k.b.emit(e, op::STORE, &[reg, five]);
    let again = k.u(e, op::LOAD, &[reg]);
    let is5 = k.bool(e, op::I_EQUAL, &[again, five]);
    let (then, join) = (k.b.new_block(), k.b.new_block());
    k.b.terminate_selection(e, is5, then, join, join);
    k.store(then, flat, five);
    k.b.terminate_branch(then, join);
    k.b.terminate_return(join);
    let (spirv, _) = k.pair(&[e, then, join]).expect("pair register reuse");
    assert_eq!(count_op(&spirv, op::SELECTION_MERGE), 1, "a branch for the whole wave is not split per lane");
    assert_eq!(count_op(&spirv, op::LOAD), 5, "the prologue's two, the per-lane load twice, the reset load once");
    check_valid(&spirv);
}

fn glsl_ops(words: &[u32]) -> Vec<u32> {
    insts(words).iter().filter(|(o, w)| *o == op::EXT_INST && w.len() > 3).map(|(_, w)| w[3]).collect()
}

#[test]
fn t6_fmin_fmax_reduce_uses_nmin_nmax() {
    let mut k = Kit::new([64, 1, 1]);
    k.b.require_cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
    let (e, sg, lane, flat) = (k.entry, k.sg, k.lane, k.flat);
    let f32_ty = k.b.ty_f32();
    let lane_f = k.b.emit_res(e, op::CONVERT_U_TO_F, f32_ty, &[lane]);
    let lo = k.b.emit_res(e, op::GROUP_NON_UNIFORM_F_MIN, f32_ty, &[sg, group_op::REDUCE, lane_f]);
    let hi = k.b.emit_res(e, op::GROUP_NON_UNIFORM_F_MAX, f32_ty, &[sg, group_op::REDUCE, lane_f]);
    let lo_u = k.u(e, op::CONVERT_F_TO_U, &[lo]);
    let hi_u = k.u(e, op::CONVERT_F_TO_U, &[hi]);
    let sum = k.u(e, op::I_ADD, &[lo_u, hi_u]);
    k.store(e, flat, sum);
    k.b.terminate_return(e);
    let (spirv, _) = k.pair(&[e]).expect("pair f min/max reductions");
    let ops = glsl_ops(&spirv);
    assert!(ops.contains(&glsl_op::N_MIN) && ops.contains(&glsl_op::N_MAX), "{ops:?}");
    assert!(!ops.contains(&glsl_op::F_MIN) && !ops.contains(&glsl_op::F_MAX), "{ops:?}");
    check_valid(&spirv);
}

#[test]
fn t7_pinned_fn_var_non_load_op_pairs() {
    let mut k = Kit::new([64, 1, 1]);
    let (e, flat) = (k.entry, k.flat);
    let rq_ty = k.b.ty(TypeKey::RayQuery);
    let rq_ptr = k.b.ty_ptr(storage::FUNCTION, rq_ty);
    let rq = k.b.add_local_var(rq_ptr);
    let junk = k.c(7);
    k.b.emit(e, op::RAY_QUERY_INITIALIZE_KHR, &[rq, junk, junk, junk, junk, junk, junk, junk]);
    let hit = k.u(e, op::RAY_QUERY_GET_INTERSECTION_TYPE_KHR, &[rq, junk]);
    k.store(e, flat, hit);
    k.b.terminate_return(e);
    let (spirv, _) = k.pair(&[e]).expect("pair a non-load reader of a pinned ray query");
    assert_eq!(count_op(&spirv, op::RAY_QUERY_GET_INTERSECTION_TYPE_KHR), 2, "the reader is per lane");
}

#[test]
fn t7_indirect_lane_builtin_use_is_refused() {
    let why = refused(|k| {
        let v3 = k.b.ty_vec(ScalarTy::U32, 3);
        let ptr = k.b.ty_ptr(storage::INPUT, v3);
        let var = k.b.add_global_var(ptr, storage::INPUT);
        k.b.decorate(var, dec::BUILTIN, &[builtin::LOCAL_INVOCATION_ID]);
        let (e, flat) = (k.entry, k.flat);
        let c0 = k.c(0);
        let elem = k.b.ty_ptr(storage::INPUT, k.u32_ty);
        let at = k.b.emit_res(e, op::ACCESS_CHAIN, elem, &[var, c0]);
        let x = k.u(e, op::LOAD, &[at]);
        k.store(e, flat, x);
        k.b.terminate_return(e);
        vec![e]
    });
    assert_eq!(why, NOT_KNOWN, "an access chain into LocalInvocationId");
}

#[test]
fn t7_varying_cond_branch_with_equal_targets_becomes_branch() {
    let mut k = Kit::new([64, 1, 1]);
    let (e, flat) = (k.entry, k.flat);
    let cond = k.below(e, 40);
    let join = k.b.new_block();
    k.b.terminate_cond_branch(e, cond, join, join);
    let one = k.c(1);
    k.store(join, flat, one);
    k.b.terminate_return(join);
    let (spirv, _) = k.pair(&[e, join]).expect("pair a conditional branch with equal targets");
    assert_eq!(count_op(&spirv, op::BRANCH_CONDITIONAL), 0);
    check_valid(&spirv);
}

#[test]
fn t8_unterminated_dispatch_merge_pairs_as_unreachable() {
    let mut k = Kit::new([64, 1, 1]);
    let (e, lane, flat) = (k.entry, k.lane, k.flat);
    let cond = k.below(e, 40);
    let (guarded, join, taken, rest) = (k.b.new_block(), k.b.new_block(), k.b.new_block(), k.b.new_block());
    k.b.terminate_selection(e, cond, guarded, join, join);
    k.store(guarded, flat, lane);
    k.b.terminate_branch(guarded, join);
    let ptr = k.b.ty_ptr(storage::FUNCTION, k.u32_ty);
    let route = k.b.add_local_var(ptr);
    let three = k.c(3);
    k.b.emit(join, op::STORE, &[route, three]);
    let loaded = k.u(join, op::LOAD, &[route]);
    let is3 = k.bool(join, op::I_EQUAL, &[loaded, three]);
    k.b.terminate_selection(join, is3, taken, rest, rest);
    k.store(taken, flat, three);
    k.b.terminate_return(taken);
    let (spirv, size) = k.pair(&[e, guarded, join, taken, rest]).expect("pair a dispatch merge left unterminated");
    assert_eq!(size.as_deref(), Some(&[32, 1, 1][..]));
    assert_eq!(count_op(&spirv, op::UNREACHABLE), 1);
    check_valid(&spirv);
}

fn decorated(words: &[u32], which: u32) -> Vec<u32> {
    insts(words).iter().filter(|(o, w)| *o == op::DECORATE && w.get(1) == Some(&which)).map(|(_, w)| w[0]).collect()
}

#[test]
fn t9_lane_b_copies_keep_their_decorations() {
    let mut k = Kit::new([64, 1, 1]);
    k.b.require_cap(cap::SHADER_NON_UNIFORM);
    let (e, lane, flat) = (k.entry, k.lane, k.flat);
    let one = k.c(1);
    let x = k.u(e, op::I_ADD, &[lane, one]);
    k.b.decorate(x, dec::NON_UNIFORM, &[]);
    k.store(e, flat, x);
    let cond = k.below(e, 40);
    let (guarded, join) = (k.b.new_block(), k.b.new_block());
    k.b.terminate_selection(e, cond, guarded, join, join);
    let three = k.c(3);
    let y = k.u(guarded, op::I_MUL, &[x, three]);
    k.b.decorate(y, dec::NON_UNIFORM, &[]);
    let c64 = k.c(64);
    let at = k.u(guarded, op::I_ADD, &[flat, c64]);
    k.store(guarded, at, y);
    k.b.terminate_branch(guarded, join);
    let z = k.b.emit_phi(join, k.u32_ty);
    k.b.set_phi_operands(join, z, &[(one, e), (y, guarded)]);
    k.b.decorate(z, dec::NON_UNIFORM, &[]);
    let c128 = k.c(128);
    let at2 = k.u(join, op::I_ADD, &[flat, c128]);
    k.store(join, at2, z);
    k.b.terminate_return(join);
    let (spirv, _) = k.pair(&[e, guarded, join]).expect("pair decorated per-lane values");
    let targets = decorated(&spirv, dec::NON_UNIFORM);
    let unique: HashSet<u32> = targets.iter().copied().collect();
    assert_eq!(targets.len(), 6, "x, y and the joined phi, each once per lane: {targets:?}");
    assert_eq!(unique.len(), 6, "{targets:?}");
    assert!(unique.contains(&x) && unique.contains(&y) && unique.contains(&z));
    check_valid(&spirv);
}

#[test]
fn t10_varying_ballot_find_and_count_stay_per_lane() {
    let mut k = Kit::new([64, 1, 1]);
    k.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
    let (e, sg, lane, flat) = (k.entry, k.sg, k.lane, k.flat);
    let uvec4 = k.b.ty_vec(ScalarTy::U32, 4);
    let zero = k.c(0);
    let v = k.b.emit_res(e, op::COMPOSITE_CONSTRUCT, uvec4, &[lane, lane, zero, zero]);
    let lsb = k.u(e, op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB, &[sg, v]);
    let count = k.u(e, op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, &[sg, group_op::REDUCE, v]);
    let mask = k.c(0x5a);
    let a = k.u(e, op::BITWISE_XOR, &[lsb, mask]);
    let b = k.u(e, op::BITWISE_XOR, &[count, mask]);
    k.store(e, flat, a);
    let c64 = k.c(64);
    let at = k.u(e, op::I_ADD, &[flat, c64]);
    k.store(e, at, b);
    k.b.terminate_return(e);
    let (spirv, _) = k.pair(&[e]).expect("pair ballot ops over a per-lane value");
    assert_eq!(count_op(&spirv, op::BITWISE_XOR), 4, "both consumers run once per lane");
    let stored: Vec<u32> = insts(&spirv).iter().filter(|(o, _)| *o == op::STORE).map(|(_, w)| w[1]).collect();
    let unique: HashSet<u32> = stored.iter().copied().collect();
    assert_eq!(unique.len(), 4, "lane B stores its own results: {stored:?}");
    check_valid(&spirv);
}

#[test]
fn t11_merge_headers_bound_regions() {
    let why = refused(|k| {
        let (e, flat) = (k.entry, k.flat);
        let cond = k.below(e, 40);
        let (hdr, body, cont, merge) = (k.b.new_block(), k.b.new_block(), k.b.new_block(), k.b.new_block());
        k.b.terminate_branch(e, hdr);
        k.b.terminate_loop_branch(hdr, merge, cont, Some((cond, body, merge)), None);
        k.store(body, flat, flat);
        k.b.terminate_branch(body, merge);
        k.b.terminate_branch(cont, hdr);
        k.b.terminate_return(merge);
        vec![e, hdr, body, cont, merge]
    });
    assert_eq!(why, LOOPS, "a loop header whose own branch varies per lane");
    let why = refused(|k| {
        let (e, flat) = (k.entry, k.flat);
        let (c0, c1) = (k.c(0), k.c(1));
        let wave = k.bool(e, op::I_EQUAL, &[c0, c1]);
        let cond = k.below(e, 40);
        let (h, inner, gone, merge) = (k.b.new_block(), k.b.new_block(), k.b.new_block(), k.b.new_block());
        k.b.terminate_selection(e, wave, h, gone, merge);
        k.b.terminate_cond_branch(h, cond, inner, merge);
        k.store(inner, flat, flat);
        k.b.terminate_branch(inner, merge);
        k.b.terminate_return(gone);
        k.b.terminate_return(merge);
        vec![e, h, inner, gone, merge]
    });
    assert_eq!(why, JOINED, "a per-lane branch joining at another header's merge");
}

fn paired_directly(bytes: &[u8]) -> Result<SpirvShader, ShaderError> {
    let c = Container::parse(bytes)?;
    let native = crate::emit::translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    crate::ir::with_gone(by_hash::stripped_gone(&c), || {
        let _rules = by_hash::enter(by_hash::rules(&c));
        let _hash = by_hash::enter_hash(by_hash::hash(&c));
        let _lowering = by_hash::enter_lowering(by_hash::lowering(&c));
        super::super::retry::lane_pairs_spirv(&c, &native, &p, &SpirvOptions::default())
    })
}

fn known_refusal(e: &ShaderError) -> bool {
    matches!(e, ShaderError::Unsupported { what, .. } if what.starts_with("lane pairs:") && *what != super::MALFORMED)
}

fn real_shader(bytes: &[u8], name: &str, strict: bool) {
    let full = translate_spirv(bytes).unwrap_or_else(|e| panic!("{name}: translate_spirv: {e:?}"));
    eprintln!(
        "{name}: translate_spirv workgroup_size={:?} required_subgroup_size={:?}",
        full.workgroup_size, full.required_subgroup_size
    );
    check_valid(&full.spirv);
    match paired_directly(bytes) {
        Ok(s) => {
            eprintln!("{name}: lane pairs workgroup_size={:?} required_subgroup_size=Some(32)", s.workgroup_size);
            assert_eq!(s.required_subgroup_size, Some(32));
            check_valid(&s.spirv);
        }
        Err(e) => {
            eprintln!("{name}: lane pairs refused: {e:?}");
            let malformed = matches!(&e, ShaderError::Unsupported { what, .. } if *what == super::MALFORMED);
            assert!(!malformed && (!strict || known_refusal(&e)), "{name}: lane pairs failed outside its refusals: {e:?}");
        }
    }
}

#[test]
fn real_shadow_tiled_shader_smoke() {
    let Ok(bytes) = std::fs::read(REAL_SHADER) else { return };
    with_host_wave32(true, || {
        let paired = paired_directly(&bytes).expect("f133 lane pairs");
        eprintln!("f133e35efed2a48a: lane pairs words={}", paired.spirv.len());
        assert_eq!(paired.workgroup_size, Some([64, 1, 1]));
        assert_eq!(paired.required_subgroup_size, Some(32));
        check_valid(&paired.spirv);
        let full = translate_spirv(&bytes).expect("f133 translate_spirv");
        eprintln!("f133e35efed2a48a: translate_spirv words={}", full.spirv.len());
        assert_eq!(full.workgroup_size, Some([64, 1, 1]));
        assert_eq!(full.required_subgroup_size, Some(32));
        check_valid(&full.spirv);
    });
}

#[test]
#[ignore = "slow: every dumped RDNA program (minutes in a debug build)"]
fn real_rdna_sweep() {
    let Ok(dir) = std::fs::read_dir(RDNA_DIR) else { return };
    let mut paths: Vec<_> = dir.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();
    with_host_wave32(true, || {
        for path in paths {
            let bytes = std::fs::read(&path).expect("read dxbc");
            let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            real_shader(&bytes, &name, false);
        }
    });
}

#[test]
fn real_lane_pairs_rule_takes_the_paired_form() {
    let Ok(dir) = std::fs::read_dir(SHADOW_DIR) else { return };
    let mut paths: Vec<_> = dir.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();
    with_host_wave32(true, || {
        for path in paths {
            let bytes = std::fs::read(&path).expect("read dxbc");
            let c = Container::parse(&bytes).expect("parse dxbc");
            let h = format!("{:016x}", by_hash::hash(&c));
            assert_eq!(by_hash::rule(&c), Some(by_hash::Rule::LanePairs), "{h}");
            let paired = paired_directly(&bytes).unwrap_or_else(|e| panic!("{h}: lane pairs: {e:?}"));
            let full = translate_spirv(&bytes).unwrap_or_else(|e| panic!("{h}: translate_spirv: {e:?}"));
            assert_eq!(full.required_subgroup_size, Some(32), "{h}");
            assert_eq!(full.workgroup_size, paired.workgroup_size, "{h}");
            assert!(full.spirv == paired.spirv, "{h}: translate_spirv did not take the lane-pairs form");
            check_valid(&full.spirv);
        }
    });
}
