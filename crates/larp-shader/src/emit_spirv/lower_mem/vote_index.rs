use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::hash::Hash;

use crate::ir::{Inst, Program, Value};

use super::ScalarVotes;

pub(super) enum UseEv {
    Phi(Value),
    Inst(u32, u32),
}

pub(super) enum DefEv {
    Phi(u32, u32),
    Inst(u32, u32),
}

pub(super) struct VoteIndex {
    pub(super) uses: HashMap<Value, Vec<UseEv>>,
    pub(super) defs: HashMap<Value, Vec<DefEv>>,
}

impl VoteIndex {
    pub(super) fn build(p: &Program) -> Self {
        let mut uses: HashMap<Value, Vec<UseEv>> = HashMap::new();
        let mut defs: HashMap<Value, Vec<DefEv>> = HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            let b = b as u32;
            for (k, phi) in blk.phis.iter().enumerate() {
                for (i, &arg) in phi.args.iter().enumerate() {
                    if !phi.args[..i].contains(&arg) {
                        uses.entry(arg).or_default().push(UseEv::Phi(phi.value));
                    }
                }
                defs.entry(phi.value).or_default().push(DefEv::Phi(b, k as u32));
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for (j, &(_, v)) in inst.reads.iter().enumerate() {
                    if !inst.reads[..j].iter().any(|&(_, w)| w == v) {
                        uses.entry(v).or_default().push(UseEv::Inst(b, i as u32));
                    }
                }
                for (j, &(_, v)) in inst.writes.iter().enumerate() {
                    if !inst.writes[..j].iter().any(|&(_, w)| w == v) {
                        defs.entry(v).or_default().push(DefEv::Inst(b, i as u32));
                    }
                }
            }
        }
        Self { uses, defs }
    }

    pub(super) fn uses_of(&self, v: Value) -> &[UseEv] {
        self.uses.get(&v).map_or(&[], Vec::as_slice)
    }

    pub(super) fn defs_of(&self, v: Value) -> &[DefEv] {
        self.defs.get(&v).map_or(&[], Vec::as_slice)
    }
}

pub(super) fn inst_at(p: &Program, blk: u32, idx: u32) -> &Inst {
    &p.blocks[blk as usize].insts[idx as usize]
}

type SeedKey = (Vec<Value>, bool);

#[derive(Default)]
pub struct VoteMemo {
    index: OnceCell<VoteIndex>,
    pub(super) uses: RefCell<HashMap<SeedKey, ScalarVotes>>,
    pub(super) defs: RefCell<HashMap<SeedKey, ScalarVotes>>,
    pub(super) src_image: RefCell<HashMap<usize, ScalarVotes>>,
    pub(super) src_atomic: RefCell<HashMap<usize, ScalarVotes>>,
    pub(super) lds_store_votes: OnceCell<ScalarVotes>,
}

impl VoteMemo {
    pub(super) fn index(&self, p: &Program) -> &VoteIndex {
        self.index.get_or_init(|| VoteIndex::build(p))
    }
}

pub(super) fn cached<K: Hash + Eq>(
    cell: &RefCell<HashMap<K, ScalarVotes>>,
    key: K,
    compute: impl FnOnce() -> ScalarVotes,
) -> ScalarVotes {
    let hit = cell.borrow().get(&key).copied();
    if let Some(votes) = hit {
        return votes;
    }
    let votes = compute();
    cell.borrow_mut().insert(key, votes);
    votes
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::super::*;
    use super::*;
    use crate::gfx10::{Encoding, Instruction, Valu};
    use crate::ir::{Block, Exit, Phi};

    type Key = (bool, bool, bool, bool);

    fn key(v: ScalarVotes) -> Key {
        (v.f32, v.u32, v.i32, v.weak_f32)
    }

    fn vec1(reg: u8) -> Operand {
        Operand::Vector { reg, dwords: 1 }
    }

    fn sgpr(code: u8) -> Operand {
        Operand::Scalar { code, dwords: 1 }
    }

    fn val(n: u32) -> Value {
        Value(n)
    }

    fn mk(enc: Encoding, opcode: u16, fields: Fields, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>) -> Inst {
        Inst {
            machine: Instruction { offset: 0, encoding: enc, opcode, words: Vec::new() },
            fields,
            reads,
            writes,
        }
    }

    fn valu(enc: Encoding, opcode: u16, name: &str, valu: Valu, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>) -> Inst {
        let inst = mk(enc, opcode, Fields::Valu(valu), reads, writes);
        assert_eq!(inst.name(), name);
        inst
    }

    fn mov(dst: u32, src: u32) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![vec1(1)], ..Valu::default() };
        valu(Encoding::Vop1, 1, "v_mov_b32", v, vec![(Reg::V(1), val(src))], vec![(Reg::V(0), val(dst))])
    }

    fn mov_neg(dst: u32, src: u32) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![vec1(1)], neg: 1, ..Valu::default() };
        valu(Encoding::Vop1, 1, "v_mov_b32", v, vec![(Reg::V(1), val(src))], vec![(Reg::V(0), val(dst))])
    }

    fn mov_const(dst: u32, op: Operand) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![op], ..Valu::default() };
        valu(Encoding::Vop1, 1, "v_mov_b32", v, Vec::new(), vec![(Reg::V(0), val(dst))])
    }

    fn s_mov(dst: u32, src: u32) -> Inst {
        let f = Fields::Sop { dst: Some(sgpr(0)), src: vec![sgpr(1)], imm: None };
        let inst = mk(Encoding::Sop1, 3, f, vec![(Reg::S(1), val(src))], vec![(Reg::S(0), val(dst))]);
        assert_eq!(inst.name(), "s_mov_b32");
        inst
    }

    fn cndmask(dst: u32, a: u32, b: u32, mask: u32) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![vec1(1), vec1(2), sgpr(106)], ..Valu::default() };
        let reads = vec![(Reg::V(1), val(a)), (Reg::V(2), val(b)), (Reg::S(106), val(mask))];
        valu(Encoding::Vop2, 1, "v_cndmask_b32", v, reads, vec![(Reg::V(0), val(dst))])
    }

    fn binop(enc: Encoding, opcode: u16, name: &str, dst: u32, first: Operand, a: u32) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![first, vec1(2)], ..Valu::default() };
        let reads = match first {
            Operand::Vector { reg, .. } => vec![(Reg::V(reg), val(a)), (Reg::V(2), val(a))],
            _ => vec![(Reg::V(2), val(a))],
        };
        valu(enc, opcode, name, v, reads, vec![(Reg::V(0), val(dst))])
    }

    fn add_f32(dst: u32, a: u32) -> Inst {
        binop(Encoding::Vop2, 3, "v_add_f32", dst, Operand::Const(128), a)
    }

    fn add_u32(dst: u32, a: u32) -> Inst {
        binop(Encoding::Vop2, 0x25, "v_add_nc_u32", dst, Operand::Const(128), a)
    }

    fn and_mask(dst: u32, a: u32) -> Inst {
        binop(Encoding::Vop2, 0x1b, "v_and_b32", dst, Operand::Literal(0xFFFF), a)
    }

    fn lshr16(dst: u32, a: u32) -> Inst {
        binop(Encoding::Vop2, 0x16, "v_lshrrev_b32", dst, Operand::Const(144), a)
    }

    fn cvt_i2f(dst: u32, a: u32) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![vec1(1)], ..Valu::default() };
        valu(Encoding::Vop1, 5, "v_cvt_f32_i32", v, vec![(Reg::V(1), val(a))], vec![(Reg::V(0), val(dst))])
    }

    fn cvt_f2u(dst: u32, a: u32) -> Inst {
        let v = Valu { dst: Some(vec1(0)), src: vec![vec1(1)], ..Valu::default() };
        valu(Encoding::Vop1, 7, "v_cvt_u32_f32", v, vec![(Reg::V(1), val(a))], vec![(Reg::V(0), val(dst))])
    }

    fn ds(opcode: u16, name: &str, addr: u32, data: Option<u32>, dst: Option<u32>) -> Inst {
        let mut reads = vec![(Reg::V(1), val(addr))];
        let mut ops = Vec::new();
        if let Some(d) = data {
            reads.push((Reg::V(2), val(d)));
            ops.push(vec1(2));
        }
        let writes = dst.map(|d| vec![(Reg::V(0), val(d))]).unwrap_or_default();
        let f = Fields::Ds {
            dst: dst.map(|_| vec1(0)),
            addr: Some(vec1(1)),
            data: ops,
            offset0: 0,
            offset1: 0,
            gds: false,
        };
        let inst = mk(Encoding::Ds, opcode, f, reads, writes);
        assert_eq!(inst.name(), name);
        inst
    }

    fn ds_write(addr: u32, data: u32) -> Inst {
        ds(0x0d, "ds_write_b32", addr, Some(data), None)
    }

    fn ds_write16(addr: u32, data: u32) -> Inst {
        ds(0x1f, "ds_write_b16", addr, Some(data), None)
    }

    fn ds_add_f32(addr: u32, data: u32) -> Inst {
        ds(0x15, "ds_add_f32", addr, Some(data), None)
    }

    fn ds_read(dst: u32, addr: u32) -> Inst {
        ds(0x36, "ds_read_b32", addr, None, Some(dst))
    }

    fn ds_read_u16(dst: u32, addr: u32) -> Inst {
        ds(0x3c, "ds_read_u16", addr, None, Some(dst))
    }

    fn phi(value: u32, args: &[u32]) -> Phi {
        Phi { reg: Reg::V(0), value: val(value), args: args.iter().map(|&a| val(a)).collect() }
    }

    fn block(phis: Vec<Phi>, insts: Vec<Inst>) -> Block {
        Block { offset: 0, preds: Vec::new(), phis, insts, exit: Exit::End }
    }

    fn program(blocks: Vec<Block>) -> Program {
        Program { wave64: false, vgprs: 256, blocks, inputs: Vec::new() }
    }

    fn ref_uses(p: &Program, seeds: &[Value], d16: bool) -> ScalarVotes {
        if seeds.is_empty() {
            return ScalarVotes::default();
        }
        let mut visited: HashSet<Value> = HashSet::new();
        let mut direct_queue: Vec<Value> = Vec::new();
        for &v in seeds {
            if visited.insert(v) {
                direct_queue.push(v);
            }
        }
        let mut direct_votes = ScalarVotes::default();
        let mut phi_seeds: Vec<Value> = Vec::new();
        let mut idx = 0;
        while idx < direct_queue.len() && visited.len() < 64 {
            let cur = direct_queue[idx];
            idx += 1;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    if phi.args.contains(&cur) {
                        phi_seeds.push(phi.value);
                    }
                }
                for inst in &blk.insts {
                    if !inst.reads.iter().any(|&(_, v)| v == cur) || !inst_uses_val_as_src(inst, cur) {
                        continue;
                    }
                    if is_passthrough_use(inst, cur, d16) {
                        for &(_, w) in &inst.writes {
                            if visited.insert(w) {
                                direct_queue.push(w);
                            }
                        }
                        continue;
                    }
                    if let Some(vote) = classify_use_inst(inst, cur) {
                        direct_votes.record_vote(vote);
                    }
                }
            }
        }
        if direct_votes.resolve_strong().is_some() {
            return direct_votes;
        }
        let mut phi_queue: Vec<Value> = Vec::new();
        for v in phi_seeds {
            if visited.insert(v) {
                phi_queue.push(v);
            }
        }
        let mut phi_votes = ScalarVotes::default();
        let mut pidx = 0;
        while pidx < phi_queue.len() && visited.len() < 64 {
            let cur = phi_queue[pidx];
            pidx += 1;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    if phi.args.contains(&cur) && visited.insert(phi.value) {
                        phi_queue.push(phi.value);
                    }
                }
                for inst in &blk.insts {
                    if !inst.reads.iter().any(|&(_, v)| v == cur) || !inst_uses_val_as_src(inst, cur) {
                        continue;
                    }
                    if is_passthrough_use(inst, cur, d16) {
                        for &(_, w) in &inst.writes {
                            if visited.insert(w) {
                                phi_queue.push(w);
                            }
                        }
                        continue;
                    }
                    if let Some(vote) = classify_use_inst(inst, cur) {
                        phi_votes.record_vote(vote);
                    }
                }
            }
        }
        phi_votes.merge(direct_votes);
        phi_votes
    }

    fn ref_defs(p: &Program, seeds: &[Value], d16: bool) -> ScalarVotes {
        if seeds.is_empty() {
            return ScalarVotes::default();
        }
        let mut visited: HashSet<Value> = HashSet::new();
        let mut queue: Vec<Value> = Vec::new();
        for &v in seeds {
            if visited.insert(v) {
                queue.push(v);
            }
        }
        let mut votes = ScalarVotes::default();
        let mut idx = 0;
        while idx < queue.len() && visited.len() < 64 {
            let cur = queue[idx];
            idx += 1;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    if phi.value == cur {
                        for &arg in &phi.args {
                            if visited.insert(arg) {
                                queue.push(arg);
                            }
                        }
                    }
                }
                for inst in &blk.insts {
                    if !inst.writes.iter().any(|&(_, w)| w == cur) {
                        continue;
                    }
                    let name = inst.name();
                    if matches!(name, "v_mov_b32" | "s_mov_b32") {
                        let src_op = match &inst.fields {
                            Fields::Valu(v) => v.src.first(),
                            Fields::Sop { src, .. } => src.first(),
                            _ => None,
                        };
                        if let Some(op) = src_op {
                            if let Some(vote) = classify_const_operand(op) {
                                votes.record_vote(vote);
                            } else {
                                for v in operand_vals(inst, op) {
                                    if visited.insert(v) {
                                        queue.push(v);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if name == "v_cndmask_b32" {
                        if let Fields::Valu(v) = &inst.fields {
                            for op in v.src.iter().take(2) {
                                if let Some(vote) = classify_const_operand(op) {
                                    votes.record_vote(vote);
                                } else {
                                    for r in operand_vals(inst, op) {
                                        if visited.insert(r) {
                                            queue.push(r);
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if matches!(
                        name,
                        "v_readfirstlane_b32" | "v_readlane_b32" | "s_cselect_b32" | "s_cmov_b32"
                    ) || (d16 && matches!(name, "v_lshl_or_b32" | "v_or_b32" | "v_bfi_b32"))
                    {
                        if let Fields::Valu(v) = &inst.fields {
                            for op in &v.src {
                                for r in operand_vals(inst, op) {
                                    if visited.insert(r) {
                                        queue.push(r);
                                    }
                                }
                            }
                        } else if let Fields::Sop { src, .. } = &inst.fields {
                            for op in src {
                                for r in operand_vals(inst, op) {
                                    if visited.insert(r) {
                                        queue.push(r);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(vote) = classify_def_inst(inst) {
                        votes.record_vote(vote);
                    }
                }
            }
        }
        votes
    }

    fn ref_reaches(p: &Program, seeds: &[Value]) -> bool {
        if seeds.is_empty() {
            return false;
        }
        let mut visited: HashSet<Value> = HashSet::new();
        let mut queue: Vec<Value> = Vec::new();
        for &v in seeds {
            if visited.insert(v) {
                queue.push(v);
            }
        }
        let mut idx = 0;
        while idx < queue.len() && visited.len() < 64 {
            let cur = queue[idx];
            idx += 1;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    if phi.value == cur {
                        for &arg in &phi.args {
                            if visited.insert(arg) {
                                queue.push(arg);
                            }
                        }
                    }
                }
                for inst in &blk.insts {
                    if !inst.writes.iter().any(|&(_, w)| w == cur) {
                        continue;
                    }
                    let name = inst.name();
                    if matches!(
                        name,
                        "ds_read_b32" | "ds_read2_b32" | "ds_read2st64_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128"
                    ) {
                        return true;
                    }
                    if matches!(
                        name,
                        "v_mov_b32"
                            | "s_mov_b32"
                            | "v_cndmask_b32"
                            | "v_readfirstlane_b32"
                            | "v_readlane_b32"
                            | "s_cselect_b32"
                            | "s_cmov_b32"
                    ) {
                        match &inst.fields {
                            Fields::Valu(v) => {
                                let limit = if name == "v_cndmask_b32" { 2 } else { v.src.len() };
                                for op in v.src.iter().take(limit) {
                                    for r in operand_vals(inst, op) {
                                        if visited.insert(r) {
                                            queue.push(r);
                                        }
                                    }
                                }
                            }
                            Fields::Sop { src, .. } => {
                                for op in src {
                                    for r in operand_vals(inst, op) {
                                        if visited.insert(r) {
                                            queue.push(r);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        false
    }

    fn ref_lds(p: &Program, seeds: &[Value]) -> ScalarVotes {
        if !ref_reaches(p, seeds) {
            return ScalarVotes::default();
        }
        let mut votes = ScalarVotes::default();
        for blk in &p.blocks {
            for inst in &blk.insts {
                let Fields::Ds { data, .. } = &inst.fields else {
                    continue;
                };
                let name = inst.name();
                if name.starts_with("ds_read") || name.starts_with("ds_swizzle") || name.contains("permute") {
                    continue;
                }
                if let Some(ty) = classify_ds_data_op(name) {
                    votes.record(ty);
                } else if name.starts_with("ds_write") {
                    for op in data {
                        if let Some(vote) = classify_const_operand(op) {
                            votes.record_vote(vote);
                        } else {
                            let wvals = operand_vals(inst, op);
                            votes.merge(ref_defs(p, &wvals, false));
                        }
                    }
                }
            }
        }
        votes
    }

    fn assert_same(p: &Program, seeds: &[Value], why: &str) {
        let index = VoteIndex::build(p);
        for d16 in [false, true] {
            assert_eq!(
                key(uses_votes_scan(p, &index, seeds, d16)),
                key(ref_uses(p, seeds, d16)),
                "uses {why} d16={d16} seeds={seeds:?}"
            );
            assert_eq!(
                key(defs_votes_scan(p, &index, seeds, d16)),
                key(ref_defs(p, seeds, d16)),
                "defs {why} d16={d16} seeds={seeds:?}"
            );
        }
        assert_eq!(
            reaches_ds_read_scan(p, &index, seeds),
            ref_reaches(p, seeds),
            "reaches {why} seeds={seeds:?}"
        );
        let new_lds = if reaches_ds_read_scan(p, &index, seeds) {
            lds_store_votes_scan(p, |w| defs_votes_scan(p, &index, w, false))
        } else {
            ScalarVotes::default()
        };
        assert_eq!(key(new_lds), key(ref_lds(p, seeds)), "lds {why} seeds={seeds:?}");
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    fn random_inst(rng: &mut Rng, pool: u32) -> Inst {
        let (d, a, b, c) = (rng.below(pool), rng.below(pool), rng.below(pool), rng.below(pool));
        let mut inst = match rng.below(22) {
            0 | 1 => mov(d, a),
            2 => mov_neg(d, a),
            3 => mov_const(d, Operand::Literal(0x3f80_0000)),
            4 => mov_const(d, Operand::Const(130)),
            5 => s_mov(d, a),
            6 | 7 => cndmask(d, a, b, c),
            8 => add_f32(d, a),
            9 => add_u32(d, a),
            10 => and_mask(d, a),
            11 => lshr16(d, a),
            12 => cvt_i2f(d, a),
            13 => cvt_f2u(d, a),
            14 => ds_write(a, b),
            15 => ds_write16(a, b),
            16 => ds_add_f32(a, b),
            17 | 18 => ds_read(d, a),
            19 => ds_read_u16(d, a),
            20 => mov_const(d, Operand::Literal(0x0000_0001)),
            _ => mov(d, a),
        };
        if rng.below(5) == 0 {
            inst.reads.push((Reg::V(200), val(c)));
        }
        if rng.below(7) == 0 {
            inst.writes.push((Reg::V(201), val(b)));
        }
        inst
    }

    fn random_program(rng: &mut Rng) -> (Program, u32) {
        let pool = 8 + rng.below(110);
        let nblocks = 1 + rng.below(5);
        let mut blocks = Vec::new();
        for _ in 0..nblocks {
            let phis = (0..rng.below(6))
                .map(|_| {
                    let args: Vec<u32> = (0..1 + rng.below(4)).map(|_| rng.below(pool)).collect();
                    phi(rng.below(pool), &args)
                })
                .collect();
            let insts = (0..rng.below(40)).map(|_| random_inst(rng, pool)).collect();
            blocks.push(block(phis, insts));
        }
        (program(blocks), pool)
    }

    #[test]
    fn fuzz_new_scan_matches_reference() {
        let mut rng = Rng(0x5eed_1234_abcd_ef01);
        let (mut uses_hit, mut defs_hit, mut reach_hit, mut lds_hit) = (0, 0, 0, 0);
        for case in 0..400 {
            let (p, pool) = random_program(&mut rng);
            for _ in 0..12 {
                let n = 1 + rng.below(4);
                let seeds: Vec<Value> = (0..n).map(|_| val(rng.below(pool))).collect();
                assert_same(&p, &seeds, &format!("fuzz case {case}"));
                uses_hit += usize::from(ref_uses(&p, &seeds, false).resolve().is_some());
                defs_hit += usize::from(ref_defs(&p, &seeds, true).resolve().is_some());
                reach_hit += usize::from(ref_reaches(&p, &seeds));
                lds_hit += usize::from(ref_lds(&p, &seeds).resolve().is_some());
            }
            assert_same(&p, &[], "empty seeds");
        }
        let covered = uses_hit > 300 && defs_hit > 300 && reach_hit > 100 && lds_hit > 30;
        assert!(covered, "fuzz coverage {uses_hit} {defs_hit} {reach_hit} {lds_hit}");
    }

    #[test]
    fn long_mov_chain_truncates_at_cap_like_reference() {
        for len in [10u32, 60, 62, 63, 64, 65, 66, 100] {
            let mut insts: Vec<Inst> = (0..len).map(|i| mov(i + 1, i)).collect();
            insts.push(add_f32(len + 100, len));
            let p = program(vec![block(Vec::new(), insts)]);
            assert_same(&p, &[val(0)], &format!("chain len {len}"));
            let seen = key(ref_uses(&p, &[val(0)], false)).0;
            assert_eq!(seen, len < 63, "cap boundary for chain {len}");
        }
    }

    #[test]
    fn reversed_mov_chain_scans_in_block_order() {
        let mut insts: Vec<Inst> = (0..90).map(|i| mov(i + 1, i)).collect();
        insts.reverse();
        insts.push(cvt_i2f(500, 40));
        let p = program(vec![block(Vec::new(), insts)]);
        for seed in [0u32, 40, 70] {
            assert_same(&p, &[val(seed)], "reversed chain");
        }
    }

    #[test]
    fn wide_fanout_past_cap_keeps_original_order() {
        let mut insts: Vec<Inst> = (0..80).map(|i| mov(i + 1, 0)).collect();
        insts.push(add_f32(900, 79));
        insts.push(cvt_f2u(901, 80));
        let p = program(vec![block(Vec::new(), insts)]);
        assert_same(&p, &[val(0)], "fanout");
        assert_same(&p, &[val(80)], "fanout tail");
    }

    #[test]
    fn cap_hit_mid_queue_depends_on_event_order() {
        let mut insts = vec![mov(1, 0), mov(2, 0), mov(3, 0), add_f32(900, 3)];
        insts.extend((0..70).map(|i| mov(100 + i, 1)));
        let p = program(vec![block(Vec::new(), insts)]);
        assert_same(&p, &[val(0)], "cap mid queue");
        assert!(!ref_uses(&p, &[val(0)], false).f32, "the f32 use sits behind the cap");

        let phi_block = block(vec![phi(10, &[0]), phi(11, &[0]), phi(12, &[0])], vec![add_f32(901, 12)]);
        let fan = block(Vec::new(), (0..70).map(|i| mov(200 + i, 10)).collect());
        let p = program(vec![phi_block, fan]);
        assert_same(&p, &[val(0)], "cap mid phi queue");
        assert!(!ref_uses(&p, &[val(0)], false).f32, "the phi-stage f32 use sits behind the cap");
    }

    #[test]
    fn phi_chain_with_duplicate_args_matches_reference() {
        let blocks = vec![
            block(vec![phi(10, &[1, 1, 2, 1])], vec![add_f32(50, 10)]),
            block(vec![phi(11, &[10, 10]), phi(12, &[11, 2, 11])], vec![mov(13, 12), cvt_i2f(51, 13)]),
            block(vec![phi(14, &[12, 12, 12])], vec![and_mask(15, 14)]),
        ];
        let p = program(blocks);
        for seed in [1u32, 2, 10, 11, 12, 13, 14, 15] {
            assert_same(&p, &[val(seed)], "phi chain");
        }
        assert_same(&p, &[val(1), val(2)], "phi chain two seeds");
        let index = VoteIndex::build(&p);
        let evs: Vec<Value> = index
            .uses_of(val(1))
            .iter()
            .map(|e| match e {
                UseEv::Phi(v) => *v,
                UseEv::Inst(..) => unreachable!(),
            })
            .collect();
        assert_eq!(evs, vec![val(10)]);
    }

    #[test]
    fn phi_cycle_terminates_and_matches() {
        let blocks = vec![
            block(vec![phi(1, &[2, 0]), phi(2, &[1, 1])], vec![mov(3, 1), cvt_i2f(4, 3)]),
            block(vec![phi(5, &[2, 3])], vec![cndmask(6, 5, 1, 2), ds_write(6, 5)]),
        ];
        let p = program(blocks);
        for seed in 0..7u32 {
            assert_same(&p, &[val(seed)], "phi cycle");
        }
    }

    #[test]
    fn passthrough_and_d16_ops_match() {
        let insts = vec![
            mov(1, 0),
            mov_neg(2, 1),
            and_mask(3, 2),
            lshr16(4, 3),
            cndmask(5, 4, 1, 9),
            s_mov(6, 5),
            add_f32(7, 6),
            add_u32(8, 4),
        ];
        let p = program(vec![block(Vec::new(), insts)]);
        for seed in 0..10u32 {
            assert_same(&p, &[val(seed)], "passthrough");
        }
    }

    #[test]
    fn lds_write_read_pairs_match() {
        let insts = vec![
            mov_const(1, Operand::Literal(0x3f80_0000)),
            ds_write(20, 1),
            ds_read(2, 21),
            mov(3, 2),
            cvt_i2f(4, 3),
            ds_write16(22, 23),
            ds_add_f32(24, 25),
            ds_read_u16(5, 26),
            cvt_f2u(6, 5),
        ];
        let p = program(vec![block(Vec::new(), insts)]);
        for seed in [2u32, 3, 4, 5, 6, 1] {
            assert_same(&p, &[val(seed)], "lds");
        }
        let index = VoteIndex::build(&p);
        assert!(reaches_ds_read_scan(&p, &index, &[val(3)]));
        assert!(!reaches_ds_read_scan(&p, &index, &[val(1)]));
        let lds = lds_store_votes_scan(&p, |w| defs_votes_scan(&p, &index, w, false));
        assert!(lds.f32 && lds.u32);
    }

    #[test]
    fn index_events_are_ordered_and_distinct() {
        let mut dup_read = mov(2, 1);
        dup_read.reads.push((Reg::V(7), val(1)));
        dup_read.writes.push((Reg::V(8), val(2)));
        let blocks = vec![
            block(vec![phi(5, &[1, 1])], vec![dup_read, add_f32(3, 1)]),
            block(vec![phi(6, &[1])], vec![cvt_i2f(4, 1)]),
        ];
        let p = program(blocks);
        let index = VoteIndex::build(&p);
        let shape: Vec<(u8, u32, u32)> = index
            .uses_of(val(1))
            .iter()
            .map(|e| match *e {
                UseEv::Phi(v) => (0, v.0, 0),
                UseEv::Inst(b, i) => (1, b, i),
            })
            .collect();
        assert_eq!(shape, vec![(0, 5, 0), (1, 0, 0), (1, 0, 1), (0, 6, 0), (1, 1, 0)]);
        let defs: Vec<(u8, u32, u32)> = index
            .defs_of(val(2))
            .iter()
            .map(|e| match *e {
                DefEv::Phi(b, k) => (0, b, k),
                DefEv::Inst(b, i) => (1, b, i),
            })
            .collect();
        assert_eq!(defs, vec![(1, 0, 0)]);
        assert!(index.uses_of(val(999)).is_empty());
        assert!(index.defs_of(val(999)).is_empty());
    }

    #[test]
    fn cached_computes_once_and_allows_reentrancy() {
        let cell: RefCell<HashMap<u32, ScalarVotes>> = RefCell::new(HashMap::new());
        let mut calls = 0;
        let mut votes = ScalarVotes::default();
        votes.f32 = true;
        let first = cached(&cell, 1, || {
            calls += 1;
            let inner = cached(&cell, 2, ScalarVotes::default);
            assert!(!inner.f32);
            votes
        });
        let second = cached(&cell, 1, || {
            calls += 1;
            ScalarVotes::default()
        });
        assert_eq!(calls, 1);
        assert!(first.f32 && second.f32);
    }
}
