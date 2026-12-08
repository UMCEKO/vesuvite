use super::*;
use super::vote_index::{DefEv, UseEv, VoteIndex, cached, inst_at};
use crate::ir::Program;

pub(super) fn infer_values_from_uses_votes(ctx: &LowerCtx<'_>, seeds: &[Value], d16: bool) -> ScalarVotes {
    if seeds.is_empty() {
        return ScalarVotes::default();
    }
    let memo = &ctx.vote_memo;
    cached(&memo.uses, (seeds.to_vec(), d16), || {
        uses_votes_scan(ctx.p, memo.index(ctx.p), seeds, d16)
    })
}

pub(super) fn uses_votes_scan(p: &Program, index: &VoteIndex, seeds: &[Value], d16: bool) -> ScalarVotes {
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
        for ev in index.uses_of(cur) {
            let inst = match *ev {
                UseEv::Phi(v) => {
                    phi_seeds.push(v);
                    continue;
                }
                UseEv::Inst(b, i) => inst_at(p, b, i),
            };
            if !inst_uses_val_as_src(inst, cur) {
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
        for ev in index.uses_of(cur) {
            let inst = match *ev {
                UseEv::Phi(v) => {
                    if visited.insert(v) {
                        phi_queue.push(v);
                    }
                    continue;
                }
                UseEv::Inst(b, i) => inst_at(p, b, i),
            };
            if !inst_uses_val_as_src(inst, cur) {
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
    phi_votes.merge(direct_votes);
    phi_votes
}

pub(super) fn classify_const_operand(op: &Operand) -> Option<TypeVote> {
    match *op {
        Operand::Const(240..=248) => Some(TypeVote::Strong(ScalarTy::F32)),
        Operand::Const(129..=192) => Some(TypeVote::Strong(ScalarTy::U32)),
        Operand::Const(193..=208) => Some(TypeVote::Strong(ScalarTy::I32)),
        Operand::Literal(0) => None,
        Operand::Literal(0x8000_0000) => Some(TypeVote::WeakF32),
        Operand::Literal(bits) => {
            let exp = bits & 0x7F80_0000;
            if exp == 0 {
                Some(TypeVote::Strong(ScalarTy::U32))
            } else if exp != 0x7F80_0000 {
                let f = f32::from_bits(bits).abs();
                (1e-6..=1e6).contains(&f).then_some(TypeVote::WeakF32)
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn classify_def_inst(inst: &Inst) -> Option<TypeVote> {
    let name = inst.name();
    if matches!(
        name,
        "ds_read_u8"
            | "ds_read_u8_d16"
            | "ds_read_u8_d16_hi"
            | "ds_read_u16"
            | "ds_read_u16_d16"
            | "ds_read_u16_d16_hi"
    ) {
        return Some(TypeVote::Strong(ScalarTy::U32));
    }
    if matches!(
        name,
        "ds_read_i8"
            | "ds_read_i8_d16"
            | "ds_read_i8_d16_hi"
            | "ds_read_i16"
            | "ds_read_i16_d16"
            | "ds_read_i16_d16_hi"
    ) {
        return Some(TypeVote::Strong(ScalarTy::I32));
    }
    if name.starts_with("ds_")
        && name.contains("_rtn_")
        && let Some(ty) = classify_ds_data_op(name)
    {
        return Some(TypeVote::Strong(ty));
    }
    if is_float_sign_mask_op(inst) {
        return Some(TypeVote::WeakF32);
    }
    if matches!(
        name,
        "v_cvt_u32_f32" | "v_cvt_u32_f16" | "v_cvt_u32_f64" | "v_pack_b32_f16"
    ) {
        return Some(TypeVote::Strong(ScalarTy::U32));
    }
    if matches!(name, "v_cvt_i32_f32" | "v_cvt_i32_f16" | "v_cvt_i32_f64") {
        return Some(TypeVote::Strong(ScalarTy::I32));
    }
    if name.contains("_f32")
        || name.contains("_f16")
        || name.contains("_f64")
        || name.starts_with("v_interp_")
        || name.starts_with("v_fma_mix")
        || name.starts_with("image_sample")
        || name == "image_gather4_c_lz"
    {
        return Some(TypeVote::Strong(ScalarTy::F32));
    }
    if let Some(op_name) = name
        .strip_prefix("image_atomic_")
        .or_else(|| name.strip_prefix("buffer_atomic_"))
        .or_else(|| name.strip_prefix("global_atomic_"))
        && let Some(kind) = parse_atomic_suffix(op_name)
    {
        return Some(TypeVote::Strong(
            if matches!(kind, AtomicKind::SMin | AtomicKind::SMax) {
                ScalarTy::I32
            } else {
                ScalarTy::U32
            },
        ));
    }
    if matches!(
        name,
        "v_ashrrev_i32"
            | "v_bfe_i32"
            | "v_min_i32"
            | "v_max_i32"
            | "v_med3_i32"
            | "v_add_nc_i32"
            | "v_sub_nc_i32"
            | "v_subrev_nc_i32"
            | "v_mul_i32_i24"
            | "v_mad_i32_i24"
            | "v_absdiff_i32"
            | "v_ffbh_i32"
            | "s_ashr_i32"
            | "s_bfe_i32"
            | "s_min_i32"
            | "s_max_i32"
            | "s_sext_i32_i8"
            | "s_sext_i32_i16"
    ) {
        return Some(TypeVote::Strong(ScalarTy::I32));
    }
    if name.contains("_u32")
        || name.contains("_u24")
        || name.contains("_u16")
        || matches!(
            name,
            "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_and_or_b32"
                | "v_or3_b32"
                | "v_lshl_or_b32"
                | "v_lshrrev_b32"
                | "v_lshlrev_b32"
                | "v_bfi_b32"
                | "v_alignbit_b32"
                | "v_perm_b32"
                | "v_ffbl_b32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_lshr_b32"
                | "s_lshl_b32"
                | "s_mul_i32"
        )
    {
        return Some(TypeVote::Strong(ScalarTy::U32));
    }
    None
}

pub(super) fn infer_values_from_defs_votes(ctx: &LowerCtx<'_>, seeds: &[Value], d16: bool) -> ScalarVotes {
    if seeds.is_empty() {
        return ScalarVotes::default();
    }
    let memo = &ctx.vote_memo;
    cached(&memo.defs, (seeds.to_vec(), d16), || {
        defs_votes_scan(ctx.p, memo.index(ctx.p), seeds, d16)
    })
}

pub(super) fn defs_votes_scan(p: &Program, index: &VoteIndex, seeds: &[Value], d16: bool) -> ScalarVotes {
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
        for ev in index.defs_of(cur) {
            let inst = match *ev {
                DefEv::Phi(b, k) => {
                    for &arg in &p.blocks[b as usize].phis[k as usize].args {
                        if visited.insert(arg) {
                            queue.push(arg);
                        }
                    }
                    continue;
                }
                DefEv::Inst(b, i) => inst_at(p, b, i),
            };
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
                "v_readfirstlane_b32"
                    | "v_readlane_b32"
                    | "s_cselect_b32"
                    | "s_cmov_b32"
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
    votes
}

pub(super) fn def_reaches_untyped_ds_read(ctx: &LowerCtx<'_>, seeds: &[Value]) -> bool {
    reaches_ds_read_scan(ctx.p, ctx.vote_memo.index(ctx.p), seeds)
}

pub(super) fn reaches_ds_read_scan(p: &Program, index: &VoteIndex, seeds: &[Value]) -> bool {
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
        for ev in index.defs_of(cur) {
            let inst = match *ev {
                DefEv::Phi(b, k) => {
                    for &arg in &p.blocks[b as usize].phis[k as usize].args {
                        if visited.insert(arg) {
                            queue.push(arg);
                        }
                    }
                    continue;
                }
                DefEv::Inst(b, i) => inst_at(p, b, i),
            };
            let name = inst.name();
            if matches!(
                name,
                "ds_read_b32"
                    | "ds_read2_b32"
                    | "ds_read2st64_b32"
                    | "ds_read_b64"
                    | "ds_read_b96"
                    | "ds_read_b128"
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
    false
}

pub(super) fn infer_lds_read_store_votes(ctx: &LowerCtx<'_>, seeds: &[Value]) -> ScalarVotes {
    if !def_reaches_untyped_ds_read(ctx, seeds) {
        return ScalarVotes::default();
    }
    *ctx.vote_memo
        .lds_store_votes
        .get_or_init(|| lds_store_votes_scan(ctx.p, |wvals| infer_values_from_defs_votes(ctx, wvals, false)))
}

pub(super) fn lds_store_votes_scan(p: &Program, mut defs: impl FnMut(&[Value]) -> ScalarVotes) -> ScalarVotes {
    let mut votes = ScalarVotes::default();
    for blk in &p.blocks {
        for inst in &blk.insts {
            let Fields::Ds { data, .. } = &inst.fields else {
                continue;
            };
            let name = inst.name();
            if name.starts_with("ds_read")
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
            {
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
                        votes.merge(defs(&wvals));
                    }
                }
            }
        }
    }
    votes
}
