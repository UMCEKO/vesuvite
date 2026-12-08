use super::*;
use super::vote_index::cached;

impl ScalarVotes {
    pub(super) fn record(&mut self, ty: ScalarTy) {
        match ty {
            ScalarTy::F32 => self.f32 = true,
            ScalarTy::I32 => self.i32 = true,
            ScalarTy::U32 => self.u32 = true,
            _ => {}
        }
    }

    pub(super) fn record_vote(&mut self, vote: TypeVote) {
        match vote {
            TypeVote::Strong(ty) => self.record(ty),
            TypeVote::WeakF32 => self.weak_f32 = true,
        }
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.f32 |= other.f32;
        self.u32 |= other.u32;
        self.i32 |= other.i32;
        self.weak_f32 |= other.weak_f32;
    }

    pub(super) fn resolve_strong(self) -> Option<ScalarTy> {
        if self.f32 {
            Some(ScalarTy::F32)
        } else if self.i32 {
            Some(ScalarTy::I32)
        } else if self.u32 {
            Some(ScalarTy::U32)
        } else {
            None
        }
    }

    pub(super) fn resolve(self) -> Option<ScalarTy> {
        self.resolve_strong()
            .or_else(|| self.weak_f32.then_some(ScalarTy::F32))
    }
}

pub(super) fn infer_source_atomic_ty(ctx: &LowerCtx<'_>, src: &Source) -> Option<ScalarTy> {
    let key = std::ptr::from_ref(src) as usize;
    cached(&ctx.vote_memo.src_atomic, key, || source_atomic_votes(ctx, src)).resolve_strong()
}

fn source_atomic_votes(ctx: &LowerCtx<'_>, src: &Source) -> ScalarVotes {
    let mut votes = ScalarVotes::default();
    for (&(site, is_sampler), &other_src) in &ctx.descriptors {
        if is_sampler || other_src != src {
            continue;
        }
        let Some(other) = ctx.p.blocks.get(site.0).and_then(|b| b.insts.get(site.1)) else {
            continue;
        };
        if let Some(op_name) = other.name().strip_prefix("image_atomic_")
            && let Some(kind) = parse_atomic_suffix(op_name)
        {
            votes.record(if matches!(kind, AtomicKind::SMin | AtomicKind::SMax) {
                ScalarTy::I32
            } else {
                ScalarTy::U32
            });
        }
    }
    votes
}

pub(super) fn infer_image_load_ty(
    ctx: &LowerCtx<'_>,
    inst: &Inst,
    src: &Source,
    data: &Operand,
    dmask: u8,
    d16: bool,
) -> ScalarTy {
    if let Some(ty) = infer_source_atomic_ty(ctx, src) {
        return ty;
    }
    let vals = image_load_written_vals(inst, data, dmask, d16);
    let use_votes = infer_values_from_uses_votes(ctx, &vals, d16);
    if let Some(ty) = use_votes.resolve_strong() {
        return ty;
    }
    let src_votes = infer_source_image_votes(ctx, src);
    if let Some(ty) = src_votes.resolve_strong() {
        return ty;
    }
    use_votes
        .resolve()
        .or_else(|| src_votes.resolve())
        .unwrap_or(ScalarTy::F32)
}

pub(super) fn infer_store_vals_votes(ctx: &LowerCtx<'_>, vals: &[Value], d16: bool) -> ScalarVotes {
    let def_votes = infer_values_from_defs_votes(ctx, vals, d16);
    if def_votes.resolve_strong().is_some() {
        return def_votes;
    }
    let mut use_votes = infer_values_from_uses_votes(ctx, vals, d16);
    use_votes.merge(def_votes);
    use_votes
}

pub(super) fn infer_image_store_ty(
    ctx: &LowerCtx<'_>,
    inst: &Inst,
    src: &Source,
    data: &Operand,
    d16: bool,
) -> ScalarTy {
    if let Some(ty) = infer_source_atomic_ty(ctx, src) {
        return ty;
    }
    let vals = image_store_read_vals(inst, data, d16);
    let val_votes = infer_store_vals_votes(ctx, &vals, d16);
    if let Some(ty) = val_votes.resolve_strong() {
        return ty;
    }
    let src_votes = infer_source_image_votes(ctx, src);
    if let Some(ty) = src_votes.resolve_strong() {
        return ty;
    }
    let lds_votes = infer_lds_read_store_votes(ctx, &vals);
    if let Some(ty) = lds_votes.resolve_strong() {
        return ty;
    }
    val_votes
        .resolve()
        .or_else(|| src_votes.resolve())
        .or_else(|| lds_votes.resolve())
        .unwrap_or(ScalarTy::F32)
}

pub(super) fn image_load_written_vals(inst: &Inst, data: &Operand, dmask: u8, d16: bool) -> Vec<Value> {
    let Operand::Vector { reg, .. } = *data else {
        return Vec::new();
    };
    let chans = dmask.count_ones() as u8;
    let regs = if d16 { chans.div_ceil(2) } else { chans };
    (0..regs)
        .filter_map(|k| inst.write(Reg::V(reg + k)))
        .collect()
}

pub(super) fn image_store_read_vals(inst: &Inst, data: &Operand, d16: bool) -> Vec<Value> {
    let Operand::Vector { reg, .. } = *data else {
        return Vec::new();
    };
    let regs = if d16 { 2u8 } else { 4u8 };
    (0..regs)
        .filter_map(|k| inst.read(Reg::V(reg + k)))
        .collect()
}

pub(super) fn infer_source_image_votes(ctx: &LowerCtx<'_>, src: &Source) -> ScalarVotes {
    let key = std::ptr::from_ref(src) as usize;
    cached(&ctx.vote_memo.src_image, key, || source_image_votes(ctx, src))
}

fn source_image_votes(ctx: &LowerCtx<'_>, src: &Source) -> ScalarVotes {
    let mut votes = ScalarVotes::default();
    for (&(site, is_sampler), &other_src) in &ctx.descriptors {
        if is_sampler || other_src != src {
            continue;
        }
        let Some(blk) = ctx.p.blocks.get(site.0) else {
            continue;
        };
        let Some(other) = blk.insts.get(site.1) else {
            continue;
        };
        let name = other.name();
        if let Some(op_name) = name.strip_prefix("image_atomic_")
            && let Some(kind) = parse_atomic_suffix(op_name)
        {
            if matches!(kind, AtomicKind::SMin | AtomicKind::SMax) {
                votes.record(ScalarTy::I32);
            } else {
                votes.record(ScalarTy::U32);
            }
            continue;
        }
        if name.starts_with("image_sample")
            || matches!(name, "image_gather4_c_lz" | "image_get_lod")
        {
            votes.record(ScalarTy::F32);
            continue;
        }
        if let Fields::Buffer {
            data: Some(data), ..
        } = &other.fields
        {
            let d16 = name.contains("_format_d16_");
            let plain = name.replace("_format_d16_", "_format_");
            if let Some(suf) = plain.strip_prefix("buffer_load_format_") {
                let dmask = match suf {
                    "x" => 0x1,
                    "xy" => 0x3,
                    "xyz" => 0x7,
                    "xyzw" => 0xF,
                    _ => continue,
                };
                let vals = image_load_written_vals(other, data, dmask, d16);
                votes.merge(infer_values_from_uses_votes(ctx, &vals, d16));
            } else if plain.starts_with("buffer_store_format_") {
                let vals = image_store_read_vals(other, data, d16);
                votes.merge(infer_store_vals_votes(ctx, &vals, d16));
            }
            continue;
        }
        let Fields::Image {
            data, dmask, d16, ..
        } = &other.fields
        else {
            continue;
        };
        let dmask = if *dmask == 0 { 1u8 } else { *dmask };
        if name == "image_store" {
            let vals = image_store_read_vals(other, data, *d16);
            votes.merge(infer_store_vals_votes(ctx, &vals, *d16));
        } else if matches!(name, "image_load" | "image_load_mip") {
            let vals = image_load_written_vals(other, data, dmask, *d16);
            votes.merge(infer_values_from_uses_votes(ctx, &vals, *d16));
        } else if name.starts_with("image_gather4") {
            let vals = image_load_written_vals(other, data, 0xF, *d16);
            votes.merge(infer_values_from_uses_votes(ctx, &vals, *d16));
        }
    }
    votes
}

pub(super) fn is_float_sign_mask_op(inst: &Inst) -> bool {
    let name = inst.name();
    if !matches!(name, "v_and_b32" | "v_xor_b32") {
        return false;
    }
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    v.src.iter().any(|op| match *op {
        Operand::Literal(b) => b == 0x7FFF_FFFF || b == 0x8000_0000 || b == 0x7F80_0000,
        _ => false,
    })
}

pub(super) fn operand_vals(inst: &Inst, op: &Operand) -> Vec<Value> {
    match *op {
        Operand::Vector { reg, dwords } => (0..dwords)
            .filter_map(|k| inst.read(Reg::V(reg + k)))
            .collect(),
        Operand::Scalar { code, dwords } => (0..dwords)
            .filter_map(|k| inst.read(Reg::S(code + k)))
            .collect(),
        _ => Vec::new(),
    }
}

pub(super) fn is_passthrough_use(inst: &Inst, val: Value, d16: bool) -> bool {
    let name = inst.name();
    if name == "v_mov_b32" {
        return match &inst.fields {
            Fields::Valu(v) => v.neg == 0 && v.abs == 0 && v.omod == 0,
            _ => true,
        };
    }
    if matches!(
        name,
        "v_readfirstlane_b32"
            | "v_readlane_b32"
            | "v_writelane_b32"
            | "s_mov_b32"
            | "s_cselect_b32"
            | "s_cmov_b32"
            | "ds_swizzle_b32"
            | "ds_bpermute_b32"
            | "ds_permute_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
    ) {
        return true;
    }
    if name == "v_cndmask_b32" {
        if let Fields::Valu(v) = &inst.fields {
            return v.neg == 0
                && v.abs == 0
                && v.omod == 0
                && v.src
                    .iter()
                    .take(2)
                    .any(|o| operand_vals(inst, o).contains(&val));
        }
    }
    if d16 && matches!(name, "v_lshrrev_b32" | "v_and_b32") {
        if let Fields::Valu(v) = &inst.fields {
            return v.src.iter().any(|o| {
                matches!(
                    *o,
                    Operand::Const(144) | Operand::Literal(16) | Operand::Literal(0xFFFF)
                )
            });
        }
    }
    false
}

pub(super) fn classify_ds_data_op(name: &str) -> Option<ScalarTy> {
    if matches!(
        name,
        "ds_or_b32"
            | "ds_and_b32"
            | "ds_xor_b32"
            | "ds_add_u32"
            | "ds_sub_u32"
            | "ds_rsub_u32"
            | "ds_inc_u32"
            | "ds_dec_u32"
            | "ds_min_u32"
            | "ds_max_u32"
            | "ds_cmpswap_b32"
            | "ds_mskor_b32"
            | "ds_or_rtn_b32"
            | "ds_and_rtn_b32"
            | "ds_xor_rtn_b32"
            | "ds_add_rtn_u32"
            | "ds_sub_rtn_u32"
            | "ds_rsub_rtn_u32"
            | "ds_inc_rtn_u32"
            | "ds_dec_rtn_u32"
            | "ds_min_rtn_u32"
            | "ds_max_rtn_u32"
            | "ds_cmpswap_rtn_b32"
            | "ds_mskor_rtn_b32"
            | "ds_write_b8"
            | "ds_write_b8_d16_hi"
            | "ds_write_b16"
            | "ds_write_b16_d16_hi"
            | "ds_or_b64"
            | "ds_and_b64"
            | "ds_xor_b64"
            | "ds_add_u64"
            | "ds_sub_u64"
            | "ds_rsub_u64"
            | "ds_inc_u64"
            | "ds_dec_u64"
            | "ds_min_u64"
            | "ds_max_u64"
            | "ds_cmpswap_b64"
            | "ds_mskor_b64"
            | "ds_or_rtn_b64"
            | "ds_and_rtn_b64"
            | "ds_xor_rtn_b64"
            | "ds_add_rtn_u64"
            | "ds_min_rtn_u64"
            | "ds_max_rtn_u64"
    ) {
        return Some(ScalarTy::U32);
    }
    if matches!(
        name,
        "ds_min_i32"
            | "ds_max_i32"
            | "ds_min_rtn_i32"
            | "ds_max_rtn_i32"
            | "ds_min_i64"
            | "ds_max_i64"
            | "ds_min_rtn_i64"
            | "ds_max_rtn_i64"
    ) {
        return Some(ScalarTy::I32);
    }
    if matches!(
        name,
        "ds_add_f32"
            | "ds_min_f32"
            | "ds_max_f32"
            | "ds_add_rtn_f32"
            | "ds_min_rtn_f32"
            | "ds_max_rtn_f32"
            | "ds_cmpswap_f32"
            | "ds_cmpswap_rtn_f32"
    ) {
        return Some(ScalarTy::F32);
    }
    None
}

pub(super) fn classify_use_inst(inst: &Inst, val: Value) -> Option<TypeVote> {
    let name = inst.name();
    if let Fields::Ds { addr, data, .. } = &inst.fields {
        if data.iter().any(|o| operand_vals(inst, o).contains(&val))
            && let Some(ty) = classify_ds_data_op(name)
        {
            return Some(TypeVote::Strong(ty));
        }
        if addr
            .as_ref()
            .is_some_and(|o| operand_vals(inst, o).contains(&val))
        {
            return Some(TypeVote::Strong(ScalarTy::U32));
        }
        return None;
    }
    if is_float_sign_mask_op(inst) {
        return Some(TypeVote::WeakF32);
    }
    if matches!(name, "v_mov_b32" | "v_cndmask_b32")
        && let Fields::Valu(v) = &inst.fields
        && (v.neg != 0 || v.abs != 0 || v.omod != 0)
    {
        return Some(TypeVote::Strong(ScalarTy::F32));
    }
    if matches!(
        name,
        "v_cvt_f32_u32"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
            | "v_cvt_f16_u16"
            | "v_cvt_f64_u32"
    ) {
        return Some(TypeVote::Strong(ScalarTy::U32));
    }
    if matches!(name, "v_cvt_f32_i32" | "v_cvt_f16_i16" | "v_cvt_f64_i32") {
        return Some(TypeVote::Strong(ScalarTy::I32));
    }
    if name.contains("_f32")
        || name.contains("_f16")
        || name.contains("_f64")
        || name.starts_with("v_fma_mix")
    {
        return Some(TypeVote::Strong(ScalarTy::F32));
    }
    if matches!(
        name,
        "v_ashrrev_i32"
            | "v_bfe_i32"
            | "v_min_i32"
            | "v_max_i32"
            | "v_med3_i32"
            | "v_mul_i32_i24"
            | "v_mad_i32_i24"
            | "v_add_nc_i32"
            | "v_sub_nc_i32"
            | "v_subrev_nc_i32"
            | "v_absdiff_i32"
            | "v_ffbh_i32"
            | "v_cmp_lt_i32"
            | "v_cmp_le_i32"
            | "v_cmp_gt_i32"
            | "v_cmp_ge_i32"
            | "v_cmpx_lt_i32"
            | "v_cmpx_le_i32"
            | "v_cmpx_gt_i32"
            | "v_cmpx_ge_i32"
            | "s_ashr_i32"
            | "s_bfe_i32"
            | "s_min_i32"
            | "s_max_i32"
            | "s_cmp_lt_i32"
            | "s_cmp_le_i32"
            | "s_cmp_gt_i32"
            | "s_cmp_ge_i32"
            | "s_add_i32"
            | "s_sub_i32"
            | "s_abs_i32"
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
                | "v_not_b32"
                | "v_and_or_b32"
                | "v_or3_b32"
                | "v_lshl_or_b32"
                | "v_lshrrev_b32"
                | "v_lshlrev_b32"
                | "v_bfi_b32"
                | "v_bfrev_b32"
                | "v_alignbit_b32"
                | "v_perm_b32"
                | "v_ffbl_b32"
                | "v_cmp_eq_i32"
                | "v_cmp_ne_i32"
                | "v_cmp_lg_i32"
                | "v_cmpx_eq_i32"
                | "v_cmpx_ne_i32"
                | "v_cmpx_lg_i32"
                | "s_cmp_eq_i32"
                | "s_cmp_lg_i32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_not_b32"
                | "s_lshr_b32"
                | "s_lshl_b32"
                | "s_mul_i32"
        )
    {
        return Some(TypeVote::Strong(ScalarTy::U32));
    }
    match &inst.fields {
        Fields::Image { addr, .. } if addr.iter().any(|o| operand_vals(inst, o).contains(&val)) => {
            if name.starts_with("image_sample") || name.starts_with("image_gather") {
                Some(TypeVote::Strong(ScalarTy::F32))
            } else {
                Some(TypeVote::Strong(ScalarTy::U32))
            }
        }
        Fields::Buffer { addr, .. } if operand_vals(inst, addr).contains(&val) => {
            Some(TypeVote::Strong(ScalarTy::U32))
        }
        Fields::Flat { addr, .. }
            if addr
                .as_ref()
                .is_some_and(|o| operand_vals(inst, o).contains(&val)) =>
        {
            Some(TypeVote::Strong(ScalarTy::U32))
        }
        _ => None,
    }
}

pub(super) fn inst_uses_val_as_src(inst: &Inst, val: Value) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            if v.src.iter().any(|o| operand_vals(inst, o).contains(&val)) {
                return true;
            }
            let dst_is_input = matches!(
                name,
                "v_mac_f32"
                    | "v_fmac_f32"
                    | "v_fmac_f16"
                    | "v_mac_legacy_f32"
                    | "v_fmac_legacy_f32"
                    | "v_writelane_b32"
            ) || name.starts_with("v_dot");
            dst_is_input && v.dst.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val))
        }
        Fields::Sop { src, .. } => src.iter().any(|o| operand_vals(inst, o).contains(&val)),
        Fields::Vintrp { src, .. } => operand_vals(inst, src).contains(&val),
        Fields::Ds { addr, data, .. } => {
            addr.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val))
                || data.iter().any(|o| operand_vals(inst, o).contains(&val))
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            ..
        } => {
            ((*offen || *idxen) && operand_vals(inst, addr).contains(&val))
                || operand_vals(inst, rsrc).contains(&val)
                || operand_vals(inst, soffset).contains(&val)
                || ((name.starts_with("buffer_store_") || name.starts_with("buffer_atomic_"))
                    && data.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val)))
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            addr.iter().any(|o| operand_vals(inst, o).contains(&val))
                || operand_vals(inst, rsrc).contains(&val)
                || sampler.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val))
                || ((name.starts_with("image_store") || name.starts_with("image_atomic_"))
                    && operand_vals(inst, data).contains(&val))
        }
        Fields::Flat {
            addr, data, saddr, ..
        } => {
            addr.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val))
                || data.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val))
                || saddr.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val))
        }
        Fields::Exp { src, .. } => src
            .iter()
            .flatten()
            .any(|o| operand_vals(inst, o).contains(&val)),
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => {
            operand_vals(inst, base).contains(&val)
                || operand_vals(inst, soffset).contains(&val)
                || (name.contains("_store_")
                    && data.as_ref().is_some_and(|o| operand_vals(inst, o).contains(&val)))
        }
        _ => true,
    }
}
