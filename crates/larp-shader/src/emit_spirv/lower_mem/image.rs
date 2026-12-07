use super::*;

pub(super) fn read_only_as_halves(ctx: &LowerCtx<'_>, value: Value) -> bool {
    let p = ctx.p;
    let mut used = false;
    let mut seen = HashSet::from([value]);
    let mut todo = vec![value];
    while let Some(v) = todo.pop() {
        for b in &p.blocks {
            for phi in b.phis.iter().filter(|phi| phi.args.contains(&v)) {
                if seen.insert(phi.value) {
                    todo.push(phi.value);
                }
            }
            for i in &b.insts {
                if !i.reads.iter().any(|r| r.1 == v) {
                    continue;
                }
                let operands = operand_reads(p, i);
                let regs: Vec<Reg> = i
                    .reads
                    .iter()
                    .filter(|r| r.1 == v && operands.contains(&r.0))
                    .map(|r| r.0)
                    .collect();
                if regs.is_empty() {
                    continue;
                }
                used = true;
                let Fields::Valu(val) = &i.fields else {
                    return false;
                };
                match i.name() {
                    "v_cvt_f32_f16" => {}
                    "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                        let whole = val.src.iter().enumerate().any(|(k, opnd)| {
                            matches!(*opnd, Operand::Vector { reg, .. } if regs.contains(&Reg::V(reg)))
                                && (val.opsel_hi >> k) & 1 == 0
                        });
                        if whole {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    used
}

pub(super) fn moves_halves(ctx: &LowerCtx<'_>, inst: &Inst) -> bool {
    let name = inst.name();
    if name.starts_with("buffer_") && name.contains("_format_d16_") {
        return true;
    }
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, .. }),
        ..
    } = inst.fields
    else {
        return false;
    };
    let count = match name.strip_prefix("buffer_load_format_") {
        Some("x") => 1u8,
        Some("xy") => 2,
        Some("xyz") => 3,
        Some("xyzw") => 4,
        _ => return false,
    };
    (0..count).all(|k| {
        inst.write(Reg::V(reg + k))
            .is_some_and(|v| read_only_as_halves(ctx, v))
    })
}

pub(super) fn half_place(ctx: &LowerCtx<'_>, src: &Source, inst: &Inst) -> Option<(u8, u32)> {
    let place = table_place(ctx, src)?;
    if !moves_halves(ctx, inst) {
        return None;
    }
    for d in &ctx.res.descriptors {
        if d.role == Role::Sampler {
            continue;
        }
        let d_inst = ctx
            .p
            .blocks
            .get(d.site.0)
            .and_then(|b| b.insts.get(d.site.1));
        let half = matches!(d.source, Source::Loaded { .. })
            && d_inst.is_some_and(|i| moves_halves(ctx, i));
        for leaf in d.source.leaves() {
            let Source::Loaded { load, .. } = leaf else {
                continue;
            };
            let Some(a) = ctx.scalar.get(load) else {
                continue;
            };
            if a.dynamic.is_some() {
                if let Some(rp) = ctx.native.layout.get(a.param)
                    && rp.root == RootType::Table
                    && rp.slot == place.0
                {
                    return None;
                }
            } else if table_place(ctx, leaf) == Some(place) && !half {
                return None;
            }
        }
    }
    Some(place)
}

pub(super) fn read_addr_u32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    regs: &[u8],
    idx: usize,
) -> Result<SpvId, Why> {
    let r = *regs.get(idx).ok_or("an image address")?;
    vreg_u32(ctx, inst, r)
}

pub(super) fn read_addr_packed(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    regs: &[u8],
    base: usize,
    k: usize,
    a16: bool,
) -> Result<SpvId, Why> {
    let x = read_addr_u32(ctx, inst, regs, base + if a16 { k / 2 } else { k })?;
    if !a16 {
        return Ok(x);
    }
    let sh = ctx.b.const_u32(16 * (k as u32 % 2));
    let shifted = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, x, sh);
    Ok(emit_u32_bin_c(ctx, op::BITWISE_AND, shifted, 0xFFFF))
}

pub(super) fn read_addr_coords_u32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    regs: &[u8],
    coords: usize,
    a16: bool,
) -> Result<Vec<SpvId>, Why> {
    (0..coords)
        .map(|k| read_addr_packed(ctx, inst, regs, 0, k, a16))
        .collect()
}

pub(super) fn build_int_coord(ctx: &mut LowerCtx<'_>, coords: &[SpvId]) -> SpvId {
    let icoords: Vec<SpvId> = coords.iter().map(|&c| ctx.as_i32(c)).collect();
    if icoords.len() == 1 {
        icoords[0]
    } else {
        let vec_ty = ctx.b.ty_vec(ScalarTy::I32, icoords.len() as u8);
        ctx.b
            .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, &icoords)
    }
}

pub(super) fn build_float_coord(ctx: &mut LowerCtx<'_>, coords: &[SpvId]) -> SpvId {
    if coords.len() == 1 {
        coords[0]
    } else {
        let vec_ty = ctx.b.ty_vec(ScalarTy::F32, coords.len() as u8);
        ctx.b
            .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, coords)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_image_atomic(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    slot: SpvId,
    non_uniform: bool,
    spv_dim: u32,
    arrayed: bool,
    coord_vec: SpvId,
    kind: AtomicKind,
    wide: bool,
    glc: bool,
    dst_reg: u8,
    vals: &[SpvId],
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let signed = !wide && matches!(kind, AtomicKind::SMin | AtomicKind::SMax);
    let (scalar, fmt) = if wide {
        ctx.b.require_cap(cap::INT64);
        ctx.b.require_cap(cap::INT64_ATOMICS);
        ctx.b.require_cap(cap::INT64_IMAGE_EXT);
        (ScalarTy::U64, img_fmt::R64UI)
    } else if signed {
        (ScalarTy::I32, img_fmt::R32I)
    } else {
        (ScalarTy::U32, img_fmt::R32UI)
    };
    let img_key = ImageKey {
        sampled_ty: scalar,
        dim: spv_dim,
        depth: 0,
        arrayed,
        ms: false,
        sampled: 2,
        format: fmt,
    };
    let compare = matches!(kind, AtomicKind::CmpSwap);
    let elem_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let texel_ptr_ty = ctx.b.ty_ptr(STORAGE_IMAGE_CLASS, elem_ty);
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    let sample0 = ctx.b.const_u32(0);
    let pre_blk = ctx.cur;
    let old_lo = if glc {
        inst.read(Reg::V(dst_reg))
            .and_then(|v| ctx.u32_of(v).ok())
            .unwrap_or_else(|| ctx.b.const_u32(0))
    } else {
        ctx.b.const_u32(0)
    };
    let old_hi = if glc && wide {
        inst.read(Reg::V(dst_reg + 1))
            .and_then(|v| ctx.u32_of(v).ok())
            .unwrap_or_else(|| ctx.b.const_u32(0))
    } else {
        ctx.b.const_u32(0)
    };
    let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
    let rov = begin_rov(ctx, true);
    let img_ptr = set0_image_ptr(ctx, BIND_STORAGE_IMAGE, img_key, slot, non_uniform);
    let texel_ptr = ctx.b.emit_res(
        ctx.cur,
        op::IMAGE_TEXEL_POINTER,
        texel_ptr_ty,
        &[img_ptr, coord_vec, sample0],
    );
    if non_uniform {
        decorate_non_uniform(ctx, texel_ptr);
    }
    let (r_lo, r_hi) = if wide {
        let v = join_u64(ctx, vals[0], vals[1]);
        let cmp = compare.then(|| join_u64(ctx, vals[2], vals[3]));
        let r64 = emit_atomic_op(ctx, texel_ptr, elem_ty, dev, sem, kind, v, cmp);
        split_u64(ctx, r64)
    } else if signed {
        let v = ctx.as_i32(vals[0]);
        let r = emit_atomic_op(ctx, texel_ptr, elem_ty, dev, sem, kind, v, None);
        (ctx.as_u32(r), ctx.b.const_u32(0))
    } else {
        let cmp = compare.then(|| vals[1]);
        let r = emit_atomic_op(ctx, texel_ptr, elem_ty, dev, sem, kind, vals[0], cmp);
        (r, ctx.b.const_u32(0))
    };
    end_rov(ctx, rov);
    let then_end = ctx.cur;
    let (out_lo, out_hi) = if let Some((_, merge)) = guarded_blk {
        ctx.end_guarded(merge);
        let u32_ty = ctx.b.ty_u32();
        let p_lo = ctx.b.emit_phi(merge, u32_ty);
        ctx.b
            .set_phi_operands(merge, p_lo, &[(r_lo, then_end), (old_lo, pre_blk)]);
        let p_hi = if wide {
            let p = ctx.b.emit_phi(merge, u32_ty);
            ctx.b
                .set_phi_operands(merge, p, &[(r_hi, then_end), (old_hi, pre_blk)]);
            p
        } else {
            r_hi
        };
        (p_lo, p_hi)
    } else {
        (r_lo, r_hi)
    };
    if glc {
        ctx.write(inst, Reg::V(dst_reg), SVal::U32(out_lo));
        if wide {
            ctx.write(inst, Reg::V(dst_reg + 1), SVal::U32(out_hi));
        }
    }
    Ok(())
}

pub(super) fn query_image_dims(
    ctx: &mut LowerCtx<'_>,
    img: SpvId,
    spv_dim: u32,
    arrayed: bool,
    uav: bool,
    mip: Option<SpvId>,
) -> [SpvId; 4] {
    ctx.b.require_cap(cap::IMAGE_QUERY);
    let u32_ty = ctx.b.ty_u32();
    let one = ctx.b.const_u32(1);
    let comps: u8 = match (spv_dim, arrayed) {
        (dim::DIM_1D, false) => 1,
        (dim::DIM_1D, true) | (dim::DIM_2D, false) | (dim::CUBE, false) => 2,
        _ => 3,
    };
    let size_ty = if comps == 1 {
        u32_ty
    } else {
        ctx.b.ty_vec(ScalarTy::U32, comps)
    };
    let sz = if uav {
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_QUERY_SIZE, size_ty, &[img])
    } else {
        let lod = mip.unwrap_or_else(|| ctx.b.const_u32(0));
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_QUERY_SIZE_LOD, size_ty, &[img, lod])
    };
    let ext = |ctx: &mut LowerCtx<'_>, idx: u32| {
        if comps == 1 {
            sz
        } else {
            ctx.b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, u32_ty, &[sz, idx])
        }
    };
    let w = ext(ctx, 0);
    let (h, d) = match (spv_dim, arrayed) {
        (dim::DIM_1D, false) => (one, one),
        (dim::DIM_1D, true) => (ext(ctx, 1), one),
        (dim::DIM_2D, false) | (dim::CUBE, false) => (ext(ctx, 1), one),
        _ => (ext(ctx, 1), ext(ctx, 2)),
    };
    let levels = if uav {
        one
    } else {
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_QUERY_LEVELS, u32_ty, &[img])
    };
    [w, h, d, levels]
}

pub(super) fn load_sampler(ctx: &mut LowerCtx<'_>, src: &Source, is_cmp: bool) -> Result<(SpvId, bool), Why> {
    let samp_ty = ctx.b.ty(TypeKey::Sampler);
    if let Source::Constant(words) = src {
        let w: [u32; 4] = words
            .get(..4)
            .and_then(|s| s.try_into().ok())
            .ok_or("a sampler constant")?;
        let idx = ctx.add_sampler(w, is_cmp);
        let var = ctx.static_sampler_var(idx);
        let val = ctx.b.emit_res(ctx.cur, op::LOAD, samp_ty, &[var]);
        return Ok((val, false));
    }
    let (slot, non_uniform) = resolve_slot(ctx, src, true, false)?;
    let var = ctx.set0_var(BIND_SAMPLER_HEAP, samp_ty, storage::UNIFORM_CONSTANT, false);
    let idx = prepare_set0_index(ctx, BIND_SAMPLER_HEAP, slot, non_uniform);
    let ptr_ty = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, samp_ty);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, ptr);
    }
    let val = ctx.b.emit_res(ctx.cur, op::LOAD, samp_ty, &[ptr]);
    if non_uniform {
        decorate_non_uniform(ctx, val);
    }
    Ok((val, non_uniform))
}
