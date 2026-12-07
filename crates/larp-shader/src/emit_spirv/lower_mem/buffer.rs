use super::*;

pub(super) fn descriptor_data(ctx: &mut LowerCtx<'_>, inst: &Inst, site: Site) -> Result<(), Why> {
    const OTHER: Why = "a descriptor's address or format read as data";
    let Fields::Smem {
        data: Some(Operand::Scalar { code, .. }),
        ..
    } = inst.fields
    else {
        return Err("a scalar memory read as data");
    };
    let count = smem_dword_count(
        inst.name()
            .strip_prefix("s_load_dword")
            .ok_or("a scalar memory read as data")?,
    )?;
    if ctx.res.lane_copied.contains(&site)
        && let Some(a) = ctx.scalar.get(&site).copied()
    {
        for k in 0..count {
            let x = ctx.b.const_u32(a.offset / 4 + k);
            ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
        }
        return Ok(());
    }
    if !read_as_numbers(ctx, site, inst) {
        for &(_, v) in &inst.writes {
            ctx.vals.insert(v, SVal::Missing(OTHER));
        }
        return Ok(());
    }
    let uses = |of: Site| {
        ctx.res
            .descriptors
            .iter()
            .filter(|d| d.role == Role::Resource)
            .filter_map(move |d| {
                d.source.leaves().into_iter().find_map(|l| match *l {
                    Source::Loaded { load, first } if load == of => Some((d.site, first)),
                    _ => None,
                })
            })
    };
    let use_of = |of: Site| {
        uses(of)
            .find(|u| !matches!(ctx.p.blocks[u.0.0].insts[u.0.1].fields, Fields::Smem { .. }))
            .or_else(|| uses(of).next())
    };
    let address = ctx.scalar.get(&site).copied();
    let use_at = use_of(site).or_else(|| {
        let a = address?;
        ctx.res
            .scalar
            .iter()
            .filter(|(s, b)| {
                *s != site && *b == a && ctx.p.blocks[s.0].insts[s.1].name() == inst.name()
            })
            .find_map(|(s, _)| use_of(*s))
    });
    let Some((at, first)) = use_at else {
        if count <= 4
            && let Some((lo, hi)) = view_address(ctx, site)
        {
            for k in 0..count {
                let reg = Reg::S(code + k as u8);
                match k {
                    0 => ctx.write(inst, reg, SVal::U32(lo)),
                    1 => ctx.write(inst, reg, SVal::U32(hi)),
                    _ => {
                        if let Some(v) = inst.write(reg) {
                            ctx.vals.insert(v, SVal::Missing(OTHER));
                        }
                    }
                }
            }
            return Ok(());
        }
        return Err("a descriptor load read only as data");
    };
    let src = Source::Loaded { load: site, first };
    let used = used_kind(ctx, &src);
    let ui = &ctx.p.blocks[at.0].insts[at.1];
    let un = ui.name();
    let uav = un.contains("store")
        || un.contains("atomic")
        || used.is_some_and(|u| u.kind == ResourceType::Uav);
    note_slot(ctx, &src);
    let words: Vec<(u32, SpvId)> = match &ui.fields {
        Fields::Image { dim: r_dim, .. } if !un.starts_with("image_bvh") => {
            let (spv_dim, arrayed, g_ty) = match r_dim {
                0 => (dim::DIM_1D, false, 8u32),
                1 => (dim::DIM_2D, false, 9),
                2 => (dim::DIM_3D, false, 10),
                4 => (dim::DIM_1D, true, 12),
                5 => (dim::DIM_2D, true, 13),
                _ => return Err("an image dimension (cube or MSAA)"),
            };
            let (slot, non_uniform) = resolve_slot(ctx, &src, false, true)?;
            let key = ImageKey {
                sampled_ty: ScalarTy::F32,
                dim: spv_dim,
                depth: 0,
                arrayed,
                ms: false,
                sampled: if uav { 2 } else { 1 },
                format: img_fmt::UNKNOWN,
            };
            let binding = if uav {
                BIND_STORAGE_IMAGE
            } else {
                BIND_SAMPLED_IMAGE
            };
            let img = load_set0_image(ctx, binding, key, slot, non_uniform);
            let lod0 = ctx.b.const_u32(0);
            let dims = query_image_dims(ctx, img, spv_dim, arrayed, uav, Some(lod0));
            let one = ctx.b.const_u32(1);
            let w = emit_u32_bin(ctx, op::I_SUB, dims[0], one);
            let h = emit_u32_bin(ctx, op::I_SUB, dims[1], one);
            let d = emit_u32_bin(ctx, op::I_SUB, dims[2], one);
            let lv = emit_u32_bin(ctx, op::I_SUB, dims[3], one);
            let d1 = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, w, 30);
            let hi = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, w, 2);
            let hi = emit_u32_bin_c(ctx, op::BITWISE_AND, hi, 0x3FFF);
            let ht = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, h, 14);
            let d2 = emit_u32_bin(ctx, op::BITWISE_OR, hi, ht);
            let base = ctx.b.const_u32(0xFAC | (g_ty << 28));
            let last = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, lv, 16);
            let d3 = emit_u32_bin(ctx, op::BITWISE_OR, base, last);
            vec![(1, d1), (2, d2), (3, d3), (4, d)]
        }
        _ => {
            let typed_buf =
                un.starts_with("buffer_load_format") || un.starts_with("buffer_store_format");
            let mut n = if typed_buf {
                let (slot, non_uniform) = resolve_slot(ctx, &src, false, true)?;
                let key = ImageKey {
                    sampled_ty: ScalarTy::F32,
                    dim: dim::BUFFER,
                    depth: 0,
                    arrayed: false,
                    ms: false,
                    sampled: if uav { 2 } else { 1 },
                    format: img_fmt::UNKNOWN,
                };
                let binding = if uav {
                    BIND_STORAGE_TEXEL
                } else {
                    BIND_UNIFORM_TEXEL
                };
                ctx.b.require_cap(cap::IMAGE_QUERY);
                let img = load_set0_image(ctx, binding, key, slot, non_uniform);
                let u32_ty = ctx.b.ty_u32();
                ctx.b
                    .emit_res(ctx.cur, op::IMAGE_QUERY_SIZE, u32_ty, &[img])
            } else {
                let (target, shift) =
                    resolve_raw_target_and_shift(ctx, &src, true, false, None)?;
                let RawTarget::Set0 { slot, non_uniform } = target else {
                    return Err("a typed root view");
                };
                let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, uav);
                let u32_ty = ctx.b.ty_u32();
                let dwords = ctx
                    .b
                    .emit_res(ctx.cur, op::ARRAY_LENGTH, u32_ty, &[buf_ptr, 0]);
                let mut bytes =
                    emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, dwords, 2);
                if let Some(sh) = shift {
                    let most = emit_umax_u32(ctx, bytes, sh);
                    bytes = emit_u32_bin(ctx, op::I_SUB, most, sh);
                }
                bytes
            };
            let stride = used.map_or(0, |u| u.stride);
            if !typed_buf && stride > 1 {
                n = emit_u32_bin_c(ctx, op::U_DIV, n, stride);
            }
            let mut ws = vec![(2, n)];
            if first == 0
                && let Some((lo, hi)) = view_address(ctx, site)
            {
                ws.extend([(0, lo), (1, hi)]);
            }
            ws
        }
    };
    for k in 0..count {
        let rel = k.wrapping_sub(u32::from(first));
        match words.iter().find(|w| w.0 == rel) {
            Some(&(_, x)) => ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x)),
            None => {
                if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                    ctx.vals.insert(v, SVal::Missing(OTHER));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn view_address(ctx: &mut LowerCtx<'_>, site: Site) -> Option<(SpvId, SpvId)> {
    let a = *ctx.scalar.get(&site)?;
    let rp = ctx.native.layout.get(a.param)?;
    if rp.root != RootType::Table || a.dynamic.is_some() {
        return None;
    }
    let slot = rp.slot;
    let dword = a.offset / 4;
    let lo = ctx.host_word(RootType::Other(USER_VIEW_ADDRESS), slot, dword);
    let hi = ctx.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), slot, dword);
    Some((lo, hi))
}

pub(super) fn read_as_numbers(ctx: &LowerCtx<'_>, site: Site, inst: &Inst) -> bool {
    let p = ctx.p;
    let mut values: HashSet<Value> = inst.writes.iter().map(|w| w.1).collect();
    let mut work: Vec<Value> = values.iter().copied().collect();
    while let Some(v) = work.pop() {
        for b in &p.blocks {
            for phi in &b.phis {
                if phi.args.contains(&v) && values.insert(phi.value) {
                    work.push(phi.value);
                }
            }
        }
    }
    let taken: HashSet<Site> = ctx
        .res
        .descriptors
        .iter()
        .filter(|d| {
            d.source.leaves().into_iter().any(|l| {
                matches!(*l, Source::Loaded { load, .. } | Source::Fetched { load, .. } if load == site)
            })
        })
        .map(|d| d.site)
        .collect();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, at) in blk.insts.iter().enumerate() {
            if taken.contains(&(b, i)) {
                continue;
            }
            if !at.reads.iter().any(|r| values.contains(&r.1)) {
                continue;
            }
            let ops = operand_reads(p, at);
            if at
                .reads
                .iter()
                .any(|r| values.contains(&r.1) && ops.contains(&r.0))
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn parse_atomic_suffix(s: &str) -> Option<AtomicKind> {
    match s {
        "add" => Some(AtomicKind::Add),
        "sub" => Some(AtomicKind::Sub),
        "and" => Some(AtomicKind::And),
        "or" => Some(AtomicKind::Or),
        "xor" => Some(AtomicKind::Xor),
        "smin" => Some(AtomicKind::SMin),
        "smax" => Some(AtomicKind::SMax),
        "umin" => Some(AtomicKind::UMin),
        "umax" => Some(AtomicKind::UMax),
        "swap" => Some(AtomicKind::Swap),
        "cmpswap" => Some(AtomicKind::CmpSwap),
        _ => None,
    }
}

pub(super) fn parse_buffer_atomic(name: &str) -> Result<Option<(AtomicKind, bool)>, Why> {
    let Some(rest) = name.strip_prefix("buffer_atomic_") else {
        return Ok(None);
    };
    let (base, wide) = match rest.strip_suffix("_x2") {
        Some(b) => (b, true),
        None => (rest, false),
    };
    let kind = parse_atomic_suffix(base).ok_or("unsupported buffer atomic")?;
    Ok(Some((kind, wide)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_buffer_narrow(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    target: RawTarget,
    byte: SpvId,
    bits: u32,
    signed: bool,
    store: bool,
    uav: bool,
    data: &Option<Operand>,
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let k3 = ctx.b.const_u32(3);
    let within = emit_u32_bin(ctx, op::BITWISE_AND, byte, k3);
    let aligned = emit_u32_bin(ctx, op::I_SUB, byte, within);
    let shift = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, within, k3);
    let next = emit_u32_bin_c(ctx, op::I_ADD, aligned, 4);
    let ones = ctx.b.const_u32(if bits == 8 { 0xFF } else { 0xFFFF });
    let k8 = ctx.b.const_u32(8);
    let bool_ty = ctx.b.ty_bool();
    let straddles = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[within, k3]);
    if !store {
        let rov = begin_rov(ctx, uav);
        let prepared = prepare_raw_read(ctx, target, uav);
        let low = load_prepared_raw_u32(ctx, prepared, aligned);
        let mut x = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, low, shift);
        if bits == 16 {
            let high = load_prepared_raw_u32(ctx, prepared, next);
            let high_sh = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, high, k8);
            let u32_ty = ctx.b.ty_u32();
            let z0 = ctx.b.const_u32(0);
            let high_sel = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[straddles, high_sh, z0]);
            x = emit_u32_bin(ctx, op::BITWISE_OR, x, high_sel);
        }
        end_rov(ctx, rov);
        x = emit_u32_bin(ctx, op::BITWISE_AND, x, ones);
        if signed {
            let up = ctx.b.const_u32(32 - bits);
            x = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, x, up);
            x = emit_u32_bin(ctx, op::SHIFT_RIGHT_ARITHMETIC, x, up);
        }
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        ctx.write_guarded(inst, Reg::V(reg), x, guard);
        return Ok(());
    }
    let v = vgprs_u32(ctx, inst, data.as_ref().ok_or("buffer store data")?, 1)?[0];
    let v = emit_u32_bin(ctx, op::BITWISE_AND, v, ones);
    let clear = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, ones, shift);
    let keep = emit_u32_bin_c(ctx, op::BITWISE_XOR, clear, u32::MAX);
    let set = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, v, shift);
    let keep_next = ctx.b.const_u32(0xFFFF_FF00);
    let set_next = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, v, k8);
    let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
    let rov = begin_rov(ctx, true);
    let _ = atomic_raw_u32(ctx, target, aligned, AtomicKind::And, keep, None);
    let _ = atomic_raw_u32(ctx, target, aligned, AtomicKind::Or, set, None);
    if bits == 16 {
        let (_, straddle_merge) = ctx.begin_guarded(straddles);
        let _ = atomic_raw_u32(ctx, target, next, AtomicKind::And, keep_next, None);
        let _ = atomic_raw_u32(ctx, target, next, AtomicKind::Or, set_next, None);
        ctx.end_guarded(straddle_merge);
    }
    end_rov(ctx, rov);
    if let Some((_, merge)) = guarded_blk {
        ctx.end_guarded(merge);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_buffer_atomic(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    target: RawTarget,
    off: SpvId,
    kind: AtomicKind,
    wide: bool,
    glc: bool,
    data: &Option<Operand>,
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let d = data.as_ref().ok_or("buffer atomic data")?;
    let Operand::Vector { reg, .. } = *d else {
        return Err("buffer atomic data");
    };
    let compare = matches!(kind, AtomicKind::CmpSwap);
    let count = (if wide { 2 } else { 1 }) * (if compare { 2 } else { 1 });
    let vals = vgprs_u32(ctx, inst, d, count)?;
    if wide {
        let v0 = join_u64(ctx, vals[0], vals[1]);
        let cmp = compare.then(|| join_u64(ctx, vals[2], vals[3]));
        let old_lo = if glc {
            inst.read(Reg::V(reg))
                .and_then(|v| ctx.u32_of(v).ok())
                .unwrap_or_else(|| ctx.b.const_u32(0))
        } else {
            ctx.b.const_u32(0)
        };
        let old_hi = if glc {
            inst.read(Reg::V(reg + 1))
                .and_then(|v| ctx.u32_of(v).ok())
                .unwrap_or_else(|| ctx.b.const_u32(0))
        } else {
            ctx.b.const_u32(0)
        };
        let pre_blk = ctx.cur;
        let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
        let rov = begin_rov(ctx, true);
        let r64 = atomic_raw_u64(ctx, target, off, kind, v0, cmp);
        end_rov(ctx, rov);
        let (r_lo, r_hi) = split_u64(ctx, r64);
        let then_end = ctx.cur;
        let (out_lo, out_hi) = if let Some((_, merge)) = guarded_blk {
            ctx.end_guarded(merge);
            let u32_ty = ctx.b.ty_u32();
            let p_lo = ctx.b.emit_phi(merge, u32_ty);
            let p_hi = ctx.b.emit_phi(merge, u32_ty);
            ctx.b
                .set_phi_operands(merge, p_lo, &[(r_lo, then_end), (old_lo, pre_blk)]);
            ctx.b
                .set_phi_operands(merge, p_hi, &[(r_hi, then_end), (old_hi, pre_blk)]);
            (p_lo, p_hi)
        } else {
            (r_lo, r_hi)
        };
        if glc {
            ctx.write(inst, Reg::V(reg), SVal::U32(out_lo));
            ctx.write(inst, Reg::V(reg + 1), SVal::U32(out_hi));
        }
        return Ok(());
    }
    let old = if glc {
        inst.read(Reg::V(reg))
            .and_then(|v| ctx.u32_of(v).ok())
            .unwrap_or_else(|| ctx.b.const_u32(0))
    } else {
        ctx.b.const_u32(0)
    };
    let cmp = compare.then(|| vals[1]);
    let pre_blk = ctx.cur;
    let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
    let rov = begin_rov(ctx, true);
    let r = atomic_raw_u32(ctx, target, off, kind, vals[0], cmp);
    end_rov(ctx, rov);
    let then_end = ctx.cur;
    let out = if let Some((_, merge)) = guarded_blk {
        ctx.end_guarded(merge);
        let u32_ty = ctx.b.ty_u32();
        let phi = ctx.b.emit_phi(merge, u32_ty);
        ctx.b
            .set_phi_operands(merge, phi, &[(r, then_end), (old, pre_blk)]);
        phi
    } else {
        r
    };
    if glc {
        ctx.write(inst, Reg::V(reg), SVal::U32(out));
    }
    Ok(())
}

pub(super) fn join_u64(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId) -> SpvId {
    let u64_ty = ctx.b.ty_u64();
    let lo64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[lo]);
    let hi64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[hi]);
    let c32 = ctx.b.const_u64(32);
    let hi_sh = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
    ctx.b
        .emit_res(ctx.cur, op::BITWISE_OR, u64_ty, &[lo64, hi_sh])
}

pub(super) fn split_u64(ctx: &mut LowerCtx<'_>, v: SpvId) -> (SpvId, SpvId) {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let lo = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[v]);
    let c32 = ctx.b.const_u64(32);
    let hi64 = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u64_ty, &[v, c32]);
    let hi = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[hi64]);
    (lo, hi)
}

pub(super) fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

pub(super) fn format_load(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    off: SpvId,
    format: u8,
    channels: u32,
    uav: bool,
) -> Result<Vec<SpvId>, Why> {
    let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
    let total: u32 = bits.iter().sum();
    let prepared = prepare_raw_read(ctx, target, uav);
    let words: Vec<SpvId> = if total < 32 {
        let aligned = emit_u32_bin_c(ctx, op::BITWISE_AND, off, !3);
        let w = load_prepared_raw_u32(ctx, prepared, aligned);
        let byte = emit_u32_bin_c(ctx, op::BITWISE_AND, off, 3);
        let sh = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, byte, 3);
        let mut val = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, w, sh);
        if total > 8 {
            let next = emit_u32_bin_c(ctx, op::I_ADD, aligned, 4);
            let high = load_prepared_raw_u32(ctx, prepared, next);
            let k32 = ctx.b.const_u32(32);
            let rsh = emit_u32_bin(ctx, op::I_SUB, k32, sh);
            let rsh = emit_u32_bin_c(ctx, op::BITWISE_AND, rsh, 31);
            let high_sh = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, high, rsh);
            let bool_ty = ctx.b.ty_bool();
            let u32_ty = ctx.b.ty_u32();
            let k0 = ctx.b.const_u32(0);
            let unaligned = ctx
                .b
                .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[byte, k0]);
            let high_sel = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[unaligned, high_sh, k0]);
            val = emit_u32_bin(ctx, op::BITWISE_OR, val, high_sel);
        }
        vec![val]
    } else {
        (0..total / 32)
            .map(|k| {
                let at = if k == 0 {
                    off
                } else {
                    emit_u32_bin_c(ctx, op::I_ADD, off, 4 * k)
                };
                load_prepared_raw_u32(ctx, prepared, at)
            })
            .collect()
    };
    let f32_ty = ctx.b.ty_f32();
    let mut out = Vec::new();
    let mut at = 0u32;
    for &w in bits {
        let word = words[(at / 32) as usize];
        let field = if w == 32 {
            word
        } else {
            let t = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, word, at % 32);
            emit_u32_bin_c(ctx, op::BITWISE_AND, t, (1u32 << w) - 1)
        };
        at += w;
        let sign_ext = |ctx: &mut LowerCtx<'_>| {
            if w == 32 {
                return field;
            }
            let k = ctx.b.const_u32(32 - w);
            let t = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, field, k);
            emit_u32_bin(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k)
        };
        let x = match numeric {
            Numeric::Unorm => {
                let f = ctx
                    .b
                    .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[field]);
                let max = ctx.b.const_f32((((1u64 << w) - 1) as f32).to_bits());
                let q = ctx.b.emit_res(ctx.cur, op::F_DIV, f32_ty, &[f, max]);
                ctx.as_u32(q)
            }
            Numeric::Snorm => {
                let s = sign_ext(ctx);
                let f = ctx.b.emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[s]);
                let max = ctx.b.const_f32((((1u64 << (w - 1)) - 1) as f32).to_bits());
                let q = ctx.b.emit_res(ctx.cur, op::F_DIV, f32_ty, &[f, max]);
                let lo = ctx.b.const_f32((-1.0f32).to_bits());
                let q = ctx.b.emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[q, lo]);
                ctx.as_u32(q)
            }
            Numeric::Uscaled => {
                let f = ctx
                    .b
                    .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[field]);
                ctx.as_u32(f)
            }
            Numeric::Sscaled => {
                let s = sign_ext(ctx);
                let f = ctx.b.emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[s]);
                ctx.as_u32(f)
            }
            Numeric::Uint => field,
            Numeric::Sint => sign_ext(ctx),
            Numeric::Float if w == 32 => field,
            Numeric::Float => {
                let h = if w == 16 {
                    field
                } else {
                    emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, field, 15 - w)
                };
                let f = unpack_f16_lo(ctx, h);
                ctx.as_u32(f)
            }
        };
        out.push(x);
    }
    let one = match numeric {
        Numeric::Uint | Numeric::Sint => 1u32,
        _ => 1.0f32.to_bits(),
    };
    for k in out.len() as u32..channels {
        out.push(ctx.b.const_u32(if k == 3 { one } else { 0 }));
    }
    out.truncate(channels as usize);
    Ok(out)
}
