use super::*;

pub(in crate::emit_spirv) fn lower_smem(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
    let Fields::Smem {
        data,
        offset,
        soffset,
        ..
    } = &inst.fields
    else {
        return Ok(false);
    };
    let name = inst.name();
    if matches!(name, "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb")
        || name.starts_with("s_dcache_discard")
    {
        return Ok(true);
    }
    let site = (ctx.cur_ir, ctx.cur_inst);
    if let Some(a) = ctx.scalar.get(&site).copied().filter(|a| a.param == CODE) {
        code_smem(ctx, inst, a)?;
        return Ok(true);
    }
    if ctx.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
        memory_smem(ctx, inst)?;
        return Ok(true);
    }
    let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
        descriptor_data(ctx, inst, site)?;
        return Ok(true);
    };
    let count = smem_dword_count(rest)?;
    let Some(Operand::Scalar { code, .. }) = *data else {
        return Err("a scalar buffer load");
    };
    let src = ctx
        .descriptors
        .get(&(site, false))
        .copied()
        .ok_or("an untracked descriptor")?;
    let kind = used_kind(ctx, src);
    let (base, extra) = built_offset(ctx, src)?;
    let eff_off = (*offset as u32).wrapping_add(base);
    let mut addr = ctx.b.const_u32(eff_off);
    let mut is_const = matches!(soffset, Operand::Scalar { code: NULL, .. }) && extra.is_none();
    if let Some(x) = extra {
        addr = emit_u32_bin(ctx, op::I_ADD, addr, x);
        is_const = false;
    }
    if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
        let so = operand_u32(ctx, inst, soffset)?;
        addr = emit_u32_bin(ctx, op::I_ADD, addr, so);
    }
    if matches!(src, Source::Built { address, .. } if address.param == CODE) {
        for k in 0..count {
            let a = if k == 0 {
                addr
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, addr, 4 * k)
            };
            let x = code_dword(ctx, a)?;
            ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
        }
        return Ok(true);
    }
    let picked = match kind {
        None => slot_stride_with_index(ctx, src)?,
        Some(_) => None,
    };
    if let Some((raw_idx, stride)) = picked {
        let (target, shift) =
            resolve_raw_target_and_shift(ctx, src, false, false, Some(raw_idx))?;
        let prepared = prepare_raw_read(ctx, target, false);
        let zero = ctx.b.const_u32(0);
        let bool_ty = ctx.b.ty_bool();
        let u32_ty = ctx.b.ty_u32();
        let is_buf = ctx
            .b
            .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[stride, zero]);
        for k in 0..count {
            let raw_a = if k == 0 {
                addr
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, addr, 4 * k)
            };
            let shifted_a = match shift {
                Some(sh) => shifted_offset(ctx, raw_a, sh),
                None => raw_a,
            };
            let aligned_cbv = emit_u32_bin_c(ctx, op::BITWISE_AND, raw_a, !3);
            let eff_a = ctx.b.emit_res(
                ctx.cur,
                op::SELECT,
                u32_ty,
                &[is_buf, shifted_a, aligned_cbv],
            );
            let x = load_prepared_raw_u32(ctx, prepared, eff_a);
            ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
        }
        return Ok(true);
    }
    if matches!(kind, Some(u) if u.kind == ResourceType::Srv) {
        let (target, shift) = resolve_raw_target_and_shift(ctx, src, false, false, None)?;
        let prepared = prepare_raw_read(ctx, target, false);
        if shift.is_none() && count >= 2 {
            let xs = load_prepared_raw_vec(ctx, prepared, addr, count);
            for (k, x) in xs.into_iter().enumerate() {
                ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
            }
        } else {
            for k in 0..count {
                let a = if k == 0 {
                    addr
                } else {
                    emit_u32_bin_c(ctx, op::I_ADD, addr, 4 * k)
                };
                let a = match shift {
                    Some(sh) => shifted_offset(ctx, a, sh),
                    None => a,
                };
                let x = load_prepared_raw_u32(ctx, prepared, a);
                ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
            }
        }
        return Ok(true);
    }
    if let Some((slot, non_uniform, at)) = table_constants(ctx, src)? {
        let end = is_const.then(|| eff_off.saturating_add(4 * count));
        note_constants(ctx, src, end);
        let prepared = prepare_raw_read(ctx, RawTarget::Set0 { slot, non_uniform }, false);
        for k in 0..count {
            let a = if k == 0 {
                addr
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, addr, 4 * k)
            };
            let a = emit_u32_bin_c(ctx, op::BITWISE_AND, a, !3);
            let byte = emit_u32_bin(ctx, op::I_ADD, at, a);
            let x = load_prepared_raw_u32(ctx, prepared, byte);
            ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
        }
        return Ok(true);
    }
    let target = resolve_raw_target(ctx, src, false, true)?;
    let prepared = prepare_raw_read(ctx, target, false);
    let xs = load_prepared_raw_vec(ctx, prepared, addr, count);
    for (k, x) in xs.into_iter().enumerate() {
        ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
    }
    Ok(true)
}

pub(in crate::emit_spirv) fn lower_buffer(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
    let Fields::Buffer {
        data,
        addr,
        soffset,
        offset,
        offen,
        idxen,
        format,
        lds,
        tfe,
        cache,
        ..
    } = &inst.fields
    else {
        return Ok(false);
    };
    let name = inst.name();
    if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
        return Ok(true);
    }
    if *lds || *tfe {
        return Err("a buffer access to LDS or with tfe");
    }
    if format.is_some() && !name.starts_with("tbuffer_load_format_") {
        return Err(name);
    }
    let site = (ctx.cur_ir, ctx.cur_inst);
    let guard = ctx.guard(site.0, site.1);
    let store = name.starts_with("buffer_store_");
    let atomic = parse_buffer_atomic(name)?;
    let narrow = match name {
        "buffer_load_ubyte" | "buffer_store_byte" => Some((8u32, false)),
        "buffer_load_sbyte" => Some((8, true)),
        "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
        "buffer_load_sshort" => Some((16, true)),
        _ => None,
    };
    let d16 = name.starts_with("buffer_") && name.contains("_format_d16_");
    let plain = name.replace("_format_d16_", "_format_");
    let (typed, count) = match plain
        .strip_prefix("buffer_load_")
        .or_else(|| plain.strip_prefix("buffer_store_"))
        .or_else(|| plain.strip_prefix("tbuffer_load_"))
    {
        _ if atomic.is_some() || narrow.is_some() => (false, 1u32),
        Some("dword") => (false, 1),
        Some("dwordx2") => (false, 2),
        Some("dwordx3") => (false, 3),
        Some("dwordx4") => (false, 4),
        Some("format_x") => (true, 1),
        Some("format_xy") => (true, 2),
        Some("format_xyz") => (true, 3),
        Some("format_xyzw") => (true, 4),
        _ => return Err(name),
    };
    let Operand::Vector { reg: areg, .. } = *addr else {
        return Err("a buffer address");
    };
    let mut index = if *idxen {
        Some(vreg_u32(ctx, inst, areg)?)
    } else {
        None
    };
    let mut off = ctx.b.const_u32(u32::from(*offset));
    let mut off_dynamic = false;
    if *offen {
        let o = vreg_u32(ctx, inst, areg + u8::from(*idxen))?;
        off = emit_u32_bin(ctx, op::I_ADD, off, o);
        off_dynamic = true;
    }
    if !matches!(
        soffset,
        Operand::Scalar { code: NULL, .. } | Operand::Const(128)
    ) {
        let so = operand_u32(ctx, inst, soffset)?;
        off = emit_u32_bin(ctx, op::I_ADD, off, so);
        off_dynamic = true;
    }
    let src = ctx
        .descriptors
        .get(&(site, false))
        .copied()
        .ok_or("an untracked buffer")?;
    let used = used_kind(ctx, src);
    let half = if typed {
        half_place(ctx, src, inst)
    } else {
        None
    };
    let halves = half.is_some();
    let (base, extra) = built_offset(ctx, src)?;
    if base != 0 {
        let b = ctx.b.const_u32(base);
        off = emit_u32_bin(ctx, op::I_ADD, off, b);
    }
    if let Some(x) = extra {
        off = emit_u32_bin(ctx, op::I_ADD, off, x);
        off_dynamic = true;
    }
    let mut cached_raw = None;
    if let Some((raw_idx, stride)) = slot_stride_with_index(ctx, src)? {
        cached_raw = Some(raw_idx);
        if let Some(element) = index
            && !typed
            && used.is_none()
        {
            let at = emit_u32_bin(ctx, op::I_MUL, element, stride);
            off = emit_u32_bin(ctx, op::I_ADD, at, off);
            index = None;
        }
    }
    if let (Some(element), Some(u)) = (index, used)
        && !typed
        && u.kind != ResourceType::Cbv
        && u.stride >= 4
        && u.stride.is_multiple_of(4)
    {
        let k = ctx.b.const_u32(u.stride);
        let at = emit_u32_bin(ctx, op::I_MUL, element, k);
        off = emit_u32_bin(ctx, op::I_ADD, at, off);
        index = None;
    }
    if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
        let byte = match index {
            Some(i) => {
                let rows = emit_u32_bin_c(ctx, op::I_MUL, i, 16);
                emit_u32_bin(ctx, op::I_ADD, rows, off)
            }
            None => off,
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        let placed = table_constants(ctx, src)?;
        let (target, base_at) = match placed {
            Some((slot, non_uniform, at)) => {
                note_constants(ctx, src, None);
                (RawTarget::Set0 { slot, non_uniform }, Some(at))
            }
            None => (resolve_raw_target(ctx, src, false, true)?, None),
        };
        let prepared = prepare_raw_read(ctx, target, false);
        if base_at.is_none() && count >= 2 {
            let xs = load_prepared_raw_vec(ctx, prepared, byte, count);
            for (k, x) in xs.into_iter().enumerate() {
                ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
            }
        } else {
            for k in 0..count {
                let a = if k == 0 {
                    byte
                } else {
                    emit_u32_bin_c(ctx, op::I_ADD, byte, 4 * k)
                };
                let a = emit_u32_bin_c(ctx, op::BITWISE_AND, a, !3);
                let a = match base_at {
                    Some(at) => emit_u32_bin(ctx, op::I_ADD, at, a),
                    None => a,
                };
                let x = load_prepared_raw_u32(ctx, prepared, a);
                ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
            }
        }
        return Ok(true);
    }
    let uav = store || atomic.is_some() || used.is_some_and(|u| u.kind == ResourceType::Uav);
    if uav {
        ctx.writes_uavs = true;
    }
    if !typed
        && let Some(element) = index
        && used.is_some_and(|u| u.stride == 1)
    {
        off = emit_u32_bin(ctx, op::I_ADD, element, off);
        index = None;
    }
    let mut pre_target = None;
    if (!typed || format.is_some()) && index.is_none() {
        if !store && atomic.is_none() {
            let (target, shift) =
                resolve_raw_target_and_shift(ctx, src, uav, false, cached_raw)?;
            if let Some(sh) = shift {
                off = shifted_offset(ctx, off, sh);
            }
            pre_target = Some(target);
        } else if let Some(shift) = view_shift(ctx, src)? {
            off = shifted_offset(ctx, off, shift);
        }
    }
    if let Some((bits, signed)) = narrow {
        if index.is_some() {
            return Err("a byte or 16-bit buffer access by index");
        }
        let target = match pre_target {
            Some(t) => t,
            None => resolve_raw_target(ctx, src, uav, false)?,
        };
        lower_buffer_narrow(
            ctx, inst, target, off, bits, signed, store, uav, data, guard,
        )?;
        return Ok(true);
    }
    if let Some((kind, wide)) = atomic {
        if index.is_some() {
            return Err("a structured buffer of unknown stride");
        }
        let target = resolve_raw_target(ctx, src, true, false)?;
        lower_buffer_atomic(ctx, inst, target, off, kind, wide, cache.glc, data, guard)?;
        return Ok(true);
    }
    if store {
        let regs = if d16 { count.div_ceil(2) } else { count };
        let mut vals = vgprs_u32(
            ctx,
            inst,
            data.as_ref().ok_or("buffer store data")?,
            regs as u8,
        )?;
        if d16 {
            let mut wide = Vec::with_capacity(count as usize);
            for k in 0..count {
                let mut x = vals[(k / 2) as usize];
                if k % 2 == 1 {
                    x = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, x, 16);
                }
                if halves {
                    wide.push(emit_u32_bin_c(ctx, op::BITWISE_AND, x, 0xFFFF));
                } else {
                    let f = unpack_f16_lo(ctx, x);
                    wide.push(ctx.as_u32(f));
                }
            }
            vals = wide;
        }
        if typed {
            if count != 4 || *offen || *offset != 0 || off_dynamic || base != 0 {
                return Err("a typed buffer store of some channels or at an offset");
            }
            let elem = index.unwrap_or_else(|| ctx.b.const_u32(0));
            let (slot, non_uniform) = resolve_slot(ctx, src, false, true)?;
            if let Some(place) = half {
                ctx.half_views.insert(place);
                ctx.half_accesses += 1;
            }
            let scalar = if halves {
                ScalarTy::U32
            } else if d16 {
                ScalarTy::F32
            } else {
                infer_image_store_ty(
                    ctx,
                    inst,
                    src,
                    data.as_ref().ok_or("buffer store data")?,
                    false,
                )
            };
            let vec_vals: Vec<SpvId> = match scalar {
                ScalarTy::U32 => vals,
                ScalarTy::I32 => vals.into_iter().map(|v| ctx.as_i32(v)).collect(),
                _ => vals.into_iter().map(|v| ctx.as_f32(v)).collect(),
            };
            let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
            let rov = begin_rov(ctx, true);
            store_texel_buffer(ctx, slot, non_uniform, elem, scalar, &vec_vals);
            end_rov(ctx, rov);
            if let Some((_, merge)) = guarded_blk {
                ctx.end_guarded(merge);
            }
            return Ok(true);
        }
        if index.is_some() {
            return Err("a structured buffer of unknown stride");
        }
        let target = resolve_raw_target(ctx, src, true, false)?;
        let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
        let rov = begin_rov(ctx, true);
        store_raw_vec(ctx, target, off, &vals);
        end_rov(ctx, rov);
        if let Some((_, merge)) = guarded_blk {
            ctx.end_guarded(merge);
        }
        return Ok(true);
    }
    if let Some(fmt) = *format {
        if index.is_some() {
            return Err("a typed-format load by index");
        }
        let target = match pre_target {
            Some(t) => t,
            None => resolve_raw_target(ctx, src, uav, false)?,
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        let rov = begin_rov(ctx, uav);
        let vals = format_load(ctx, target, off, fmt, count, uav)?;
        end_rov(ctx, rov);
        for (k, x) in vals.into_iter().enumerate() {
            ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
        }
        return Ok(true);
    }
    let Some(Operand::Vector { reg, .. }) = *data else {
        return Err("a buffer result");
    };
    let loaded: Vec<SpvId> = if typed {
        if *offen || off_dynamic || *offset != 0 || base != 0 {
            return Err("a typed buffer load at an offset");
        }
        let elem = index.unwrap_or_else(|| ctx.b.const_u32(0));
        let (slot, non_uniform) = resolve_slot(ctx, src, false, true)?;
        if let Some(place) = half {
            ctx.half_views.insert(place);
            ctx.half_accesses += 1;
        }
        let scalar = if halves {
            ScalarTy::U32
        } else if d16 {
            ScalarTy::F32
        } else {
            let dmask = (1u8 << count) - 1;
            infer_image_load_ty(
                ctx,
                inst,
                src,
                data.as_ref().ok_or("a buffer result")?,
                dmask,
                false,
            )
        };
        let rov = begin_rov(ctx, uav);
        let vec4 = load_texel_buffer(ctx, slot, non_uniform, elem, scalar, uav);
        end_rov(ctx, rov);
        let elem_ty = ctx.b.ty(TypeKey::Scalar(scalar));
        (0..count)
            .map(|k| {
                let c = ctx
                    .b
                    .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, elem_ty, &[vec4, k]);
                if scalar == ScalarTy::U32 {
                    c
                } else {
                    ctx.as_u32(c)
                }
            })
            .collect()
    } else {
        if index.is_some() {
            return Err("a structured buffer of unknown stride");
        }
        let target = match pre_target {
            Some(t) => t,
            None => resolve_raw_target(ctx, src, uav, false)?,
        };
        let rov = begin_rov(ctx, uav);
        let prepared = prepare_raw_read(ctx, target, uav);
        let xs = load_prepared_raw_vec(ctx, prepared, off, count);
        end_rov(ctx, rov);
        xs
    };
    if d16 {
        let k16 = ctx.b.const_u32(16);
        for k in 0..count.div_ceil(2) {
            let mut acc = None;
            for ch in (2 * k..(2 * k + 2).min(count)).rev() {
                let v = loaded[ch as usize];
                let h = if halves {
                    emit_u32_bin_c(ctx, op::BITWISE_AND, v, 0xFFFF)
                } else {
                    let f = ctx.as_f32(v);
                    pack_f32_to_f16(ctx, f)
                };
                acc = Some(match acc {
                    Some(hi) => {
                        let hi_sh = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
                        emit_u32_bin(ctx, op::BITWISE_OR, h, hi_sh)
                    }
                    None => h,
                });
            }
            ctx.write_guarded(inst, Reg::V(reg + k as u8), acc.expect("a channel"), guard);
        }
        return Ok(true);
    }
    for (k, x) in loaded.into_iter().enumerate() {
        ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
    }
    Ok(true)
}

pub(in crate::emit_spirv) fn lower_image(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
    let Fields::Image {
        data,
        addr,
        dmask,
        dim: r_dim,
        unorm,
        a16,
        d16,
        tfe,
        lwe,
        cache,
        ..
    } = &inst.fields
    else {
        return Ok(false);
    };
    let name = inst.name();
    if name.starts_with("image_bvh") {
        return Ok(false);
    }
    if *tfe || *lwe {
        return Err("an image access with tfe or lwe");
    }
    let dmask = if *dmask == 0 { 1u8 } else { *dmask };
    let site = (ctx.cur_ir, ctx.cur_inst);
    let guard = ctx.guard(site.0, site.1);
    let (spv_dim, arrayed, coords, spatial) = match r_dim {
        0 => (dim::DIM_1D, false, 1usize, 1usize),
        1 => (dim::DIM_2D, false, 2, 2),
        2 => (dim::DIM_3D, false, 3, 3),
        3 if name.starts_with("image_sample")
            || name.starts_with("image_gather")
            || name == "image_get_resinfo" =>
        {
            (dim::CUBE, false, 3, 3)
        }
        4 => (dim::DIM_1D, true, 2, 1),
        5 => (dim::DIM_2D, true, 3, 2),
        _ => return Err("an image dimension (cube loads or MSAA)"),
    };
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let src = ctx
        .descriptors
        .get(&(site, false))
        .copied()
        .ok_or("an untracked image")?;
    let store = name.starts_with("image_store");
    let atomic_op = name.strip_prefix("image_atomic_");
    let uav = store
        || atomic_op.is_some()
        || used_kind(ctx, src).is_some_and(|u| u.kind == ResourceType::Uav);
    if uav {
        ctx.writes_uavs = true;
    }
    if let Some(op_name) = atomic_op {
        if *d16 || *a16 {
            return Err("a 16-bit image atomic");
        }
        let kind = parse_atomic_suffix(op_name).ok_or(name)?;
        let compare = matches!(kind, AtomicKind::CmpSwap);
        let wide = match (compare, dmask) {
            (false, 1) | (true, 3) => false,
            (false, 3) | (true, 15) => true,
            _ => return Err("an image atomic data mask"),
        };
        let (slot, non_uniform) = resolve_slot(ctx, src, false, true)?;
        let coord_u32 = read_addr_coords_u32(ctx, inst, &regs, coords, *a16)?;
        let coord_vec = build_int_coord(ctx, &coord_u32);
        let Operand::Vector { reg, .. } = *data else {
            return Err("image atomic data");
        };
        let width = if wide { 2u8 } else { 1 };
        let vals = vgprs_u32(ctx, inst, data, if compare { 2 * width } else { width })?;
        lower_image_atomic(
            ctx,
            inst,
            slot,
            non_uniform,
            spv_dim,
            arrayed,
            coord_vec,
            kind,
            wide,
            cache.glc,
            reg,
            &vals,
            guard,
        )?;
        return Ok(true);
    }
    if store {
        if name != "image_store" {
            return Err("an image store to a mip level");
        }
        if dmask != 0xF {
            return Err("an image store of some channels");
        }
        let (slot, non_uniform) = resolve_slot(ctx, src, false, true)?;
        let coord_u32 = read_addr_coords_u32(ctx, inst, &regs, coords, *a16)?;
        let coord_vec = build_int_coord(ctx, &coord_u32);
        let Operand::Vector { reg, .. } = *data else {
            return Err("image store data");
        };
        let scalar = infer_image_store_ty(ctx, inst, src, data, *d16);
        let mut vals = Vec::with_capacity(4);
        for k in 0..4u8 {
            let r = if *d16 { k / 2 } else { k };
            let raw = vreg_u32(ctx, inst, reg + r)?;
            let v = if *d16 {
                let half = if k % 2 == 1 {
                    emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, raw, 16)
                } else {
                    raw
                };
                match scalar {
                    ScalarTy::F32 => unpack_f16_lo(ctx, half),
                    ScalarTy::U32 => emit_u32_bin_c(ctx, op::BITWISE_AND, half, 0xFFFF),
                    ScalarTy::I32 => {
                        let shl = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, half, 16);
                        let ext = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_ARITHMETIC, shl, 16);
                        ctx.as_i32(ext)
                    }
                    _ => unpack_f16_lo(ctx, half),
                }
            } else {
                match scalar {
                    ScalarTy::F32 => ctx.as_f32(raw),
                    ScalarTy::U32 => raw,
                    ScalarTy::I32 => ctx.as_i32(raw),
                    _ => ctx.as_f32(raw),
                }
            };
            vals.push(v);
        }
        let vec4_ty = ctx.b.ty_vec(scalar, 4);
        let texel = ctx
            .b
            .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec4_ty, &vals);
        let img_key = ImageKey {
            sampled_ty: scalar,
            dim: spv_dim,
            depth: 0,
            arrayed,
            ms: false,
            sampled: 2,
            format: img_fmt::UNKNOWN,
        };
        ctx.b.require_cap(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
        let rov = begin_rov(ctx, true);
        let img = load_set0_image(ctx, BIND_STORAGE_IMAGE, img_key, slot, non_uniform);
        ctx.b
            .emit(ctx.cur, op::IMAGE_WRITE, &[img, coord_vec, texel]);
        end_rov(ctx, rov);
        if let Some((_, merge)) = guarded_blk {
            ctx.end_guarded(merge);
        }
        return Ok(true);
    }
    if name == "image_get_resinfo" {
        let (slot, non_uniform) = resolve_slot(ctx, src, false, true)?;
        let img_key = ImageKey {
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
        let img = load_set0_image(ctx, binding, img_key, slot, non_uniform);
        let mip = if uav {
            None
        } else {
            Some(read_addr_packed(ctx, inst, &regs, 0, 0, *a16)?)
        };
        let dims = query_image_dims(ctx, img, spv_dim, arrayed, uav, mip);
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        for (k, ch) in (0..4usize).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
            ctx.write_guarded(inst, Reg::V(reg + k as u8), dims[ch], guard);
        }
        return Ok(true);
    }
    if name == "image_load" || name == "image_load_mip" {
        let (slot, non_uniform) = resolve_slot(ctx, src, false, true)?;
        let coord_u32 = read_addr_coords_u32(ctx, inst, &regs, coords, *a16)?;
        let coord_vec = build_int_coord(ctx, &coord_u32);
        let scalar = infer_image_load_ty(ctx, inst, src, data, dmask, *d16);
        let img_key = ImageKey {
            sampled_ty: scalar,
            dim: spv_dim,
            depth: 0,
            arrayed,
            ms: false,
            sampled: if uav { 2 } else { 1 },
            format: img_fmt::UNKNOWN,
        };
        let vec4_ty = ctx.b.ty_vec(scalar, 4);
        let res = if uav {
            ctx.b.require_cap(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            let rov = begin_rov(ctx, true);
            let img = load_set0_image(ctx, BIND_STORAGE_IMAGE, img_key, slot, non_uniform);
            let r = ctx
                .b
                .emit_res(ctx.cur, op::IMAGE_READ, vec4_ty, &[img, coord_vec]);
            end_rov(ctx, rov);
            r
        } else {
            let mip = if name == "image_load_mip" {
                read_addr_packed(ctx, inst, &regs, 0, coords, *a16)?
            } else {
                ctx.b.const_u32(0)
            };
            let mip_i32 = ctx.as_i32(mip);
            let img = load_set0_image(ctx, BIND_SAMPLED_IMAGE, img_key, slot, non_uniform);
            ctx.b.emit_res(
                ctx.cur,
                op::IMAGE_FETCH,
                vec4_ty,
                &[img, coord_vec, img_op::LOD, mip_i32],
            )
        };
        write_image_result(ctx, inst, data, res, dmask, *d16, false, scalar, guard)?;
        return Ok(true);
    }
    if uav {
        return Err("sampling a UAV");
    }
    lower_image_sample(
        ctx, inst, site, src, &regs, data, dmask, spv_dim, arrayed, coords, spatial, *unorm, *a16,
        *d16, guard,
    )?;
    Ok(true)
}
