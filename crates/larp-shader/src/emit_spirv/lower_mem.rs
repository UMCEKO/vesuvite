use std::collections::HashSet;

use crate::emit::{
    EVERY_ENTRY, MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLES, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    heap_view_slot, view_heap_limit, view_title_limit,
};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value, operand_reads};
use crate::native::{HwStage, ResourceType, RootType, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Role, Site, Source};

use super::types::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY,
    GLOBAL_OFF_SHIFTS, GLOBAL_OFF_STRIDES, GLOBAL_OFF_TABLES, ImageKey, RAW_OFFSET_CLAMP,
    SAMPLER_HEAP_CLAMP, SVal, ScalarTy, SpvId, TYPED_ELEM_CLAMP, TypeKey, cap, dec, dim, exec_mode,
    glsl_op, img_fmt, img_op, mem_sem, op, scope, storage,
};
use super::{LowerCtx, RootDescKind};

type Why = &'static str;

const STORAGE_IMAGE_CLASS: u32 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

#[derive(Debug, Clone, Copy)]
enum RawTarget {
    Bda { addr: SpvId, size: SpvId, read_only: bool },
    Set0 { slot: SpvId, non_uniform: bool },
}

#[derive(Debug, Clone, Copy)]
enum PreparedRawRead {
    Bda { addr: SpvId, size: SpvId, read_only: bool },
    Set0 { buf_ptr: SpvId, non_uniform: bool },
}

#[derive(Debug, Clone, Copy)]
enum AtomicKind {
    Add,
    Sub,
    And,
    Or,
    Xor,
    SMin,
    SMax,
    UMin,
    UMax,
    Swap,
    CmpSwap,
}

pub(super) fn lower_smem(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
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

pub(super) fn lower_buffer(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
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

pub(super) fn lower_image(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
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

pub(super) fn lower_flat_memory(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
    let Fields::Flat {
        dst,
        addr,
        data,
        saddr,
        offset,
        lds,
        cache,
    } = &inst.fields
    else {
        return Ok(false);
    };
    let site = (ctx.cur_ir, ctx.cur_inst);
    if ctx.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        memory_flat(ctx, inst, site, dst, addr, data, *offset, cache.glc)?;
        return Ok(true);
    }
    let name = inst.name();
    let a = *ctx.scalar.get(&site).ok_or("an untracked global address")?;
    let guard = ctx.guard(site.0, site.1);
    let mut off = ctx.b.const_u32(a.offset);
    if let Some(d) = a.dynamic {
        let d_id = ctx.u32_of(d)?;
        off = emit_u32_bin(ctx, op::I_ADD, off, d_id);
    }
    if let Some(rest) = name.strip_prefix("global_store_") {
        let n = match rest {
            "dword" => 1u8,
            "dwordx2" => 2,
            "dwordx3" => 3,
            "dwordx4" => 4,
            _ => return Err(name),
        };
        if a.param == CODE {
            return Err("a write to code table");
        }
        if let Some(bias) = root_bias(ctx, a.param) {
            off = emit_u32_bin(ctx, op::I_ADD, off, bias);
        }
        let src = Source::Built {
            address: a,
            bits: 0,
            words: [0, 0],
        };
        ctx.writes_uavs = true;
        let target = resolve_raw_target(ctx, &src, true, false)?;
        let vals = vgprs_u32(ctx, inst, data.as_ref().ok_or("global store data")?, n)?;
        let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
        let rov = begin_rov(ctx, true);
        store_raw_vec(ctx, target, off, &vals);
        end_rov(ctx, rov);
        if let Some((_, merge)) = guarded_blk {
            ctx.end_guarded(merge);
        }
        return Ok(true);
    }
    let rest = name
        .strip_prefix("global_load_")
        .ok_or("a global memory write")?;
    let (n, sub) = match rest {
        "dword" => (1u32, None),
        "dwordx2" => (2, None),
        "dwordx3" => (3, None),
        "dwordx4" => (4, None),
        "ubyte" => (1, Some((8u32, false))),
        "sbyte" => (1, Some((8, true))),
        "ushort" => (1, Some((16, false))),
        "sshort" => (1, Some((16, true))),
        _ => return Err(name),
    };
    let Some(Operand::Vector { reg, .. }) = *dst else {
        return Err("a global load result");
    };
    let target = if a.param == CODE {
        None
    } else {
        if let Some(bias) = root_bias(ctx, a.param) {
            off = emit_u32_bin(ctx, op::I_ADD, off, bias);
        }
        let src = Source::Built {
            address: a,
            bits: 0,
            words: [0, 0],
        };
        Some(resolve_raw_target(ctx, &src, false, false)?)
    };
    let prepared = target.map(|t| prepare_raw_read(ctx, t, false));
    if sub.is_none()
        && let Some(p) = prepared
        && n >= 2
    {
        let xs = load_prepared_raw_vec(ctx, p, off, n);
        for (k, x) in xs.into_iter().enumerate() {
            ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
        }
        return Ok(true);
    }
    for k in 0..n {
        let x = match sub {
            None => {
                let at = if k == 0 {
                    off
                } else {
                    emit_u32_bin_c(ctx, op::I_ADD, off, 4 * k)
                };
                match prepared {
                    None => code_dword(ctx, at)?,
                    Some(p) => load_prepared_raw_u32(ctx, p, at),
                }
            }
            Some((width, signed)) => {
                let aligned = emit_u32_bin_c(ctx, op::BITWISE_AND, off, !3);
                let w = match prepared {
                    None => code_dword(ctx, aligned)?,
                    Some(p) => load_prepared_raw_u32(ctx, p, aligned),
                };
                let byte = emit_u32_bin_c(ctx, op::BITWISE_AND, off, 3);
                let sh = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, byte, 3);
                let mut v = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, w, sh);
                let left = ctx.b.const_u32(32 - width);
                v = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, v, left);
                emit_u32_bin(
                    ctx,
                    if signed {
                        op::SHIFT_RIGHT_ARITHMETIC
                    } else {
                        op::SHIFT_RIGHT_LOGICAL
                    },
                    v,
                    left,
                )
            }
        };
        ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
    }
    Ok(true)
}

pub(super) fn lower_lds(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
    let Fields::Ds {
        dst,
        addr,
        data,
        offset0,
        offset1,
        gds,
    } = &inst.fields
    else {
        return Ok(false);
    };
    let name = inst.name();
    if matches!(
        name,
        "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"
    ) {
        return Ok(false);
    }
    if name == "ds_nop" {
        return Ok(true);
    }
    if *gds {
        return Err("GDS");
    }
    if ctx.lds_dwords == 0 {
        return Err("LDS the program does not allocate");
    }
    if ctx.split_lds
        && ctx
            .lds_meet
            .as_ref()
            .is_none_or(|(all, _)| all.get(ctx.cur_ir).copied().unwrap_or(false))
    {
        let left = ctx
            .split_facts
            .lds_left
            .reads
            .contains(&(ctx.cur_ir, ctx.cur_inst));
        ctx.lds_meetings[usize::from(left)] += 1;
        if !left {
            ctx.group_barrier(ctx.cur, false);
        }
    }
    let site = (ctx.cur_ir, ctx.cur_inst);
    let guard = ctx.guard(site.0, site.1);
    let offset = u32::from(*offset0) | (u32::from(*offset1) << 8);
    let dst_reg = match dst {
        Some(Operand::Vector { reg, .. }) => Some(*reg),
        _ => None,
    };
    let a = vgprs_u32(ctx, inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
    let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
    let sub = match base {
        "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
        "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
        _ => None,
    }
    .filter(|_| {
        base == name
            || (name.ends_with("_d16") && base.starts_with("ds_read"))
            || name.ends_with("_d16_hi")
    });
    if let Some(bits) = sub {
        let ptr = lds_dword_ptr(ctx, a, offset);
        let at = emit_u32_bin_c(ctx, op::I_ADD, a, offset);
        let byte = emit_u32_bin_c(ctx, op::BITWISE_AND, at, 3);
        let sh = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, byte, 3);
        let mask = ctx.b.const_u32((1u32 << bits) - 1);
        if name.starts_with("ds_read") {
            let reg = dst_reg.ok_or("an LDS read result")?;
            let u32_ty = ctx.b.ty_u32();
            let w = ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[ptr]);
            let mut x = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, w, sh);
            x = if base.contains("_i") {
                let k = ctx.b.const_u32(32 - bits);
                let t = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, x, k);
                emit_u32_bin(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, k)
            } else {
                emit_u32_bin(ctx, op::BITWISE_AND, x, mask)
            };
            if base != name {
                let old = inst
                    .read(Reg::V(reg))
                    .and_then(|v| ctx.u32_of(v).ok())
                    .unwrap_or_else(|| ctx.b.const_u32(0));
                let half_mask = ctx.b.const_u32(0xFFFF);
                let lo_x = emit_u32_bin(ctx, op::BITWISE_AND, x, half_mask);
                let (ins, keep) = if name.ends_with("_hi") {
                    (
                        emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, lo_x, 16),
                        half_mask,
                    )
                } else {
                    (lo_x, ctx.b.const_u32(0xFFFF_0000))
                };
                let kept = emit_u32_bin(ctx, op::BITWISE_AND, old, keep);
                x = emit_u32_bin(ctx, op::BITWISE_OR, kept, ins);
            }
            ctx.write_guarded(inst, Reg::V(reg), x, guard);
        } else {
            let mut x = vgprs_u32(ctx, inst, data.first().ok_or("an LDS write")?, 1)?[0];
            if name != base {
                x = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, x, 16);
            }
            x = emit_u32_bin(ctx, op::BITWISE_AND, x, mask);
            let set = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, x, sh);
            let clear = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, mask, sh);
            let keep = emit_u32_bin_c(ctx, op::BITWISE_XOR, clear, u32::MAX);
            let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
            let u32_ty = ctx.b.ty_u32();
            let wg = ctx.b.const_u32(scope::WORKGROUP);
            let sem = ctx.b.const_u32(mem_sem::NONE);
            let _ = ctx
                .b
                .emit_res(ctx.cur, op::ATOMIC_AND, u32_ty, &[ptr, wg, sem, keep]);
            let _ = ctx
                .b
                .emit_res(ctx.cur, op::ATOMIC_OR, u32_ty, &[ptr, wg, sem, set]);
            if let Some((_, merge)) = guarded_blk {
                ctx.end_guarded(merge);
            }
        }
        return Ok(true);
    }
    let lds_width = |n: &str| match n.rsplit('_').next() {
        Some("b64") => 2u32,
        Some("b96") => 3,
        Some("b128") => 4,
        _ => 1,
    };
    let lds_pair = |n: &str| -> Vec<(u32, u32)> {
        let w = lds_width(n);
        let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
        vec![
            (u32::from(*offset0) * scale, w),
            (u32::from(*offset1) * scale, w),
        ]
    };
    if let Some(rest) = name.strip_prefix("ds_read") {
        let elements = if rest.starts_with('2') {
            lds_pair(name)
        } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
            vec![(offset, lds_width(name))]
        } else {
            return Err("an LDS read of bytes or halves");
        };
        let reg = dst_reg.ok_or("an LDS read result")?;
        let u32_ty = ctx.b.ty_u32();
        let mut n = 0u8;
        for (off, w) in elements {
            for k in 0..w {
                let ptr = lds_dword_ptr(ctx, a, off + 4 * k);
                let val = ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[ptr]);
                ctx.write_guarded(inst, Reg::V(reg + n), val, guard);
                n += 1;
            }
        }
        return Ok(true);
    }
    if let Some(rest) = name.strip_prefix("ds_write") {
        let elements = if rest.starts_with('2') {
            lds_pair(name)
        } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
            vec![(offset, lds_width(name))]
        } else {
            return Err("an LDS write of bytes or halves");
        };
        let mut stores = Vec::new();
        for (e, (off, w)) in elements.into_iter().enumerate() {
            let vals = vgprs_u32(ctx, inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
            for (k, x) in vals.into_iter().enumerate() {
                stores.push((off + 4 * k as u32, x));
            }
        }
        let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
        for (off, x) in stores {
            let ptr = lds_dword_ptr(ctx, a, off);
            ctx.b.emit(ctx.cur, op::STORE, &[ptr, x]);
        }
        if let Some((_, merge)) = guarded_blk {
            ctx.end_guarded(merge);
        }
        return Ok(true);
    }
    let op_str = name
        .strip_prefix("ds_")
        .map(|n| n.replace("_rtn", ""))
        .ok_or("an LDS operation")?;
    let v0 = vgprs_u32(ctx, inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
    let v1 = match data.get(1) {
        Some(d) => Some(vgprs_u32(ctx, inst, d, 1)?[0]),
        None => None,
    };
    let ptr = lds_dword_ptr(ctx, a, offset);
    let old = dst_reg
        .and_then(|r| inst.read(Reg::V(r)))
        .and_then(|v| ctx.u32_of(v).ok())
        .unwrap_or_else(|| ctx.b.const_u32(0));
    let pre_blk = ctx.cur;
    let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
    let u32_ty = ctx.b.ty_u32();
    let wg = ctx.b.const_u32(scope::WORKGROUP);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    let res = match op_str.as_str() {
        "add_u32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_I_ADD, u32_ty, &[ptr, wg, sem, v0]),
        "sub_u32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_I_SUB, u32_ty, &[ptr, wg, sem, v0]),
        "and_b32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_AND, u32_ty, &[ptr, wg, sem, v0]),
        "or_b32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_OR, u32_ty, &[ptr, wg, sem, v0]),
        "xor_b32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_XOR, u32_ty, &[ptr, wg, sem, v0]),
        "min_i32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_S_MIN, u32_ty, &[ptr, wg, sem, v0]),
        "max_i32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_S_MAX, u32_ty, &[ptr, wg, sem, v0]),
        "min_u32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_U_MIN, u32_ty, &[ptr, wg, sem, v0]),
        "max_u32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_U_MAX, u32_ty, &[ptr, wg, sem, v0]),
        "wrxchg_b32" => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_EXCHANGE, u32_ty, &[ptr, wg, sem, v0]),
        "cmpst_b32" => {
            let new_val = v1.ok_or("an LDS compare")?;
            ctx.b.emit_res(
                ctx.cur,
                op::ATOMIC_COMPARE_EXCHANGE,
                u32_ty,
                &[ptr, wg, sem, sem, new_val, v0],
            )
        }
        "min_f32" => lds_float_min_max(ctx, ptr, v0, false),
        "max_f32" => lds_float_min_max(ctx, ptr, v0, true),
        _ => return Err("an LDS operation"),
    };
    let then_end = ctx.cur;
    let final_res = if let Some((_, merge)) = guarded_blk {
        ctx.end_guarded(merge);
        let phi = ctx.b.emit_phi(merge, u32_ty);
        ctx.b
            .set_phi_operands(merge, phi, &[(res, then_end), (old, pre_blk)]);
        phi
    } else {
        res
    };
    if let Some(reg) = dst_reg {
        ctx.write(inst, Reg::V(reg), SVal::U32(final_res));
    }
    Ok(true)
}

fn begin_rov(ctx: &mut LowerCtx<'_>, uav: bool) -> bool {
    if !(uav && ctx.ordered_views && ctx.native.stage == HwStage::Ps) {
        return false;
    }
    ctx.b.require_cap(cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT);
    ctx.b
        .add_exec_mode(exec_mode::PIXEL_INTERLOCK_ORDERED_EXT, &[]);
    ctx.b.emit(ctx.cur, op::BEGIN_INVOCATION_INTERLOCK_EXT, &[]);
    true
}

fn end_rov(ctx: &mut LowerCtx<'_>, active: bool) {
    if active {
        ctx.b.emit(ctx.cur, op::END_INVOCATION_INTERLOCK_EXT, &[]);
    }
}

fn note_layer_srv(ctx: &mut LowerCtx<'_>, slot: u8) {
    if !ctx.root_srvs.contains(&slot) {
        ctx.root_srvs.push(slot);
    }
}

fn note_layer_uav(ctx: &mut LowerCtx<'_>, slot: u8) {
    if !ctx.root_uavs.contains(&slot) {
        ctx.root_uavs.push(slot);
    }
}

fn smem_dword_count(rest: &str) -> Result<u32, Why> {
    match rest {
        "" => Ok(1),
        "x2" => Ok(2),
        "x4" => Ok(4),
        "x8" => Ok(8),
        "x16" => Ok(16),
        _ => Err("a scalar buffer load"),
    }
}

fn emit_u32_bin(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
    if let (Some(av), Some(bv)) = (ctx.b.const_u32_value(a), ctx.b.const_u32_value(b)) {
        let folded = match opc {
            op::I_ADD => Some(av.wrapping_add(bv)),
            op::I_SUB => Some(av.wrapping_sub(bv)),
            op::I_MUL => Some(av.wrapping_mul(bv)),
            op::BITWISE_AND => Some(av & bv),
            op::BITWISE_OR => Some(av | bv),
            op::BITWISE_XOR => Some(av ^ bv),
            op::SHIFT_LEFT_LOGICAL if bv < 32 => Some(av << bv),
            op::SHIFT_RIGHT_LOGICAL if bv < 32 => Some(av >> bv),
            op::SHIFT_RIGHT_ARITHMETIC if bv < 32 => Some(((av as i32) >> bv) as u32),
            _ => None,
        };
        if let Some(v) = folded {
            return ctx.b.const_u32(v);
        }
    }
    let u32_ty = ctx.b.ty_u32();
    ctx.b.emit_res(ctx.cur, opc, u32_ty, &[a, b])
}

fn emit_u32_bin_c(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, c: u32) -> SpvId {
    let b = ctx.b.const_u32(c);
    emit_u32_bin(ctx, opc, a, b)
}

fn emit_umin_u32(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId) -> SpvId {
    if let (Some(av), Some(bv)) = (ctx.b.const_u32_value(a), ctx.b.const_u32_value(b)) {
        return ctx.b.const_u32(av.min(bv));
    }
    let u32_ty = ctx.b.ty_u32();
    ctx.b.emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[a, b])
}

fn emit_umin_u32_c(ctx: &mut LowerCtx<'_>, a: SpvId, c: u32) -> SpvId {
    let b = ctx.b.const_u32(c);
    emit_umin_u32(ctx, a, b)
}

fn emit_umax_u32(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    ctx.b.emit_glsl(ctx.cur, glsl_op::U_MAX, u32_ty, &[a, b])
}

fn vreg_u32(ctx: &mut LowerCtx<'_>, inst: &Inst, reg: u8) -> Result<SpvId, Why> {
    let v = inst.read(Reg::V(reg)).ok_or("a missing VGPR operand")?;
    ctx.u32_of(v)
}

fn vgprs_u32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    opnd: &Operand,
    count: u8,
) -> Result<Vec<SpvId>, Why> {
    let Operand::Vector { reg, .. } = *opnd else {
        return Err("expected a VGPR operand");
    };
    (0..count).map(|k| vreg_u32(ctx, inst, reg + k)).collect()
}

fn operand_u32(ctx: &mut LowerCtx<'_>, inst: &Inst, opnd: &Operand) -> Result<SpvId, Why> {
    match *opnd {
        Operand::Scalar { code: NULL, .. } => Ok(ctx.b.const_u32(0)),
        Operand::Scalar { code, .. } => {
            let v = inst.read(Reg::S(code)).ok_or("a missing SGPR operand")?;
            ctx.u32_of(v)
        }
        Operand::Vector { reg, .. } => vreg_u32(ctx, inst, reg),
        Operand::Const(c) => ctx.inline_const(c).ok_or("an unsupported inline constant"),
        Operand::Literal(bits) => Ok(ctx.b.const_u32(bits)),
        Operand::Attr { .. } => Err("an attribute operand in memory access"),
    }
}

fn unpack_f16_lo(ctx: &mut LowerCtx<'_>, u: SpvId) -> SpvId {
    let v2f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let pair = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, v2f32, &[u]);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, 0])
}

fn pack_f32_to_f16(ctx: &mut LowerCtx<'_>, f: SpvId) -> SpvId {
    let v2f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let u32_ty = ctx.b.ty_u32();
    let zero_f = ctx.b.const_f32(0);
    let pair = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, v2f32, &[f, zero_f]);
    let packed = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::PACK_HALF2X16, u32_ty, &[pair]);
    emit_u32_bin_c(ctx, op::BITWISE_AND, packed, 0xFFFF)
}

fn raw_buf_block_ty(ctx: &mut LowerCtx<'_>) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let rarr = ctx.b.ty(TypeKey::RuntimeArray {
        elem: u32_ty,
        stride: Some(4),
    });
    ctx.b.ty(TypeKey::Struct {
        fields: vec![rarr],
        block: true,
        offsets: vec![0],
    })
}

fn decorate_non_uniform(ctx: &mut LowerCtx<'_>, id: SpvId) {
    ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
    ctx.b.decorate(id, dec::NON_UNIFORM, &[]);
}

fn require_set0_indexing_caps(ctx: &mut LowerCtx<'_>, binding: u32, non_uniform: bool) {
    match binding {
        BIND_SAMPLED_IMAGE | BIND_SAMPLER_HEAP => {
            ctx.b.require_cap(cap::SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_STORAGE_IMAGE => {
            ctx.b.require_cap(cap::STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_STORAGE_BUFFER => {
            ctx.b
                .require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_UNIFORM_TEXEL => {
            ctx.b
                .require_cap(cap::UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_STORAGE_TEXEL => {
            ctx.b
                .require_cap(cap::STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        _ => {}
    }
}

fn prepare_set0_index(
    ctx: &mut LowerCtx<'_>,
    binding: u32,
    raw_slot: SpvId,
    non_uniform: bool,
) -> SpvId {
    require_set0_indexing_caps(ctx, binding, non_uniform);
    let limit = if binding == BIND_SAMPLER_HEAP {
        SAMPLER_HEAP_CLAMP
    } else {
        view_heap_limit()
    };
    let clamped = if limit != 0 {
        let lim = ctx.b.const_u32(limit);
        emit_umin_u32(ctx, raw_slot, lim)
    } else {
        raw_slot
    };
    if non_uniform {
        let u32_ty = ctx.b.ty_u32();
        let copy = ctx.b.emit_res(ctx.cur, op::COPY_OBJECT, u32_ty, &[clamped]);
        decorate_non_uniform(ctx, copy);
        copy
    } else {
        clamped
    }
}

fn set0_storage_buf_ptr(
    ctx: &mut LowerCtx<'_>,
    slot: SpvId,
    non_uniform: bool,
    writable: bool,
) -> SpvId {
    let block_ty = raw_buf_block_ty(ctx);
    let var = ctx.set0_var(
        BIND_STORAGE_BUFFER,
        block_ty,
        storage::STORAGE_BUFFER,
        !writable,
    );
    let idx = prepare_set0_index(ctx, BIND_STORAGE_BUFFER, slot, non_uniform);
    let ptr_block = ctx.b.ty_ptr(storage::STORAGE_BUFFER, block_ty);
    let buf_ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_block, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, buf_ptr);
    }
    buf_ptr
}

fn prepare_raw_read(ctx: &mut LowerCtx<'_>, target: RawTarget, writable: bool) -> PreparedRawRead {
    match target {
        RawTarget::Bda {
            addr,
            size,
            read_only,
        } => PreparedRawRead::Bda {
            addr,
            size,
            read_only: read_only && !writable,
        },
        RawTarget::Set0 { slot, non_uniform } => PreparedRawRead::Set0 {
            buf_ptr: set0_storage_buf_ptr(ctx, slot, non_uniform, writable),
            non_uniform,
        },
    }
}

fn load_prepared_raw_u32(
    ctx: &mut LowerCtx<'_>,
    prepared: PreparedRawRead,
    byte_off: SpvId,
) -> SpvId {
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match prepared {
        PreparedRawRead::Bda {
            addr,
            size,
            read_only,
        } => ctx.load_bda_u32_checked(addr, size, clamped, read_only),
        PreparedRawRead::Set0 {
            buf_ptr,
            non_uniform,
        } => {
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u32,
                &[buf_ptr, c0, dword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[elem_ptr])
        }
    }
}

fn load_prepared_raw_vec(
    ctx: &mut LowerCtx<'_>,
    prepared: PreparedRawRead,
    byte_off: SpvId,
    count: u32,
) -> Vec<SpvId> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![load_prepared_raw_u32(ctx, prepared, byte_off)];
    }
    if count > 4 {
        let mut out = Vec::with_capacity(count as usize);
        let mut done = 0u32;
        while done < count {
            let chunk = (count - done).min(4);
            let at = if done == 0 {
                byte_off
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, byte_off, 4 * done)
            };
            out.extend(load_prepared_raw_vec(ctx, prepared, at, chunk));
            done += chunk;
        }
        return out;
    }
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match prepared {
        PreparedRawRead::Bda {
            addr,
            size,
            read_only,
        } => {
            let vec = ctx.load_bda_vec_checked(addr, size, clamped, read_only, count);
            let u32_ty = ctx.b.ty_u32();
            (0..count)
                .map(|k| {
                    ctx.b
                        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, u32_ty, &[vec, k])
                })
                .collect()
        }
        PreparedRawRead::Set0 {
            buf_ptr,
            non_uniform,
        } => {
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            (0..count)
                .map(|k| {
                    let idx = if k == 0 {
                        dword_idx
                    } else {
                        emit_u32_bin_c(ctx, op::I_ADD, dword_idx, k)
                    };
                    let elem_ptr = ctx.b.emit_res(
                        ctx.cur,
                        op::ACCESS_CHAIN,
                        ptr_u32,
                        &[buf_ptr, c0, idx],
                    );
                    if non_uniform {
                        decorate_non_uniform(ctx, elem_ptr);
                    }
                    ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[elem_ptr])
                })
                .collect()
        }
    }
}

fn store_raw_vec(ctx: &mut LowerCtx<'_>, target: RawTarget, byte_off: SpvId, vals: &[SpvId]) {
    if vals.is_empty() {
        return;
    }
    if vals.len() == 1 {
        store_raw_u32(ctx, target, byte_off, vals[0]);
        return;
    }
    if vals.len() > 4 {
        let mut done = 0usize;
        while done < vals.len() {
            let chunk = (vals.len() - done).min(4);
            let at = if done == 0 {
                byte_off
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, byte_off, 4 * done as u32)
            };
            store_raw_vec(ctx, target, at, &vals[done..done + chunk]);
            done += chunk;
        }
        return;
    }
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match target {
        RawTarget::Bda { addr, size, .. } => {
            let n = vals.len() as u32;
            let vec_ty = ctx.b.ty_vec(ScalarTy::U32, n as u8);
            let vec = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, vals);
            ctx.store_bda_vec_checked(addr, size, clamped, vec, n);
        }
        RawTarget::Set0 { slot, non_uniform } => {
            let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, true);
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            for (k, &val) in vals.iter().enumerate() {
                let idx = if k == 0 {
                    dword_idx
                } else {
                    emit_u32_bin_c(ctx, op::I_ADD, dword_idx, k as u32)
                };
                let elem_ptr = ctx.b.emit_res(
                    ctx.cur,
                    op::ACCESS_CHAIN,
                    ptr_u32,
                    &[buf_ptr, c0, idx],
                );
                if non_uniform {
                    decorate_non_uniform(ctx, elem_ptr);
                }
                ctx.b.emit(ctx.cur, op::STORE, &[elem_ptr, val]);
            }
        }
    }
}

fn load_raw_u32(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte_off: SpvId,
    writable: bool,
) -> SpvId {
    let prepared = prepare_raw_read(ctx, target, writable);
    load_prepared_raw_u32(ctx, prepared, byte_off)
}

fn store_raw_u32(ctx: &mut LowerCtx<'_>, target: RawTarget, byte_off: SpvId, val: SpvId) {
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match target {
        RawTarget::Bda { addr, size, .. } => ctx.store_bda_u32_checked(addr, size, clamped, val),
        RawTarget::Set0 { slot, non_uniform } => {
            let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, true);
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u32,
                &[buf_ptr, c0, dword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            ctx.b.emit(ctx.cur, op::STORE, &[elem_ptr, val]);
        }
    }
}

fn atomic_raw_u32(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte_off: SpvId,
    kind: AtomicKind,
    val: SpvId,
    cmp: Option<SpvId>,
) -> SpvId {
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    let u32_ty = ctx.b.ty_u32();
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    match target {
        RawTarget::Bda { addr, size, .. } => {
            let u64_ty = ctx.b.ty_u64();
            let bool_ty = ctx.b.ty_bool();
            let aligned = emit_u32_bin_c(ctx, op::BITWISE_AND, clamped, !3u32);
            let end_off = emit_u32_bin_c(ctx, op::I_ADD, aligned, 4);
            let no_wrap = ctx.b.emit_res(
                ctx.cur,
                op::U_GREATER_THAN_EQUAL,
                bool_ty,
                &[end_off, aligned],
            );
            let in_sz = ctx
                .b
                .emit_res(ctx.cur, op::U_LESS_THAN_EQUAL, bool_ty, &[end_off, size]);
            let z64 = ctx.b.const_u64(0);
            let non_null = ctx
                .b
                .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[addr, z64]);
            let ok0 = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[no_wrap, in_sz]);
            let ok = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[ok0, non_null]);
            let pre_blk = ctx.cur;
            let (then_blk, merge_blk) = ctx.begin_guarded(ok);
            let off64 = ctx.b.emit_res(then_blk, op::U_CONVERT, u64_ty, &[aligned]);
            let va = ctx.b.emit_res(then_blk, op::I_ADD, u64_ty, &[addr, off64]);
            let ptr_u32 = ctx.b.ty_psb_ptr(u32_ty, true);
            let ptr = ctx
                .b
                .emit_res(then_blk, op::CONVERT_U_TO_PTR, ptr_u32, &[va]);
            let r = emit_atomic_op(ctx, ptr, u32_ty, dev, sem, kind, val, cmp);
            ctx.end_guarded(merge_blk);
            let phi = ctx.b.emit_phi(merge_blk, u32_ty);
            let z32 = ctx.b.const_u32(0);
            ctx.b
                .set_phi_operands(merge_blk, phi, &[(r, then_blk), (z32, pre_blk)]);
            phi
        }
        RawTarget::Set0 { slot, non_uniform } => {
            let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, true);
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u32,
                &[buf_ptr, c0, dword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            emit_atomic_op(ctx, elem_ptr, u32_ty, dev, sem, kind, val, cmp)
        }
    }
}

fn atomic_raw_u64(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte_off: SpvId,
    kind: AtomicKind,
    val: SpvId,
    cmp: Option<SpvId>,
) -> SpvId {
    ctx.b.require_cap(cap::INT64);
    ctx.b.require_cap(cap::INT64_ATOMICS);
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    let u64_ty = ctx.b.ty_u64();
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    match target {
        RawTarget::Bda { addr, size, .. } => {
            let bool_ty = ctx.b.ty_bool();
            let aligned = emit_u32_bin_c(ctx, op::BITWISE_AND, clamped, !7u32);
            let end_off = emit_u32_bin_c(ctx, op::I_ADD, aligned, 8);
            let no_wrap = ctx.b.emit_res(
                ctx.cur,
                op::U_GREATER_THAN_EQUAL,
                bool_ty,
                &[end_off, aligned],
            );
            let in_sz = ctx
                .b
                .emit_res(ctx.cur, op::U_LESS_THAN_EQUAL, bool_ty, &[end_off, size]);
            let z64 = ctx.b.const_u64(0);
            let non_null = ctx
                .b
                .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[addr, z64]);
            let ok0 = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[no_wrap, in_sz]);
            let ok = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[ok0, non_null]);
            let pre_blk = ctx.cur;
            let (then_blk, merge_blk) = ctx.begin_guarded(ok);
            let off64 = ctx.b.emit_res(then_blk, op::U_CONVERT, u64_ty, &[aligned]);
            let va = ctx.b.emit_res(then_blk, op::I_ADD, u64_ty, &[addr, off64]);
            let ptr_u64 = ctx.b.ty_psb_ptr(u64_ty, true);
            let ptr = ctx
                .b
                .emit_res(then_blk, op::CONVERT_U_TO_PTR, ptr_u64, &[va]);
            let r = emit_atomic_op(ctx, ptr, u64_ty, dev, sem, kind, val, cmp);
            ctx.end_guarded(merge_blk);
            let phi = ctx.b.emit_phi(merge_blk, u64_ty);
            let z64 = ctx.b.const_u64(0);
            ctx.b
                .set_phi_operands(merge_blk, phi, &[(r, then_blk), (z64, pre_blk)]);
            phi
        }
        RawTarget::Set0 { slot, non_uniform } => {
            let rarr = ctx.b.ty(TypeKey::RuntimeArray {
                elem: u64_ty,
                stride: Some(8),
            });
            let block_ty = ctx.b.ty(TypeKey::Struct {
                fields: vec![rarr],
                block: true,
                offsets: vec![0],
            });
            let var = ctx.set0_var(
                BIND_STORAGE_BUFFER,
                block_ty,
                storage::STORAGE_BUFFER,
                false,
            );
            let idx = prepare_set0_index(ctx, BIND_STORAGE_BUFFER, slot, non_uniform);
            let ptr_block = ctx.b.ty_ptr(storage::STORAGE_BUFFER, block_ty);
            let buf_ptr = ctx
                .b
                .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_block, &[var, idx]);
            if non_uniform {
                decorate_non_uniform(ctx, buf_ptr);
            }
            let qword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 3);
            let ptr_u64 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u64_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u64,
                &[buf_ptr, c0, qword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            emit_atomic_op(ctx, elem_ptr, u64_ty, dev, sem, kind, val, cmp)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_atomic_op(
    ctx: &mut LowerCtx<'_>,
    ptr: SpvId,
    ty: SpvId,
    mem_scope: SpvId,
    sem: SpvId,
    kind: AtomicKind,
    val: SpvId,
    cmp: Option<SpvId>,
) -> SpvId {
    match kind {
        AtomicKind::Add => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_I_ADD, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::Sub => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_I_SUB, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::And => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_AND, ty, &[ptr, mem_scope, sem, val]),
        AtomicKind::Or => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_OR, ty, &[ptr, mem_scope, sem, val]),
        AtomicKind::Xor => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_XOR, ty, &[ptr, mem_scope, sem, val]),
        AtomicKind::SMin => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_S_MIN, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::SMax => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_S_MAX, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::UMin => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_U_MIN, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::UMax => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_U_MAX, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::Swap => ctx.b.emit_res(
            ctx.cur,
            op::ATOMIC_EXCHANGE,
            ty,
            &[ptr, mem_scope, sem, val],
        ),
        AtomicKind::CmpSwap => {
            let comparator = cmp.expect("cmpswap comparator");
            ctx.b.emit_res(
                ctx.cur,
                op::ATOMIC_COMPARE_EXCHANGE,
                ty,
                &[ptr, mem_scope, sem, sem, val, comparator],
            )
        }
    }
}

fn load_set0_image(
    ctx: &mut LowerCtx<'_>,
    binding: u32,
    key: ImageKey,
    slot: SpvId,
    non_uniform: bool,
) -> SpvId {
    let img_ty = ctx.b.ty(TypeKey::Image(key));
    let var = ctx.set0_var(binding, img_ty, storage::UNIFORM_CONSTANT, false);
    let idx = prepare_set0_index(ctx, binding, slot, non_uniform);
    let ptr_ty = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, ptr);
    }
    let val = ctx.b.emit_res(ctx.cur, op::LOAD, img_ty, &[ptr]);
    if non_uniform {
        decorate_non_uniform(ctx, val);
    }
    val
}

fn set0_image_ptr(
    ctx: &mut LowerCtx<'_>,
    binding: u32,
    key: ImageKey,
    slot: SpvId,
    non_uniform: bool,
) -> SpvId {
    let img_ty = ctx.b.ty(TypeKey::Image(key));
    let var = ctx.set0_var(binding, img_ty, storage::UNIFORM_CONSTANT, false);
    let idx = prepare_set0_index(ctx, binding, slot, non_uniform);
    let ptr_ty = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, ptr);
    }
    ptr
}

fn load_texel_buffer(
    ctx: &mut LowerCtx<'_>,
    slot: SpvId,
    non_uniform: bool,
    elem: SpvId,
    scalar: ScalarTy,
    uav: bool,
) -> SpvId {
    let clamped = emit_umin_u32_c(ctx, elem, TYPED_ELEM_CLAMP);
    let coord = ctx.as_i32(clamped);
    let vec4_ty = ctx.b.ty_vec(scalar, 4);
    let key = ImageKey {
        sampled_ty: scalar,
        dim: dim::BUFFER,
        depth: 0,
        arrayed: false,
        ms: false,
        sampled: if uav { 2 } else { 1 },
        format: img_fmt::UNKNOWN,
    };
    if uav {
        ctx.b.require_cap(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        let img = load_set0_image(ctx, BIND_STORAGE_TEXEL, key, slot, non_uniform);
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_READ, vec4_ty, &[img, coord])
    } else {
        let img = load_set0_image(ctx, BIND_UNIFORM_TEXEL, key, slot, non_uniform);
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_FETCH, vec4_ty, &[img, coord])
    }
}

fn store_texel_buffer(
    ctx: &mut LowerCtx<'_>,
    slot: SpvId,
    non_uniform: bool,
    elem: SpvId,
    scalar: ScalarTy,
    vals: &[SpvId],
) {
    let clamped = emit_umin_u32_c(ctx, elem, TYPED_ELEM_CLAMP);
    let coord = ctx.as_i32(clamped);
    let vec4_ty = ctx.b.ty_vec(scalar, 4);
    let texel = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec4_ty, vals);
    let key = ImageKey {
        sampled_ty: scalar,
        dim: dim::BUFFER,
        depth: 0,
        arrayed: false,
        ms: false,
        sampled: 2,
        format: img_fmt::UNKNOWN,
    };
    ctx.b.require_cap(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    let img = load_set0_image(ctx, BIND_STORAGE_TEXEL, key, slot, non_uniform);
    ctx.b.emit(ctx.cur, op::IMAGE_WRITE, &[img, coord, texel]);
}

fn is_vgpr_value(ctx: &LowerCtx<'_>, v: Value) -> bool {
    ctx.def_block.get(&v).is_some_and(|&b| {
        ctx.p.blocks[b].insts.iter().any(|i| {
            i.writes
                .iter()
                .any(|w| w.1 == v && matches!(w.0, Reg::V(_)))
        })
    })
}

fn is_non_uniform_load(ctx: &LowerCtx<'_>, load: Site) -> bool {
    if ctx.res.waterfall.loads.contains(&load) {
        return true;
    }
    if let Some(a) = ctx.scalar.get(&load) {
        if let Some(rp) = ctx.native.layout.get(a.param)
            && matches!(rp.root, RootType::ResourceHeap | RootType::SamplerHeap)
        {
            return true;
        }
        if let Some(dyn_v) = a.dynamic
            && is_vgpr_value(ctx, dyn_v)
        {
            return true;
        }
    }
    false
}

fn is_source_non_uniform(ctx: &LowerCtx<'_>, src: &Source) -> bool {
    match src {
        Source::Loaded { load, .. } => is_non_uniform_load(ctx, *load),
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => true,
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            args.iter().any(|a| is_source_non_uniform(ctx, a))
        }
        Source::Built { .. } | Source::Constant(_) => false,
    }
}

fn resolve_raw_target(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    uav: bool,
    is_cbv: bool,
) -> Result<RawTarget, Why> {
    if let Source::Built { address, .. } = src {
        let rp = *ctx
            .native
            .layout
            .get(address.param)
            .ok_or("a descriptor built around a table in the code")?;
        if rp.root != RootType::Descriptor {
            return Err("a typed root view");
        }
        let kind = ctx
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let desc_kind = match (kind, uav, is_cbv) {
            (Some(ResourceType::Cbv) | None, false, true) => RootDescKind::Cbv,
            (Some(ResourceType::Srv), false, _) => RootDescKind::Srv,
            (Some(ResourceType::Uav), _, _) => RootDescKind::Uav,
            (Some(ResourceType::Srv), true, _) => return Err("a write through a root SRV"),
            _ => return Err("a typed root view"),
        };
        let (addr, size) = ctx.bda_root(desc_kind, rp.slot);
        return Ok(RawTarget::Bda {
            addr,
            size,
            read_only: desc_kind != RootDescKind::Uav,
        });
    }
    let note_as_slot = uav || is_cbv;
    let (slot, non_uniform) = resolve_slot(ctx, src, false, note_as_slot)?;
    Ok(RawTarget::Set0 { slot, non_uniform })
}

fn source_raw_index(ctx: &mut LowerCtx<'_>, src: &Source, sampler: bool) -> Result<SpvId, Why> {
    match src {
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, sampler),
        Source::Phi { block, args } => descriptor_phi(ctx, *block, args, sampler, 8),
        Source::Select { scc, args } => select_index(ctx, *scc, args, sampler),
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
            lane_heap_index(ctx, src, sampler)
        }
        Source::Constant(_) => Err("a constant resource descriptor"),
        Source::Built { .. } => Err("a typed root view"),
    }
}

fn resolve_raw_target_and_shift(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    uav: bool,
    is_cbv: bool,
    cached_raw: Option<SpvId>,
) -> Result<(RawTarget, Option<SpvId>), Why> {
    if matches!(src, Source::Built { .. }) {
        let target = resolve_raw_target(ctx, src, uav, is_cbv)?;
        return Ok((target, None));
    }
    let non_uniform = is_source_non_uniform(ctx, src);
    let raw = match cached_raw {
        Some(id) => id,
        None => source_raw_index(ctx, src, false)?,
    };
    let note_as_slot = uav || is_cbv;
    let (slot, shift) = if through_tables(ctx, src, false) {
        let (is_in, heap_slot, offset) = in_heap(ctx, raw);
        let sh = shift_at(ctx, raw);
        let u32_ty = ctx.b.ty_u32();
        let shift = ctx
            .b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[is_in, offset, sh]);
        let slot = if note_as_slot {
            note_slot(ctx, src);
            raw
        } else {
            heap_slot
        };
        (slot, shift)
    } else {
        if note_as_slot {
            note_slot(ctx, src);
        }
        (raw, shift_at(ctx, raw))
    };
    Ok((RawTarget::Set0 { slot, non_uniform }, Some(shift)))
}

fn resolve_slot(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    sampler: bool,
    note_as_slot: bool,
) -> Result<(SpvId, bool), Why> {
    let non_uniform = is_source_non_uniform(ctx, src);
    let raw = source_raw_index(ctx, src, sampler)?;
    let slot = if sampler {
        raw
    } else if note_as_slot {
        note_slot(ctx, src);
        raw
    } else if through_tables(ctx, src, false) {
        in_heap(ctx, raw).1
    } else {
        raw
    };
    Ok((slot, non_uniform))
}

fn in_heap(ctx: &mut LowerCtx<'_>, entry: SpvId) -> (SpvId, SpvId, SpvId) {
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let flag = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, entry, 31);
    let z0 = ctx.b.const_u32(0);
    let is_in = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[flag, z0]);
    let heap_slot = ctx.b.const_u32(heap_view_slot());
    let slot = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[is_in, heap_slot, entry]);
    let offset = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, entry, 4);
    (is_in, slot, offset)
}

fn through_tables(ctx: &LowerCtx<'_>, src: &Source, all: bool) -> bool {
    let leaves = src.leaves();
    let tabled = |leaf: &&Source| match leaf {
        Source::Loaded { load, .. } | Source::Fetched { load, .. } => ctx
            .scalar
            .get(load)
            .and_then(|a| ctx.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::Table),
        _ => false,
    };
    if all {
        !leaves.is_empty() && leaves.iter().all(tabled)
    } else {
        leaves.iter().any(tabled)
    }
}

fn note_slot(ctx: &mut LowerCtx<'_>, src: &Source) {
    for leaf in src.leaves() {
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
            continue;
        };
        let Some(a) = ctx.scalar.get(load) else {
            continue;
        };
        let Some(rp) = ctx.native.layout.get(a.param) else {
            continue;
        };
        if rp.root != RootType::Table {
            continue;
        }
        let fixed = matches!(leaf, Source::Loaded { .. })
            && a.dynamic.is_none()
            && !ctx.res.waterfall.loads.contains(load);
        let entry = if fixed {
            (a.offset / 4 + u32::from(*first)) / 8
        } else {
            EVERY_ENTRY
        };
        ctx.slot_entries.insert((rp.slot, entry));
    }
}

fn table_place(ctx: &LowerCtx<'_>, src: &Source) -> Option<(u8, u32)> {
    let Source::Loaded { load, first } = src else {
        return None;
    };
    let a = ctx.scalar.get(load)?;
    let rp = ctx.native.layout.get(a.param)?;
    (rp.root == RootType::Table && a.dynamic.is_none())
        .then(|| (rp.slot, a.offset / 4 + u32::from(*first)))
}

fn note_constants(ctx: &mut LowerCtx<'_>, src: &Source, end: Option<u32>) {
    let Some(place) = table_place(ctx, src) else {
        return;
    };
    let e = ctx.constant_reads.entry(place).or_insert((0, 0));
    match end {
        Some(end) => e.0 = e.0.max(end),
        None => e.1 += 1,
    }
}

fn table_constants(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
) -> Result<Option<(SpvId, bool, SpvId)>, Why> {
    if !through_tables(ctx, src, false) {
        return Ok(None);
    }
    if !through_tables(ctx, src, true) {
        return Err("a constant view chosen between a table's and another descriptor");
    }
    if matches!(src, Source::Built { .. } | Source::Constant(_)) {
        return Ok(None);
    }
    let non_uniform = is_source_non_uniform(ctx, src);
    let entry = match src {
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, false)?,
        Source::Phi { block, args } => descriptor_phi(ctx, *block, args, false, 8)?,
        Source::Select { scc, args } => select_index(ctx, *scc, args, false)?,
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
            lane_heap_index(ctx, src, false)?
        }
        Source::Built { .. } | Source::Constant(_) => return Ok(None),
    };
    let (is_in, slot, offset) = in_heap(ctx, entry);
    let u32_ty = ctx.b.ty_u32();
    let zero = ctx.b.const_u32(0);
    let at = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[is_in, offset, zero]);
    Ok(Some((slot, non_uniform, at)))
}

fn load_addr_and_root(
    ctx: &mut LowerCtx<'_>,
    load: Site,
    first: u8,
) -> Result<(RootType, SpvId), Why> {
    let a = *ctx
        .scalar
        .get(&load)
        .ok_or("an untracked descriptor load")?;
    let root = match ctx.native.layout.get(a.param).map(|p| p.root) {
        Some(r @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => r,
        _ => return Err("a descriptor outside the heaps"),
    };
    let li = &ctx.p.blocks[load.0].insts[load.1];
    let Fields::Smem {
        base,
        offset,
        soffset,
        ..
    } = &li.fields
    else {
        return Err("a descriptor load");
    };
    let Operand::Scalar { code, .. } = *base else {
        return Err("a descriptor load");
    };
    let base_v = li.read(Reg::S(code)).ok_or("a descriptor load")?;
    let mut addr = ctx.u32_of(base_v)?;
    let k = ctx
        .b
        .const_u32((*offset as u32).wrapping_add(4 * u32::from(first)));
    addr = emit_u32_bin(ctx, op::I_ADD, addr, k);
    if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
        let so = operand_u32(ctx, li, soffset)?;
        addr = emit_u32_bin(ctx, op::I_ADD, addr, so);
    }
    Ok((root, addr))
}

fn fetched_addr_and_root(
    ctx: &mut LowerCtx<'_>,
    load: Site,
    first: u8,
) -> Result<(RootType, SpvId), Why> {
    const WHY: Why = "a per-lane descriptor load";
    let a = *ctx
        .scalar
        .get(&load)
        .ok_or("an untracked descriptor load")?;
    let root = match ctx.native.layout.get(a.param).map(|p| p.root) {
        Some(r @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => r,
        _ => return Err("a descriptor outside the heaps"),
    };
    let li = &ctx.p.blocks[load.0].insts[load.1];
    let Fields::Flat {
        addr: Some(Operand::Vector { reg, .. }),
        saddr,
        offset,
        ..
    } = li.fields
    else {
        return Err(WHY);
    };
    let mut at = ctx.u32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
    if let Some(Operand::Scalar { code, .. }) = saddr
        && code != NULL
    {
        let base = ctx.u32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
        at = emit_u32_bin(ctx, op::I_ADD, base, at);
    }
    let k = ctx
        .b
        .const_u32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
    at = emit_u32_bin(ctx, op::I_ADD, at, k);
    Ok((root, at))
}

fn heap_index(ctx: &mut LowerCtx<'_>, load: Site, first: u8, sampler: bool) -> Result<SpvId, Why> {
    let (root, addr) = load_addr_and_root(ctx, load, first)?;
    Ok(heap_slot(ctx, root, addr, sampler))
}

fn fetched_index(
    ctx: &mut LowerCtx<'_>,
    load: Site,
    first: u8,
    sampler: bool,
) -> Result<SpvId, Why> {
    let (root, addr) = fetched_addr_and_root(ctx, load, first)?;
    Ok(heap_slot(ctx, root, addr, sampler))
}

fn heap_slot(ctx: &mut LowerCtx<'_>, root: RootType, addr: SpvId, sampler: bool) -> SpvId {
    let shift = ctx.b.const_u32(if sampler { 4 } else { 5 });
    let index = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, addr, shift);
    if sampler {
        return emit_umin_u32_c(ctx, index, SAMPLER_HEAP_CLAMP);
    }
    match root {
        RootType::Table => {
            note_layer_srv(ctx, SLOT_TABLES);
            let byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, index, 2);
            let (t_addr, t_size) = ctx.bda_global(GLOBAL_OFF_TABLES);
            ctx.load_bda_u32_checked(t_addr, t_size, byte, true)
        }
        RootType::ResourceHeap => match view_title_limit() {
            0 => index,
            limit => emit_umin_u32_c(ctx, index, limit),
        },
        _ => index,
    }
}

fn select_index(
    ctx: &mut LowerCtx<'_>,
    scc: Value,
    args: &[Source],
    sampler: bool,
) -> Result<SpvId, Why> {
    let [
        Source::Loaded { load: a, first: fa },
        Source::Loaded { load: b, first: fb },
    ] = args[..]
    else {
        return Err("a descriptor chosen by a condition");
    };
    let cond = ctx.bool_of(scc)?;
    let set = heap_index(ctx, a, fa, sampler)?;
    let clear = heap_index(ctx, b, fb, sampler)?;
    let u32_ty = ctx.b.ty_u32();
    Ok(ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[cond, set, clear]))
}

// Computes pure-arithmetic addresses in predecessor tails so terminated blocks are never split.
fn descriptor_phi(
    ctx: &mut LowerCtx<'_>,
    block: usize,
    args: &[Source],
    sampler: bool,
    depth: u32,
) -> Result<SpvId, Why> {
    let (root, addr) = descriptor_phi_addr(ctx, block, args, depth)?;
    Ok(heap_slot(ctx, root, addr, sampler))
}

fn descriptor_phi_addr(
    ctx: &mut LowerCtx<'_>,
    block: usize,
    args: &[Source],
    depth: u32,
) -> Result<(RootType, SpvId), Why> {
    const WHY: Why = "a descriptor chosen by control flow";
    let mut incoming = Vec::new();
    let mut common_root: Option<RootType> = None;
    let preds = ctx.p.blocks[block].preds.clone();
    for (&q, arg) in preds.iter().zip(args) {
        if ctx.block_map[q].is_none() {
            continue;
        }
        let pred_blk = ctx.tail_map[q].or(ctx.block_map[q]).ok_or(WHY)?;
        let (r, addr) = match arg {
            Source::Loaded { load, first } => {
                let saved = ctx.cur();
                ctx.set_cur(pred_blk);
                let res = load_addr_and_root(ctx, *load, *first);
                ctx.set_cur(saved);
                res?
            }
            Source::Phi {
                block: inner,
                args: inner_args,
            } if depth > 0 => descriptor_phi_addr(ctx, *inner, inner_args, depth - 1)?,
            _ => return Err(WHY),
        };
        if let Some(prev) = common_root
            && prev != r
        {
            return Err(WHY);
        }
        common_root = Some(r);
        incoming.push((addr, pred_blk));
    }
    let root = common_root.ok_or(WHY)?;
    let join = ctx.block_map[block].ok_or(WHY)?;
    let u32_ty = ctx.b.ty_u32();
    let ptr_u32 = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let var = ctx.b.add_local_var(ptr_u32);
    let c0 = ctx.b.const_u32(0);
    ctx.b.emit(ctx.entry, op::STORE, &[var, c0]);
    for (addr, pred_blk) in incoming {
        ctx.b.emit(pred_blk, op::STORE, &[var, addr]);
    }
    let val = ctx.b.emit_res_front(join, op::LOAD, u32_ty, &[var]);
    Ok((root, val))
}

fn lane_heap_index(ctx: &mut LowerCtx<'_>, src: &Source, sampler: bool) -> Result<SpvId, Why> {
    match src {
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, sampler),
        Source::Fetched { load, first } => fetched_index(ctx, *load, *first, sampler),
        Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
            let [a, b] = &args[..] else {
                return Err("a descriptor chosen per lane");
            };
            let cond = if matches!(src, Source::Lanes { .. }) {
                let &m = ctx
                    .st
                    .masks
                    .get(mask)
                    .ok_or("a descriptor chosen per lane by an untracked mask")?;
                ctx.eval_bool(m)
            } else {
                ctx.bool_of(*mask)?
            };
            let set = lane_heap_index(ctx, a, sampler)?;
            let clear = lane_heap_index(ctx, b, sampler)?;
            let u32_ty = ctx.b.ty_u32();
            Ok(ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[cond, set, clear]))
        }
        Source::LanePhi { block, args } => {
            let (root, addr) = lane_phi_addr(ctx, *block, args, 8)?;
            Ok(heap_slot(ctx, root, addr, sampler))
        }
        _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
    }
}

fn lane_phi_addr(
    ctx: &mut LowerCtx<'_>,
    block: usize,
    args: &[Option<Source>],
    depth: u32,
) -> Result<(RootType, SpvId), Why> {
    const WHY: Why = "a per-lane descriptor chosen by control flow";
    let join = ctx.block_map[block].ok_or(WHY)?;
    let preds = ctx.p.blocks[block].preds.clone();
    let mut incoming = Vec::new();
    let mut common_root: Option<RootType> = None;
    for (&q, arg) in preds.iter().zip(args) {
        if ctx.block_map[q].is_none() {
            continue;
        }
        let pred_blk = ctx.tail_map[q].or(ctx.block_map[q]).ok_or(WHY)?;
        let addr = match arg {
            Some(Source::Loaded { load, first }) => {
                let saved = ctx.cur();
                ctx.set_cur(pred_blk);
                let res = load_addr_and_root(ctx, *load, *first);
                ctx.set_cur(saved);
                let (r, a) = res?;
                common_root = Some(r);
                a
            }
            Some(Source::Fetched { load, first }) => {
                let saved = ctx.cur();
                ctx.set_cur(pred_blk);
                let res = fetched_addr_and_root(ctx, *load, *first);
                ctx.set_cur(saved);
                let (r, a) = res?;
                common_root = Some(r);
                a
            }
            Some(Source::LanePhi {
                block: inner,
                args: inner_args,
            }) if depth > 0 => {
                let (r, a) = lane_phi_addr(ctx, *inner, inner_args, depth - 1)?;
                common_root = Some(r);
                a
            }
            None => ctx.b.const_u32(0),
            _ => return Err(WHY),
        };
        incoming.push((addr, pred_blk));
    }
    let root = common_root.ok_or(WHY)?;
    let u32_ty = ctx.b.ty_u32();
    let ptr_u32 = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let var = ctx.b.add_local_var(ptr_u32);
    let c0 = ctx.b.const_u32(0);
    ctx.b.emit(ctx.entry, op::STORE, &[var, c0]);
    for (addr, pred_blk) in incoming {
        ctx.b.emit(pred_blk, op::STORE, &[var, addr]);
    }
    let val = ctx.b.emit_res_front(join, op::LOAD, u32_ty, &[var]);
    Ok((root, val))
}

fn slot_stride_with_index(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
) -> Result<Option<(SpvId, SpvId)>, Why> {
    let Source::Loaded { load, first } = src else {
        return Ok(None);
    };
    let is_heap = ctx
        .scalar
        .get(load)
        .and_then(|a| ctx.native.layout.get(a.param))
        .is_some_and(|p| p.root == RootType::ResourceHeap);
    if !is_heap {
        return Ok(None);
    }
    note_layer_srv(ctx, SLOT_STRIDES);
    let slot = heap_index(ctx, *load, *first, false)?;
    let clamped = emit_umin_u32_c(ctx, slot, SLOT_STRIDES_COUNT - 1);
    let byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, clamped, 2);
    let (addr, size) = ctx.bda_global(GLOBAL_OFF_STRIDES);
    Ok(Some((slot, ctx.load_bda_u32_checked(addr, size, byte, true))))
}

fn view_shift(ctx: &mut LowerCtx<'_>, src: &Source) -> Result<Option<SpvId>, Why> {
    let index = match src {
        Source::Built { .. } | Source::Constant(_) => return Ok(None),
        Source::Loaded { load, first } => heap_index(ctx, *load, *first, false)?,
        Source::Phi { block, args } => descriptor_phi(ctx, *block, args, false, 8)?,
        Source::Select { scc, args } => select_index(ctx, *scc, args, false)?,
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
            lane_heap_index(ctx, src, false)?
        }
    };
    if !through_tables(ctx, src, false) {
        return Ok(Some(shift_at(ctx, index)));
    }
    let (is_in, _, offset) = in_heap(ctx, index);
    let sh = shift_at(ctx, index);
    let u32_ty = ctx.b.ty_u32();
    Ok(Some(ctx.b.emit_res(
        ctx.cur,
        op::SELECT,
        u32_ty,
        &[is_in, offset, sh],
    )))
}

fn shift_at(ctx: &mut LowerCtx<'_>, index: SpvId) -> SpvId {
    note_layer_srv(ctx, SLOT_SHIFTS);
    let clamped = emit_umin_u32_c(ctx, index, SLOT_STRIDES_COUNT - 1);
    let byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, clamped, 2);
    let (addr, size) = ctx.bda_global(GLOBAL_OFF_SHIFTS);
    ctx.load_bda_u32_checked(addr, size, byte, true)
}

fn shifted_offset(ctx: &mut LowerCtx<'_>, off: SpvId, shift: SpvId) -> SpvId {
    let biased = emit_u32_bin(ctx, op::I_ADD, off, shift);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let wrapped = ctx
        .b
        .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[biased, shift]);
    let oob = ctx.b.const_u32(RAW_OFFSET_CLAMP);
    ctx.b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[wrapped, oob, biased])
}

fn built_offset(ctx: &mut LowerCtx<'_>, src: &Source) -> Result<(u32, Option<SpvId>), Why> {
    match src {
        Source::Built { address, .. } => {
            let mut x = match address.dynamic {
                Some(v) => Some(ctx.u32_of(v)?),
                None => None,
            };
            if let Some(bias) = root_bias(ctx, address.param) {
                x = Some(match x {
                    Some(d) => emit_u32_bin(ctx, op::I_ADD, d, bias),
                    None => bias,
                });
            }
            Ok((address.offset, x))
        }
        _ => Ok((0, None)),
    }
}

fn root_bias(ctx: &mut LowerCtx<'_>, param: usize) -> Option<SpvId> {
    let rp = *ctx.native.layout.get(param)?;
    if rp.root != RootType::Descriptor {
        return None;
    }
    let kind = ctx
        .native
        .used
        .iter()
        .find(|u| u.user_data == rp.user_data)
        .map(|u| u.kind);
    let biased = match kind {
        Some(ResourceType::Uav) => true,
        Some(ResourceType::Srv) => crate::spill::is_spilled(ctx.native),
        _ => false,
    };
    biased.then(|| ctx.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
}

fn used_kind<'a>(ctx: &LowerCtx<'a>, src: &Source) -> Option<&'a UsedResource> {
    if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } = src
    {
        return used_kind(ctx, args.first()?);
    }
    if let Source::LanePhi { args, .. } = src {
        return args.iter().flatten().find_map(|a| used_kind(ctx, a));
    }
    if let Source::Built { address, .. } = src {
        let rp = ctx.native.layout.get(address.param)?;
        return ctx
            .native
            .used
            .iter()
            .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
    }
    let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
        return None;
    };
    let a = ctx.scalar.get(load)?;
    let rp = ctx.native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let dword = (a.offset / 4) + u32::from(*first);
    ctx.native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.user_data == rp.user_data
                && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

fn code_table_bounds(ctx: &LowerCtx<'_>) -> Result<(u32, u32), Why> {
    let first = ctx
        .res
        .scalar
        .iter()
        .map(|s| s.1)
        .chain(ctx.res.descriptors.iter().flat_map(|d| {
            d.source.leaves().into_iter().filter_map(|l| match l {
                Source::Built { address, .. } => Some(*address),
                _ => None,
            })
        }))
        .filter(|a| a.param == CODE)
        .map(|a| a.offset & !3)
        .min()
        .ok_or("a code table")?;
    let code_end = ctx
        .p
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .map(|i| i.machine.offset + 4 * i.machine.words.len())
        .max()
        .unwrap_or(0) as u32;
    let first = if (code_end as usize) < ctx.native.code.len() {
        first.max(code_end & !3)
    } else {
        first
    };
    let tail = ctx
        .native
        .code
        .get(first as usize..)
        .ok_or("a code table past the code")?;
    let len = tail.len().div_ceil(4) as u32;
    if len == 0 {
        return Err("a code table past the code");
    }
    Ok((first, len))
}

fn code_table_word(code: &[u8], first: u32, idx: u32) -> u32 {
    let start = first as usize + (idx as usize) * 4;
    let end = (start + 4).min(code.len());
    let mut w = [0u8; 4];
    let slice = &code[start..end];
    w[..slice.len()].copy_from_slice(slice);
    u32::from_le_bytes(w)
}

fn code_dword(ctx: &mut LowerCtx<'_>, byte: SpvId) -> Result<SpvId, Why> {
    if let Some(byte_val) = ctx.b.const_u32_value(byte) {
        let (base, len) = match ctx.code_table {
            Some((_, base, len)) => (base, len),
            None => code_table_bounds(ctx)?,
        };
        let rel = byte_val.wrapping_sub(base);
        let idx = (rel >> 2).min(len - 1);
        let word = code_table_word(&ctx.native.code, base, idx);
        return Ok(ctx.b.const_u32(word));
    }
    let (var, base, len) = match ctx.code_table {
        Some(t) => t,
        None => {
            let (first, len) = code_table_bounds(ctx)?;
            let words: Vec<u32> = ctx
                .native
                .code
                .get(first as usize..)
                .ok_or("a code table past the code")?
                .chunks(4)
                .map(|c| {
                    let mut w = [0u8; 4];
                    w[..c.len()].copy_from_slice(c);
                    u32::from_le_bytes(w)
                })
                .collect();
            let u32_ty = ctx.b.ty_u32();
            let arr_ty = ctx.b.ty(TypeKey::Array(u32_ty, len));
            let elems: Vec<SpvId> = words.iter().map(|&w| ctx.b.const_u32(w)).collect();
            let init = ctx.b.const_composite(arr_ty, &elems);
            let ptr_arr = ctx.b.ty_ptr(storage::PRIVATE, arr_ty);
            let var = ctx.b.add_private_var_init(ptr_arr, init);
            let t = (var, first, len);
            ctx.code_table = Some(t);
            t
        }
    };
    let rel = emit_u32_bin_c(ctx, op::I_SUB, byte, base);
    let idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, rel, 2);
    let clamped = emit_umin_u32_c(ctx, idx, len - 1);
    let u32_ty = ctx.b.ty_u32();
    let ptr_u32 = ctx.b.ty_ptr(storage::PRIVATE, u32_ty);
    let elem_ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_u32, &[var, clamped]);
    Ok(ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[elem_ptr]))
}

fn code_smem(ctx: &mut LowerCtx<'_>, inst: &Inst, a: Address) -> Result<(), Why> {
    let Fields::Smem {
        data: Some(Operand::Scalar { code, .. }),
        ..
    } = inst.fields
    else {
        return Err("a scalar load");
    };
    let count = smem_dword_count(
        inst.name()
            .strip_prefix("s_load_dword")
            .ok_or("a scalar load from the code")?,
    )?;
    let mut addr = ctx.b.const_u32(a.offset);
    if let Some(value) = a.dynamic {
        let mut d = ctx.u32_of(value)?;
        if is_vgpr_value(ctx, value) {
            ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
            ctx.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
            let u32_ty = ctx.b.ty_u32();
            let sg = ctx.b.const_u32(scope::SUBGROUP);
            d = ctx.b.emit_res(
                ctx.cur,
                op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                u32_ty,
                &[sg, d],
            );
        }
        addr = emit_u32_bin(ctx, op::I_ADD, addr, d);
    }
    for k in 0..count {
        let at = if k == 0 {
            addr
        } else {
            emit_u32_bin_c(ctx, op::I_ADD, addr, 4 * k)
        };
        let x = code_dword(ctx, at)?;
        ctx.write(inst, Reg::S(code + k as u8), SVal::U32(x));
    }
    Ok(())
}

fn address_plus(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId, off: i32) -> (SpvId, SpvId) {
    if off == 0 {
        return (lo, hi);
    }
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let k = ctx.b.const_u32(off as u32);
    let sum = emit_u32_bin(ctx, op::I_ADD, lo, k);
    let cmp_op = if off > 0 {
        op::U_LESS_THAN
    } else {
        op::U_GREATER_THAN
    };
    let wrapped = ctx.b.emit_res(ctx.cur, cmp_op, bool_ty, &[sum, lo]);
    let c1 = ctx.b.const_u32(1);
    let c0 = ctx.b.const_u32(0);
    let delta = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[wrapped, c1, c0]);
    let hi2 = emit_u32_bin(ctx, if off > 0 { op::I_ADD } else { op::I_SUB }, hi, delta);
    (sum, hi2)
}

fn memory_lookup(
    ctx: &mut LowerCtx<'_>,
    lo: SpvId,
    hi: SpvId,
    guard: Option<SpvId>,
) -> (RawTarget, SpvId) {
    note_layer_srv(ctx, SLOT_MEMORY);
    note_layer_uav(ctx, SLOT_FAULTS);
    let low = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, lo, 16);
    let high_m = emit_u32_bin_c(ctx, op::BITWISE_AND, hi, 0xFF);
    let high = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, high_m, 16);
    let raw_page = emit_u32_bin(ctx, op::BITWISE_OR, low, high);
    let page = emit_umin_u32_c(ctx, raw_page, MEMORY_PAGES - 1);
    let at = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, page, 3);
    let at4 = emit_u32_bin_c(ctx, op::I_ADD, at, 4);
    let (mem_addr, mem_size) = ctx.bda_global(GLOBAL_OFF_MEMORY);
    let copy = ctx.load_bda_u32_checked(mem_addr, mem_size, at, true);
    let start = ctx.load_bda_u32_checked(mem_addr, mem_size, at4, true);
    let bool_ty = ctx.b.ty_bool();
    let z0 = ctx.b.const_u32(0);
    let mut missing = ctx
        .b
        .emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[copy, z0]);
    if let Some(g) = guard {
        missing = ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[missing, g]);
    }
    let place = emit_u32_bin_c(ctx, op::U_MOD, page, MEMORY_FAULTS - 1);
    let place = emit_u32_bin_c(ctx, op::I_ADD, place, 1);
    let place_byte = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, place, 2);
    let (f_addr, f_size) = ctx.bda_global(GLOBAL_OFF_FAULTS);
    let (_, merge_blk) = ctx.begin_guarded(missing);
    ctx.store_bda_u32_checked(f_addr, f_size, place_byte, page);
    ctx.end_guarded(merge_blk);
    let base = ctx.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
    let slot = emit_u32_bin(ctx, op::I_ADD, base, copy);
    let within = emit_u32_bin_c(ctx, op::BITWISE_AND, lo, 0xFFFF);
    let byte = emit_u32_bin(ctx, op::I_ADD, start, within);
    (
        RawTarget::Set0 {
            slot,
            non_uniform: true,
        },
        byte,
    )
}

fn memory_smem(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), Why> {
    let Fields::Smem {
        data: Some(Operand::Scalar { code, .. }),
        base: Operand::Scalar { code: base, .. },
        offset,
        soffset,
        ..
    } = inst.fields
    else {
        return Err("a scalar load from memory");
    };
    let count = smem_dword_count(
        inst.name()
            .strip_prefix("s_load_dword")
            .ok_or("a scalar memory access by address")?,
    )?;
    let mut lo = ctx.u32_of(inst.read(Reg::S(base)).ok_or("an address not in SGPRs")?)?;
    let mut hi = ctx.u32_of(
        inst.read(Reg::S(base + 1))
            .ok_or("an address not in SGPRs")?,
    )?;
    if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
        let so = operand_u32(ctx, inst, &soffset)?;
        let sum = emit_u32_bin(ctx, op::I_ADD, lo, so);
        let bool_ty = ctx.b.ty_bool();
        let u32_ty = ctx.b.ty_u32();
        let carry_b = ctx
            .b
            .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[sum, lo]);
        let c1 = ctx.b.const_u32(1);
        let c0 = ctx.b.const_u32(0);
        let carry = ctx
            .b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[carry_b, c1, c0]);
        hi = emit_u32_bin(ctx, op::I_ADD, hi, carry);
        lo = sum;
    }
    for first in (0..count).step_by(4) {
        let n = (count - first).min(4);
        let (alo, ahi) = address_plus(ctx, lo, hi, offset + 4 * first as i32);
        let (target, byte) = memory_lookup(ctx, alo, ahi, None);
        let prepared = prepare_raw_read(ctx, target, true);
        for k in 0..n {
            let at = if k == 0 {
                byte
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, byte, 4 * k)
            };
            let val = load_prepared_raw_u32(ctx, prepared, at);
            ctx.write(inst, Reg::S(code + (first + k) as u8), SVal::U32(val));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn memory_flat(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    site: Site,
    dst: &Option<Operand>,
    addr: &Option<Operand>,
    data: &Option<Operand>,
    offset: i16,
    glc: bool,
) -> Result<(), Why> {
    let Some(Operand::Vector { reg: areg, .. }) = *addr else {
        return Err("a global address not in VGPRs");
    };
    let lo0 = vreg_u32(ctx, inst, areg)?;
    let hi0 = vreg_u32(ctx, inst, areg + 1)?;
    let (lo, hi) = address_plus(ctx, lo0, hi0, i32::from(offset));
    let guard = ctx.guard(site.0, site.1);
    let name = inst.name();
    let dwords = |rest: &str| match rest {
        "dword" => Ok(1u8),
        "dwordx2" => Ok(2),
        "dwordx3" => Ok(3),
        "dwordx4" => Ok(4),
        _ => Err(name),
    };
    if let Some(rest) = name.strip_prefix("global_load_") {
        let n = dwords(rest)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let (target, byte) = memory_lookup(ctx, lo, hi, guard);
        let prepared = prepare_raw_read(ctx, target, true);
        for k in 0..n {
            let at = if k == 0 {
                byte
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, byte, 4 * u32::from(k))
            };
            let val = load_prepared_raw_u32(ctx, prepared, at);
            ctx.write_guarded(inst, Reg::V(reg + k), val, guard);
        }
        return Ok(());
    }
    if let Some(rest) = name.strip_prefix("global_store_") {
        let n = dwords(rest)?;
        let vals = vgprs_u32(ctx, inst, data.as_ref().ok_or("global store data")?, n)?;
        ctx.writes_uavs = true;
        let (target, byte) = memory_lookup(ctx, lo, hi, guard);
        let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
        for (k, val) in vals.into_iter().enumerate() {
            let at = emit_u32_bin_c(ctx, op::I_ADD, byte, 4 * k as u32);
            store_raw_u32(ctx, target, at, val);
        }
        if let Some((_, merge)) = guarded_blk {
            ctx.end_guarded(merge);
        }
        return Ok(());
    }
    let op_name = name.strip_prefix("global_atomic_").ok_or(name)?;
    ctx.writes_uavs = true;
    let d = data.as_ref().ok_or("global atomic data")?;
    let back = match (*dst, glc) {
        (Some(Operand::Vector { reg, .. }), true) => Some(reg),
        _ => None,
    };
    let old = back
        .and_then(|reg| inst.read(Reg::V(reg)))
        .and_then(|v| ctx.u32_of(v).ok())
        .unwrap_or_else(|| ctx.b.const_u32(0));
    let (target, byte) = memory_lookup(ctx, lo, hi, guard);
    let pre_blk = ctx.cur;
    let guarded_blk = guard.map(|g| ctx.begin_guarded(g));
    let was = if matches!(op_name, "fmin" | "fmax") {
        let v = vgprs_u32(ctx, inst, d, 1)?[0];
        global_float_min_max(ctx, target, byte, v, op_name == "fmax")
    } else {
        let kind = parse_atomic_suffix(op_name).ok_or(name)?;
        if matches!(kind, AtomicKind::CmpSwap) {
            let vals = vgprs_u32(ctx, inst, d, 2)?;
            atomic_raw_u32(ctx, target, byte, kind, vals[0], Some(vals[1]))
        } else {
            let v = vgprs_u32(ctx, inst, d, 1)?[0];
            atomic_raw_u32(ctx, target, byte, kind, v, None)
        }
    };
    let then_end = ctx.cur;
    let final_res = if let Some((_, merge)) = guarded_blk {
        ctx.end_guarded(merge);
        let u32_ty = ctx.b.ty_u32();
        let phi = ctx.b.emit_phi(merge, u32_ty);
        ctx.b
            .set_phi_operands(merge, phi, &[(was, then_end), (old, pre_blk)]);
        phi
    } else {
        was
    };
    if let Some(reg) = back {
        ctx.write(inst, Reg::V(reg), SVal::U32(final_res));
    }
    Ok(())
}

fn global_float_min_max(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte: SpvId,
    v: SpvId,
    is_max: bool,
) -> SpvId {
    let head = ctx.cur;
    let first = load_raw_u32(ctx, target, byte, true);
    let lp = ctx.b.new_block();
    let cont = ctx.b.new_block();
    let done = ctx.b.new_block();
    ctx.b.terminate_branch(head, lp);
    ctx.set_cur(lp);
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let seen = ctx.b.emit_phi(lp, u32_ty);
    let iter = ctx.b.emit_phi(lp, u32_ty);
    let fv = ctx.as_f32(v);
    let fseen = ctx.as_f32(seen);
    let pick_op = if is_max {
        glsl_op::F_MAX
    } else {
        glsl_op::F_MIN
    };
    let wanted_f = ctx.b.emit_glsl(lp, pick_op, f32_ty, &[fseen, fv]);
    let wanted = ctx.as_u32(wanted_f);
    let found = atomic_raw_u32(ctx, target, byte, AtomicKind::CmpSwap, wanted, Some(seen));
    let n1 = emit_u32_bin_c(ctx, op::I_ADD, iter, 1);
    let lost = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[found, seen]);
    let lim = ctx.b.const_u32(1 << 16);
    let more = ctx
        .b
        .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[n1, lim]);
    let again = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[lost, more]);
    ctx.b
        .terminate_loop_branch(ctx.cur, done, cont, Some((again, cont, done)), None);
    ctx.b.terminate_branch(cont, lp);
    ctx.b
        .set_phi_operands(lp, seen, &[(first, head), (found, cont)]);
    let z0 = ctx.b.const_u32(0);
    ctx.b
        .set_phi_operands(lp, iter, &[(z0, head), (n1, cont)]);
    ctx.set_cur(done);
    found
}

fn descriptor_data(ctx: &mut LowerCtx<'_>, inst: &Inst, site: Site) -> Result<(), Why> {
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

fn view_address(ctx: &mut LowerCtx<'_>, site: Site) -> Option<(SpvId, SpvId)> {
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

fn read_as_numbers(ctx: &LowerCtx<'_>, site: Site, inst: &Inst) -> bool {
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

fn parse_atomic_suffix(s: &str) -> Option<AtomicKind> {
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

fn parse_buffer_atomic(name: &str) -> Result<Option<(AtomicKind, bool)>, Why> {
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
fn lower_buffer_narrow(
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
fn lower_buffer_atomic(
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

fn join_u64(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId) -> SpvId {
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

fn split_u64(ctx: &mut LowerCtx<'_>, v: SpvId) -> (SpvId, SpvId) {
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

fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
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

fn format_load(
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

fn read_only_as_halves(ctx: &LowerCtx<'_>, value: Value) -> bool {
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

fn moves_halves(ctx: &LowerCtx<'_>, inst: &Inst) -> bool {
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

fn half_place(ctx: &LowerCtx<'_>, src: &Source, inst: &Inst) -> Option<(u8, u32)> {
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

fn read_addr_u32(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    regs: &[u8],
    idx: usize,
) -> Result<SpvId, Why> {
    let r = *regs.get(idx).ok_or("an image address")?;
    vreg_u32(ctx, inst, r)
}

fn read_addr_packed(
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

fn read_addr_coords_u32(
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

fn build_int_coord(ctx: &mut LowerCtx<'_>, coords: &[SpvId]) -> SpvId {
    let icoords: Vec<SpvId> = coords.iter().map(|&c| ctx.as_i32(c)).collect();
    if icoords.len() == 1 {
        icoords[0]
    } else {
        let vec_ty = ctx.b.ty_vec(ScalarTy::I32, icoords.len() as u8);
        ctx.b
            .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, &icoords)
    }
}

fn build_float_coord(ctx: &mut LowerCtx<'_>, coords: &[SpvId]) -> SpvId {
    if coords.len() == 1 {
        coords[0]
    } else {
        let vec_ty = ctx.b.ty_vec(ScalarTy::F32, coords.len() as u8);
        ctx.b
            .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, coords)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_image_atomic(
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

fn query_image_dims(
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

fn load_sampler(ctx: &mut LowerCtx<'_>, src: &Source, is_cmp: bool) -> Result<(SpvId, bool), Why> {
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

#[allow(clippy::too_many_arguments)]
fn lower_image_sample(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    site: Site,
    src: &Source,
    regs: &[u8],
    data: &Operand,
    dmask: u8,
    spv_dim: u32,
    arrayed: bool,
    coords: usize,
    spatial: usize,
    unorm: bool,
    a16: bool,
    d16: bool,
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let name = inst.name();
    let is_ps = ctx.native.stage == HwStage::Ps;
    let has_cl = name.ends_with("_cl");
    let offset_word = name.ends_with("_o");
    let is_cmp = matches!(
        name,
        "image_sample_c" | "image_sample_c_cl" | "image_sample_c_lz" | "image_gather4_c_lz"
    );
    let is_gather = name.starts_with("image_gather4");
    let is_lod_query = name == "image_get_lod";
    if is_lod_query && !is_ps {
        return Err("image_get_lod outside pixel shader");
    }
    if is_cmp && (a16 || dmask.count_ones() != 1) {
        return Err("a comparison sample of 16-bit coordinates or several channels");
    }
    if spv_dim == dim::CUBE && (unorm || is_lod_query) {
        return Err("a cube sample with texel coordinates or a level query");
    }
    let (img_slot, img_nu) = resolve_slot(ctx, src, false, true)?;
    let scalar = if is_gather && !is_cmp {
        infer_image_load_ty(ctx, inst, src, data, 0xF, d16)
    } else {
        ScalarTy::F32
    };
    let img_key = ImageKey {
        sampled_ty: scalar,
        dim: spv_dim,
        depth: u32::from(is_cmp),
        arrayed,
        ms: false,
        sampled: 1,
        format: img_fmt::UNKNOWN,
    };
    let img_ty = ctx.b.ty(TypeKey::Image(img_key));
    let img = load_set0_image(ctx, BIND_SAMPLED_IMAGE, img_key, img_slot, img_nu);
    let ss = ctx
        .descriptors
        .get(&(site, true))
        .copied()
        .ok_or("an untracked sampler")?;
    let (samp, samp_nu) = load_sampler(ctx, ss, is_cmp)?;
    let sampled_ty = ctx.b.ty(TypeKey::SampledImage(img_ty));
    let sampled_img = ctx
        .b
        .emit_res(ctx.cur, op::SAMPLED_IMAGE, sampled_ty, &[img, samp]);
    if img_nu || samp_nu {
        decorate_non_uniform(ctx, sampled_img);
    }
    let has_bias = name.starts_with("image_sample_b");
    let has_grad = matches!(name, "image_sample_d" | "image_sample_d_cl");
    let first = usize::from(offset_word) + usize::from(has_bias) + usize::from(is_cmp);
    let grads = if spv_dim == dim::CUBE { 2 } else { spatial };
    let deriv_regs = if has_grad {
        if a16 { grads.div_ceil(2) } else { grads }
    } else {
        0
    };
    let coord_base = first + 2 * deriv_regs;
    let to_f32 = |ctx: &mut LowerCtx<'_>, x: SpvId| {
        if a16 {
            unpack_f16_lo(ctx, x)
        } else {
            ctx.as_f32(x)
        }
    };
    let coord_regs = if a16 { coords.div_ceil(2) } else { coords };
    let raw_coords: Vec<SpvId> = (0..coord_regs)
        .map(|j| read_addr_u32(ctx, inst, regs, coord_base + j))
        .collect::<Result<_, _>>()?;
    let cs = make_sample_coords(
        ctx,
        img,
        spv_dim,
        arrayed,
        coords,
        spatial,
        unorm,
        a16,
        &raw_coords,
    );
    if is_lod_query {
        ctx.b.require_cap(cap::IMAGE_QUERY);
        let lod_coord = build_float_coord(ctx, &cs[..spatial]);
        let v2f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
        let f32_ty = ctx.b.ty_f32();
        let lod_res = ctx.b.emit_res(
            ctx.cur,
            op::IMAGE_QUERY_LOD,
            v2f32,
            &[sampled_img, lod_coord],
        );
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
            let f = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[lod_res, ch]);
            let u = ctx.as_u32(f);
            ctx.write_guarded(inst, Reg::V(reg + k as u8), u, guard);
        }
        return Ok(());
    }
    let off_count = if spv_dim == dim::CUBE {
        0
    } else {
        spatial.min(3)
    };
    let (const_off, dyn_offsets): (Option<SpvId>, Option<Vec<SpvId>>) =
        if offset_word && off_count > 0 {
            let w = read_addr_u32(ctx, inst, regs, 0)?;
            let folded = ctx.b.const_u32_value(w).and_then(|val| {
                let fields: Vec<i32> = (0..off_count)
                    .map(|k| {
                        let x = ((val >> (8 * k)) & 0x3F) as i32;
                        if x >= 32 { x - 64 } else { x }
                    })
                    .collect();
                fields.iter().all(|&f| (-8..=7).contains(&f)).then_some(fields)
            });
            if let Some(fields) = folded {
                let elems: Vec<SpvId> = fields.iter().map(|&f| ctx.b.const_i32(f)).collect();
                let co = if off_count == 1 {
                    elems[0]
                } else {
                    let vty = ctx.b.ty_vec(ScalarTy::I32, off_count as u8);
                    ctx.b.const_composite(vty, &elems)
                };
                (Some(co), Some(elems))
            } else {
                let mut os = Vec::with_capacity(off_count);
                for &at in [26u32, 18, 10].iter().take(off_count) {
                    let t = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, w, at);
                    let s = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, 26);
                    os.push(ctx.as_i32(s));
                }
                (None, Some(os))
            }
        } else {
            (None, None)
        };
    let min_lod = if has_cl {
        ctx.b.require_cap(cap::MIN_LOD);
        let x = read_addr_packed(ctx, inst, regs, coord_base, coords, a16)?;
        Some(to_f32(ctx, x))
    } else {
        None
    };
    let coord_vec = build_float_coord(ctx, &cs[..coords]);
    if is_gather {
        if name == "image_gather4" {
            return Err("a gather with implicit level");
        }
        if dmask.count_ones() != 1 {
            return Err("a gather of several channels");
        }
        if matches!(name, "image_gather4_l" | "image_gather4_l_o") {
            if spatial != 2 || coords != 2 + usize::from(arrayed) {
                return Err("an explicit-level gather on this dimension");
            }
            let lod_x = read_addr_packed(ctx, inst, regs, coord_base, coords, a16)?;
            let lod_f = to_f32(ctx, lod_x);
            let res = gather4_level_as_fetches(
                ctx,
                img,
                &cs,
                arrayed,
                lod_f,
                dyn_offsets.as_deref(),
                dmask.trailing_zeros(),
                scalar,
            );
            write_image_result(ctx, inst, data, res, 0xF, d16, false, scalar, guard)?;
            return Ok(());
        }
        let vec4_ty = ctx.b.ty_vec(scalar, 4);
        let mut args = vec![sampled_img, coord_vec];
        if is_cmp {
            let ref_u = read_addr_u32(ctx, inst, regs, first - 1)?;
            args.push(ctx.as_f32(ref_u));
        } else {
            args.push(ctx.b.const_u32(dmask.trailing_zeros()));
        }
        if let Some(co) = const_off {
            args.push(img_op::CONST_OFFSET);
            args.push(co);
        } else if let Some(os) = &dyn_offsets {
            ctx.b.require_cap(cap::IMAGE_GATHER_EXTENDED);
            args.push(img_op::OFFSET);
            let off_vec = if os.len() == 1 {
                os[0]
            } else {
                let vty = ctx.b.ty_vec(ScalarTy::I32, os.len() as u8);
                ctx.b.emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vty, os)
            };
            args.push(off_vec);
        }
        let opc = if is_cmp {
            op::IMAGE_DREF_GATHER
        } else {
            op::IMAGE_GATHER
        };
        let res = ctx.b.emit_res(ctx.cur, opc, vec4_ty, &args);
        write_image_result(ctx, inst, data, res, 0xF, d16, false, scalar, guard)?;
        return Ok(());
    }
    let adj_coord_vec = if const_off.is_none()
        && let Some(os) = &dyn_offsets
    {
        let lod0 = ctx.b.const_u32(0);
        let dims = query_image_dims(ctx, img, spv_dim, arrayed, false, Some(lod0));
        let f32_ty = ctx.b.ty_f32();
        let mut shifted = cs.clone();
        for k in 0..os.len().min(spatial) {
            let of = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[os[k]]);
            let df = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[k]]);
            let delta = ctx.b.emit_res(ctx.cur, op::F_DIV, f32_ty, &[of, df]);
            shifted[k] = ctx
                .b
                .emit_res(ctx.cur, op::F_ADD, f32_ty, &[shifted[k], delta]);
        }
        build_float_coord(ctx, &shifted[..coords])
    } else {
        coord_vec
    };
    let vec4_f32 = ctx.b.ty_vec(ScalarTy::F32, 4);
    let f32_ty = ctx.b.ty_f32();
    let res = match name {
        "image_sample" | "image_sample_o" | "image_sample_cl" if is_ps => {
            let mut args = vec![sampled_img, adj_coord_vec];
            if const_off.is_some() || min_lod.is_some() {
                let mut mask = 0u32;
                let mask_idx = args.len();
                args.push(0);
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                if let Some(ml) = min_lod {
                    mask |= img_op::MIN_LOD;
                    args.push(ml);
                }
                args[mask_idx] = mask;
            }
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample" | "image_sample_o" | "image_sample_cl" | "image_sample_b"
        | "image_sample_b_cl"
            if ctx.native.stage == HwStage::Cs =>
        {
            let bias = if has_bias {
                let raw_b = read_addr_u32(ctx, inst, regs, usize::from(offset_word))?;
                let b = if a16 {
                    let lo = emit_u32_bin_c(ctx, op::BITWISE_AND, raw_b, 0xFFFF);
                    unpack_f16_lo(ctx, lo)
                } else {
                    ctx.as_f32(raw_b)
                };
                Some(ctx.b.emit_glsl(ctx.cur, glsl_op::EXP2, f32_ty, &[b]))
            } else {
                None
            };
            ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
            ctx.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
            let sg = ctx.b.const_u32(scope::SUBGROUP);
            let u32_ty = ctx.b.ty_u32();
            let mut q0 = Vec::with_capacity(raw_coords.len());
            let mut q1 = Vec::with_capacity(raw_coords.len());
            let mut q2 = Vec::with_capacity(raw_coords.len());
            let q0_c = ctx.b.const_u32(0);
            let q1_c = ctx.b.const_u32(1);
            let q2_c = ctx.b.const_u32(2);
            for &x in &raw_coords {
                q0.push(ctx.b.emit_res(
                    ctx.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    u32_ty,
                    &[sg, x, q0_c],
                ));
                q1.push(ctx.b.emit_res(
                    ctx.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    u32_ty,
                    &[sg, x, q1_c],
                ));
                q2.push(ctx.b.emit_res(
                    ctx.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    u32_ty,
                    &[sg, x, q2_c],
                ));
            }
            let c0 =
                make_sample_coords(ctx, img, spv_dim, arrayed, coords, spatial, unorm, a16, &q0);
            let c1 =
                make_sample_coords(ctx, img, spv_dim, arrayed, coords, spatial, unorm, a16, &q1);
            let c2 =
                make_sample_coords(ctx, img, spv_dim, arrayed, coords, spatial, unorm, a16, &q2);
            let g_len = if spv_dim == dim::CUBE { 3 } else { spatial };
            let mut dx_v = Vec::with_capacity(g_len);
            let mut dy_v = Vec::with_capacity(g_len);
            for k in 0..g_len {
                let mut dx = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[c1[k], c0[k]]);
                let mut dy = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[c2[k], c0[k]]);
                if let Some(s) = bias {
                    dx = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[dx, s]);
                    dy = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[dy, s]);
                }
                dx_v.push(dx);
                dy_v.push(dy);
            }
            let dx_arg = build_float_coord(ctx, &dx_v);
            let dy_arg = build_float_coord(ctx, &dy_v);
            let mut mask = img_op::GRAD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, dx_arg, dy_arg];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            if let Some(ml) = min_lod {
                mask |= img_op::MIN_LOD;
                args.push(ml);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample" | "image_sample_o" | "image_sample_cl" => {
            let f0 = ctx.b.const_f32(0);
            let mut mask = img_op::LOD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, f0];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample_b" | "image_sample_b_cl" => {
            let raw_b = read_addr_u32(ctx, inst, regs, usize::from(offset_word))?;
            let bias = if a16 {
                let lo = emit_u32_bin_c(ctx, op::BITWISE_AND, raw_b, 0xFFFF);
                unpack_f16_lo(ctx, lo)
            } else {
                ctx.as_f32(raw_b)
            };
            if is_ps {
                let mut mask = img_op::BIAS;
                let mut args = vec![sampled_img, adj_coord_vec, 0, bias];
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                if let Some(ml) = min_lod {
                    mask |= img_op::MIN_LOD;
                    args.push(ml);
                }
                args[2] = mask;
                ctx.b
                    .emit_res(ctx.cur, op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4_f32, &args)
            } else {
                let mut mask = img_op::LOD;
                let mut args = vec![sampled_img, adj_coord_vec, 0, bias];
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                args[2] = mask;
                ctx.b
                    .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
            }
        }
        "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => {
            let lod = if name == "image_sample_l" {
                let x = read_addr_packed(ctx, inst, regs, coord_base, coords, a16)?;
                to_f32(ctx, x)
            } else {
                ctx.b.const_f32(0)
            };
            let mut mask = img_op::LOD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, lod];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample_d" | "image_sample_d_cl" if spv_dim == dim::CUBE => {
            let mut lens = [0u32; 2];
            for (axis, slot) in lens.iter_mut().enumerate() {
                let mut sum = ctx.b.const_f32(0);
                for k in 0..2 {
                    let x = read_addr_packed(ctx, inst, regs, first + axis * deriv_regs, k, a16)?;
                    let xf = to_f32(ctx, x);
                    let sq = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[xf, xf]);
                    sum = ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[sum, sq]);
                }
                *slot = ctx.b.emit_glsl(ctx.cur, glsl_op::SQRT, f32_ty, &[sum]);
            }
            let longer = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[lens[0], lens[1]]);
            let lod0 = ctx.b.const_u32(0);
            let dims = query_image_dims(ctx, img, spv_dim, arrayed, false, Some(lod0));
            let wf = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[0]]);
            let texels = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[longer, wf]);
            let mut lod = ctx.b.emit_glsl(ctx.cur, glsl_op::LOG2, f32_ty, &[texels]);
            if let Some(ml) = min_lod {
                lod = ctx.b.emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[lod, ml]);
            }
            ctx.b.emit_res(
                ctx.cur,
                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                vec4_f32,
                &[sampled_img, adj_coord_vec, img_op::LOD, lod],
            )
        }
        "image_sample_d" | "image_sample_d_cl" => {
            let mut dx_v = Vec::with_capacity(spatial);
            let mut dy_v = Vec::with_capacity(spatial);
            for k in 0..spatial {
                let gx = read_addr_packed(ctx, inst, regs, first, k, a16)?;
                let gy = read_addr_packed(ctx, inst, regs, first + deriv_regs, k, a16)?;
                dx_v.push(to_f32(ctx, gx));
                dy_v.push(to_f32(ctx, gy));
            }
            let dx_arg = build_float_coord(ctx, &dx_v);
            let dy_arg = build_float_coord(ctx, &dy_v);
            let mut mask = img_op::GRAD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, dx_arg, dy_arg];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            if let Some(ml) = min_lod {
                mask |= img_op::MIN_LOD;
                args.push(ml);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample_c" | "image_sample_c_cl" if is_ps => {
            let ref_u = read_addr_u32(ctx, inst, regs, first - 1)?;
            let dref = ctx.as_f32(ref_u);
            let mut args = vec![sampled_img, adj_coord_vec, dref];
            if const_off.is_some() || min_lod.is_some() {
                let mut mask = 0u32;
                let mask_idx = args.len();
                args.push(0);
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                if let Some(ml) = min_lod {
                    mask |= img_op::MIN_LOD;
                    args.push(ml);
                }
                args[mask_idx] = mask;
            }
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, f32_ty, &args)
        }
        "image_sample_c_lz" | "image_sample_c" | "image_sample_c_cl" => {
            let ref_u = read_addr_u32(ctx, inst, regs, first - 1)?;
            let dref = ctx.as_f32(ref_u);
            let f0 = ctx.b.const_f32(0);
            let mut mask = img_op::LOD;
            let mut args = vec![sampled_img, adj_coord_vec, dref, 0, f0];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            args[3] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, f32_ty, &args)
        }
        _ => return Err(name),
    };
    write_image_result(ctx, inst, data, res, dmask, d16, is_cmp, ScalarTy::F32, guard)
}

#[allow(clippy::too_many_arguments)]
fn make_sample_coords(
    ctx: &mut LowerCtx<'_>,
    img: SpvId,
    spv_dim: u32,
    arrayed: bool,
    coords: usize,
    spatial: usize,
    unorm: bool,
    a16: bool,
    raw: &[SpvId],
) -> Vec<SpvId> {
    let mut cs = Vec::with_capacity(coords);
    for k in 0..coords {
        let mut x = raw[if a16 { k / 2 } else { k }];
        if a16 {
            let sh = ctx.b.const_u32(16 * (k as u32 % 2));
            let t = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, x, sh);
            x = emit_u32_bin_c(ctx, op::BITWISE_AND, t, 0xFFFF);
            cs.push(unpack_f16_lo(ctx, x));
        } else {
            cs.push(ctx.as_f32(x));
        }
    }
    if spv_dim == dim::CUBE {
        let dir = cube_direction(ctx, cs[0], cs[1], cs[2]);
        cs[0] = dir[0];
        cs[1] = dir[1];
        cs[2] = dir[2];
    }
    if unorm {
        let lod0 = ctx.b.const_u32(0);
        let dims = query_image_dims(ctx, img, spv_dim, arrayed, false, Some(lod0));
        let f32_ty = ctx.b.ty_f32();
        for k in 0..spatial {
            let df = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[k]]);
            cs[k] = ctx.b.emit_res(ctx.cur, op::F_DIV, f32_ty, &[cs[k], df]);
        }
    }
    cs
}

fn cube_direction(ctx: &mut LowerCtx<'_>, s: SpvId, t: SpvId, face: SpvId) -> [SpvId; 3] {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let two = ctx.b.const_f32(2.0f32.to_bits());
    let three = ctx.b.const_f32(3.0f32.to_bits());
    let u = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[s, two]);
    let u = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[u, three]);
    let v = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[t, two]);
    let v = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[v, three]);
    let nu = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[u]);
    let nv = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[v]);
    let one = ctx.b.const_f32(1.0f32.to_bits());
    let mone = ctx.b.const_f32((-1.0f32).to_bits());
    let f = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[face]);
    let table = [
        [one, mone, u, u, u, nu],
        [nv, nv, one, mone, nv, nv],
        [nu, u, v, nv, one, mone],
    ];
    table.map(|row| {
        let mut r = row[0];
        for (n, &x) in row.iter().enumerate().skip(1) {
            let kn = ctx.b.const_u32(n as u32);
            let eq = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[f, kn]);
            r = ctx.b.emit_res(ctx.cur, op::SELECT, f32_ty, &[eq, x, r]);
        }
        r
    })
}

fn gather4_level_as_fetches(
    ctx: &mut LowerCtx<'_>,
    img: SpvId,
    cs: &[SpvId],
    arrayed: bool,
    lod_f: SpvId,
    offsets: Option<&[SpvId]>,
    ch: u32,
    scalar: ScalarTy,
) -> SpvId {
    let f32_ty = ctx.b.ty_f32();
    let i32_ty = ctx.b.ty_i32();
    let u32_ty = ctx.b.ty_u32();
    let vec4_ty = ctx.b.ty_vec(scalar, 4);
    let elem_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let coord_ty = ctx.b.ty_vec(ScalarTy::I32, if arrayed { 3 } else { 2 });
    let zero_f = ctx.b.const_f32(0);
    let half_f = ctx.b.const_f32(0.5f32.to_bits());
    let one_f = ctx.b.const_f32(1.0f32.to_bits());
    let lod = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[lod_f, zero_f]);
    let lod = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::ROUND_EVEN, f32_ty, &[lod]);
    let mip_u = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[lod]);
    let mip_i = ctx.as_i32(mip_u);
    let dims = query_image_dims(ctx, img, dim::DIM_2D, arrayed, false, Some(mip_u));
    let mut lo = [0u32; 2];
    let mut hi = [0u32; 2];
    for k in 0..2 {
        let nf = ctx
            .b
            .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[k]]);
        let last = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[nf, one_f]);
        let t = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[cs[k], nf]);
        let t = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[t, half_f]);
        let mut first = ctx.b.emit_glsl(ctx.cur, glsl_op::FLOOR, f32_ty, &[t]);
        if let Some(os) = offsets {
            let by = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[os[k]]);
            first = ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[first, by]);
        }
        let next = ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[first, one_f]);
        for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
            let c0 = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[x, zero_f]);
            let c1 = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::F_MIN, f32_ty, &[c0, last]);
            *slot = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, i32_ty, &[c1]);
        }
    }
    let layer_i = arrayed.then(|| {
        let nf = ctx
            .b
            .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[2]]);
        let last = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[nf, one_f]);
        let r = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::ROUND_EVEN, f32_ty, &[cs[2]]);
        let c0 = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[r, zero_f]);
        let c1 = ctx.b.emit_glsl(ctx.cur, glsl_op::F_MIN, f32_ty, &[c0, last]);
        ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, i32_ty, &[c1])
    });
    let texels = [
        (lo[0], hi[1]),
        (hi[0], hi[1]),
        (hi[0], lo[1]),
        (lo[0], lo[1]),
    ];
    let mut g = [0u32; 4];
    for (slot, (x, y)) in g.iter_mut().zip(texels) {
        let cv = if let Some(layer) = layer_i {
            ctx.b
                .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, coord_ty, &[x, y, layer])
        } else {
            ctx.b
                .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, coord_ty, &[x, y])
        };
        let r = ctx.b.emit_res(
            ctx.cur,
            op::IMAGE_FETCH,
            vec4_ty,
            &[img, cv, img_op::LOD, mip_i],
        );
        *slot = ctx
            .b
            .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, elem_ty, &[r, ch]);
    }
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec4_ty, &g)
}

#[allow(clippy::too_many_arguments)]
fn write_image_result(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    data: &Operand,
    res: SpvId,
    dmask: u8,
    d16: bool,
    scalar_dref: bool,
    scalar: ScalarTy,
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let Operand::Vector { reg, .. } = *data else {
        return Err("an image result");
    };
    let elem_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let mut xs = Vec::new();
    if scalar_dref {
        xs.push(if d16 {
            pack_f32_to_f16(ctx, res)
        } else {
            ctx.as_u32(res)
        });
    } else {
        for ch in (0..4u32).filter(|ch| dmask >> ch & 1 != 0) {
            let c = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, elem_ty, &[res, ch]);
            let u = if d16 {
                match scalar {
                    ScalarTy::F32 => pack_f32_to_f16(ctx, c),
                    ScalarTy::U32 => emit_u32_bin_c(ctx, op::BITWISE_AND, c, 0xFFFF),
                    ScalarTy::I32 => {
                        let bits = ctx.as_u32(c);
                        emit_u32_bin_c(ctx, op::BITWISE_AND, bits, 0xFFFF)
                    }
                    _ => pack_f32_to_f16(ctx, c),
                }
            } else {
                match scalar {
                    ScalarTy::U32 => c,
                    _ => ctx.as_u32(c),
                }
            };
            xs.push(u);
        }
    }
    if d16 {
        let k16 = ctx.b.const_u32(16);
        xs = xs
            .chunks(2)
            .map(|p| match *p {
                [lo, hi] => {
                    let hi_sh = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
                    emit_u32_bin(ctx, op::BITWISE_OR, lo, hi_sh)
                }
                _ => p[0],
            })
            .collect();
    }
    for (k, x) in xs.into_iter().enumerate() {
        ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
    }
    Ok(())
}

fn lds_dword_ptr(ctx: &mut LowerCtx<'_>, addr: SpvId, bytes: u32) -> SpvId {
    let at = if bytes == 0 {
        addr
    } else {
        emit_u32_bin_c(ctx, op::I_ADD, addr, bytes)
    };
    let idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, at, 2);
    let max_idx = ctx.b.const_u32(ctx.lds_dwords.max(1) - 1);
    let clamped = emit_umin_u32(ctx, idx, max_idx);
    let lds_var = ctx.lds_var();
    let u32_ty = ctx.b.ty_u32();
    let ptr_ty = ctx.b.ty_ptr(storage::WORKGROUP, u32_ty);
    ctx.b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[lds_var, clamped])
}

fn lds_float_min_max(ctx: &mut LowerCtx<'_>, ptr: SpvId, data: SpvId, is_max: bool) -> SpvId {
    let pre = ctx.cur;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let init = ctx.b.emit_res(pre, op::LOAD, u32_ty, &[ptr]);
    let lp = ctx.b.new_block();
    let cont = ctx.b.new_block();
    let exit = ctx.b.new_block();
    ctx.b.terminate_branch(pre, lp);
    ctx.set_cur(lp);
    let old = ctx.b.emit_phi(lp, u32_ty);
    let new = lds_float_pick(ctx, old, data, is_max);
    let wg = ctx.b.const_u32(scope::WORKGROUP);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    let prev = ctx.b.emit_res(
        lp,
        op::ATOMIC_COMPARE_EXCHANGE,
        u32_ty,
        &[ptr, wg, sem, sem, new, old],
    );
    let done = ctx.b.emit_res(lp, op::I_EQUAL, bool_ty, &[prev, old]);
    ctx.b
        .terminate_loop_branch(lp, exit, cont, Some((done, exit, cont)), None);
    ctx.b.terminate_branch(cont, lp);
    ctx.b
        .set_phi_operands(lp, old, &[(init, pre), (prev, cont)]);
    ctx.set_cur(exit);
    old
}

fn lds_float_pick(ctx: &mut LowerCtx<'_>, mem: SpvId, data: SpvId, is_max: bool) -> SpvId {
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let abs_mask = ctx.b.const_u32(0x7FFF_FFFF);
    let inf = ctx.b.const_u32(0x7F80_0000);
    let quiet = ctx.b.const_u32(0x0040_0000);
    let zero = ctx.b.const_u32(0);
    let is_nan = |ctx: &mut LowerCtx<'_>, x: SpvId| {
        let m = emit_u32_bin(ctx, op::BITWISE_AND, x, abs_mask);
        ctx.b
            .emit_res(ctx.cur, op::U_GREATER_THAN, bool_ty, &[m, inf])
    };
    let is_snan = |ctx: &mut LowerCtx<'_>, x: SpvId| {
        let n = is_nan(ctx, x);
        let q = emit_u32_bin(ctx, op::BITWISE_AND, x, quiet);
        let sig = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[q, zero]);
        ctx.b.emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[n, sig])
    };
    let order_key = |ctx: &mut LowerCtx<'_>, x: SpvId| {
        let sign = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_ARITHMETIC, x, 31);
        let flip = emit_u32_bin(ctx, op::BITWISE_AND, sign, abs_mask);
        emit_u32_bin(ctx, op::BITWISE_XOR, x, flip)
    };
    let dk = order_key(ctx, data);
    let mk = order_key(ctx, mem);
    let take = ctx.b.emit_res(
        ctx.cur,
        if is_max {
            op::S_GREATER_THAN
        } else {
            op::S_LESS_THAN
        },
        bool_ty,
        &[dk, mk],
    );
    let r = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[take, data, mem]);
    let dn = is_nan(ctx, data);
    let mn = is_nan(ctx, mem);
    let r = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[mn, data, r]);
    let both = ctx.b.emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[dn, mn]);
    let not_both = ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, bool_ty, &[both]);
    let only_data = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[dn, not_both]);
    let r = ctx
        .b
        .emit_res(ctx.cur, op::SELECT, u32_ty, &[only_data, mem, r]);
    let qm = emit_u32_bin(ctx, op::BITWISE_OR, mem, quiet);
    let sm = is_snan(ctx, mem);
    let r = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[sm, qm, r]);
    let qd = emit_u32_bin(ctx, op::BITWISE_OR, data, quiet);
    let sd = is_snan(ctx, data);
    ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[sd, qd, r])
}

#[derive(Clone, Copy)]
enum TypeVote {
    Strong(ScalarTy),
    WeakF32,
}

#[derive(Default, Clone, Copy)]
struct ScalarVotes {
    f32: bool,
    u32: bool,
    i32: bool,
    weak_f32: bool,
}

impl ScalarVotes {
    fn record(&mut self, ty: ScalarTy) {
        match ty {
            ScalarTy::F32 => self.f32 = true,
            ScalarTy::I32 => self.i32 = true,
            ScalarTy::U32 => self.u32 = true,
            _ => {}
        }
    }

    fn record_vote(&mut self, vote: TypeVote) {
        match vote {
            TypeVote::Strong(ty) => self.record(ty),
            TypeVote::WeakF32 => self.weak_f32 = true,
        }
    }

    fn merge(&mut self, other: Self) {
        self.f32 |= other.f32;
        self.u32 |= other.u32;
        self.i32 |= other.i32;
        self.weak_f32 |= other.weak_f32;
    }

    fn resolve_strong(self) -> Option<ScalarTy> {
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

    fn resolve(self) -> Option<ScalarTy> {
        self.resolve_strong()
            .or_else(|| self.weak_f32.then_some(ScalarTy::F32))
    }
}

fn infer_source_atomic_ty(ctx: &LowerCtx<'_>, src: &Source) -> Option<ScalarTy> {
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
    votes.resolve_strong()
}

fn infer_image_load_ty(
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

fn infer_store_vals_votes(ctx: &LowerCtx<'_>, vals: &[Value], d16: bool) -> ScalarVotes {
    let def_votes = infer_values_from_defs_votes(ctx, vals, d16);
    if def_votes.resolve_strong().is_some() {
        return def_votes;
    }
    let mut use_votes = infer_values_from_uses_votes(ctx, vals, d16);
    use_votes.merge(def_votes);
    use_votes
}

fn infer_image_store_ty(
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

fn image_load_written_vals(inst: &Inst, data: &Operand, dmask: u8, d16: bool) -> Vec<Value> {
    let Operand::Vector { reg, .. } = *data else {
        return Vec::new();
    };
    let chans = dmask.count_ones() as u8;
    let regs = if d16 { chans.div_ceil(2) } else { chans };
    (0..regs)
        .filter_map(|k| inst.write(Reg::V(reg + k)))
        .collect()
}

fn image_store_read_vals(inst: &Inst, data: &Operand, d16: bool) -> Vec<Value> {
    let Operand::Vector { reg, .. } = *data else {
        return Vec::new();
    };
    let regs = if d16 { 2u8 } else { 4u8 };
    (0..regs)
        .filter_map(|k| inst.read(Reg::V(reg + k)))
        .collect()
}

fn infer_source_image_votes(ctx: &LowerCtx<'_>, src: &Source) -> ScalarVotes {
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

fn is_float_sign_mask_op(inst: &Inst) -> bool {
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

fn operand_vals(inst: &Inst, op: &Operand) -> Vec<Value> {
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

fn is_passthrough_use(inst: &Inst, val: Value, d16: bool) -> bool {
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

fn classify_ds_data_op(name: &str) -> Option<ScalarTy> {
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

fn classify_use_inst(inst: &Inst, val: Value) -> Option<TypeVote> {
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

fn inst_uses_val_as_src(inst: &Inst, val: Value) -> bool {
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

fn infer_values_from_uses_votes(ctx: &LowerCtx<'_>, seeds: &[Value], d16: bool) -> ScalarVotes {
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
        for blk in &ctx.p.blocks {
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
        for blk in &ctx.p.blocks {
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

fn classify_const_operand(op: &Operand) -> Option<TypeVote> {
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

fn classify_def_inst(inst: &Inst) -> Option<TypeVote> {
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

fn infer_values_from_defs_votes(ctx: &LowerCtx<'_>, seeds: &[Value], d16: bool) -> ScalarVotes {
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
        for blk in &ctx.p.blocks {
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
    }
    votes
}

fn def_reaches_untyped_ds_read(ctx: &LowerCtx<'_>, seeds: &[Value]) -> bool {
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
        for blk in &ctx.p.blocks {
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
    }
    false
}

fn infer_lds_read_store_votes(ctx: &LowerCtx<'_>, seeds: &[Value]) -> ScalarVotes {
    if !def_reaches_untyped_ds_read(ctx, seeds) {
        return ScalarVotes::default();
    }
    let mut votes = ScalarVotes::default();
    for blk in &ctx.p.blocks {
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
                        votes.merge(infer_values_from_defs_votes(ctx, &wvals, false));
                    }
                }
            }
        }
    }
    votes
}
