use super::*;

pub(in crate::emit_spirv) fn lower_flat_memory(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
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

pub(in crate::emit_spirv) fn lower_lds(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<bool, Why> {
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

pub(super) fn begin_rov(ctx: &mut LowerCtx<'_>, uav: bool) -> bool {
    if !(uav && ctx.ordered_views && ctx.native.stage == HwStage::Ps) {
        return false;
    }
    ctx.b.require_cap(cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT);
    ctx.b
        .add_exec_mode(exec_mode::PIXEL_INTERLOCK_ORDERED_EXT, &[]);
    ctx.b.emit(ctx.cur, op::BEGIN_INVOCATION_INTERLOCK_EXT, &[]);
    true
}

pub(super) fn end_rov(ctx: &mut LowerCtx<'_>, active: bool) {
    if active {
        ctx.b.emit(ctx.cur, op::END_INVOCATION_INTERLOCK_EXT, &[]);
    }
}

pub(super) fn note_layer_srv(ctx: &mut LowerCtx<'_>, slot: u8) {
    if !ctx.root_srvs.contains(&slot) {
        ctx.root_srvs.push(slot);
    }
}

pub(super) fn note_layer_uav(ctx: &mut LowerCtx<'_>, slot: u8) {
    if !ctx.root_uavs.contains(&slot) {
        ctx.root_uavs.push(slot);
    }
}

pub(super) fn smem_dword_count(rest: &str) -> Result<u32, Why> {
    match rest {
        "" => Ok(1),
        "x2" => Ok(2),
        "x4" => Ok(4),
        "x8" => Ok(8),
        "x16" => Ok(16),
        _ => Err("a scalar buffer load"),
    }
}

pub(super) fn emit_u32_bin(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, b: SpvId) -> SpvId {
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

pub(super) fn emit_u32_bin_c(ctx: &mut LowerCtx<'_>, opc: u16, a: SpvId, c: u32) -> SpvId {
    let b = ctx.b.const_u32(c);
    emit_u32_bin(ctx, opc, a, b)
}

pub(super) fn emit_umin_u32(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId) -> SpvId {
    if let (Some(av), Some(bv)) = (ctx.b.const_u32_value(a), ctx.b.const_u32_value(b)) {
        return ctx.b.const_u32(av.min(bv));
    }
    let u32_ty = ctx.b.ty_u32();
    ctx.b.emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[a, b])
}

pub(super) fn emit_umin_u32_c(ctx: &mut LowerCtx<'_>, a: SpvId, c: u32) -> SpvId {
    let b = ctx.b.const_u32(c);
    emit_umin_u32(ctx, a, b)
}

pub(super) fn emit_umax_u32(ctx: &mut LowerCtx<'_>, a: SpvId, b: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    ctx.b.emit_glsl(ctx.cur, glsl_op::U_MAX, u32_ty, &[a, b])
}

pub(super) fn vreg_u32(ctx: &mut LowerCtx<'_>, inst: &Inst, reg: u8) -> Result<SpvId, Why> {
    let v = inst.read(Reg::V(reg)).ok_or("a missing VGPR operand")?;
    ctx.u32_of(v)
}

pub(super) fn vgprs_u32(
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

pub(super) fn operand_u32(ctx: &mut LowerCtx<'_>, inst: &Inst, opnd: &Operand) -> Result<SpvId, Why> {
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

pub(super) fn unpack_f16_lo(ctx: &mut LowerCtx<'_>, u: SpvId) -> SpvId {
    let v2f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let pair = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, v2f32, &[u]);
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, 0])
}

pub(super) fn pack_f32_to_f16(ctx: &mut LowerCtx<'_>, f: SpvId) -> SpvId {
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

pub(super) fn raw_buf_block_ty(ctx: &mut LowerCtx<'_>) -> SpvId {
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

pub(super) fn lds_dword_ptr(ctx: &mut LowerCtx<'_>, addr: SpvId, bytes: u32) -> SpvId {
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

pub(super) fn lds_float_min_max(ctx: &mut LowerCtx<'_>, ptr: SpvId, data: SpvId, is_max: bool) -> SpvId {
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

pub(super) fn lds_float_pick(ctx: &mut LowerCtx<'_>, mem: SpvId, data: SpvId, is_max: bool) -> SpvId {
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
