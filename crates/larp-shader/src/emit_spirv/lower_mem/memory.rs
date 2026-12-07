use super::*;

pub(super) fn code_table_bounds(ctx: &LowerCtx<'_>) -> Result<(u32, u32), Why> {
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

pub(super) fn code_table_word(code: &[u8], first: u32, idx: u32) -> u32 {
    let start = first as usize + (idx as usize) * 4;
    let end = (start + 4).min(code.len());
    let mut w = [0u8; 4];
    let slice = &code[start..end];
    w[..slice.len()].copy_from_slice(slice);
    u32::from_le_bytes(w)
}

pub(super) fn code_dword(ctx: &mut LowerCtx<'_>, byte: SpvId) -> Result<SpvId, Why> {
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

pub(super) fn code_smem(ctx: &mut LowerCtx<'_>, inst: &Inst, a: Address) -> Result<(), Why> {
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

pub(super) fn address_plus(ctx: &mut LowerCtx<'_>, lo: SpvId, hi: SpvId, off: i32) -> (SpvId, SpvId) {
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

pub(super) fn memory_lookup(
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

pub(super) fn memory_smem(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), Why> {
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
pub(super) fn memory_flat(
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

pub(super) fn global_float_min_max(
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
