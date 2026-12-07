use super::*;

pub(super) fn root_bda(ctx: &mut LowerCtx<'_>) -> SpvId {
    if let Some(id) = ctx.root_bda {
        return id;
    }
    let off = match ctx.native.stage {
        HwStage::Ps => PC_OFF_PS_ROOT_BDA,
        _ => PC_OFF_STAGE0_ROOT_BDA,
    };
    let id = ctx.load_pc_u64(ctx.entry, off);
    ctx.root_bda = Some(id);
    id
}

pub(super) fn load_tlas(ctx: &mut LowerCtx<'_>, k: u32) -> SpvId {
    let base = root_bda(ctx);
    let u64_ty = ctx.b.ty_u64();
    let u32_ty = ctx.b.ty_u32();
    let byte_off = ROOT_OFF_RTAS_SLOTS + 4 * k;
    let va = if byte_off == 0 {
        base
    } else {
        let off_c = ctx.b.const_u64(u64::from(byte_off));
        ctx.b.emit_res(ctx.cur, op::I_ADD, u64_ty, &[base, off_c])
    };
    let ptr_u32 = ctx.b.ty_psb_ptr(u32_ty, true);
    let p_slot = ctx
        .b
        .emit_res(ctx.cur, op::CONVERT_U_TO_PTR, ptr_u32, &[va]);
    let raw_slot = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, u32_ty, &[p_slot, mem_op::ALIGNED, 4]);
    let lim = ctx.b.const_u32(view_heap_limit());
    let slot = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[raw_slot, lim]);

    let as_ty = ctx.b.ty(TypeKey::AccelerationStructure);
    let arr_var = ctx.set0_var(BIND_TLAS, as_ty, storage::UNIFORM_CONSTANT, false);
    let ptr_as = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, as_ty);
    let tlas_ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_as, &[arr_var, slot]);
    ctx.b.emit_res(ctx.cur, op::LOAD, as_ty, &[tlas_ptr])
}

pub(super) fn rtas_view(ctx: &LowerCtx<'_>, offset: usize) -> Result<(u8, u32), &'static str> {
    let at = ctx
        .p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| {
            block
                .insts
                .iter()
                .position(|i| i.machine.offset == offset)
                .map(|i| (b, i))
        })
        .ok_or("a ray-query site's structure view load is gone")?;
    let a = ctx
        .scalar
        .get(&at)
        .copied()
        .ok_or("an untracked structure view load")?;
    let rp = *ctx
        .native
        .layout
        .get(a.param)
        .ok_or("a structure view not in a table")?;
    if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
        return Err("a structure view not at a fixed place of a table");
    }
    Ok((rp.slot, a.offset / 4))
}

pub(super) fn site_ray(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    s: Synthetic,
    site: &sites::Site,
) -> Result<SiteRay, &'static str> {
    let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
    if k >= u32::from(RTAS_VIEWS) {
        return Err("more structure views in a program than structure slots");
    }
    let (slot, dword) = rtas_view(ctx, site.view)?;
    ctx.host_word(RootType::Other(USER_RTAS + k), slot, dword);
    ctx.rtas_mask |= 1u8 << k;
    let rtas_srv = SLOT_RTAS + k as u8;
    if !ctx.root_srvs.contains(&rtas_srv) {
        ctx.root_srvs.push(rtas_srv);
    }
    let tlas = load_tlas(ctx, k);

    let mut bits = Vec::with_capacity(8);
    for &r in &site.ray {
        let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
        bits.push(ctx.u32_of(v)?);
    }
    let tmin_bits = match site.tmin {
        Tmin::Const(f) => ctx.b.const_u32(f.to_bits()),
        Tmin::Reg { reg, .. } => {
            let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
            ctx.u32_of(v)?
        }
    };
    bits.push(tmin_bits);
    let x: Vec<SpvId> = bits.iter().map(|&b| ctx.as_f32(b)).collect();
    Ok(SiteRay {
        tlas,
        tmax: x[0],
        origin: [x[1], x[2], x[3]],
        direction: [x[4], x[5], x[6]],
        tmin: x[7],
        ray: [
            bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0],
        ],
    })
}

pub(in crate::emit_spirv) fn ray_valid(
    ctx: &mut LowerCtx<'_>,
    tmin: SpvId,
    tmax: SpvId,
    origin: [SpvId; 3],
    direction: [SpvId; 3],
) -> SpvId {
    let bool_ty = ctx.b.ty_bool();
    let zero_f = ctx.b.const_f32(0);
    let non_neg = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[tmin, zero_f]);
    let le_max = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_LESS_THAN_EQUAL, bool_ty, &[tmin, tmax]);
    let mut valid = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[non_neg, le_max]);
    for &v in origin.iter().chain(&direction) {
        let is_nan = ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[v]);
        let is_inf = ctx.b.emit_res(ctx.cur, op::IS_INF, bool_ty, &[v]);
        let bad = ctx.b.emit_res(ctx.cur, op::LOGICAL_OR, bool_ty, &[is_nan, is_inf]);
        let finite = ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, bool_ty, &[bad]);
        valid = ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[valid, finite]);
    }
    valid
}
