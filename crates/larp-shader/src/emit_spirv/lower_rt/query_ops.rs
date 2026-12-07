use super::*;

pub(super) fn alloc_ray_query(ctx: &mut LowerCtx<'_>) -> SpvId {
    let rq_ty = ctx.b.ty(TypeKey::RayQuery);
    let ptr_ty = ctx.b.ty_ptr(storage::FUNCTION, rq_ty);
    ctx.b.add_local_var(ptr_ty)
}

// SPIR-V RayFlagsSkipAABBsKHRMask (0x200); all BLASes are triangle-only so RT cores can skip AABB checks.
pub(super) const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

pub(super) fn emit_ray_init(ctx: &mut LowerCtx<'_>, rq_var: SpvId, ray: &SiteRay, flags: u32, mask: u32) {
    let vec3_ty = ctx.b.ty_vec(ScalarTy::F32, 3);
    let orig_v3 = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec3_ty, &ray.origin);
    let dir_v3 = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec3_ty, &ray.direction);
    let flags_c = ctx.b.const_u32(flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
    let mask_c = ctx.b.const_u32(mask);
    ctx.b.emit(
        ctx.cur,
        op::RAY_QUERY_INITIALIZE_KHR,
        &[
            rq_var, ray.tlas, flags_c, mask_c, orig_v3, ray.tmin, dir_v3, ray.tmax,
        ],
    );
}

pub(super) fn open_query(ctx: &LowerCtx<'_>, s: Synthetic) -> Result<OpenQuery, &'static str> {
    let &(rq_var, traced_var, ray_vars) = ctx
        .open_queries
        .get(&s.site)
        .ok_or("a ray query used before its trace")?;
    Ok(OpenQuery {
        rq_var,
        traced_var,
        ray_vars,
    })
}

pub(super) fn query_fields(ctx: &mut LowerCtx<'_>, rq_var: SpvId, committed: bool) -> [SpvId; 5] {
    let u32_ty = ctx.b.ty_u32();
    let inter = ctx.b.const_u32(u32::from(committed));
    let id = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let contrib = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_INSTANCE_SHADER_BINDING_TABLE_RECORD_OFFSET_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let inst_idx = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let geom_raw = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let c8 = ctx.b.const_u32(8);
    let geom = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[geom_raw, c8]);
    let prim = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    [id, contrib, inst_idx, geom, prim]
}

pub(super) fn query_barycentrics(ctx: &mut LowerCtx<'_>, rq_var: SpvId, committed: bool) -> [SpvId; 2] {
    let vec2_ty = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let inter = ctx.b.const_u32(u32::from(committed));
    let bary = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        vec2_ty,
        &[rq_var, inter],
    );
    let bi = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[bary, 0]);
    let bj = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[bary, 1]);
    [bi, bj]
}

pub(super) fn hit_kind(ctx: &mut LowerCtx<'_>, front: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let f = ctx.b.const_u32(0xFE);
    let k = ctx.b.const_u32(0xFF);
    ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[front, f, k])
}

pub(super) fn atomic_add_bda_u32_checked(
    ctx: &mut LowerCtx<'_>,
    addr: SpvId,
    size_bytes: SpvId,
    byte_off: SpvId,
    val: SpvId,
) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let c4 = ctx.b.const_u32(4);
    let c0_64 = ctx.b.const_u64(0);
    let end_off = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[byte_off, c4]);
    let no_wrap = ctx.b.emit_res(
        ctx.cur,
        op::U_GREATER_THAN_EQUAL,
        bool_ty,
        &[end_off, byte_off],
    );
    let in_sz = ctx.b.emit_res(
        ctx.cur,
        op::U_LESS_THAN_EQUAL,
        bool_ty,
        &[end_off, size_bytes],
    );
    let non_null = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[addr, c0_64]);
    let ok0 = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[no_wrap, in_sz]);
    let ok = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[ok0, non_null]);

    let pre_blk = ctx.cur;
    let (then_blk, merge_blk) = ctx.begin_guarded(ok);
    let off64 = ctx.b.emit_res(then_blk, op::U_CONVERT, u64_ty, &[byte_off]);
    let va = ctx.b.emit_res(then_blk, op::I_ADD, u64_ty, &[addr, off64]);
    let ptr_u32 = ctx.b.ty_psb_ptr(u32_ty, true);
    let ptr = ctx
        .b
        .emit_res(then_blk, op::CONVERT_U_TO_PTR, ptr_u32, &[va]);
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    let old = ctx
        .b
        .emit_res(then_blk, op::ATOMIC_I_ADD, u32_ty, &[ptr, dev, sem, val]);
    ctx.end_guarded(merge_blk);
    let oob = ctx.b.const_u32(u32::MAX);
    let phi = ctx.b.emit_phi(merge_blk, u32_ty);
    ctx.b
        .set_phi_operands(merge_blk, phi, &[(old, then_blk), (oob, pre_blk)]);
    phi
}

pub(super) fn rt_counts_bda(ctx: &mut LowerCtx<'_>) -> (SpvId, SpvId) {
    if !ctx.root_uavs.contains(&SLOT_RT_COUNTS) {
        ctx.root_uavs.push(SLOT_RT_COUNTS);
    }
    ctx.bda_global(GLOBAL_OFF_RT_COUNTS)
}

pub(super) fn body_count(ctx: &mut LowerCtx<'_>, s: Synthetic, cell: u32) {
    let (addr, size) = rt_counts_bda(ctx);
    let byte_off = ctx.b.const_u32((s.site * 4 + cell) * 4);
    let one = ctx.b.const_u32(1);
    let _ = atomic_add_bda_u32_checked(ctx, addr, size, byte_off, one);
}

pub(super) fn body_sample(ctx: &mut LowerCtx<'_>, s: Synthetic, hit: SpvId, record: &[SpvId]) {
    let (_, hit_merge) = ctx.begin_guarded(hit);
    let (addr, size) = rt_counts_bda(ctx);
    let area = SAMPLES_AT + s.site * SITE_SAMPLES;
    let counter_off = ctx.b.const_u32(area * 4);
    let one = ctx.b.const_u32(1);
    let n = atomic_add_bda_u32_checked(ctx, addr, size, counter_off, one);
    let bool_ty = ctx.b.ty_bool();
    let lim = ctx.b.const_u32(SAMPLES_KEPT);
    let room = ctx.b.emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[n, lim]);
    let (_, room_merge) = ctx.begin_guarded(room);
    let u32_ty = ctx.b.ty_u32();
    let stride = ctx.b.const_u32(SAMPLE_DWORDS);
    let first = ctx.b.const_u32(area + 1);
    let c4 = ctx.b.const_u32(4);
    let scaled = ctx.b.emit_res(ctx.cur, op::I_MUL, u32_ty, &[n, stride]);
    let elem = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[first, scaled]);
    let base_byte = ctx.b.emit_res(ctx.cur, op::I_MUL, u32_ty, &[elem, c4]);
    for (k, &word) in record.iter().enumerate() {
        let off = if k == 0 {
            base_byte
        } else {
            let ko = ctx.b.const_u32(4 * k as u32);
            ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[base_byte, ko])
        };
        ctx.store_bda_u32_checked(addr, size, off, word);
    }
    ctx.end_guarded(room_merge);
    ctx.end_guarded(hit_merge);
}

pub(super) fn lower_query_output(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    reg: u8,
    meaning: Meaning,
    hit: SpvId,
    t: Option<SpvId>,
) -> Result<SpvId, &'static str> {
    let u32_ty = ctx.b.ty_u32();
    let one = ctx.b.const_u32(1);
    let zero = ctx.b.const_u32(0);
    Ok(match meaning {
        Meaning::Hit => ctx
            .b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, one, zero]),
        Meaning::Zero => zero,
        Meaning::CommittedTOrEntry => {
            let entry = inst
                .read(Reg::V(reg))
                .ok_or("an unread committed-t output")?;
            let entry = ctx.u32_of(entry)?;
            let t = t.ok_or("a committed-t output without the query's t")?;
            let t_u32 = ctx.as_u32(t);
            ctx.b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, t_u32, entry])
        }
        _ => return Err("an output a query without a candidate body cannot give"),
    })
}
