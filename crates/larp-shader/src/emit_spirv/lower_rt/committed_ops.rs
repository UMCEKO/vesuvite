use super::*;

pub(super) fn lower_ray_committed(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let oq = open_query(ctx, s)?;
    let guard = ctx.guard(b, i);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let fls = ctx.b.const_bool(false);
    let zero = ctx.b.const_u32(0);
    let one = ctx.b.const_u32(1);
    let no_t = ctx.b.const_f32(0);

    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let run = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, traced]),
        None => traced,
    };

    let pre_blk = ctx.cur;
    let (_, merge_blk) = ctx.begin_guarded(run);
    let status = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        u32_ty,
        &[oq.rq_var, one],
    );
    let raw_hit = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[status, zero]);
    let is_tri = ctx
        .b
        .emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[status, one]);
    let needs_bary = site
        .outputs
        .iter()
        .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));

    let status_blk = ctx.cur;
    let (_, hit_merge) = ctx.begin_guarded(raw_hit);
    let hit_t = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_T_KHR,
        f32_ty,
        &[oq.rq_var, one],
    );
    let hit_fields = query_fields(ctx, oq.rq_var, true);
    let hit_geom = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        u32_ty,
        &[oq.rq_var, one],
    );
    let pre_tri = ctx.cur;
    let (_, tri_merge) = ctx.begin_guarded(is_tri);
    let tri_front = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        bool_ty,
        &[oq.rq_var, one],
    );
    let tri_bary = needs_bary.then(|| query_barycentrics(ctx, oq.rq_var, true));
    let tri_end = ctx.cur;
    ctx.end_guarded(tri_merge);
    let hit_front = ctx.b.emit_phi(tri_merge, bool_ty);
    ctx.b
        .set_phi_operands(tri_merge, hit_front, &[(tri_front, tri_end), (fls, pre_tri)]);
    let hit_bary = tri_bary.map(|[bi, bj]| {
        let p0 = ctx.b.emit_phi(tri_merge, f32_ty);
        ctx.b
            .set_phi_operands(tri_merge, p0, &[(bi, tri_end), (no_t, pre_tri)]);
        let p1 = ctx.b.emit_phi(tri_merge, f32_ty);
        ctx.b
            .set_phi_operands(tri_merge, p1, &[(bj, tri_end), (no_t, pre_tri)]);
        [p0, p1]
    });
    let hit_end = ctx.cur;
    ctx.end_guarded(hit_merge);

    let raw_t = ctx.b.emit_phi(hit_merge, f32_ty);
    ctx.b
        .set_phi_operands(hit_merge, raw_t, &[(hit_t, hit_end), (no_t, status_blk)]);
    let raw_front = ctx.b.emit_phi(hit_merge, bool_ty);
    ctx.b.set_phi_operands(
        hit_merge,
        raw_front,
        &[(hit_front, hit_end), (fls, status_blk)],
    );
    let raw_geom = ctx.b.emit_phi(hit_merge, u32_ty);
    ctx.b.set_phi_operands(
        hit_merge,
        raw_geom,
        &[(hit_geom, hit_end), (zero, status_blk)],
    );
    let raw_bary = hit_bary.map(|[bi, bj]| {
        let p0 = ctx.b.emit_phi(hit_merge, f32_ty);
        ctx.b
            .set_phi_operands(hit_merge, p0, &[(bi, hit_end), (no_t, status_blk)]);
        let p1 = ctx.b.emit_phi(hit_merge, f32_ty);
        ctx.b
            .set_phi_operands(hit_merge, p1, &[(bj, hit_end), (no_t, status_blk)]);
        [p0, p1]
    });
    let raw_fields: [SpvId; 5] = std::array::from_fn(|k| {
        let p = ctx.b.emit_phi(hit_merge, u32_ty);
        ctx.b
            .set_phi_operands(hit_merge, p, &[(hit_fields[k], hit_end), (zero, status_blk)]);
        p
    });
    let d_end = ctx.cur;
    ctx.end_guarded(merge_blk);

    let phi_bool = |ctx: &mut LowerCtx<'_>, val: SpvId| {
        let p = ctx.b.emit_phi(merge_blk, bool_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(val, d_end), (fls, pre_blk)]);
        p
    };
    let phi_f32 = |ctx: &mut LowerCtx<'_>, val: SpvId| {
        let p = ctx.b.emit_phi(merge_blk, f32_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(val, d_end), (no_t, pre_blk)]);
        p
    };
    let phi_u32 = |ctx: &mut LowerCtx<'_>, val: SpvId| {
        let p = ctx.b.emit_phi(merge_blk, u32_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(val, d_end), (zero, pre_blk)]);
        p
    };

    let hit = phi_bool(ctx, raw_hit);
    let t_f32 = phi_f32(ctx, raw_t);
    let front = phi_bool(ctx, raw_front);
    let geometry = phi_u32(ctx, raw_geom);
    let bary_f32 = raw_bary.map(|[bi, bj]| [phi_f32(ctx, bi), phi_f32(ctx, bj)]);
    let raw_fields_phi: [SpvId; 5] = std::array::from_fn(|k| phi_u32(ctx, raw_fields[k]));

    let t = ctx.as_u32(t_f32);
    let bary: Option<[SpvId; 2]> = bary_f32.map(|[bi, bj]| [ctx.as_u32(bi), ctx.as_u32(bj)]);
    let fields: [SpvId; 5] = std::array::from_fn(|k| {
        ctx.b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, raw_fields_phi[k], zero])
    });
    let kind = hit_kind(ctx, front);

    let mut regs = Vec::new();
    let mut vals = Vec::new();
    for &(reg, meaning) in site.outputs {
        let v = match meaning {
            Meaning::Hit | Meaning::Instance => {
                ctx.b
                    .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, one, zero])
            }
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let e = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                let e = ctx.u32_of(e)?;
                ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, t, e])
            }
            Meaning::HitKind => {
                let e = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                let e = ctx.u32_of(e)?;
                ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, kind, e])
            }
            Meaning::BaryI | Meaning::BaryJ => {
                let e = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                let e = ctx.u32_of(e)?;
                let [bi, bj] = bary.ok_or("barycentrics not read")?;
                let bv = if meaning == Meaning::BaryJ { bj } else { bi };
                ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, bv, e])
            }
            Meaning::T => return Err("an output the committed hit cannot give"),
        };
        regs.push(Reg::V(reg));
        vals.push(v);
    }
    regs.extend(s.committed_fields());
    vals.extend(fields);

    if sites::counted() {
        let (_, cnt_merge) = ctx.begin_guarded(hit);
        body_count(ctx, s, 3);
        ctx.end_guarded(cnt_merge);
        if s.site < SAMPLE_SITES {
            let front_u32 = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[front, one, zero]);
            let geom_sel = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, geometry, zero]);
            let [index, id, primitive] = [fields[2], fields[0], fields[4]];
            let mut record = Vec::with_capacity(16);
            for rv in oq.ray_vars {
                record.push(ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[rv]));
            }
            record.extend_from_slice(&[t, index, id, geom_sel, primitive, front_u32, zero, zero]);
            body_sample(ctx, s, hit, &record);
        }
    }

    for (reg, v) in regs.into_iter().zip(vals) {
        ctx.write_guarded(inst, reg, v, guard);
    }
    Ok(())
}

pub(in crate::emit_spirv) fn lower_synthetic_rt(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
) -> Result<(), &'static str> {
    let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
    match s.kind {
        Kind::Init => {
            let zero = ctx.b.const_u32(0);
            for k in 0..SPARES {
                ctx.write(inst, Reg::V(s.spare + k), SVal::U32(zero));
            }
            Ok(())
        }
        Kind::Query => {
            let guard = ctx.guard(b, i);
            let q = lower_ray_query(ctx, inst, s, site, guard)?;
            for &(reg, meaning) in site.outputs {
                let v = lower_query_output(ctx, inst, reg, meaning, q.hit, q.t)?;
                ctx.write_guarded(inst, Reg::V(reg), v, guard);
            }
            Ok(())
        }
        Kind::Trace => lower_ray_trace(ctx, inst, b, i, s, site),
        Kind::Proceed => lower_ray_proceed(ctx, inst, s),
        Kind::Candidate => lower_ray_candidate(ctx, inst, b, i, s, site),
        Kind::Commit => lower_ray_commit(ctx, inst, b, i, s, site),
        Kind::Committed => lower_ray_committed(ctx, inst, b, i, s, site),
    }
}
