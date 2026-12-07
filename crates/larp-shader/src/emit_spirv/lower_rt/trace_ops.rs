use super::*;

pub(super) fn lower_ray_query(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    s: Synthetic,
    site: &sites::Site,
    guard: Option<SpvId>,
) -> Result<Traced, &'static str> {
    let ray = site_ray(ctx, inst, s, site)?;
    let rq_var = alloc_ray_query(ctx);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let fls = ctx.b.const_bool(false);
    let no_t = ctx.b.const_f32(0);

    let valid = ray_valid(ctx, ray.tmin, ray.tmax, ray.origin, ray.direction);
    let run = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, valid]),
        None => valid,
    };

    let pre_blk = ctx.cur;
    let trace_blk = ctx.b.new_block();
    let loop_hdr = ctx.b.new_block();
    let loop_cont = ctx.b.new_block();
    let done_blk = ctx.b.new_block();
    let merge_blk = ctx.b.new_block();

    ctx.b
        .terminate_selection(pre_blk, run, trace_blk, merge_blk, merge_blk);

    ctx.cur = trace_blk;
    emit_ray_init(ctx, rq_var, &ray, site.flags, site.mask);
    ctx.b.terminate_branch(trace_blk, loop_hdr);

    ctx.cur = loop_hdr;
    let more = ctx
        .b
        .emit_res(loop_hdr, op::RAY_QUERY_PROCEED_KHR, bool_ty, &[rq_var]);
    ctx.b.terminate_loop_branch(
        loop_hdr,
        done_blk,
        loop_cont,
        Some((more, loop_cont, done_blk)),
        None,
    );
    ctx.b.terminate_branch(loop_cont, loop_hdr);

    ctx.cur = done_blk;
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let status = ctx.b.emit_res(
        done_blk,
        op::RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        u32_ty,
        &[rq_var, c1],
    );
    let hit = ctx
        .b
        .emit_res(done_blk, op::I_NOT_EQUAL, bool_ty, &[status, c0]);
    let (t, done_end) = if site.needs_t() {
        let (hit_blk, hit_merge) = ctx.begin_guarded(hit);
        let tv = ctx.b.emit_res(
            hit_blk,
            op::RAY_QUERY_GET_INTERSECTION_T_KHR,
            f32_ty,
            &[rq_var, c1],
        );
        ctx.end_guarded(hit_merge);
        let tp = ctx.b.emit_phi(hit_merge, f32_ty);
        ctx.b
            .set_phi_operands(hit_merge, tp, &[(tv, hit_blk), (no_t, done_blk)]);
        (Some(tp), hit_merge)
    } else {
        (None, done_blk)
    };
    ctx.b.terminate_branch(done_end, merge_blk);

    ctx.cur = merge_blk;
    let phi_hit = ctx.b.emit_phi(merge_blk, bool_ty);
    ctx.b
        .set_phi_operands(merge_blk, phi_hit, &[(hit, done_end), (fls, pre_blk)]);
    let phi_t = t.map(|t_val| {
        let p = ctx.b.emit_phi(merge_blk, f32_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(t_val, done_end), (no_t, pre_blk)]);
        p
    });
    Ok(Traced {
        hit: phi_hit,
        t: phi_t,
    })
}

pub(super) fn lower_ray_trace(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let guard = ctx.guard(b, i);
    let ray = site_ray(ctx, inst, s, site)?;
    let rq_var = alloc_ray_query(ctx);
    let bool_ty = ctx.b.ty_bool();
    let valid = ray_valid(ctx, ray.tmin, ray.tmax, ray.origin, ray.direction);
    let traced = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, valid]),
        None => valid,
    };
    let bool_ptr = ctx.b.ty_ptr(storage::FUNCTION, bool_ty);
    let traced_var = ctx.b.add_local_var(bool_ptr);
    let fls = ctx.b.const_bool(false);
    ctx.b.emit(ctx.entry, op::STORE, &[traced_var, fls]);
    ctx.b.emit(ctx.cur, op::STORE, &[traced_var, traced]);
    let u32_ty = ctx.b.ty_u32();
    let u32_ptr = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let zero_u32 = ctx.b.const_u32(0);
    let ray_vars: [SpvId; 8] = std::array::from_fn(|k| {
        let v = ctx.b.add_local_var(u32_ptr);
        ctx.b.emit(ctx.entry, op::STORE, &[v, zero_u32]);
        ctx.b.emit(ctx.cur, op::STORE, &[v, ray.ray[k]]);
        v
    });
    let (_, merge_blk) = ctx.begin_guarded(traced);
    emit_ray_init(ctx, rq_var, &ray, site.flags, site.mask);
    if sites::counted() {
        body_count(ctx, s, 0);
    }
    ctx.end_guarded(merge_blk);
    ctx.open_queries.insert(s.site, (rq_var, traced_var, ray_vars));
    Ok(())
}

pub(super) fn lower_ray_proceed(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    s: Synthetic,
) -> Result<(), &'static str> {
    let oq = open_query(ctx, s)?;
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let fls = ctx.b.const_bool(false);

    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let pre_blk = ctx.cur;
    let (step_blk, merge_blk) = ctx.begin_guarded(traced);
    let more = ctx
        .b
        .emit_res(step_blk, op::RAY_QUERY_PROCEED_KHR, bool_ty, &[oq.rq_var]);
    if sites::counted() {
        let (_, cnt_merge) = ctx.begin_guarded(more);
        body_count(ctx, s, 1);
        ctx.end_guarded(cnt_merge);
    }
    let step_end = ctx.cur;
    ctx.end_guarded(merge_blk);

    let phi = ctx.b.emit_phi(merge_blk, bool_ty);
    ctx.b
        .set_phi_operands(merge_blk, phi, &[(fls, pre_blk), (more, step_end)]);
    let one = ctx.b.const_u32(1);
    let zero = ctx.b.const_u32(0);
    let flag = ctx
        .b
        .emit_res(merge_blk, op::SELECT, u32_ty, &[phi, one, zero]);
    ctx.write(inst, s.proceed(), SVal::U32(flag));
    Ok(())
}

pub(super) fn lower_ray_candidate(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let body = site
        .body
        .as_ref()
        .ok_or("a candidate at a site without a body")?;
    let oq = open_query(ctx, s)?;
    let guard = ctx.guard(b, i);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let zero = ctx.b.const_u32(0);
    let one = ctx.b.const_u32(1);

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
    let t = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_T_KHR,
        f32_ty,
        &[oq.rq_var, zero],
    );
    let front = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        bool_ty,
        &[oq.rq_var, zero],
    );
    let bary = body
        .candidates
        .iter()
        .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
        .then(|| query_barycentrics(ctx, oq.rq_var, false));
    let mut regs = Vec::new();
    let mut values = Vec::new();
    for &(reg, meaning) in body.candidates {
        let v = match meaning {
            Meaning::T => ctx.as_u32(t),
            Meaning::HitKind => hit_kind(ctx, front),
            Meaning::Hit | Meaning::Instance => one,
            Meaning::BaryI | Meaning::BaryJ => {
                let [bi, bj] = bary.ok_or("barycentrics not read")?;
                ctx.as_u32(if meaning == Meaning::BaryI { bi } else { bj })
            }
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
        };
        regs.push(Reg::V(reg));
        values.push(v);
    }
    let fields = query_fields(ctx, oq.rq_var, false);
    for (reg, v) in s.candidate_fields().into_iter().zip(fields) {
        regs.push(reg);
        values.push(v);
    }
    let body_end = ctx.cur;
    ctx.end_guarded(merge_blk);
    let final_vals = values
        .into_iter()
        .map(|v| {
            let phi = ctx.b.emit_phi(merge_blk, u32_ty);
            ctx.b
                .set_phi_operands(merge_blk, phi, &[(v, body_end), (zero, pre_blk)]);
            phi
        })
        .collect::<Vec<_>>();

    for (reg, v) in regs.into_iter().zip(final_vals) {
        ctx.write_guarded(inst, reg, v, guard);
    }
    Ok(())
}

pub(super) fn lower_ray_commit(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let body = site
        .body
        .as_ref()
        .ok_or("a commit at a site without a body")?;
    let oq = open_query(ctx, s)?;
    let guard = ctx.guard(b, i);
    let d_val = inst
        .read(Reg::V(body.decision))
        .ok_or("an unread decision register")?;
    let d = ctx.u32_of(d_val)?;
    let bool_ty = ctx.b.ty_bool();
    let (cmp_op, want_val) = match body.commit {
        Commit::Eq(k) => (op::I_EQUAL, k),
        Commit::Ne(k) => (op::I_NOT_EQUAL, k),
    };
    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let want = ctx.b.const_u32(want_val);
    let mut yes = ctx.b.emit_res(ctx.cur, cmp_op, bool_ty, &[d, want]);
    yes = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[traced, yes]);
    if let Some(g) = guard {
        yes = ctx.b.emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, yes]);
    }
    let (_, merge_blk) = ctx.begin_guarded(yes);
    ctx.b.emit(
        ctx.cur,
        op::RAY_QUERY_CONFIRM_INTERSECTION_KHR,
        &[oq.rq_var],
    );
    if sites::counted() {
        body_count(ctx, s, 2);
    }
    ctx.end_guarded(merge_blk);
    Ok(())
}
