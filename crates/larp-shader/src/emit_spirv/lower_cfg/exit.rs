use super::*;

pub(in crate::emit_spirv) fn emit_dispatch_skeleton(ctx: &mut LowerCtx<'_>, cfg: &CfgPlan) {
    let Some(d) = cfg.dispatch.as_ref() else {
        return;
    };
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);

    let first_ir = cfg.rpo_order.first().copied().unwrap_or(0) as u32;
    let first_c = ctx.b.const_u32(first_ir);
    ctx.b.emit(ctx.cur, op::STORE, &[d.state_var, first_c]);
    for &h in &cfg.rpo_order {
        if let Some(&(cv, _)) = d.loop_counters.get(&h) {
            ctx.b.emit(ctx.entry, op::STORE, &[cv, c0]);
        }
    }
    if let Some((gcv, gab)) = d.global_counter {
        ctx.b.emit(ctx.entry, op::STORE, &[gcv, c0]);
        let guard_blk = ctx.b.new_block();
        ctx.b.terminate_loop_branch(
            d.dispatch_hdr,
            d.dispatch_merge,
            d.dispatch_cont,
            None,
            Some(guard_blk),
        );
        let cnt = ctx.b.emit_res(guard_blk, op::LOAD, u32_ty, &[gcv]);
        let next = ctx.b.emit_res(guard_blk, op::I_ADD, u32_ty, &[cnt, c1]);
        ctx.b.emit(guard_blk, op::STORE, &[gcv, next]);
        let limit = stage_loop_limit(ctx)
            .saturating_mul(cfg.rpo_order.len().max(1) as u32)
            .saturating_mul(d.counted_scale);
        let limit_c = ctx.b.const_u32(limit);
        let ok = ctx
            .b
            .emit_res(guard_blk, op::U_LESS_THAN, bool_ty, &[cnt, limit_c]);
        ctx.b
            .terminate_selection(guard_blk, ok, d.dispatch_switch, gab, d.dispatch_switch);
        if !ctx.b.block_is_terminated(gab) {
            if ctx.native.stage == HwStage::Ps {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(gab, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.b.terminate_return(gab);
        }
        ctx.abort.get_or_insert(gab);
    } else {
        ctx.b.terminate_loop_branch(
            d.dispatch_hdr,
            d.dispatch_merge,
            d.dispatch_cont,
            None,
            Some(d.dispatch_switch),
        );
    }
    ctx.b.terminate_branch(ctx.cur, d.dispatch_hdr);

    let st_val = ctx
        .b
        .emit_res(d.dispatch_switch, op::LOAD, u32_ty, &[d.state_var]);
    let cases: Vec<(u32, BlockId)> = cfg
        .rpo_order
        .iter()
        .filter_map(|&u| cfg.ir_block(u).map(|blk| (u as u32, blk)))
        .collect();
    let default_blk = ctx.b.new_block();
    ctx.b.terminate_branch(default_blk, d.dispatch_merge);
    ctx.b.terminate_switch(
        d.dispatch_switch,
        st_val,
        default_blk,
        &cases,
        d.switch_merge,
    );
    ctx.b.terminate_branch(d.switch_merge, d.dispatch_cont);
    ctx.b.terminate_branch(d.dispatch_cont, d.dispatch_hdr);
    ctx.b.terminate_return(d.dispatch_merge);
}

pub(in crate::emit_spirv) fn emit_loop_header_guard(ctx: &mut LowerCtx<'_>, cfg: &CfgPlan, ir_b: usize) {
    if let Some(d) = cfg.dispatch.as_ref() {
        let Some(&(counter_var, abort_blk)) = d.loop_counters.get(&ir_b) else {
            return;
        };
        let hdr = ctx.cur();
        let u32_ty = ctx.b.ty_u32();
        let bool_ty = ctx.b.ty_bool();
        let c1 = ctx.b.const_u32(1);
        let cnt = ctx.b.emit_res(hdr, op::LOAD, u32_ty, &[counter_var]);
        let next = ctx.b.emit_res(hdr, op::I_ADD, u32_ty, &[cnt, c1]);
        ctx.b.emit(hdr, op::STORE, &[counter_var, next]);
        let limit = stage_loop_limit(ctx);
        let limit_c = ctx.b.const_u32(limit);
        let ok = ctx
            .b
            .emit_res(hdr, op::U_LESS_THAN, bool_ty, &[cnt, limit_c]);
        let body_blk = ctx.b.new_block();
        ctx.b
            .terminate_selection(hdr, ok, body_blk, abort_blk, body_blk);
        if !ctx.b.block_is_terminated(abort_blk) {
            if loop_report() {
                let offset = ctx.p.blocks[ir_b].offset as u32;
                emit_loop_report_store(ctx, abort_blk, by_hash::current_hash(), offset);
            }
            if ctx.native.stage == HwStage::Ps {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(abort_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.b.terminate_return(abort_blk);
        }
        ctx.abort.get_or_insert(abort_blk);
        ctx.set_cur(body_blk);
        return;
    }
    let Some(lp) = cfg.loops.get(&ir_b) else {
        return;
    };
    let hdr = ctx.cur();
    let Some(guard) = lp.guard else {
        let body_blk = ctx.b.new_block();
        ctx.b
            .terminate_loop_branch(hdr, lp.merge_block, lp.latch_block, None, Some(body_blk));
        ctx.set_cur(body_blk);
        return;
    };
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);

    ctx.b.emit(ctx.entry, op::STORE, &[guard.counter_var, c0]);

    let guard_blk = ctx.b.new_block();
    ctx.b.terminate_loop_branch(
        hdr,
        lp.merge_block,
        lp.latch_block,
        None,
        Some(guard_blk),
    );

    let cnt = ctx.b.emit_res(guard_blk, op::LOAD, u32_ty, &[guard.counter_var]);
    let next = ctx.b.emit_res(guard_blk, op::I_ADD, u32_ty, &[cnt, c1]);
    ctx.b.emit(guard_blk, op::STORE, &[guard.counter_var, next]);

    let limit = stage_loop_limit(ctx);
    let limit_c = ctx.b.const_u32(limit);
    let ok = ctx
        .b
        .emit_res(guard_blk, op::U_LESS_THAN, bool_ty, &[cnt, limit_c]);

    let body_blk = ctx.b.new_block();
    let abort_blk = guard.abort_block;
    ctx.b
        .terminate_selection(guard_blk, ok, body_blk, abort_blk, body_blk);

    if !ctx.b.block_is_terminated(abort_blk) {
        if loop_report() {
            let offset = ctx.p.blocks[ir_b].offset as u32;
            emit_loop_report_store(ctx, abort_blk, by_hash::current_hash(), offset);
        }
        if ctx.native.stage == HwStage::Ps {
            ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
            ctx.b.emit(abort_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
        }
        ctx.b.terminate_return(abort_blk);
    }
    ctx.abort.get_or_insert(abort_blk);
    ctx.set_cur(body_blk);
}

pub(super) fn materialize_branch_arm(
    ctx: &mut LowerCtx<'_>,
    cfg: &CfgPlan,
    ir_b: usize,
    target_ir: usize,
    step: EdgeStep,
    force_block: bool,
    sm_edges: &mut Vec<DispatchEdge>,
) -> BlockId {
    let needs_phi = cfg.demoted_phi_blocks.contains(&target_ir);
    if !force_block
        && !needs_phi
        && step.set_var.is_none()
        && step.reset_loop_counter.is_none()
    {
        return step.target;
    }
    let eb = ctx.b.new_block();
    if let Some(cv) = step.reset_loop_counter {
        let c0 = ctx.b.const_u32(0);
        ctx.b.emit(eb, op::STORE, &[cv, c0]);
    }
    if let Some((var, code)) = step.set_var {
        let c = ctx.b.const_u32(code);
        ctx.b.emit(eb, op::STORE, &[var, c]);
    }
    if needs_phi {
        sm_edges.push(DispatchEdge {
            edge_block: eb,
            from_ir: ir_b,
            to_ir: target_ir,
            next_block: step.target,
        });
    } else {
        ctx.b.terminate_branch(eb, step.target);
    }
    eb
}

pub(in crate::emit_spirv) fn emit_block_exit(
    ctx: &mut LowerCtx<'_>,
    cfg: &CfgPlan,
    ir_b: usize,
    sm_edges: &mut Vec<DispatchEdge>,
) -> Result<(), &'static str> {
    if ctx.b.block_is_terminated(ctx.cur) {
        ctx.tail_map[ir_b] = Some(ctx.cur);
        return Ok(());
    }

    if let Some(d) = cfg.dispatch.as_ref() {
        return emit_dispatch_exit(ctx, cfg, d, ir_b, sm_edges);
    }

    match ctx.st.exits[ir_b] {
        LaneExit::Jump(target) => {
            let step = cfg.jump_edges[&ir_b];
            ctx.tail_map[ir_b] = Some(ctx.cur);
            if let Some(cv) = step.reset_loop_counter {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(ctx.cur, op::STORE, &[cv, c0]);
            }
            if let Some((var, code)) = step.set_var {
                let c = ctx.b.const_u32(code);
                ctx.b.emit(ctx.cur, op::STORE, &[var, c]);
            }
            if cfg.demoted_phi_blocks.contains(&target) {
                sm_edges.push(DispatchEdge {
                    edge_block: ctx.cur,
                    from_ir: ir_b,
                    to_ir: target,
                    next_block: step.target,
                });
            } else {
                ctx.b.terminate_branch(ctx.cur, step.target);
            }
            Ok(())
        }
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } => {
            if taken == not_taken {
                let step = cfg.jump_edges[&ir_b];
                ctx.tail_map[ir_b] = Some(ctx.cur);
                if let Some(cv) = step.reset_loop_counter {
                    let c0 = ctx.b.const_u32(0);
                    ctx.b.emit(ctx.cur, op::STORE, &[cv, c0]);
                }
                if let Some((var, code)) = step.set_var {
                    let c = ctx.b.const_u32(code);
                    ctx.b.emit(ctx.cur, op::STORE, &[var, c]);
                }
                if cfg.demoted_phi_blocks.contains(&taken) {
                    sm_edges.push(DispatchEdge {
                        edge_block: ctx.cur,
                        from_ir: ir_b,
                        to_ir: taken,
                        next_block: step.target,
                    });
                } else {
                    ctx.b.terminate_branch(ctx.cur, step.target);
                }
                return Ok(());
            }

            let cond = if ctx.st.wide.contains(&ir_b) {
                emit_wide_branch_cond(ctx, ir_b, when)?
            } else {
                ctx.eval_bool(when)
            };

            ctx.tail_map[ir_b] = Some(ctx.cur);
            let sel = cfg.selection_merges[&ir_b];
            let t_blk = materialize_branch_arm(
                ctx,
                cfg,
                ir_b,
                taken,
                sel.true_edge,
                sel.both_loop_escape,
                sm_edges,
            );
            let f_blk = materialize_branch_arm(
                ctx,
                cfg,
                ir_b,
                not_taken,
                sel.false_edge,
                sel.both_loop_escape,
                sm_edges,
            );
            if t_blk == f_blk {
                ctx.b.terminate_branch(ctx.cur, t_blk);
            } else {
                ctx.b
                    .terminate_selection(ctx.cur, cond, t_blk, f_blk, sel.merge_block);
            }
            Ok(())
        }
        LaneExit::End => {
            if ctx.native.stage == HwStage::Ps && !ctx.exported[ir_b] && !has_done_export(ctx, ir_b)
            {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(ctx.cur, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.tail_map[ir_b] = Some(ctx.cur);
            ctx.b.terminate_return(ctx.cur);
            Ok(())
        }
        LaneExit::Indirect => Err("an indirect jump"),
    }
}

pub(super) fn stage_loop_limit(ctx: &LowerCtx<'_>) -> u32 {
    match loop_limit() {
        LOOP_LIMIT if ctx.native.stage == HwStage::Ps => 1 << 7,
        LOOP_LIMIT if ctx.mesh_info.is_some() || ctx.threads.is_none() => 1 << 8,
        LOOP_LIMIT => 1 << 12,
        named => named,
    }
}

pub(super) fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

pub(super) fn emit_loop_report_store(ctx: &mut LowerCtx<'_>, block: BlockId, hash: u64, offset: u32) {
    let (entry, dwords) = loop_report_entry(hash, offset);
    let u32_ty = ctx.b.ty_u32();
    let rarr = ctx.b.ty(TypeKey::RuntimeArray {
        elem: u32_ty,
        stride: Some(4),
    });
    let blk_ty = ctx.b.ty(TypeKey::Struct {
        fields: vec![rarr],
        block: true,
        offsets: vec![0],
    });
    let buf_var = ctx.set0_var(BIND_STORAGE_BUFFER, blk_ty, storage::STORAGE_BUFFER, false);
    let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
    let slot_c = ctx.b.const_u32(loop_report_slot());
    let c0 = ctx.b.const_u32(0);
    for (k, &val) in dwords.iter().enumerate() {
        let idx_c = ctx.b.const_u32(entry * 4 + k as u32);
        let ptr = ctx.b.emit_res(
            block,
            op::ACCESS_CHAIN,
            ptr_u32,
            &[buf_var, slot_c, c0, idx_c],
        );
        let val_c = ctx.b.const_u32(val);
        ctx.b.emit(block, op::STORE, &[ptr, val_c]);
    }
    ctx.writes_uavs = true;
}

pub(super) fn has_done_export(ctx: &LowerCtx<'_>, ir_b: usize) -> bool {
    (0..ctx.p.blocks[ir_b].insts.len()).any(|i| ctx.exports.get(&(ir_b, i)).is_some_and(|e| e.done))
}

pub(super) fn emit_wide_branch_cond(
    ctx: &mut LowerCtx<'_>,
    ir_b: usize,
    when: Bool,
) -> Result<SpvId, &'static str> {
    let any = ctx
        .st
        .wave_any
        .get(ir_b)
        .copied()
        .flatten()
        .ok_or("a wave-wide branch on a scalar condition")?;
    if let Some((_, false, all_lanes)) = ctx.exchange.as_ref()
        && !all_lanes.get(ir_b).copied().unwrap_or(true)
    {
        crate::emit::lower::need(ir_b);
        return Err("a wave-wide branch where not every lane runs");
    }
    let mine = ctx.eval_bool(when);
    Ok(super::super::lower_wave::lower_wide_branch_cond(
        ctx, ctx.cur, mine, any,
    ))
}

pub(super) fn emit_dispatch_exit(
    ctx: &mut LowerCtx<'_>,
    cfg: &CfgPlan,
    d: &DispatchPlan,
    ir_b: usize,
    sm_edges: &mut Vec<DispatchEdge>,
) -> Result<(), &'static str> {
    match ctx.st.exits[ir_b] {
        LaneExit::Jump(target) => {
            ctx.tail_map[ir_b] = Some(ctx.cur);
            let edge_blk = ctx.b.new_block();
            ctx.b.terminate_branch(ctx.cur, edge_blk);
            if let Some(&(cv, _)) = d.loop_counters.get(&target)
                && !cfg.dominates(target, ir_b)
            {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(edge_blk, op::STORE, &[cv, c0]);
            }
            sm_edges.push(DispatchEdge {
                edge_block: edge_blk,
                from_ir: ir_b,
                to_ir: target,
                next_block: d.switch_merge,
            });
            Ok(())
        }
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } => {
            if taken == not_taken {
                ctx.tail_map[ir_b] = Some(ctx.cur);
                let edge_blk = ctx.b.new_block();
                ctx.b.terminate_branch(ctx.cur, edge_blk);
                if let Some(&(cv, _)) = d.loop_counters.get(&taken)
                    && !cfg.dominates(taken, ir_b)
                {
                    let c0 = ctx.b.const_u32(0);
                    ctx.b.emit(edge_blk, op::STORE, &[cv, c0]);
                }
                sm_edges.push(DispatchEdge {
                    edge_block: edge_blk,
                    from_ir: ir_b,
                    to_ir: taken,
                    next_block: d.switch_merge,
                });
                return Ok(());
            }
            let cond = if ctx.st.wide.contains(&ir_b) {
                emit_wide_branch_cond(ctx, ir_b, when)?
            } else {
                ctx.eval_bool(when)
            };
            ctx.tail_map[ir_b] = Some(ctx.cur);
            let then_edge = ctx.b.new_block();
            let else_edge = ctx.b.new_block();
            let br_merge = ctx.b.new_block();
            ctx.b
                .terminate_selection(ctx.cur, cond, then_edge, else_edge, br_merge);
            ctx.b.terminate_branch(br_merge, d.switch_merge);
            if let Some(&(cv, _)) = d.loop_counters.get(&taken)
                && !cfg.dominates(taken, ir_b)
            {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(then_edge, op::STORE, &[cv, c0]);
            }
            if let Some(&(cv, _)) = d.loop_counters.get(&not_taken)
                && !cfg.dominates(not_taken, ir_b)
            {
                let c0 = ctx.b.const_u32(0);
                ctx.b.emit(else_edge, op::STORE, &[cv, c0]);
            }
            sm_edges.push(DispatchEdge {
                edge_block: then_edge,
                from_ir: ir_b,
                to_ir: taken,
                next_block: br_merge,
            });
            sm_edges.push(DispatchEdge {
                edge_block: else_edge,
                from_ir: ir_b,
                to_ir: not_taken,
                next_block: br_merge,
            });
            Ok(())
        }
        LaneExit::End => {
            if ctx.native.stage == HwStage::Ps && !ctx.exported[ir_b] && !has_done_export(ctx, ir_b)
            {
                ctx.b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);
                ctx.b.emit(ctx.cur, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            ctx.tail_map[ir_b] = Some(ctx.cur);
            ctx.b.terminate_return(ctx.cur);
            Ok(())
        }
        LaneExit::Indirect => Err("an indirect jump"),
    }
}
