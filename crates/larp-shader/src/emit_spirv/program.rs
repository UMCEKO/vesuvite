use super::*;

pub(super) fn emit_spirv_program(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    let sig = |fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => crate::emit::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|part| crate::emit::psv_interps(part.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            (13, _) => 1,
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| e.kind != 30);
    for e in &mut prims {
        e.interp = 1;
    }
    let mesh_stride = match &native.io {
        StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|part| part.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };

    let rules = by_hash::rules(c);
    let mut ctx = LowerCtx::new(
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
        *opts,
        rules,
    );

    let wave_plan = lower_wave::plan_wave(&ctx);
    ctx.wave_size = wave_plan.required_subgroup_size;
    ctx.console_lanes = wave_plan.required_subgroup_size.is_some();
    ctx.split_lds = wave_plan.split_lds;
    ctx.local = wave_plan.local;
    ctx.local_any = ctx.local && crate::emit::lower::local_waves_any();
    ctx.lds_meet = wave_plan.lds_meet;
    ctx.split_facts = wave_plan.split_facts;
    if wave_plan.split_wave64 && wave_plan.lds_exchange_bytes > 0 {
        let slot = ctx.lds_dwords;
        ctx.lds_dwords += wave_plan.lds_exchange_bytes.div_ceil(4);
        let small = wave_plan.host_threads.iter().product::<u32>() <= 32;
        ctx.exchange = Some((slot, small, wave_plan.all_lanes));
        ctx.exchange_pairs = wave_plan.exchange_pairs.max(1);
    }

    let unsup = |offset, what| ShaderError::Unsupported { offset, what };
    lower_io::declare_stage_io(&mut ctx).map_err(|w| unsup(0, w))?;
    if native.stage == HwStage::Ms {
        lower_mesh::declare_mesh_outputs(&mut ctx).map_err(|w| unsup(0, w))?;
    }

    let cfg = lower_cfg::analyze_cfg(st, p, &mut ctx.b);
    ctx.block_map = cfg.block_map.clone();

    for b in 0..p.blocks.len() {
        let found = wave::sections(p, b);
        if !found.is_empty() {
            for sec in found.values() {
                for &v in sec.shapes.keys() {
                    ctx.section_out.insert(v);
                }
            }
            ctx.sections.insert(b, found);
        }
    }

    ctx.set_cur(ctx.entry);
    lower_entry_inputs(&mut ctx);
    if native.stage == HwStage::Ms {
        lower_mesh::emit_mesh_entry_alloc(&mut ctx).map_err(|w| unsup(0, w))?;
    }
    if native.stage == HwStage::Ps && opts.quad_mask {
        let mask = ctx.host_word(RootType::Other(crate::emit::USER_QUAD_MASK), 0, 0);
        lower_io::emit_quad_mask_kill(&mut ctx, mask);
    }
    if cfg.dispatch.is_some() {
        lower_cfg::emit_dispatch_skeleton(&mut ctx, &cfg);
    } else if let Some(&first_ir) = cfg.rpo_order.first()
        && let Some(first_spv) = cfg.ir_block(first_ir)
    {
        ctx.b.terminate_branch(ctx.cur, first_spv);
    } else {
        ctx.b.terminate_return(ctx.cur);
    }

    let mut data_phis: Vec<(SpvId, usize, usize, bool)> = Vec::new();
    let mut mask_phi_list: Vec<(SpvId, usize, usize)> = Vec::new();
    let mut made_phi_list: Vec<(SpvId, usize, usize)> = Vec::new();
    let mut sm_data_phis: HashMap<usize, Vec<(SpvId, usize, bool)>> = HashMap::new();
    let mut sm_mask_phis: HashMap<usize, Vec<(SpvId, usize)>> = HashMap::new();
    let mut sm_made_phis: HashMap<usize, Vec<(SpvId, usize)>> = HashMap::new();
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let ptr_bool = ctx.b.ty_ptr(storage::FUNCTION, bool_ty);
    let ptr_u32 = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let c_false = ctx.b.const_bool(false);
    let c_zero = ctx.b.const_u32(0);
    // lane pairs need one variable per phi, or a shared slot mixes per-lane and uniform values
    let mut phi_u32_pool: Vec<SpvId> = Vec::new();
    let mut phi_bool_pool: Vec<SpvId> = Vec::new();
    for &ir_b in &cfg.rpo_order {
        let spv_b = cfg.ir_block(ir_b).expect("reachable IR block");
        let use_var = cfg.dispatch.is_some() || cfg.demoted_phi_blocks.contains(&ir_b);
        let mut u32_slot = 0usize;
        let mut bool_slot = 0usize;
        for (pi, phi) in p.blocks[ir_b].phis.iter().enumerate() {
            if st.phi_masks.contains_key(&phi.value) {
                let id = if use_var {
                    let var = if !opts.pair_lanes && bool_slot < phi_bool_pool.len() {
                        phi_bool_pool[bool_slot]
                    } else {
                        let v = ctx.b.add_local_var(ptr_bool);
                        ctx.b.emit(ctx.entry, op::STORE, &[v, c_false]);
                        phi_bool_pool.push(v);
                        v
                    };
                    bool_slot += 1;
                    sm_mask_phis.entry(ir_b).or_default().push((var, pi));
                    ctx.b.emit_res(spv_b, op::LOAD, bool_ty, &[var])
                } else {
                    let id = ctx.b.emit_phi(spv_b, bool_ty);
                    mask_phi_list.push((id, ir_b, pi));
                    id
                };
                ctx.mask_phis.insert(phi.value, id);
                ctx.lane_bits.insert(phi.value, id);
            }
            if matches!(phi.reg, Reg::S(code) if code == EXEC || code == EXEC + 1) {
                ctx.vals.insert(phi.value, SVal::Missing("a lane mask"));
            } else if phi.reg == Reg::Scc {
                let id = if use_var {
                    let var = if !opts.pair_lanes && bool_slot < phi_bool_pool.len() {
                        phi_bool_pool[bool_slot]
                    } else {
                        let v = ctx.b.add_local_var(ptr_bool);
                        ctx.b.emit(ctx.entry, op::STORE, &[v, c_false]);
                        phi_bool_pool.push(v);
                        v
                    };
                    bool_slot += 1;
                    sm_data_phis.entry(ir_b).or_default().push((var, pi, true));
                    ctx.b.emit_res(spv_b, op::LOAD, bool_ty, &[var])
                } else {
                    let id = ctx.b.emit_phi(spv_b, bool_ty);
                    data_phis.push((id, ir_b, pi, true));
                    id
                };
                ctx.vals.insert(phi.value, SVal::Bool(id));
            } else {
                let id = if use_var {
                    let var = if !opts.pair_lanes && u32_slot < phi_u32_pool.len() {
                        phi_u32_pool[u32_slot]
                    } else {
                        let v = ctx.b.add_local_var(ptr_u32);
                        ctx.b.emit(ctx.entry, op::STORE, &[v, c_zero]);
                        phi_u32_pool.push(v);
                        v
                    };
                    u32_slot += 1;
                    sm_data_phis.entry(ir_b).or_default().push((var, pi, false));
                    ctx.b.emit_res(spv_b, op::LOAD, u32_ty, &[var])
                } else {
                    let id = ctx.b.emit_phi(spv_b, u32_ty);
                    data_phis.push((id, ir_b, pi, false));
                    id
                };
                ctx.vals.insert(phi.value, SVal::U32(id));
            }
            if ctx.split_facts.made_of.makes.contains(&phi.value) {
                let id = if use_var {
                    let v = ctx.b.add_local_var(ptr_u32);
                    ctx.b.emit(ctx.entry, op::STORE, &[v, c_zero]);
                    sm_made_phis.entry(ir_b).or_default().push((v, pi));
                    ctx.b.emit_res(spv_b, op::LOAD, u32_ty, &[v])
                } else {
                    let id = ctx.b.emit_phi(spv_b, u32_ty);
                    made_phi_list.push((id, ir_b, pi));
                    id
                };
                ctx.made.insert(phi.value, id);
            }
        }
    }

    let mut sm_edges: Vec<lower_cfg::DispatchEdge> = Vec::new();
    for &ir_b in &cfg.rpo_order {
        let spv_b = cfg.ir_block(ir_b).expect("reachable IR block");
        ctx.set_cur(spv_b);
        ctx.cur_ir = ir_b;
        let preds: Vec<usize> = p.blocks[ir_b]
            .preds
            .iter()
            .copied()
            .filter(|&q| cfg.ir_block(q).is_some())
            .collect();
        ctx.exported[ir_b] = !preds.is_empty()
            && preds
                .iter()
                .all(|&q| ctx.exported[q] || block_has_done_export(&ctx, q));

        lower_cfg::emit_loop_header_guard(&mut ctx, &cfg, ir_b);
        if ctx.lds_meet.as_ref().is_some_and(|(_, m)| m[ir_b].start) {
            let left = ctx
                .split_facts
                .lds_left
                .start
                .get(ir_b)
                .copied()
                .unwrap_or(false);
            ctx.lds_meetings[usize::from(left)] += 1;
            if !left {
                ctx.group_barrier(ctx.cur, false);
            }
        }

        let mut i = 0usize;
        ctx.mode16 = ctx.round16[ir_b];
        while i < p.blocks[ir_b].insts.len() {
            ctx.cur_inst = i;
            let offset = p.blocks[ir_b].insts[i].machine.offset;
            if let Some(sec) = ctx.sections.get_mut(&ir_b).and_then(|s| s.remove(&i)) {
                let mut secs = vec![sec];
                let mut end = secs[0].end;
                let mut written: HashSet<Value> = secs[0].shapes.keys().copied().collect();
                let mut m16 = ctx.mode16;
                for k in i..end {
                    m16 = crate::emit::lower::round16_after(&p.blocks[ir_b].insts[k], m16);
                }
                if !secs[0].shapes.is_empty()
                    && lower_wave::is_split_exchange(&ctx)
                    && ctx.exchange_pairs >= 2
                {
                    loop {
                        let can_merge = ctx
                            .sections
                            .get(&ir_b)
                            .and_then(|s| s.get(&end))
                            .is_some_and(|next_sec| {
                                !next_sec.shapes.is_empty()
                                    && m16 == ctx.mode16
                                    && lower_wave::section_independent_of(&ctx, next_sec, &written)
                            });
                        if !can_merge {
                            break;
                        }
                        let next_sec = ctx
                            .sections
                            .get_mut(&ir_b)
                            .and_then(|s| s.remove(&end))
                            .expect("checked above");
                        let next_start = end;
                        end = next_sec.end;
                        for k in next_start..end {
                            m16 = crate::emit::lower::round16_after(&p.blocks[ir_b].insts[k], m16);
                        }
                        written.extend(next_sec.shapes.keys().copied());
                        secs.push(next_sec);
                    }
                }
                if lower_wave::lower_wave_sections(&mut ctx, &secs)
                    .map_err(|w| unsup(offset, w))?
                {
                    ctx.mode16 = m16;
                    i = end;
                    continue;
                }
            }
            let inst_name = p.blocks[ir_b].insts[i].name();
            ctx.local_mask_ok = inst_name.starts_with("s_bcnt1_i32_")
                || inst_name.starts_with("s_ff1_i32_")
                || inst_name.starts_with("v_mbcnt_");
            let lowered = lower_instruction(&mut ctx, ir_b, i);
            ctx.local_mask_ok = false;
            lowered?;
            ctx.mode16 = crate::emit::lower::round16_after(&p.blocks[ir_b].insts[i], ctx.mode16);
            i += 1;
        }
        if ctx.lds_meet.as_ref().is_some_and(|(_, m)| m[ir_b].exit) {
            let left = ctx
                .split_facts
                .lds_left
                .exit
                .get(ir_b)
                .copied()
                .unwrap_or(false);
            ctx.lds_meetings[usize::from(left)] += 1;
            if !left {
                ctx.group_barrier(ctx.cur, false);
            }
        }
        let end_off = p.blocks[ir_b]
            .insts
            .last()
            .map_or(p.blocks[ir_b].offset, |inst| inst.machine.offset);
        lower_cfg::emit_block_exit(&mut ctx, &cfg, ir_b, &mut sm_edges)
            .map_err(|w| unsup(end_off, w))?;
    }

    ctx.cur_ir = usize::MAX;
    if !sm_edges.is_empty() {
        patch_dispatch_edges(
            &mut ctx,
            cfg.dispatch.as_ref(),
            &sm_edges,
            &sm_data_phis,
            &sm_mask_phis,
            &sm_made_phis,
        )?;
    }
    if cfg.dispatch.is_none() {
        let rpo = lower_cfg::linearize_rpo(&ctx.b, ctx.entry);
        patch_phis(
            &mut ctx,
            &cfg,
            &rpo,
            &data_phis,
            &mask_phi_list,
            &made_phi_list,
        )?;
    }
    if let Some(what) = ctx.local_fail {
        return Err(unsup(0, what));
    }

    let rpo = lower_cfg::linearize_rpo(&ctx.b, ctx.entry);
    ctx.b.demote_non_dominated_ssa(&rpo);
    let mut order = ctx.b.optimize_order(&rpo);
    let mut workgroup_size = ctx.host_threads();
    let mut required_subgroup_size = ctx.wave_size;
    if opts.pair_lanes {
        let group = match workgroup_size {
            Some(group)
                if native.stage == HwStage::Cs
                    && ctx.wave_size == Some(64)
                    && ctx.lds_dwords == 0
                    && ctx.exchange.is_none()
                    && {
                        let n = group[0] as u64 * group[1] as u64 * group[2] as u64;
                        n > 0 && n % 64 == 0
                    } =>
            {
                group
            }
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "lane pairs: not a compute program of whole 64-lane waves without group memory",
                });
            }
        };
        pairs::pair_lanes(&mut ctx.b, &mut order, group)
            .map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        order = ctx.b.optimize_order(&order);
        let g = group[0] * group[1] * group[2];
        workgroup_size = Some([g / 2, 1, 1]);
        required_subgroup_size = Some(32);
    }
    let mesh_info = ctx.mesh_info;
    let uses_bda_user_data = ctx.uses_bda_user_data;
    let uses_globals_table = ctx.uses_globals_table;
    let rtas_mask = ctx.rtas_mask;
    let rt_instances_mask = ctx.rt_instances_mask;
    let user_data: Vec<UserData> = ctx.user_reads.values().copied().collect();
    let static_samplers: Vec<StaticSampler> = ctx
        .samplers
        .iter()
        .enumerate()
        .map(|(n, &w)| {
            let mut s = StaticSampler::from_words(w);
            if ctx.cmp_samplers >> n & 1 != 0 {
                s.filter |= 0x80;
            }
            s
        })
        .collect();
    let samplers = ctx.samplers;
    let root_bindings = ctx.root_bindings;
    let root_cbvs = ctx.root_cbvs;
    let root_srvs = ctx.root_srvs;
    let root_uavs = ctx.root_uavs;
    let half_views: Vec<(u8, u32)> = ctx.half_views.into_iter().collect();
    let half_accesses = ctx.half_accesses;
    let lds_meetings = ctx.lds_meetings;
    let constant_reads: Vec<(u8, u32, u32, u32)> = ctx
        .constant_reads
        .into_iter()
        .map(|((slot, off), (end, dyn_n))| (slot, off, end, dyn_n))
        .collect();
    let slot_views: Vec<(u8, u32)> = ctx.slot_entries.into_iter().collect();
    let input_semantics = ctx.input_semantics;
    let output_semantics = ctx.output_semantics;
    let prim_output_semantics = ctx.prim_output_semantics;

    let (spirv, capabilities) = ctx.b.serialize(&order);
    validate::validate_spirv(&spirv)
        .map_err(|_| ShaderError::Malformed("SPIR-V self-validation failed"))?;

    Ok(SpirvShader {
        stage: native.stage,
        spirv,
        entry_point: "main",
        workgroup_size,
        required_subgroup_size,
        mesh_info,
        uses_bda_user_data,
        uses_globals_table,
        rtas_mask,
        rt_instances_mask,
        capabilities,
        user_data,
        samplers,
        static_samplers,
        root_bindings,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        input_semantics,
        output_semantics,
        prim_output_semantics,
    })
}

pub(super) fn lower_entry_inputs(ctx: &mut LowerCtx<'_>) {
    let io_inputs: HashMap<Value, Input> = ctx.io.inputs.iter().copied().collect();
    let params: HashMap<Value, (usize, u32)> = ctx
        .res
        .params
        .iter()
        .map(|&(v, p, d)| (v, (p, d)))
        .collect();
    let zero = ctx.b.const_u32(0);
    for &(reg, v) in &ctx.p.inputs {
        if let Some(&(param, d)) = params.get(&v) {
            let rp = ctx.native.layout[param];
            let val = match rp.root {
                RootType::ResourceHeap | RootType::SamplerHeap => SVal::U32(zero),
                RootType::Constants | RootType::Table => {
                    let idx = (u32::from(rp.user_data) + d).saturating_sub(ctx.user_first);
                    SVal::U32(ctx.user_word(idx, rp.slot, rp.root, d))
                }
                _ => SVal::Missing("a root descriptor"),
            };
            ctx.vals.insert(v, val);
            continue;
        }
        let val = match reg {
            Reg::S(n) => match io_inputs.get(&v) {
                Some(&input) => lower_io::lower_input(ctx, input),
                None if n <= 105 && ctx.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                    SVal::U32(zero)
                }
                None if n >= crate::ir::PARKED => SVal::U32(zero),
                None => SVal::Missing("a hardware SGPR input"),
            },
            Reg::Scc => SVal::Missing("SCC on entry"),
            Reg::V(_) => match io_inputs.get(&v) {
                Some(&input) => lower_io::lower_input(ctx, input),
                None => SVal::U32(zero),
            },
        };
        ctx.vals.insert(v, val);
    }
}

pub(super) fn block_has_done_export(ctx: &LowerCtx<'_>, ir_b: usize) -> bool {
    (0..ctx.p.blocks[ir_b].insts.len())
        .any(|i| ctx.exports.get(&(ir_b, i)).is_some_and(|e| e.done))
}
