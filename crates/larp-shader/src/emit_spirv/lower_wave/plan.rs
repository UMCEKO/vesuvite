use super::*;

pub(in crate::emit_spirv) fn plan_wave(ctx: &LowerCtx<'_>) -> WavePlan {
    let wave64 = ctx.native.wave64;
    let non_waterfall_readfirstlane = |i: &Inst| {
        i.name() == "v_readfirstlane_b32"
            && i.writes
                .first()
                .is_some_and(|w| !ctx.res.waterfall.reads.contains(&w.1))
    };
    match &ctx.native.io {
        StageIo::Ms(ms) => WavePlan {
            wave64,
            split_wave64: false,
            split_lds: false,
            lds_meet: None,
            flat_group: false,
            host_threads: [ms.threads, 1, 1],
            required_subgroup_size: None,
            lds_exchange_bytes: 0,
            exchange_pairs: 0,
            all_lanes: Vec::new(),
            split_facts: SplitFacts::default(),
            local: false,
        },
        StageIo::Cs(cs) => {
            let t = cs.threads;
            let group = t.iter().product::<u32>();
            let lowering = by_hash::current_lowering();
            let mut lds_dwords = cs.lds_bytes() / 4;
            if let Some(own) = lowering.own_barriers {
                lds_dwords = lds_dwords.min(own);
            }
            let insts = || ctx.p.blocks.iter().flat_map(|b| &b.insts);
            let dxil_console_lanes = insts().any(|i| {
                let n = i.name();
                implicit_derivatives(n)
                    || n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(ctx.st, i)
            }) || lane_constant_masks(ctx.st)
                || !ctx.st.wide.is_empty();
            let console_lanes = dxil_console_lanes || insts().any(non_waterfall_readfirstlane);
            let mut wave = if wave64 { 64 } else { 32 };
            let one_wave = group <= wave;
            let mut split_wave64 = false;
            let mut split_lds = false;
            let mut plan_local = false;
            let mut lds_meet: Option<(Vec<bool>, Vec<dxil_lower::Meetings>)> = None;
            let mut exchange_dwords = 0u32;
            let mut exchange_pairs = 0u32;
            let mut all_lanes = vec![true; ctx.p.blocks.len()];
            let mut split_facts = SplitFacts::default();
            if wave == 64
                && crate::emit::host_uses_wave32()
                && (console_lanes || one_wave && lds_dwords > 0)
            {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        || non_waterfall_readfirstlane(i)
                        || reads_mask_as_data(ctx.st, i)
                }) || lane_constant_masks(ctx.st)
                    || !ctx.st.wide.is_empty();
                if !crosses && (lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    let every = if lowering.alike {
                        crate::emit::alike::find(ctx.p, ctx.st, &ctx.res.waterfall.reads)
                            .map(|a| a.all)
                    } else {
                        dxil_lower::all_lane_blocks(ctx.st)
                    };
                    if let Some(all) = every {
                        let lds = |i: &Inst| {
                            matches!(i.fields, Fields::Ds { .. })
                                && !(i.name().starts_with("ds_swizzle")
                                    || i.name().contains("permute"))
                        };
                        let within = |blocks: &[bool]| {
                            ctx.p.blocks.iter().enumerate().all(|(b, blk)| {
                                blk.insts.iter().all(|inst| {
                                    !lds(inst) || blocks.get(b).copied().unwrap_or(false)
                                })
                            })
                        };
                        let split = lds_dwords > 0 && group > 32;
                        let own_barriers =
                            lowering.own_barriers.is_some() && dxil_lower::local_waves();
                        let mut lds_ok = !split || within(&all);
                        let tests = dxil_lower::own_loop_tests(ctx.st).unwrap_or_default();
                        let once: Vec<bool> = all
                            .iter()
                            .enumerate()
                            .map(|(b, &a)| a && !tests.get(b).copied().unwrap_or(false))
                            .collect();
                        if split && !own_barriers && !within(&once) {
                            let lane = dxil_lower::half_lane(ctx.p, ctx.native);
                            if let Some(meet) =
                                dxil_lower::lds_meetings(ctx.p, ctx.st, &once, lane)
                            {
                                lds_meet = Some((once, meet));
                                lds_ok = true;
                            } else if !lds_ok
                                && let Some(meet) =
                                    dxil_lower::lds_meetings(ctx.p, ctx.st, &all, lane)
                            {
                                lds_meet = Some((all.clone(), meet));
                                lds_ok = true;
                            }
                        }
                        if !lds_ok && !own_barriers {
                            for (b, blk) in ctx.p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false)
                                    && blk.insts.iter().any(lds)
                                {
                                    dxil_lower::need(b);
                                }
                            }
                        }
                        if lds_ok || own_barriers {
                            let local = dxil_lower::local_waves();
                            wave = 32;
                            split_wave64 = true;
                            split_lds = split && !own_barriers;
                            all_lanes = all;
                            plan_local = local && crosses;
                            if split_lds {
                                let (blocks, meet) = match &lds_meet {
                                    Some((blocks, meet)) => (&blocks[..], Some(&meet[..])),
                                    None => (&all_lanes[..], None),
                                };
                                split_facts.lds_left =
                                    dxil_lower::lds_left_out(ctx.p, ctx.st, blocks, meet);
                            }
                            if crosses && !local {
                                let console_waves = group.div_ceil(64).max(1);
                                let avail = MAX_LDS_DWORDS.saturating_sub(ctx.lds_dwords);
                                let pairs = if group > 32 {
                                    (avail / (2 * console_waves)).clamp(1, EXCHANGE_BATCH_MAX)
                                } else {
                                    1
                                };
                                exchange_dwords += 2 * pairs * console_waves;
                                exchange_pairs = pairs;
                                if group > 32 {
                                    let own_bits = crate::emit::own_bits::find(ctx.p, ctx.st);
                                    let mut per_lane = ctx.res.waterfall.reads.clone();
                                    per_lane.extend(
                                        own_bits
                                            .totals
                                            .iter()
                                            .chain(&own_bits.alike)
                                            .copied(),
                                    );
                                    split_facts.uniform = dxil_lower::lane_uniform(
                                        ctx.p,
                                        ctx.st,
                                        &all_lanes,
                                        &per_lane,
                                    );
                                    if dxil_lower::console_branches() {
                                        let made = dxil_lower::scalar_made(
                                            ctx.p,
                                            ctx.st,
                                            &all_lanes,
                                            &per_lane,
                                        );
                                        split_facts.made_of = prune_made(ctx.p, made);
                                    }
                                    split_facts.own_alike = own_bits.alike;
                                    split_facts.own_totals = own_bits.totals;
                                }
                            }
                        }
                    }
                }
            }
            let need_subgroup = if wave == 64 && crate::emit::host_uses_wave32() {
                dxil_console_lanes || one_wave && lds_dwords > 0
            } else {
                console_lanes || one_wave && lds_dwords > 0
            };
            let required_subgroup_size = need_subgroup.then_some(wave);
            let flat_group =
                required_subgroup_size.is_some_and(|w| w != 0 && t[0] % w != 0 && group % w == 0);
            let host_threads = if flat_group { [group, 1, 1] } else { t };
            WavePlan {
                wave64,
                split_wave64,
                split_lds,
                lds_meet,
                flat_group,
                host_threads,
                required_subgroup_size,
                lds_exchange_bytes: exchange_dwords * 4,
                exchange_pairs,
                all_lanes,
                split_facts,
                local: plan_local,
            }
        }
        _ => WavePlan {
            wave64,
            split_wave64: false,
            split_lds: false,
            lds_meet: None,
            flat_group: false,
            host_threads: [0, 0, 0],
            required_subgroup_size: None,
            lds_exchange_bytes: 0,
            exchange_pairs: 0,
            all_lanes: Vec::new(),
            split_facts: SplitFacts::default(),
            local: false,
        },
    }
}
