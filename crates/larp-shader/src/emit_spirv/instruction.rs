use super::*;

pub(super) fn lower_instruction(ctx: &mut LowerCtx<'_>, b: usize, i: usize) -> Result<(), ShaderError> {
    let inst = &ctx.p.blocks[b].insts[i];
    let offset = inst.machine.offset;
    let name = inst.name();
    let unsup = |what| ShaderError::Unsupported { offset, what };

    if let Some(s) = sites::Synthetic::of(&inst.machine) {
        return lower_rt::lower_synthetic_rt(ctx, inst, b, i, s).map_err(unsup);
    }

    if matches!(&inst.fields, Fields::Image { .. }) && name.starts_with("image_bvh") {
        let _ = lower_rt::lower_bvh_intersect(ctx, inst).map_err(unsup)?;
        return Ok(());
    }

    let effect = matches!(
        &inst.fields,
        Fields::Exp { .. } | Fields::Flat { .. }
    ) || matches!(&inst.fields, Fields::Sopp { imm } if name == "s_sendmsg" && (imm & 0xF) == GS_ALLOC_REQ)
        || (matches!(&inst.fields, Fields::Buffer { .. } | Fields::Image { .. })
            && (name.contains("store") || name.contains("atomic")))
        || (matches!(&inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_read")
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute"));

    let res: Result<(), &'static str> = if ctx.split_facts.made_of.evals.contains(&(b, i)) {
        lower_made_instruction(ctx, b, i)
    } else {
        (|| match &inst.fields {
        Fields::Sopp { imm } if name == "s_sendmsg" && (imm & 0xF) == GS_ALLOC_REQ => {
            lower_mesh::lower_gs_alloc_req(ctx, inst)
        }
        Fields::Sopp { .. } if name == "s_barrier" && ctx.no_barrier.contains(&b) => Ok(()),
        Fields::Sopp { .. } if name == "s_barrier" => {
            let include_uav = ctx.writes_uavs || ctx.device_barrier;
            ctx.group_barrier_scoped(ctx.cur, include_uav, ctx.device_barrier);
            Ok(())
        }
        Fields::Sopp { .. } => Ok(()),
        Fields::Exp { .. } => {
            if let Some(&exp) = ctx.exports.get(&(b, i)) {
                let guard = ctx.guard(b, i);
                if ctx.native.stage == HwStage::Ms {
                    lower_mesh::lower_mesh_export(ctx, inst, exp, guard)
                } else {
                    lower_io::lower_export(ctx, inst, exp, guard)
                }
            } else {
                Ok(())
            }
        }
        Fields::Vintrp { .. } => lower_io::lower_interp(ctx, inst, (b, i)),
        Fields::Valu(_) if name.starts_with("v_interp_") => {
            lower_io::lower_interp(ctx, inst, (b, i))
        }
        Fields::Sop { .. } => {
            if lower_alu::lower_salu(ctx, inst)? {
                Ok(())
            } else if inst.writes.iter().any(|(_, v)| {
                ctx.st.masks.contains_key(v) || ctx.st.highs.contains_key(v)
            }) || name.contains("exec")
                || name.contains("vcc")
            {
                lower_mask_salu(ctx, inst);
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Valu(v) => {
            if v.dpp.is_some()
                && (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_"))
            {
                Err("a compare with DPP")
            } else if lower_wave::lower_cross_lane(ctx, inst)? {
                Ok(())
            } else {
                if let Some(dpp) = v.dpp {
                    let (x, enable) = lower_wave::lower_dpp(ctx, inst, dpp)?;
                    ctx.src0 = Some(x);
                    ctx.dpp_guard = enable;
                }
                let r = match lower_alu::lower_cvt_pack(ctx, inst) {
                    Ok(true) => Ok(()),
                    Ok(false) => match lower_alu::lower_valu(ctx, inst) {
                        Ok(true) => Ok(()),
                        Ok(false) => Err(name),
                        Err(e) => Err(e),
                    },
                    Err(e) => Err(e),
                };
                ctx.src0 = None;
                ctx.dpp_guard = None;
                r
            }
        }
        Fields::Smem { .. } => {
            if lower_mem::lower_smem(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Buffer { .. } => {
            if lower_mem::lower_buffer(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Image { .. } => {
            if lower_mem::lower_image(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Ds { .. } => {
            if lower_wave::lower_cross_lane(ctx, inst)? {
                Ok(())
            } else if lower_mem::lower_lds(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
        Fields::Flat { .. } => {
            if lower_mem::lower_flat_memory(ctx, inst)? {
                Ok(())
            } else {
                Err(name)
            }
        }
    })()
    };

    match res {
        Ok(()) => Ok(()),
        Err(why) if effect => Err(unsup(why)),
        Err(why) => {
            for &(_, v) in &inst.writes {
                ctx.vals.insert(v, SVal::Missing(why));
                ctx.floats.remove(&v);
            }
            Ok(())
        }
    }
}

pub(super) fn lower_made_instruction(
    ctx: &mut LowerCtx<'_>,
    b: usize,
    i: usize,
) -> Result<(), &'static str> {
    let inst = &ctx.p.blocks[b].insts[i];
    let name = inst.name();
    let guard = ctx.guard(b, i);
    let operands: Vec<u8> = match &inst.fields {
        Fields::Valu(v) => v
            .src
            .iter()
            .filter_map(|opnd| match *opnd {
                crate::gfx10::Operand::Vector { reg, .. } => Some(reg),
                _ => None,
            })
            .collect(),
        Fields::Buffer {
            addr: crate::gfx10::Operand::Vector { reg, dwords },
            offen,
            idxen,
            ..
        } if *offen || *idxen => (*reg..*reg + *dwords).collect(),
        Fields::Image { addr, .. } => addr
            .iter()
            .flat_map(|opnd| match *opnd {
                crate::gfx10::Operand::Vector { reg, dwords } => reg..reg + dwords,
                _ => 0..0,
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut own: Vec<(Value, Option<SVal>, Option<SpvId>)> = Vec::new();
    for reg in operands {
        if let Some(y) = inst.read(Reg::V(reg))
            && let Some(&m) = ctx.made.get(&y)
            && !own.iter().any(|o| o.0 == y)
        {
            ctx.made_read_vals.insert(y);
            own.push((y, ctx.vals.insert(y, SVal::U32(m)), ctx.floats.remove(&y)));
        }
    }
    ctx.unguarded = true;
    let r = match &inst.fields {
        Fields::Valu(_) => match lower_alu::lower_cvt_pack(ctx, inst) {
            Ok(true) => Ok(()),
            Ok(false) => match lower_alu::lower_valu(ctx, inst) {
                Ok(true) => Ok(()),
                Ok(false) => Err(name),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        },
        Fields::Image { .. } => match lower_mem::lower_image(ctx, inst) {
            Ok(true) => Ok(()),
            Ok(false) => Err(name),
            Err(e) => Err(e),
        },
        Fields::Buffer { .. } => match lower_mem::lower_buffer(ctx, inst) {
            Ok(true) => Ok(()),
            Ok(false) => Err(name),
            Err(e) => Err(e),
        },
        _ => Err(name),
    };
    ctx.unguarded = false;
    for (y, prev_val, prev_flt) in own {
        match prev_val {
            Some(v) => {
                ctx.vals.insert(y, v);
            }
            None => {
                ctx.vals.remove(&y);
            }
        }
        match prev_flt {
            Some(f) => {
                ctx.floats.insert(y, f);
            }
            None => {
                ctx.floats.remove(&y);
            }
        }
    }
    r?;
    for &(reg, w) in &inst.writes {
        let Some(SVal::U32(x)) = ctx.vals.get(&w).copied() else {
            return Err("a value made of scalars without a number");
        };
        ctx.made.insert(w, x);
        if let Some(g) = guard {
            let old = inst
                .read(reg)
                .and_then(|v| {
                    let was_read = ctx.read_vals.contains(&v);
                    match ctx.u32_of(v) {
                        Ok(id) => Some(id),
                        Err(_) => {
                            if !was_read {
                                ctx.read_vals.remove(&v);
                            }
                            None
                        }
                    }
                })
                .unwrap_or_else(|| ctx.b.const_u32(0));
            let u32_ty = ctx.b.ty_u32();
            let sel = ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[g, x, old]);
            ctx.vals.insert(w, SVal::U32(sel));
            ctx.floats.remove(&w);
        }
    }
    Ok(())
}
pub(super) fn lower_mask_salu(ctx: &mut LowerCtx<'_>, inst: &Inst) {
    let mut tracked_mask: Option<Bool> = None;
    for &(reg, v) in &inst.writes {
        if let Some(&cond) = ctx.st.masks.get(&v) {
            let bit = ctx.eval_bool(cond);
            ctx.lane_bits.insert(v, bit);
            ctx.vals.insert(v, SVal::Missing("a lane mask"));
            tracked_mask = Some(cond);
        } else if reg != Reg::Scc {
            ctx.vals.insert(v, SVal::Missing("a lane mask"));
        }
    }
    if let Some(scc) = inst.write(Reg::Scc) {
        if let Some(cond) = tracked_mask {
            ctx.mask_scc.insert(scc, cond);
        }
        ctx.vals.insert(scc, SVal::Missing("SCC of a mask op"));
    }
}
