use super::*;

pub(in crate::emit_spirv) fn lower_input(ctx: &mut LowerCtx<'_>, input: Input) -> SVal {
    let entry = ctx.entry;
    match input {
        Input::VertexId => {
            ctx.b.require_cap(cap::DRAW_PARAMETERS);
            let u32_ty = ctx.b.ty_u32();
            let vi_var = ctx.builtin_var(storage::INPUT, builtin::VERTEX_INDEX, u32_ty);
            let bv_var = ctx.builtin_var(storage::INPUT, builtin::BASE_VERTEX, u32_ty);
            let vi = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[vi_var]);
            let bv = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[bv_var]);
            let id = ctx.b.emit_res(entry, op::I_SUB, u32_ty, &[vi, bv]);
            SVal::U32(id)
        }
        Input::InstanceId => {
            ctx.b.require_cap(cap::DRAW_PARAMETERS);
            let u32_ty = ctx.b.ty_u32();
            let ii_var = ctx.builtin_var(storage::INPUT, builtin::INSTANCE_INDEX, u32_ty);
            let bi_var = ctx.builtin_var(storage::INPUT, builtin::BASE_INSTANCE, u32_ty);
            let ii = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[ii_var]);
            let bi = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[bi_var]);
            let id = ctx.b.emit_res(entry, op::I_SUB, u32_ty, &[ii, bi]);
            SVal::U32(id)
        }
        Input::PrimitiveId => {
            if ctx.native.stage != HwStage::Ps {
                return SVal::Missing("the primitive id");
            }
            ctx.b.require_cap(cap::GEOMETRY);
            let u32_ty = ctx.b.ty_u32();
            let existed = ctx
                .builtin_vars
                .contains_key(&(storage::INPUT, builtin::PRIMITIVE_ID));
            let var = ctx.builtin_var(storage::INPUT, builtin::PRIMITIVE_ID, u32_ty);
            if !existed {
                ctx.b.decorate(var, dec::FLAT, &[]);
            }
            let val = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[var]);
            SVal::U32(val)
        }
        Input::Attribute { row, channel } => {
            let Some((id, col)) = find_input(&ctx.inputs, row, channel) else {
                return SVal::Missing("a vertex input the signature lacks");
            };
            if ctx.inputs[id].half {
                return SVal::Missing("a 16-bit input");
            }
            match load_input_channel_u32(ctx, entry, id, col) {
                Ok(v) => SVal::U32(v),
                Err(why) => SVal::Missing(why),
            }
        }
        Input::Barycentric { kind, index } => load_barycentric_sval(ctx, entry, kind, index),
        Input::Position(c) => {
            if c > 3 {
                return SVal::Missing("a pixel position channel");
            }
            let v4 = ctx.b.ty_vec(ScalarTy::F32, 4);
            let f32_ty = ctx.b.ty_f32();
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::FRAG_COORD, v4);
            let fc = ctx.b.emit_res(entry, op::LOAD, v4, &[var]);
            let comp = ctx
                .b
                .emit_res(entry, op::COMPOSITE_EXTRACT, f32_ty, &[fc, u32::from(c)]);
            let bits = ctx.b.emit_res(entry, op::BITCAST, u32_ty, &[comp]);
            SVal::U32(bits)
        }
        Input::FrontFace => {
            let bool_ty = ctx.b.ty_bool();
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::FRONT_FACING, bool_ty);
            let ff = ctx.b.emit_res(entry, op::LOAD, bool_ty, &[var]);
            let one = ctx.b.const_u32(1);
            let zero = ctx.b.const_u32(0);
            let val = ctx.b.emit_res(entry, op::SELECT, u32_ty, &[ff, one, zero]);
            SVal::U32(val)
        }
        Input::Ancillary => {
            ctx.b.require_cap(cap::SAMPLE_RATE_SHADING);
            let u32_ty = ctx.b.ty_u32();
            let existed = ctx
                .builtin_vars
                .contains_key(&(storage::INPUT, builtin::SAMPLE_ID));
            let var = ctx.builtin_var(storage::INPUT, builtin::SAMPLE_ID, u32_ty);
            if !existed {
                ctx.b.decorate(var, dec::FLAT, &[]);
            }
            let sid = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[var]);
            let c8 = ctx.b.const_u32(8);
            let shifted = ctx
                .b
                .emit_res(entry, op::SHIFT_LEFT_LOGICAL, u32_ty, &[sid, c8]);
            SVal::U32(shifted)
        }
        Input::SampleCoverage => {
            let u32_ty = ctx.b.ty_u32();
            let arr_ty = ctx.b.ty(TypeKey::Array(u32_ty, 1));
            let var = ctx.builtin_var(storage::INPUT, builtin::SAMPLE_MASK, arr_ty);
            let ptr_u32 = ctx.b.ty_ptr(storage::INPUT, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let ptr = ctx.b.emit_res(entry, op::ACCESS_CHAIN, ptr_u32, &[var, c0]);
            let val = ctx.b.emit_res(entry, op::LOAD, u32_ty, &[ptr]);
            SVal::U32(val)
        }
        Input::FixedPosition | Input::LineStipple => SVal::Missing("a pixel system input"),
        Input::GroupId(c) => {
            let v3 = ctx.b.ty_vec(ScalarTy::U32, 3);
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::WORKGROUP_ID, v3);
            let gid = ctx.b.emit_res(entry, op::LOAD, v3, &[var]);
            let comp = ctx
                .b
                .emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[gid, u32::from(c)]);
            if c == 0 && one_dimensional_cs(ctx) {
                let prev = ctx.cur;
                ctx.cur = entry;
                let base = ctx.host_word(RootType::Other(USER_GROUP_BASE), 0, 0);
                ctx.cur = prev;
                let sum = ctx.b.emit_res(entry, op::I_ADD, u32_ty, &[comp, base]);
                SVal::U32(sum)
            } else {
                SVal::U32(comp)
            }
        }
        Input::ThreadIdInGroup(c) => {
            let u32_ty = ctx.b.ty_u32();
            if ctx.flat_group() {
                let flat = ensure_flat_tid(ctx);
                let [tx, ty, _] = ctx.threads.unwrap_or([1, 1, 1]);
                let tx_c = ctx.b.const_u32(tx);
                let ty_c = ctx.b.const_u32(ty);
                let txy_c = ctx.b.const_u32(tx * ty);
                let res = match c {
                    0 => ctx.b.emit_res(entry, op::U_MOD, u32_ty, &[flat, tx_c]),
                    1 => {
                        let q = ctx.b.emit_res(entry, op::U_DIV, u32_ty, &[flat, tx_c]);
                        ctx.b.emit_res(entry, op::U_MOD, u32_ty, &[q, ty_c])
                    }
                    _ => ctx.b.emit_res(entry, op::U_DIV, u32_ty, &[flat, txy_c]),
                };
                SVal::U32(res)
            } else {
                let v3 = ctx.b.ty_vec(ScalarTy::U32, 3);
                let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_ID, v3);
                let lid = ctx.b.emit_res(entry, op::LOAD, v3, &[var]);
                let comp =
                    ctx.b
                        .emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[lid, u32::from(c)]);
                SVal::U32(comp)
            }
        }
        Input::GroupInfo => SVal::Missing("the thread-group info SGPR"),
        Input::MeshGroup => {
            let v3 = ctx.b.ty_vec(ScalarTy::U32, 3);
            let u32_ty = ctx.b.ty_u32();
            let var = ctx.builtin_var(storage::INPUT, builtin::WORKGROUP_ID, v3);
            let gid = ctx.b.emit_res(entry, op::LOAD, v3, &[var]);
            let gx = ctx
                .b
                .emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[gid, 0]);
            let stride = ctx.b.const_u32(ctx.mesh_stride);
            let prod = ctx.b.emit_res(entry, op::I_MUL, u32_ty, &[gx, stride]);
            SVal::U32(prod)
        }
        Input::MergedWaveInfo => {
            let u32_ty = ctx.b.ty_u32();
            let flat = ensure_flat_tid(ctx);
            let wave = ctx
                .wave_size
                .unwrap_or(if ctx.native.wave64 { 64 } else { 32 });
            let shift = ctx.b.const_u32(wave.trailing_zeros());
            let w = ctx
                .b
                .emit_res(entry, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[flat, shift]);
            let c24 = ctx.b.const_u32(24);
            let res = ctx
                .b
                .emit_res(entry, op::SHIFT_LEFT_LOGICAL, u32_ty, &[w, c24]);
            SVal::U32(res)
        }
    }
}

pub(in crate::emit_spirv) fn lower_interp(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    site: Site,
) -> Result<(), &'static str> {
    let interp = ctx
        .interps
        .get(&site)
        .copied()
        .or_else(|| {
            ctx.io.interps.iter().find_map(|(_, i)| match i {
                Interp::Interpolated { first, .. } if first.contains(&site) => Some(i),
                _ => None,
            })
        })
        .ok_or("the first half of an interpolation")?;

    let name = inst.name();
    let (dst, src) = match &inst.fields {
        Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 {
                return Err("interpolation operand modifiers");
            }
            (v.dst.ok_or("an interpolation")?, v.src.get(1).copied())
        }
        _ => return Err("an interpolation"),
    };
    let Operand::Vector { reg, .. } = dst else {
        return Err("an interpolation");
    };

    let mut add = None;
    let (attribute, eval) = match *interp {
        Interp::Interpolated {
            attribute,
            barycentric,
            ..
        } => {
            let mode = interp_mode(barycentric).ok_or("pull-model interpolation")?;
            let eval = if is_per_vertex(ctx, attribute.row) {
                let i_bits = match load_barycentric_sval(ctx, ctx.cur, barycentric, 0) {
                    SVal::U32(v) => v,
                    SVal::Missing(why) => return Err(why),
                    SVal::Bool(_) => return Err("unexpected bool barycentric"),
                };
                let j_bits = match load_barycentric_sval(ctx, ctx.cur, barycentric, 1) {
                    SVal::U32(v) => v,
                    SVal::Missing(why) => return Err(why),
                    SVal::Bool(_) => return Err("unexpected bool barycentric"),
                };
                let i_f = ctx.as_f32(i_bits);
                let j_f = ctx.as_f32(j_bits);
                InterpEval::Weights {
                    p0: true,
                    i: Some(i_f),
                    j: Some(j_f),
                }
            } else {
                InterpEval::Mode(mode)
            };
            (attribute, eval)
        }
        Interp::Vertex {
            attribute,
            vertex: 2,
        } => (attribute, InterpEval::Mode(1)),
        Interp::Vertex { attribute, vertex } if is_interpolated(ctx, attribute.row) => {
            let one = Some(ctx.b.const_f32(1.0f32.to_bits()));
            let (i, j) = if vertex == 0 {
                (one, None)
            } else {
                (None, one)
            };
            (attribute, InterpEval::Weights { p0: false, i, j })
        }
        Interp::Vertex { .. } => return Err("a non-provoking vertex value"),
        Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
            let i = eval_float_operand(ctx, inst, src)?;
            (
                attribute,
                InterpEval::Weights {
                    p0: true,
                    i: Some(i),
                    j: None,
                },
            )
        }
        Interp::Weighted { attribute } => {
            let old = match &inst.fields {
                Fields::Valu(v) => v.src.get(2).copied(),
                _ => Some(dst),
            };
            add = Some(eval_float_operand(ctx, inst, old)?);
            let j = eval_float_operand(ctx, inst, src)?;
            (
                attribute,
                InterpEval::Weights {
                    p0: false,
                    i: None,
                    j: Some(j),
                },
            )
        }
    };

    let packing = match &ctx.native.io {
        StageIo::Ps { inputs, .. } => inputs
            .iter()
            .find(|i| i.row == attribute.row && i.fp16)
            .map(|i| {
                let packs = if i.pack2 {
                    input_packs(&ctx.native.io, &ctx.inputs)
                } else {
                    Vec::new()
                };
                (i.pack2, packs)
            }),
        _ => None,
    };
    let f16 = name.ends_with("_f16");

    let x = match packing {
        None if f16 || attribute.high => return Err("a 16-bit read of a 32-bit input"),
        None => {
            let f = eval_channel_with_add(ctx, attribute.row, attribute.channel, eval, add)?;
            ctx.as_u32(f)
        }
        Some((pack2, packs)) => {
            let h = 2 * attribute.channel + u8::from(attribute.high);
            if name == "v_interp_p1ll_f16" {
                let src_rc = resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h)
                    .ok_or("a packed input half no element holds")?;
                let f = eval_channel_with_add(ctx, src_rc.0, src_rc.1, eval, add)?;
                ctx.as_u32(f)
            } else if f16 {
                let src_rc = resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h)
                    .ok_or("a packed input half no element holds")?;
                let f = eval_channel_with_add(ctx, src_rc.0, src_rc.1, eval, add)?;
                let lo = super::super::lower_alu::f16_narrow(ctx, f);
                merge_low_half(ctx, inst, reg, lo)
            } else if matches!(eval, InterpEval::Mode(1)) {
                let h0 = 2 * attribute.channel;
                let lo = match resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h0) {
                    Some((r, ch)) => {
                        let f = eval_channel_with_add(ctx, r, ch, eval, add)?;
                        super::super::lower_alu::f16_narrow(ctx, f)
                    }
                    None => ctx.b.const_u32(0),
                };
                let hi =
                    match resolve_packed_input(&ctx.inputs, &packs, pack2, attribute.row, h0 + 1) {
                        Some((r, ch)) => {
                            let f = eval_channel_with_add(ctx, r, ch, eval, add)?;
                            super::super::lower_alu::f16_narrow(ctx, f)
                        }
                        None => ctx.b.const_u32(0),
                    };
                let u32_ty = ctx.b.ty_u32();
                let c16 = ctx.b.const_u32(16);
                let hi_sh = ctx
                    .b
                    .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[hi, c16]);
                ctx.b
                    .emit_res(ctx.cur, op::BITWISE_OR, u32_ty, &[lo, hi_sh])
            } else {
                return Err("32-bit interpolation of a 16-bit input");
            }
        }
    };

    ctx.write(inst, Reg::V(reg), SVal::U32(x));
    Ok(())
}
