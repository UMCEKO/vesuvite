use super::*;

pub(in crate::emit_spirv) fn lower_export(
    ctx: &mut LowerCtx<'_>,
    _inst: &Inst,
    exp: &Export,
    guard: Option<SpvId>,
) -> Result<(), &'static str> {
    if exp.compressed {
        return Err("a compressed export");
    }
    let mesh = ctx.native.stage == HwStage::Ms;
    if let Some(g) = guard
        && !mesh
    {
        let (b, i) = exp.site;
        let before_done = (i + 1..ctx.p.blocks[b].insts.len()).any(|k| {
            ctx.exports.get(&(b, k)).is_some_and(|d| d.done)
                && ctx.st.guards[b][k] == ctx.st.guards[b][i]
        });
        if !(ctx.native.stage == HwStage::Ps && (exp.done || before_done)) {
            return Err("a conditional export");
        }
        let bool_ty = ctx.b.ty_bool();
        let kill = ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, bool_ty, &[g]);
        emit_demote_if(ctx, kill);
    }

    if mesh
        && matches!(
            exp.target,
            Target::Primitive | Target::PrimitiveParam { .. }
        )
    {
        return Err("mesh primitive export must be handled by lower_mesh");
    }

    match exp.target {
        Target::Null | Target::Unread => Ok(()),
        Target::Color(n) => {
            let Some(id) = ctx
                .outputs
                .iter()
                .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
            else {
                return Ok(());
            };
            let cols = ctx.outputs[id].cols;
            if (2..=4).contains(&cols)
                && exp.values[..usize::from(cols)].iter().all(Option::is_some)
            {
                let mut bits = Vec::with_capacity(usize::from(cols));
                for &val in &exp.values[..usize::from(cols)] {
                    bits.push(ctx.u32_of(val.expect("checked"))?);
                }
                return store_output_vector(ctx, id, &bits);
            }
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                if ch < cols {
                    let bits = ctx.u32_of(val)?;
                    store_output_channel(ctx, id, ch, bits)?;
                }
            }
            Ok(())
        }
        Target::Depth => {
            if let Some(val) = exp.values[0]
                && let Some(id) = ctx
                    .outputs
                    .iter()
                    .position(|o| matches!(o.kind, 17 | 18 | 19))
            {
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, 0, bits)?;
            }
            if let Some(val) = exp.values[1]
                && let Some(id) = ctx.outputs.iter().position(|o| o.kind == 20)
            {
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, 0, bits)?;
            }
            if let Some(val) = exp.values[2]
                && let Some(id) = ctx.outputs.iter().position(|o| o.kind == 14)
            {
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, 0, bits)?;
            }
            Ok(())
        }
        Target::Position(0) => {
            let Some(id) = ctx.outputs.iter().position(|o| o.kind == 3) else {
                return Ok(());
            };
            // Negative viewport height in Vulkan handles Y flip; NDC Z [0, 1] is unchanged.
            if let [Some(v0), Some(v1), Some(v2), Some(v3)] = exp.values {
                let bits = [
                    ctx.u32_of(v0)?,
                    ctx.u32_of(v1)?,
                    ctx.u32_of(v2)?,
                    ctx.u32_of(v3)?,
                ];
                return store_output_vector(ctx, id, &bits);
            }
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, ch, bits)?;
            }
            Ok(())
        }
        Target::Position(n @ 1..=2) => {
            if ctx.outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                return Err("render-target or viewport index exports");
            }
            let mut dists: Vec<usize> = (0..ctx.outputs.len())
                .filter(|&i| matches!(ctx.outputs[i].kind, 6 | 7))
                .collect();
            dists.sort_by_key(|&i| (ctx.outputs[i].kind, ctx.outputs[i].index));
            let flat: Vec<(usize, u8)> = dists
                .iter()
                .flat_map(|&i| (0..ctx.outputs[i].cols).map(move |c| (i, c)))
                .collect();
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let k = usize::from(n - 1) * 4 + usize::from(ch);
                let Some(&(id, col)) = flat.get(k) else {
                    continue;
                };
                let bits = ctx.u32_of(val)?;
                store_clip_cull_channel(ctx, id, col, bits)?;
            }
            Ok(())
        }
        Target::Position(_) => Err("clip, cull or point-size exports"),
        Target::Param { usage: _, row } => {
            let halves_map = half_outputs(&ctx.native.io, &ctx.outputs);
            if let Some(&(pack2, _)) = halves_map.get(&row) {
                let packs: Vec<(u8, Option<u8>)> = halves_map
                    .iter()
                    .filter(|(_, h)| h.0)
                    .map(|(&r, h)| (r, h.1))
                    .collect();
                for ch in 0..4u8 {
                    let Some(val) = exp.values[usize::from(ch)] else {
                        continue;
                    };
                    let bits = ctx.u32_of(val)?;
                    for high in [false, true] {
                        let h = 2 * ch + u8::from(high);
                        let src = if pack2 {
                            packed_half(&ctx.outputs, &packs, row, h)
                        } else {
                            (!high).then_some((row, ch))
                        };
                        let Some((r, c)) = src else {
                            continue;
                        };
                        let Some(id) = ctx
                            .outputs
                            .iter()
                            .position(|o| {
                                o.kind == 0
                                    && o.row == Some(u32::from(r))
                                    && c >= o.col
                                    && c < o.col + o.cols
                            })
                            .or_else(|| {
                                ctx.outputs.iter().position(|o| {
                                    matches!(o.kind, 6 | 7)
                                        && o.row == Some(u32::from(r))
                                        && c >= o.col
                                        && c < o.col + o.cols
                                })
                            }) else {
                            continue;
                        };
                        let col = c - ctx.outputs[id].col;
                        let f = f16_half_to_f32(ctx, bits, high);
                        let f_bits = ctx.as_u32(f);
                        store_output_channel(ctx, id, col, f_bits)?;
                    }
                }
                return Ok(());
            }

            let mut writes: Vec<(usize, u8, crate::ir::Value)> = Vec::new();
            for ch in 0..4u8 {
                let Some(val) = exp.values[usize::from(ch)] else {
                    continue;
                };
                let Some(id) = ctx
                    .outputs
                    .iter()
                    .position(|o| {
                        o.kind == 0
                            && o.row == Some(u32::from(row))
                            && ch >= o.col
                            && ch < o.col + o.cols
                    })
                    .or_else(|| {
                        ctx.outputs.iter().position(|o| {
                            matches!(o.kind, 6 | 7)
                                && o.row == Some(u32::from(row))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                    }) else {
                    continue;
                };
                if ctx.outputs[id].half {
                    return Err("a 16-bit output the stage data does not mark");
                }
                let col = ch - ctx.outputs[id].col;
                writes.push((id, col, val));
            }
            let mut i = 0;
            while i < writes.len() {
                let (id, col, val) = writes[i];
                let cols = ctx.outputs[id].cols;
                if ctx.outputs[id].kind == 0 && (2..=4).contains(&cols) {
                    let n = usize::from(cols);
                    if i + n <= writes.len()
                        && (0..n).all(|k| writes[i + k].0 == id && writes[i + k].1 == k as u8)
                    {
                        let mut bits = Vec::with_capacity(n);
                        for &(_, _, v) in &writes[i..i + n] {
                            bits.push(ctx.u32_of(v)?);
                        }
                        store_output_vector(ctx, id, &bits)?;
                        i += n;
                        continue;
                    }
                }
                let bits = ctx.u32_of(val)?;
                store_output_channel(ctx, id, col, bits)?;
                i += 1;
            }
            Ok(())
        }
        Target::Primitive | Target::PrimitiveParam { .. } => Err("a primitive export"),
    }
}

pub(in crate::emit_spirv) fn emit_quad_mask_kill(ctx: &mut LowerCtx<'_>, mask: SpvId) {
    let v4 = ctx.b.ty_vec(ScalarTy::F32, 4);
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let fc_var = ctx.builtin_var(storage::INPUT, builtin::FRAG_COORD, v4);
    let fc = ctx.b.emit_res(ctx.cur, op::LOAD, v4, &[fc_var]);
    let fx = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 0]);
    let fy = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 1]);
    let ix = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[fx]);
    let iy = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[fy]);
    let one = ctx.b.const_u32(1);
    let zero = ctx.b.const_u32(0);
    let px = ctx.b.emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[ix, one]);
    let py = ctx.b.emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[iy, one]);
    let py_sh = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[py, one]);
    let bit = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_OR, u32_ty, &[px, py_sh]);
    let shifted = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[mask, bit]);
    let keep = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[shifted, one]);
    let kill = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[keep, zero]);
    emit_demote_if(ctx, kill);
}
