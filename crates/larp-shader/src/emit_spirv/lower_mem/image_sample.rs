use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_image_sample(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    site: Site,
    src: &Source,
    regs: &[u8],
    data: &Operand,
    dmask: u8,
    spv_dim: u32,
    arrayed: bool,
    coords: usize,
    spatial: usize,
    unorm: bool,
    a16: bool,
    d16: bool,
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let name = inst.name();
    let is_ps = ctx.native.stage == HwStage::Ps;
    let has_cl = name.ends_with("_cl");
    let offset_word = name.ends_with("_o");
    let is_cmp = matches!(
        name,
        "image_sample_c" | "image_sample_c_cl" | "image_sample_c_lz" | "image_gather4_c_lz"
    );
    let is_gather = name.starts_with("image_gather4");
    let is_lod_query = name == "image_get_lod";
    if is_lod_query && !is_ps {
        return Err("image_get_lod outside pixel shader");
    }
    if is_cmp && (a16 || dmask.count_ones() != 1) {
        return Err("a comparison sample of 16-bit coordinates or several channels");
    }
    if spv_dim == dim::CUBE && (unorm || is_lod_query) {
        return Err("a cube sample with texel coordinates or a level query");
    }
    let (img_slot, img_nu) = resolve_slot(ctx, src, false, true)?;
    let scalar = if is_gather && !is_cmp {
        infer_image_load_ty(ctx, inst, src, data, 0xF, d16)
    } else {
        ScalarTy::F32
    };
    let img_key = ImageKey {
        sampled_ty: scalar,
        dim: spv_dim,
        depth: u32::from(is_cmp),
        arrayed,
        ms: false,
        sampled: 1,
        format: img_fmt::UNKNOWN,
    };
    let img_ty = ctx.b.ty(TypeKey::Image(img_key));
    let img = load_set0_image(ctx, BIND_SAMPLED_IMAGE, img_key, img_slot, img_nu);
    let ss = ctx
        .descriptors
        .get(&(site, true))
        .copied()
        .ok_or("an untracked sampler")?;
    let (samp, samp_nu) = load_sampler(ctx, ss, is_cmp)?;
    let sampled_ty = ctx.b.ty(TypeKey::SampledImage(img_ty));
    let sampled_img = ctx
        .b
        .emit_res(ctx.cur, op::SAMPLED_IMAGE, sampled_ty, &[img, samp]);
    if img_nu || samp_nu {
        decorate_non_uniform(ctx, sampled_img);
    }
    let has_bias = name.starts_with("image_sample_b");
    let has_grad = matches!(name, "image_sample_d" | "image_sample_d_cl");
    let first = usize::from(offset_word) + usize::from(has_bias) + usize::from(is_cmp);
    let grads = if spv_dim == dim::CUBE { 2 } else { spatial };
    let deriv_regs = if has_grad {
        if a16 { grads.div_ceil(2) } else { grads }
    } else {
        0
    };
    let coord_base = first + 2 * deriv_regs;
    let to_f32 = |ctx: &mut LowerCtx<'_>, x: SpvId| {
        if a16 {
            unpack_f16_lo(ctx, x)
        } else {
            ctx.as_f32(x)
        }
    };
    let coord_regs = if a16 { coords.div_ceil(2) } else { coords };
    let raw_coords: Vec<SpvId> = (0..coord_regs)
        .map(|j| read_addr_u32(ctx, inst, regs, coord_base + j))
        .collect::<Result<_, _>>()?;
    let cs = make_sample_coords(
        ctx,
        img,
        spv_dim,
        arrayed,
        coords,
        spatial,
        unorm,
        a16,
        &raw_coords,
    );
    if is_lod_query {
        ctx.b.require_cap(cap::IMAGE_QUERY);
        let lod_coord = build_float_coord(ctx, &cs[..spatial]);
        let v2f32 = ctx.b.ty_vec(ScalarTy::F32, 2);
        let f32_ty = ctx.b.ty_f32();
        let lod_res = ctx.b.emit_res(
            ctx.cur,
            op::IMAGE_QUERY_LOD,
            v2f32,
            &[sampled_img, lod_coord],
        );
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
            let f = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[lod_res, ch]);
            let u = ctx.as_u32(f);
            ctx.write_guarded(inst, Reg::V(reg + k as u8), u, guard);
        }
        return Ok(());
    }
    let off_count = if spv_dim == dim::CUBE {
        0
    } else {
        spatial.min(3)
    };
    let (const_off, dyn_offsets): (Option<SpvId>, Option<Vec<SpvId>>) =
        if offset_word && off_count > 0 {
            let w = read_addr_u32(ctx, inst, regs, 0)?;
            let folded = ctx.b.const_u32_value(w).and_then(|val| {
                let fields: Vec<i32> = (0..off_count)
                    .map(|k| {
                        let x = ((val >> (8 * k)) & 0x3F) as i32;
                        if x >= 32 { x - 64 } else { x }
                    })
                    .collect();
                fields.iter().all(|&f| (-8..=7).contains(&f)).then_some(fields)
            });
            if let Some(fields) = folded {
                let elems: Vec<SpvId> = fields.iter().map(|&f| ctx.b.const_i32(f)).collect();
                let co = if off_count == 1 {
                    elems[0]
                } else {
                    let vty = ctx.b.ty_vec(ScalarTy::I32, off_count as u8);
                    ctx.b.const_composite(vty, &elems)
                };
                (Some(co), Some(elems))
            } else {
                let mut os = Vec::with_capacity(off_count);
                for &at in [26u32, 18, 10].iter().take(off_count) {
                    let t = emit_u32_bin_c(ctx, op::SHIFT_LEFT_LOGICAL, w, at);
                    let s = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_ARITHMETIC, t, 26);
                    os.push(ctx.as_i32(s));
                }
                (None, Some(os))
            }
        } else {
            (None, None)
        };
    let min_lod = if has_cl {
        ctx.b.require_cap(cap::MIN_LOD);
        let x = read_addr_packed(ctx, inst, regs, coord_base, coords, a16)?;
        Some(to_f32(ctx, x))
    } else {
        None
    };
    let coord_vec = build_float_coord(ctx, &cs[..coords]);
    if is_gather {
        if name == "image_gather4" {
            return Err("a gather with implicit level");
        }
        if dmask.count_ones() != 1 {
            return Err("a gather of several channels");
        }
        if matches!(name, "image_gather4_l" | "image_gather4_l_o") {
            if spatial != 2 || coords != 2 + usize::from(arrayed) {
                return Err("an explicit-level gather on this dimension");
            }
            let lod_x = read_addr_packed(ctx, inst, regs, coord_base, coords, a16)?;
            let lod_f = to_f32(ctx, lod_x);
            let res = gather4_level_as_fetches(
                ctx,
                img,
                &cs,
                arrayed,
                lod_f,
                dyn_offsets.as_deref(),
                dmask.trailing_zeros(),
                scalar,
            );
            write_image_result(ctx, inst, data, res, 0xF, d16, false, scalar, guard)?;
            return Ok(());
        }
        let vec4_ty = ctx.b.ty_vec(scalar, 4);
        let mut args = vec![sampled_img, coord_vec];
        if is_cmp {
            let ref_u = read_addr_u32(ctx, inst, regs, first - 1)?;
            args.push(ctx.as_f32(ref_u));
        } else {
            args.push(ctx.b.const_u32(dmask.trailing_zeros()));
        }
        if let Some(co) = const_off {
            args.push(img_op::CONST_OFFSET);
            args.push(co);
        } else if let Some(os) = &dyn_offsets {
            ctx.b.require_cap(cap::IMAGE_GATHER_EXTENDED);
            args.push(img_op::OFFSET);
            let off_vec = if os.len() == 1 {
                os[0]
            } else {
                let vty = ctx.b.ty_vec(ScalarTy::I32, os.len() as u8);
                ctx.b.emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vty, os)
            };
            args.push(off_vec);
        }
        let opc = if is_cmp {
            op::IMAGE_DREF_GATHER
        } else {
            op::IMAGE_GATHER
        };
        let res = ctx.b.emit_res(ctx.cur, opc, vec4_ty, &args);
        write_image_result(ctx, inst, data, res, 0xF, d16, false, scalar, guard)?;
        return Ok(());
    }
    let adj_coord_vec = if const_off.is_none()
        && let Some(os) = &dyn_offsets
    {
        let lod0 = ctx.b.const_u32(0);
        let dims = query_image_dims(ctx, img, spv_dim, arrayed, false, Some(lod0));
        let f32_ty = ctx.b.ty_f32();
        let mut shifted = cs.clone();
        for k in 0..os.len().min(spatial) {
            let of = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[os[k]]);
            let df = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[k]]);
            let delta = ctx.b.emit_res(ctx.cur, op::F_DIV, f32_ty, &[of, df]);
            shifted[k] = ctx
                .b
                .emit_res(ctx.cur, op::F_ADD, f32_ty, &[shifted[k], delta]);
        }
        build_float_coord(ctx, &shifted[..coords])
    } else {
        coord_vec
    };
    let vec4_f32 = ctx.b.ty_vec(ScalarTy::F32, 4);
    let f32_ty = ctx.b.ty_f32();
    let res = match name {
        "image_sample" | "image_sample_o" | "image_sample_cl" if is_ps => {
            let mut args = vec![sampled_img, adj_coord_vec];
            if const_off.is_some() || min_lod.is_some() {
                let mut mask = 0u32;
                let mask_idx = args.len();
                args.push(0);
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                if let Some(ml) = min_lod {
                    mask |= img_op::MIN_LOD;
                    args.push(ml);
                }
                args[mask_idx] = mask;
            }
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample" | "image_sample_o" | "image_sample_cl" | "image_sample_b"
        | "image_sample_b_cl"
            if ctx.native.stage == HwStage::Cs =>
        {
            let bias = if has_bias {
                let raw_b = read_addr_u32(ctx, inst, regs, usize::from(offset_word))?;
                let b = if a16 {
                    let lo = emit_u32_bin_c(ctx, op::BITWISE_AND, raw_b, 0xFFFF);
                    unpack_f16_lo(ctx, lo)
                } else {
                    ctx.as_f32(raw_b)
                };
                Some(ctx.b.emit_glsl(ctx.cur, glsl_op::EXP2, f32_ty, &[b]))
            } else {
                None
            };
            ctx.b.require_cap(cap::GROUP_NON_UNIFORM);
            ctx.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
            let sg = ctx.b.const_u32(scope::SUBGROUP);
            let u32_ty = ctx.b.ty_u32();
            let mut q0 = Vec::with_capacity(raw_coords.len());
            let mut q1 = Vec::with_capacity(raw_coords.len());
            let mut q2 = Vec::with_capacity(raw_coords.len());
            let q0_c = ctx.b.const_u32(0);
            let q1_c = ctx.b.const_u32(1);
            let q2_c = ctx.b.const_u32(2);
            for &x in &raw_coords {
                q0.push(ctx.b.emit_res(
                    ctx.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    u32_ty,
                    &[sg, x, q0_c],
                ));
                q1.push(ctx.b.emit_res(
                    ctx.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    u32_ty,
                    &[sg, x, q1_c],
                ));
                q2.push(ctx.b.emit_res(
                    ctx.cur,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    u32_ty,
                    &[sg, x, q2_c],
                ));
            }
            let c0 =
                make_sample_coords(ctx, img, spv_dim, arrayed, coords, spatial, unorm, a16, &q0);
            let c1 =
                make_sample_coords(ctx, img, spv_dim, arrayed, coords, spatial, unorm, a16, &q1);
            let c2 =
                make_sample_coords(ctx, img, spv_dim, arrayed, coords, spatial, unorm, a16, &q2);
            let g_len = if spv_dim == dim::CUBE { 3 } else { spatial };
            let mut dx_v = Vec::with_capacity(g_len);
            let mut dy_v = Vec::with_capacity(g_len);
            for k in 0..g_len {
                let mut dx = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[c1[k], c0[k]]);
                let mut dy = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[c2[k], c0[k]]);
                if let Some(s) = bias {
                    dx = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[dx, s]);
                    dy = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[dy, s]);
                }
                dx_v.push(dx);
                dy_v.push(dy);
            }
            let dx_arg = build_float_coord(ctx, &dx_v);
            let dy_arg = build_float_coord(ctx, &dy_v);
            let mut mask = img_op::GRAD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, dx_arg, dy_arg];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            if let Some(ml) = min_lod {
                mask |= img_op::MIN_LOD;
                args.push(ml);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample" | "image_sample_o" | "image_sample_cl" => {
            let f0 = ctx.b.const_f32(0);
            let mut mask = img_op::LOD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, f0];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample_b" | "image_sample_b_cl" => {
            let raw_b = read_addr_u32(ctx, inst, regs, usize::from(offset_word))?;
            let bias = if a16 {
                let lo = emit_u32_bin_c(ctx, op::BITWISE_AND, raw_b, 0xFFFF);
                unpack_f16_lo(ctx, lo)
            } else {
                ctx.as_f32(raw_b)
            };
            if is_ps {
                let mut mask = img_op::BIAS;
                let mut args = vec![sampled_img, adj_coord_vec, 0, bias];
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                if let Some(ml) = min_lod {
                    mask |= img_op::MIN_LOD;
                    args.push(ml);
                }
                args[2] = mask;
                ctx.b
                    .emit_res(ctx.cur, op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4_f32, &args)
            } else {
                let mut mask = img_op::LOD;
                let mut args = vec![sampled_img, adj_coord_vec, 0, bias];
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                args[2] = mask;
                ctx.b
                    .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
            }
        }
        "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => {
            let lod = if name == "image_sample_l" {
                let x = read_addr_packed(ctx, inst, regs, coord_base, coords, a16)?;
                to_f32(ctx, x)
            } else {
                ctx.b.const_f32(0)
            };
            let mut mask = img_op::LOD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, lod];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample_d" | "image_sample_d_cl" if spv_dim == dim::CUBE => {
            let mut lens = [0u32; 2];
            for (axis, slot) in lens.iter_mut().enumerate() {
                let mut sum = ctx.b.const_f32(0);
                for k in 0..2 {
                    let x = read_addr_packed(ctx, inst, regs, first + axis * deriv_regs, k, a16)?;
                    let xf = to_f32(ctx, x);
                    let sq = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[xf, xf]);
                    sum = ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[sum, sq]);
                }
                *slot = ctx.b.emit_glsl(ctx.cur, glsl_op::SQRT, f32_ty, &[sum]);
            }
            let longer = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[lens[0], lens[1]]);
            let lod0 = ctx.b.const_u32(0);
            let dims = query_image_dims(ctx, img, spv_dim, arrayed, false, Some(lod0));
            let wf = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[0]]);
            let texels = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[longer, wf]);
            let mut lod = ctx.b.emit_glsl(ctx.cur, glsl_op::LOG2, f32_ty, &[texels]);
            if let Some(ml) = min_lod {
                lod = ctx.b.emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[lod, ml]);
            }
            ctx.b.emit_res(
                ctx.cur,
                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                vec4_f32,
                &[sampled_img, adj_coord_vec, img_op::LOD, lod],
            )
        }
        "image_sample_d" | "image_sample_d_cl" => {
            let mut dx_v = Vec::with_capacity(spatial);
            let mut dy_v = Vec::with_capacity(spatial);
            for k in 0..spatial {
                let gx = read_addr_packed(ctx, inst, regs, first, k, a16)?;
                let gy = read_addr_packed(ctx, inst, regs, first + deriv_regs, k, a16)?;
                dx_v.push(to_f32(ctx, gx));
                dy_v.push(to_f32(ctx, gy));
            }
            let dx_arg = build_float_coord(ctx, &dx_v);
            let dy_arg = build_float_coord(ctx, &dy_v);
            let mut mask = img_op::GRAD;
            let mut args = vec![sampled_img, adj_coord_vec, 0, dx_arg, dy_arg];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            if let Some(ml) = min_lod {
                mask |= img_op::MIN_LOD;
                args.push(ml);
            }
            args[2] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_EXPLICIT_LOD, vec4_f32, &args)
        }
        "image_sample_c" | "image_sample_c_cl" if is_ps => {
            let ref_u = read_addr_u32(ctx, inst, regs, first - 1)?;
            let dref = ctx.as_f32(ref_u);
            let mut args = vec![sampled_img, adj_coord_vec, dref];
            if const_off.is_some() || min_lod.is_some() {
                let mut mask = 0u32;
                let mask_idx = args.len();
                args.push(0);
                if let Some(co) = const_off {
                    mask |= img_op::CONST_OFFSET;
                    args.push(co);
                }
                if let Some(ml) = min_lod {
                    mask |= img_op::MIN_LOD;
                    args.push(ml);
                }
                args[mask_idx] = mask;
            }
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, f32_ty, &args)
        }
        "image_sample_c_lz" | "image_sample_c" | "image_sample_c_cl" => {
            let ref_u = read_addr_u32(ctx, inst, regs, first - 1)?;
            let dref = ctx.as_f32(ref_u);
            let f0 = ctx.b.const_f32(0);
            let mut mask = img_op::LOD;
            let mut args = vec![sampled_img, adj_coord_vec, dref, 0, f0];
            if let Some(co) = const_off {
                mask |= img_op::CONST_OFFSET;
                args.push(co);
            }
            args[3] = mask;
            ctx.b
                .emit_res(ctx.cur, op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, f32_ty, &args)
        }
        _ => return Err(name),
    };
    write_image_result(ctx, inst, data, res, dmask, d16, is_cmp, ScalarTy::F32, guard)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_sample_coords(
    ctx: &mut LowerCtx<'_>,
    img: SpvId,
    spv_dim: u32,
    arrayed: bool,
    coords: usize,
    spatial: usize,
    unorm: bool,
    a16: bool,
    raw: &[SpvId],
) -> Vec<SpvId> {
    let mut cs = Vec::with_capacity(coords);
    for k in 0..coords {
        let mut x = raw[if a16 { k / 2 } else { k }];
        if a16 {
            let sh = ctx.b.const_u32(16 * (k as u32 % 2));
            let t = emit_u32_bin(ctx, op::SHIFT_RIGHT_LOGICAL, x, sh);
            x = emit_u32_bin_c(ctx, op::BITWISE_AND, t, 0xFFFF);
            cs.push(unpack_f16_lo(ctx, x));
        } else {
            cs.push(ctx.as_f32(x));
        }
    }
    if spv_dim == dim::CUBE {
        let dir = cube_direction(ctx, cs[0], cs[1], cs[2]);
        cs[0] = dir[0];
        cs[1] = dir[1];
        cs[2] = dir[2];
    }
    if unorm {
        let lod0 = ctx.b.const_u32(0);
        let dims = query_image_dims(ctx, img, spv_dim, arrayed, false, Some(lod0));
        let f32_ty = ctx.b.ty_f32();
        for k in 0..spatial {
            let df = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[k]]);
            cs[k] = ctx.b.emit_res(ctx.cur, op::F_DIV, f32_ty, &[cs[k], df]);
        }
    }
    cs
}

pub(super) fn cube_direction(ctx: &mut LowerCtx<'_>, s: SpvId, t: SpvId, face: SpvId) -> [SpvId; 3] {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let two = ctx.b.const_f32(2.0f32.to_bits());
    let three = ctx.b.const_f32(3.0f32.to_bits());
    let u = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[s, two]);
    let u = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[u, three]);
    let v = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[t, two]);
    let v = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[v, three]);
    let nu = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[u]);
    let nv = ctx.b.emit_res(ctx.cur, op::F_NEGATE, f32_ty, &[v]);
    let one = ctx.b.const_f32(1.0f32.to_bits());
    let mone = ctx.b.const_f32((-1.0f32).to_bits());
    let f = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[face]);
    let table = [
        [one, mone, u, u, u, nu],
        [nv, nv, one, mone, nv, nv],
        [nu, u, v, nv, one, mone],
    ];
    table.map(|row| {
        let mut r = row[0];
        for (n, &x) in row.iter().enumerate().skip(1) {
            let kn = ctx.b.const_u32(n as u32);
            let eq = ctx.b.emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[f, kn]);
            r = ctx.b.emit_res(ctx.cur, op::SELECT, f32_ty, &[eq, x, r]);
        }
        r
    })
}

pub(super) fn gather4_level_as_fetches(
    ctx: &mut LowerCtx<'_>,
    img: SpvId,
    cs: &[SpvId],
    arrayed: bool,
    lod_f: SpvId,
    offsets: Option<&[SpvId]>,
    ch: u32,
    scalar: ScalarTy,
) -> SpvId {
    let f32_ty = ctx.b.ty_f32();
    let i32_ty = ctx.b.ty_i32();
    let u32_ty = ctx.b.ty_u32();
    let vec4_ty = ctx.b.ty_vec(scalar, 4);
    let elem_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let coord_ty = ctx.b.ty_vec(ScalarTy::I32, if arrayed { 3 } else { 2 });
    let zero_f = ctx.b.const_f32(0);
    let half_f = ctx.b.const_f32(0.5f32.to_bits());
    let one_f = ctx.b.const_f32(1.0f32.to_bits());
    let lod = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[lod_f, zero_f]);
    let lod = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::ROUND_EVEN, f32_ty, &[lod]);
    let mip_u = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_U, u32_ty, &[lod]);
    let mip_i = ctx.as_i32(mip_u);
    let dims = query_image_dims(ctx, img, dim::DIM_2D, arrayed, false, Some(mip_u));
    let mut lo = [0u32; 2];
    let mut hi = [0u32; 2];
    for k in 0..2 {
        let nf = ctx
            .b
            .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[k]]);
        let last = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[nf, one_f]);
        let t = ctx.b.emit_res(ctx.cur, op::F_MUL, f32_ty, &[cs[k], nf]);
        let t = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[t, half_f]);
        let mut first = ctx.b.emit_glsl(ctx.cur, glsl_op::FLOOR, f32_ty, &[t]);
        if let Some(os) = offsets {
            let by = ctx
                .b
                .emit_res(ctx.cur, op::CONVERT_S_TO_F, f32_ty, &[os[k]]);
            first = ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[first, by]);
        }
        let next = ctx.b.emit_res(ctx.cur, op::F_ADD, f32_ty, &[first, one_f]);
        for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
            let c0 = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[x, zero_f]);
            let c1 = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::F_MIN, f32_ty, &[c0, last]);
            *slot = ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, i32_ty, &[c1]);
        }
    }
    let layer_i = arrayed.then(|| {
        let nf = ctx
            .b
            .emit_res(ctx.cur, op::CONVERT_U_TO_F, f32_ty, &[dims[2]]);
        let last = ctx.b.emit_res(ctx.cur, op::F_SUB, f32_ty, &[nf, one_f]);
        let r = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::ROUND_EVEN, f32_ty, &[cs[2]]);
        let c0 = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::F_MAX, f32_ty, &[r, zero_f]);
        let c1 = ctx.b.emit_glsl(ctx.cur, glsl_op::F_MIN, f32_ty, &[c0, last]);
        ctx.b.emit_res(ctx.cur, op::CONVERT_F_TO_S, i32_ty, &[c1])
    });
    let texels = [
        (lo[0], hi[1]),
        (hi[0], hi[1]),
        (hi[0], lo[1]),
        (lo[0], lo[1]),
    ];
    let mut g = [0u32; 4];
    for (slot, (x, y)) in g.iter_mut().zip(texels) {
        let cv = if let Some(layer) = layer_i {
            ctx.b
                .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, coord_ty, &[x, y, layer])
        } else {
            ctx.b
                .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, coord_ty, &[x, y])
        };
        let r = ctx.b.emit_res(
            ctx.cur,
            op::IMAGE_FETCH,
            vec4_ty,
            &[img, cv, img_op::LOD, mip_i],
        );
        *slot = ctx
            .b
            .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, elem_ty, &[r, ch]);
    }
    ctx.b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec4_ty, &g)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_image_result(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    data: &Operand,
    res: SpvId,
    dmask: u8,
    d16: bool,
    scalar_dref: bool,
    scalar: ScalarTy,
    guard: Option<SpvId>,
) -> Result<(), Why> {
    let Operand::Vector { reg, .. } = *data else {
        return Err("an image result");
    };
    let elem_ty = ctx.b.ty(TypeKey::Scalar(scalar));
    let mut xs = Vec::new();
    if scalar_dref {
        xs.push(if d16 {
            pack_f32_to_f16(ctx, res)
        } else {
            ctx.as_u32(res)
        });
    } else {
        for ch in (0..4u32).filter(|ch| dmask >> ch & 1 != 0) {
            let c = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, elem_ty, &[res, ch]);
            let u = if d16 {
                match scalar {
                    ScalarTy::F32 => pack_f32_to_f16(ctx, c),
                    ScalarTy::U32 => emit_u32_bin_c(ctx, op::BITWISE_AND, c, 0xFFFF),
                    ScalarTy::I32 => {
                        let bits = ctx.as_u32(c);
                        emit_u32_bin_c(ctx, op::BITWISE_AND, bits, 0xFFFF)
                    }
                    _ => pack_f32_to_f16(ctx, c),
                }
            } else {
                match scalar {
                    ScalarTy::U32 => c,
                    _ => ctx.as_u32(c),
                }
            };
            xs.push(u);
        }
    }
    if d16 {
        let k16 = ctx.b.const_u32(16);
        xs = xs
            .chunks(2)
            .map(|p| match *p {
                [lo, hi] => {
                    let hi_sh = emit_u32_bin(ctx, op::SHIFT_LEFT_LOGICAL, hi, k16);
                    emit_u32_bin(ctx, op::BITWISE_OR, lo, hi_sh)
                }
                _ => p[0],
            })
            .collect();
    }
    for (k, x) in xs.into_iter().enumerate() {
        ctx.write_guarded(inst, Reg::V(reg + k as u8), x, guard);
    }
    Ok(())
}
