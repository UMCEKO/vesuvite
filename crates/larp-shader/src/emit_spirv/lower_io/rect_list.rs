use super::*;

pub fn rect_list_gs_for_spirv(
    vs: &super::super::SpirvShader,
    _ps: Option<&super::super::SpirvShader>,
) -> Result<Vec<u32>, ShaderError> {
    rect_list_gs_spirv(&vs.output_semantics)
}

pub fn rect_list_gs_spirv(outputs: &[IoSemantic]) -> Result<Vec<u32>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if outputs.iter().any(|e| matches!(e.kind, 4 | 5)) {
        return Err(unsupported(
            "a rectangle list with SV_RenderTargetArrayIndex or SV_ViewportArrayIndex",
        ));
    }
    let mut merged: Vec<IoSemantic> = Vec::with_capacity(outputs.len());
    for e in outputs {
        if matches!(e.kind, 6 | 7)
            && let Some(prev) = merged.iter_mut().find(|m| m.kind == e.kind)
        {
            prev.cols = prev.cols.saturating_add(e.cols);
            continue;
        }
        merged.push(e.clone());
    }
    let outputs = &merged;
    let Some(pos_idx) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    else {
        return Err(unsupported(
            "a rectangle list without a four-component position",
        ));
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * RECT_VERTICES > RECT_MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }

    let mut b = SpvBuilder::new_logical(exec_model::GEOMETRY);
    b.require_cap(cap::GEOMETRY);
    b.add_exec_mode(exec_mode::TRIANGLES, &[]);
    b.add_exec_mode(exec_mode::INVOCATIONS, &[1]);
    b.add_exec_mode(exec_mode::OUTPUT_TRIANGLE_STRIP, &[]);
    b.add_exec_mode(exec_mode::OUTPUT_VERTICES, &[RECT_VERTICES]);

    let entry = b.new_block();
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();

    let mut in_vars = Vec::with_capacity(outputs.len());
    let mut out_vars = Vec::with_capacity(outputs.len());
    let mut elem_tys = Vec::with_capacity(outputs.len());

    let elem_scalar = |e: &IoSemantic| match e.kind {
        6 | 7 => ScalarTy::F32,
        4 | 5 => ScalarTy::I32,
        _ => sig_scalar_ty(e.comp),
    };

    for e in outputs {
        let is_dist = matches!(e.kind, 6 | 7);
        if e.kind == 6 {
            b.require_cap(cap::CLIP_DISTANCE);
        } else if e.kind == 7 {
            b.require_cap(cap::CULL_DISTANCE);
        } else if e.kind == 5 {
            b.require_cap(CAP_MULTI_VIEWPORT);
        }
        let val_ty = if is_dist {
            b.ty(TypeKey::Array(f32_ty, u32::from(e.cols.max(1))))
        } else if matches!(e.kind, 4 | 5) {
            b.ty_i32()
        } else {
            sig_val_ty(&mut b, e.comp, e.cols)
        };
        let in_arr_ty = b.ty(TypeKey::Array(val_ty, 3));
        let in_ptr_ty = b.ty_ptr(storage::INPUT, in_arr_ty);
        let out_ptr_ty = b.ty_ptr(storage::OUTPUT, val_ty);
        let in_var = b.add_global_var(in_ptr_ty, storage::INPUT);
        let out_var = b.add_global_var(out_ptr_ty, storage::OUTPUT);

        match e.kind {
            3 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::POSITION]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::POSITION]);
            }
            4 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::LAYER]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::LAYER]);
            }
            5 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::VIEWPORT_INDEX]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::VIEWPORT_INDEX]);
            }
            6 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::CLIP_DISTANCE]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::CLIP_DISTANCE]);
            }
            7 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::CULL_DISTANCE]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::CULL_DISTANCE]);
            }
            10 => {
                b.decorate(in_var, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
                b.decorate(out_var, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
            }
            _ => {
                b.decorate(in_var, dec::LOCATION, &[e.location]);
                b.decorate(out_var, dec::LOCATION, &[e.location]);
                if e.component != 0 {
                    b.decorate(in_var, dec::COMPONENT, &[u32::from(e.component)]);
                    b.decorate(out_var, dec::COMPONENT, &[u32::from(e.component)]);
                }
            }
        }
        in_vars.push(in_var);
        out_vars.push(out_var);
        elem_tys.push(val_ty);
    }

    let forward_prim_id = !outputs.iter().any(|e| e.kind == 10);
    let prim_pair = if forward_prim_id {
        let in_ptr = b.ty_ptr(storage::INPUT, u32_ty);
        let out_ptr = b.ty_ptr(storage::OUTPUT, u32_ty);
        let in_p = b.add_global_var(in_ptr, storage::INPUT);
        let out_p = b.add_global_var(out_ptr, storage::OUTPUT);
        b.decorate(in_p, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
        b.decorate(out_p, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
        let pid = b.emit_res(entry, op::LOAD, u32_ty, &[in_p]);
        Some((out_p, pid))
    } else {
        None
    };

    let mut corners: Vec<Vec<[SpvId; 3]>> = Vec::with_capacity(outputs.len());
    for (id, e) in outputs.iter().enumerate() {
        let scalar = elem_scalar(e);
        let scalar_id = b.ty(TypeKey::Scalar(scalar));
        let val_ty = elem_tys[id];
        let elem_ptr_ty = b.ty_ptr(storage::INPUT, val_ty);
        let mut loaded_verts = [0u32; 3];
        for v in 0..3u32 {
            let vi = b.const_u32(v);
            let ptr = b.emit_res(entry, op::ACCESS_CHAIN, elem_ptr_ty, &[in_vars[id], vi]);
            loaded_verts[v as usize] = b.emit_res(entry, op::LOAD, val_ty, &[ptr]);
        }
        let mut columns = Vec::with_capacity(usize::from(e.cols));
        for col in 0..e.cols {
            let mut per_v = [0u32; 3];
            for v in 0..3usize {
                per_v[v] = if e.cols == 1 && !matches!(e.kind, 6 | 7) {
                    loaded_verts[v]
                } else {
                    b.emit_res(
                        entry,
                        op::COMPOSITE_EXTRACT,
                        scalar_id,
                        &[loaded_verts[v], u32::from(col)],
                    )
                };
            }
            columns.push(per_v);
        }
        corners.push(columns);
    }

    let (x, y, w) = (
        corners[pos_idx][0],
        corners[pos_idx][1],
        corners[pos_idx][3],
    );
    let zero_f = b.const_f32(0);
    let mut plain = b.emit_res(entry, op::F_ORD_GREATER_THAN, bool_ty, &[w[0], zero_f]);
    for &other in &w[1..] {
        let eq = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[other, w[0]]);
        plain = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[plain, eq]);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let sx = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[x[i], x[j]]);
        let sy = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[y[i], y[j]]);
        let together = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[sx, sy]);
        let apart = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[together]);
        plain = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[plain, apart]);
    }

    let mut corner = Vec::with_capacity(3);
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let xa = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[x[i], x[a]]);
        let yc = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[y[i], y[c]]);
        let xc = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[x[i], x[c]]);
        let ya = b.emit_res(entry, op::F_ORD_EQUAL, bool_ty, &[y[i], y[a]]);
        let one = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[xa, yc]);
        let other = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[xc, ya]);
        let shares = b.emit_res(entry, op::LOGICAL_OR, bool_ty, &[one, other]);
        let mut here = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[shares, plain]);
        for &found in &corner {
            let earlier = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[found]);
            here = b.emit_res(entry, op::LOGICAL_AND, bool_ty, &[here, earlier]);
        }
        corner.push(here);
    }

    let mut emitted: Vec<Vec<[SpvId; 6]>> = Vec::with_capacity(outputs.len());
    for (id, columns) in corners.iter().enumerate() {
        let scalar = elem_scalar(&outputs[id]);
        let is_float = scalar == ScalarTy::F32;
        let scalar_id = b.ty(TypeKey::Scalar(scalar));
        let mut out_cols = Vec::with_capacity(columns.len());
        for &[p0, p1, p2] in columns {
            let mut fourth = p0;
            if is_float {
                for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                    .into_iter()
                    .enumerate()
                {
                    let sum = b.emit_res(entry, op::F_ADD, f32_ty, &[a, c]);
                    let opp = b.emit_res(entry, op::F_SUB, f32_ty, &[sum, at]);
                    fourth = b.emit_res(entry, op::SELECT, f32_ty, &[corner[k], opp, fourth]);
                }
            }
            let third = b.emit_res(entry, op::SELECT, scalar_id, &[corner[0], fourth, p2]);
            let fifth = b.emit_res(entry, op::SELECT, scalar_id, &[corner[1], p2, fourth]);
            let sixth0 = b.emit_res(entry, op::SELECT, scalar_id, &[corner[0], p2, p1]);
            let sixth = b.emit_res(entry, op::SELECT, scalar_id, &[corner[1], fourth, sixth0]);
            out_cols.push([p0, p1, third, p0, fifth, sixth]);
        }
        emitted.push(out_cols);
    }

    for vertex in 0..RECT_VERTICES as usize {
        for (id, columns) in emitted.iter().enumerate() {
            let val = if outputs[id].cols == 1 && !matches!(outputs[id].kind, 6 | 7) {
                columns[0][vertex]
            } else {
                let comps: Vec<SpvId> = columns.iter().map(|c| c[vertex]).collect();
                b.emit_res(entry, op::COMPOSITE_CONSTRUCT, elem_tys[id], &comps)
            };
            b.emit(entry, op::STORE, &[out_vars[id], val]);
        }
        if let Some((out_p, pid)) = prim_pair {
            b.emit(entry, op::STORE, &[out_p, pid]);
        }
        b.emit(entry, op::EMIT_VERTEX, &[]);
        if vertex == 2 || vertex == 5 {
            b.emit(entry, op::END_PRIMITIVE, &[]);
        }
    }

    b.terminate_return(entry);
    let (words, _) = b.finish(&[entry]);
    Ok(words)
}
