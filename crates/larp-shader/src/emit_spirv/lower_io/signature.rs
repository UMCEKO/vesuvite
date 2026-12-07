use super::*;

pub(super) fn sig_scalar_ty(comp: u8) -> ScalarTy {
    match comp {
        9 => ScalarTy::F32,
        4 => ScalarTy::I32,
        _ => ScalarTy::U32,
    }
}

pub(super) fn sig_val_ty(b: &mut SpvBuilder, comp: u8, cols: u8) -> SpvId {
    let s = sig_scalar_ty(comp);
    if cols <= 1 {
        b.ty(TypeKey::Scalar(s))
    } else {
        b.ty_vec(s, cols.min(4))
    }
}

pub(super) fn sig_semantic(e: &SigElement, location: u32, per_primitive: bool, var_id: SpvId) -> IoSemantic {
    IoSemantic {
        name: e.name.clone(),
        index: e.index,
        kind: e.kind,
        comp: e.comp,
        row: e.row.unwrap_or(0),
        col: e.col,
        cols: e.cols,
        location,
        component: e.col,
        per_primitive,
        var_id,
    }
}

pub(super) fn decorate_ps_interp(b: &mut SpvBuilder, var: SpvId, mode: u8, comp: u8) {
    if comp != 9 {
        b.decorate(var, dec::FLAT, &[]);
        return;
    }
    match mode {
        1 => b.decorate(var, dec::FLAT, &[]),
        3 => b.decorate(var, dec::CENTROID, &[]),
        4 => b.decorate(var, dec::NO_PERSPECTIVE, &[]),
        5 => {
            b.decorate(var, dec::NO_PERSPECTIVE, &[]);
            b.decorate(var, dec::CENTROID, &[]);
        }
        6 => {
            b.require_cap(cap::SAMPLE_RATE_SHADING);
            b.decorate(var, dec::SAMPLE, &[]);
        }
        7 => {
            b.require_cap(cap::SAMPLE_RATE_SHADING);
            b.decorate(var, dec::NO_PERSPECTIVE, &[]);
            b.decorate(var, dec::SAMPLE, &[]);
        }
        _ => {}
    }
}

pub(super) fn inferred_ps_interp(ctx: &LowerCtx<'_>, row: u8) -> Option<u8> {
    for (_, interp) in &ctx.io.interps {
        match *interp {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } if attribute.row == row => return interp_mode(barycentric),
            Interp::Vertex {
                attribute,
                vertex: 2,
            } if attribute.row == row => return Some(1),
            _ => {}
        }
    }
    None
}

pub(super) fn early_depth(io: &StageIo, outputs: &[SigElement]) -> bool {
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    const EXPORTS: u32 = 0b111 | (1 << 8);
    let StageIo::Ps {
        db_shader_control, ..
    } = io
    else {
        return false;
    };
    db_shader_control & DEPTH_BEFORE_SHADER != 0
        && db_shader_control & EXPORTS == 0
        && !outputs
            .iter()
            .any(|o| matches!(o.kind, 14 | 17 | 18 | 19 | 20))
}

pub(super) fn one_dimensional_cs(ctx: &LowerCtx<'_>) -> bool {
    const MOST: u32 = 20;
    let reads = |c| ctx.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
    let words = ctx
        .native
        .layout
        .iter()
        .map(|e| u32::from(e.user_data) + e.sgprs)
        .max()
        .unwrap_or(0);
    matches!(ctx.native.io, StageIo::Cs(_))
        && reads(0)
        && !reads(1)
        && !reads(2)
        && words <= MOST
        && !crate::spill::is_spilled(ctx.native)
}

pub(super) fn ensure_flat_tid(ctx: &mut LowerCtx<'_>) -> SpvId {
    if let Some(id) = ctx.flat_tid {
        return id;
    }
    let u32_ty = ctx.b.ty_u32();
    let var = ctx.builtin_var(storage::INPUT, builtin::LOCAL_INVOCATION_INDEX, u32_ty);
    let val = ctx.b.emit_res(ctx.entry, op::LOAD, u32_ty, &[var]);
    ctx.flat_tid = Some(val);
    val
}

pub(super) fn find_input(inputs: &[SigElement], row: u8, channel: u8) -> Option<(usize, u8)> {
    inputs.iter().enumerate().find_map(|(id, e)| {
        let r = e.row?;
        (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
            .then(|| (id, channel - e.col))
    })
}

pub(super) fn is_per_vertex(ctx: &LowerCtx<'_>, row: u8) -> bool {
    ctx.io.interps.iter().any(|(_, i)| match *i {
        Interp::Weighted { attribute } => attribute.row == row,
        Interp::Vertex { attribute, vertex } => {
            attribute.row == row && vertex != 2 && is_interpolated(ctx, row)
        }
        Interp::Interpolated { .. } => false,
    })
}

pub(super) fn is_interpolated(ctx: &LowerCtx<'_>, row: u8) -> bool {
    ctx.io.interps.iter().any(|(_, i)| match *i {
        Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
            attribute.row == row
        }
        Interp::Vertex { .. } => false,
    })
}

pub(super) fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}
