use super::*;

pub(super) fn decorate_non_uniform(ctx: &mut LowerCtx<'_>, id: SpvId) {
    ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
    ctx.b.decorate(id, dec::NON_UNIFORM, &[]);
}

pub(super) fn require_set0_indexing_caps(ctx: &mut LowerCtx<'_>, binding: u32, non_uniform: bool) {
    match binding {
        BIND_SAMPLED_IMAGE | BIND_SAMPLER_HEAP => {
            ctx.b.require_cap(cap::SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_STORAGE_IMAGE => {
            ctx.b.require_cap(cap::STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_STORAGE_BUFFER => {
            ctx.b
                .require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_UNIFORM_TEXEL => {
            ctx.b
                .require_cap(cap::UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        BIND_STORAGE_TEXEL => {
            ctx.b
                .require_cap(cap::STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
            if non_uniform {
                ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
                ctx.b
                    .require_cap(cap::STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
            }
        }
        _ => {}
    }
}

pub(super) fn prepare_set0_index(
    ctx: &mut LowerCtx<'_>,
    binding: u32,
    raw_slot: SpvId,
    non_uniform: bool,
) -> SpvId {
    require_set0_indexing_caps(ctx, binding, non_uniform);
    let limit = if binding == BIND_SAMPLER_HEAP {
        SAMPLER_HEAP_CLAMP
    } else {
        view_heap_limit()
    };
    let clamped = if limit != 0 {
        let lim = ctx.b.const_u32(limit);
        emit_umin_u32(ctx, raw_slot, lim)
    } else {
        raw_slot
    };
    if non_uniform {
        let u32_ty = ctx.b.ty_u32();
        let copy = ctx.b.emit_res(ctx.cur, op::COPY_OBJECT, u32_ty, &[clamped]);
        decorate_non_uniform(ctx, copy);
        copy
    } else {
        clamped
    }
}

pub(super) fn set0_storage_buf_ptr(
    ctx: &mut LowerCtx<'_>,
    slot: SpvId,
    non_uniform: bool,
    writable: bool,
) -> SpvId {
    let block_ty = raw_buf_block_ty(ctx);
    let var = ctx.set0_var(
        BIND_STORAGE_BUFFER,
        block_ty,
        storage::STORAGE_BUFFER,
        !writable,
    );
    let idx = prepare_set0_index(ctx, BIND_STORAGE_BUFFER, slot, non_uniform);
    let ptr_block = ctx.b.ty_ptr(storage::STORAGE_BUFFER, block_ty);
    let buf_ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_block, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, buf_ptr);
    }
    buf_ptr
}

pub(super) fn prepare_raw_read(ctx: &mut LowerCtx<'_>, target: RawTarget, writable: bool) -> PreparedRawRead {
    match target {
        RawTarget::Bda {
            addr,
            size,
            read_only,
        } => PreparedRawRead::Bda {
            addr,
            size,
            read_only: read_only && !writable,
        },
        RawTarget::Set0 { slot, non_uniform } => PreparedRawRead::Set0 {
            buf_ptr: set0_storage_buf_ptr(ctx, slot, non_uniform, writable),
            non_uniform,
        },
    }
}

pub(super) fn load_prepared_raw_u32(
    ctx: &mut LowerCtx<'_>,
    prepared: PreparedRawRead,
    byte_off: SpvId,
) -> SpvId {
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match prepared {
        PreparedRawRead::Bda {
            addr,
            size,
            read_only,
        } => ctx.load_bda_u32_checked(addr, size, clamped, read_only),
        PreparedRawRead::Set0 {
            buf_ptr,
            non_uniform,
        } => {
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u32,
                &[buf_ptr, c0, dword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[elem_ptr])
        }
    }
}

pub(super) fn load_prepared_raw_vec(
    ctx: &mut LowerCtx<'_>,
    prepared: PreparedRawRead,
    byte_off: SpvId,
    count: u32,
) -> Vec<SpvId> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![load_prepared_raw_u32(ctx, prepared, byte_off)];
    }
    if count > 4 {
        // Pre-clamp base so adding 4 * done cannot wrap negative/OOB byte_off in u32.
        let base = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
        let mut out = Vec::with_capacity(count as usize);
        let mut done = 0u32;
        while done < count {
            let chunk = (count - done).min(4);
            let at = if done == 0 {
                byte_off
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, base, 4 * done)
            };
            out.extend(load_prepared_raw_vec(ctx, prepared, at, chunk));
            done += chunk;
        }
        return out;
    }
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match prepared {
        PreparedRawRead::Bda {
            addr,
            size,
            read_only,
        } => {
            let vec = ctx.load_bda_vec_checked(addr, size, clamped, read_only, count);
            let u32_ty = ctx.b.ty_u32();
            (0..count)
                .map(|k| {
                    ctx.b
                        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, u32_ty, &[vec, k])
                })
                .collect()
        }
        PreparedRawRead::Set0 {
            buf_ptr,
            non_uniform,
        } => {
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            (0..count)
                .map(|k| {
                    let idx = if k == 0 {
                        dword_idx
                    } else {
                        emit_u32_bin_c(ctx, op::I_ADD, dword_idx, k)
                    };
                    let elem_ptr = ctx.b.emit_res(
                        ctx.cur,
                        op::ACCESS_CHAIN,
                        ptr_u32,
                        &[buf_ptr, c0, idx],
                    );
                    if non_uniform {
                        decorate_non_uniform(ctx, elem_ptr);
                    }
                    ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[elem_ptr])
                })
                .collect()
        }
    }
}

pub(super) fn store_raw_vec(ctx: &mut LowerCtx<'_>, target: RawTarget, byte_off: SpvId, vals: &[SpvId]) {
    if vals.is_empty() {
        return;
    }
    if vals.len() == 1 {
        store_raw_u32(ctx, target, byte_off, vals[0]);
        return;
    }
    if vals.len() > 4 {
        // Pre-clamp base so adding 4 * done cannot wrap negative/OOB byte_off in u32.
        let base = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
        let mut done = 0usize;
        while done < vals.len() {
            let chunk = (vals.len() - done).min(4);
            let at = if done == 0 {
                byte_off
            } else {
                emit_u32_bin_c(ctx, op::I_ADD, base, 4 * done as u32)
            };
            store_raw_vec(ctx, target, at, &vals[done..done + chunk]);
            done += chunk;
        }
        return;
    }
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match target {
        RawTarget::Bda { addr, size, .. } => {
            let n = vals.len() as u32;
            let vec_ty = ctx.b.ty_vec(ScalarTy::U32, n as u8);
            let vec = ctx
                .b
                .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec_ty, vals);
            ctx.store_bda_vec_checked(addr, size, clamped, vec, n);
        }
        RawTarget::Set0 { slot, non_uniform } => {
            let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, true);
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            for (k, &val) in vals.iter().enumerate() {
                let idx = if k == 0 {
                    dword_idx
                } else {
                    emit_u32_bin_c(ctx, op::I_ADD, dword_idx, k as u32)
                };
                let elem_ptr = ctx.b.emit_res(
                    ctx.cur,
                    op::ACCESS_CHAIN,
                    ptr_u32,
                    &[buf_ptr, c0, idx],
                );
                if non_uniform {
                    decorate_non_uniform(ctx, elem_ptr);
                }
                ctx.b.emit(ctx.cur, op::STORE, &[elem_ptr, val]);
            }
        }
    }
}

pub(super) fn load_raw_u32(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte_off: SpvId,
    writable: bool,
) -> SpvId {
    let prepared = prepare_raw_read(ctx, target, writable);
    load_prepared_raw_u32(ctx, prepared, byte_off)
}

pub(super) fn store_raw_u32(ctx: &mut LowerCtx<'_>, target: RawTarget, byte_off: SpvId, val: SpvId) {
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    match target {
        RawTarget::Bda { addr, size, .. } => ctx.store_bda_u32_checked(addr, size, clamped, val),
        RawTarget::Set0 { slot, non_uniform } => {
            let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, true);
            let u32_ty = ctx.b.ty_u32();
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u32,
                &[buf_ptr, c0, dword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            ctx.b.emit(ctx.cur, op::STORE, &[elem_ptr, val]);
        }
    }
}

pub(super) fn atomic_raw_u32(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte_off: SpvId,
    kind: AtomicKind,
    val: SpvId,
    cmp: Option<SpvId>,
) -> SpvId {
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    let u32_ty = ctx.b.ty_u32();
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    match target {
        RawTarget::Bda { addr, size, .. } => {
            let u64_ty = ctx.b.ty_u64();
            let bool_ty = ctx.b.ty_bool();
            let aligned = emit_u32_bin_c(ctx, op::BITWISE_AND, clamped, !3u32);
            let end_off = emit_u32_bin_c(ctx, op::I_ADD, aligned, 4);
            let no_wrap = ctx.b.emit_res(
                ctx.cur,
                op::U_GREATER_THAN_EQUAL,
                bool_ty,
                &[end_off, aligned],
            );
            let in_sz = ctx
                .b
                .emit_res(ctx.cur, op::U_LESS_THAN_EQUAL, bool_ty, &[end_off, size]);
            let z64 = ctx.b.const_u64(0);
            let non_null = ctx
                .b
                .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[addr, z64]);
            let ok0 = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[no_wrap, in_sz]);
            let ok = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[ok0, non_null]);
            let pre_blk = ctx.cur;
            let (then_blk, merge_blk) = ctx.begin_guarded(ok);
            let off64 = ctx.b.emit_res(then_blk, op::U_CONVERT, u64_ty, &[aligned]);
            let va = ctx.b.emit_res(then_blk, op::I_ADD, u64_ty, &[addr, off64]);
            let ptr_u32 = ctx.b.ty_psb_ptr(u32_ty, true);
            let ptr = ctx
                .b
                .emit_res(then_blk, op::CONVERT_U_TO_PTR, ptr_u32, &[va]);
            let r = emit_atomic_op(ctx, ptr, u32_ty, dev, sem, kind, val, cmp);
            ctx.end_guarded(merge_blk);
            let phi = ctx.b.emit_phi(merge_blk, u32_ty);
            let z32 = ctx.b.const_u32(0);
            ctx.b
                .set_phi_operands(merge_blk, phi, &[(r, then_blk), (z32, pre_blk)]);
            phi
        }
        RawTarget::Set0 { slot, non_uniform } => {
            let buf_ptr = set0_storage_buf_ptr(ctx, slot, non_uniform, true);
            let dword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 2);
            let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u32,
                &[buf_ptr, c0, dword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            emit_atomic_op(ctx, elem_ptr, u32_ty, dev, sem, kind, val, cmp)
        }
    }
}

pub(super) fn atomic_raw_u64(
    ctx: &mut LowerCtx<'_>,
    target: RawTarget,
    byte_off: SpvId,
    kind: AtomicKind,
    val: SpvId,
    cmp: Option<SpvId>,
) -> SpvId {
    ctx.b.require_cap(cap::INT64);
    ctx.b.require_cap(cap::INT64_ATOMICS);
    let clamped = emit_umin_u32_c(ctx, byte_off, RAW_OFFSET_CLAMP);
    let u64_ty = ctx.b.ty_u64();
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    match target {
        RawTarget::Bda { addr, size, .. } => {
            let bool_ty = ctx.b.ty_bool();
            let aligned = emit_u32_bin_c(ctx, op::BITWISE_AND, clamped, !7u32);
            let end_off = emit_u32_bin_c(ctx, op::I_ADD, aligned, 8);
            let no_wrap = ctx.b.emit_res(
                ctx.cur,
                op::U_GREATER_THAN_EQUAL,
                bool_ty,
                &[end_off, aligned],
            );
            let in_sz = ctx
                .b
                .emit_res(ctx.cur, op::U_LESS_THAN_EQUAL, bool_ty, &[end_off, size]);
            let z64 = ctx.b.const_u64(0);
            let non_null = ctx
                .b
                .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[addr, z64]);
            let ok0 = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[no_wrap, in_sz]);
            let ok = ctx
                .b
                .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[ok0, non_null]);
            let pre_blk = ctx.cur;
            let (then_blk, merge_blk) = ctx.begin_guarded(ok);
            let off64 = ctx.b.emit_res(then_blk, op::U_CONVERT, u64_ty, &[aligned]);
            let va = ctx.b.emit_res(then_blk, op::I_ADD, u64_ty, &[addr, off64]);
            let ptr_u64 = ctx.b.ty_psb_ptr(u64_ty, true);
            let ptr = ctx
                .b
                .emit_res(then_blk, op::CONVERT_U_TO_PTR, ptr_u64, &[va]);
            let r = emit_atomic_op(ctx, ptr, u64_ty, dev, sem, kind, val, cmp);
            ctx.end_guarded(merge_blk);
            let phi = ctx.b.emit_phi(merge_blk, u64_ty);
            let z64 = ctx.b.const_u64(0);
            ctx.b
                .set_phi_operands(merge_blk, phi, &[(r, then_blk), (z64, pre_blk)]);
            phi
        }
        RawTarget::Set0 { slot, non_uniform } => {
            let rarr = ctx.b.ty(TypeKey::RuntimeArray {
                elem: u64_ty,
                stride: Some(8),
            });
            let block_ty = ctx.b.ty(TypeKey::Struct {
                fields: vec![rarr],
                block: true,
                offsets: vec![0],
            });
            let var = ctx.set0_var(
                BIND_STORAGE_BUFFER,
                block_ty,
                storage::STORAGE_BUFFER,
                false,
            );
            let idx = prepare_set0_index(ctx, BIND_STORAGE_BUFFER, slot, non_uniform);
            let ptr_block = ctx.b.ty_ptr(storage::STORAGE_BUFFER, block_ty);
            let buf_ptr = ctx
                .b
                .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_block, &[var, idx]);
            if non_uniform {
                decorate_non_uniform(ctx, buf_ptr);
            }
            let qword_idx = emit_u32_bin_c(ctx, op::SHIFT_RIGHT_LOGICAL, clamped, 3);
            let ptr_u64 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u64_ty);
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.emit_res(
                ctx.cur,
                op::ACCESS_CHAIN,
                ptr_u64,
                &[buf_ptr, c0, qword_idx],
            );
            if non_uniform {
                decorate_non_uniform(ctx, elem_ptr);
            }
            emit_atomic_op(ctx, elem_ptr, u64_ty, dev, sem, kind, val, cmp)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_atomic_op(
    ctx: &mut LowerCtx<'_>,
    ptr: SpvId,
    ty: SpvId,
    mem_scope: SpvId,
    sem: SpvId,
    kind: AtomicKind,
    val: SpvId,
    cmp: Option<SpvId>,
) -> SpvId {
    match kind {
        AtomicKind::Add => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_I_ADD, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::Sub => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_I_SUB, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::And => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_AND, ty, &[ptr, mem_scope, sem, val]),
        AtomicKind::Or => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_OR, ty, &[ptr, mem_scope, sem, val]),
        AtomicKind::Xor => ctx
            .b
            .emit_res(ctx.cur, op::ATOMIC_XOR, ty, &[ptr, mem_scope, sem, val]),
        AtomicKind::SMin => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_S_MIN, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::SMax => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_S_MAX, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::UMin => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_U_MIN, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::UMax => {
            ctx.b
                .emit_res(ctx.cur, op::ATOMIC_U_MAX, ty, &[ptr, mem_scope, sem, val])
        }
        AtomicKind::Swap => ctx.b.emit_res(
            ctx.cur,
            op::ATOMIC_EXCHANGE,
            ty,
            &[ptr, mem_scope, sem, val],
        ),
        AtomicKind::CmpSwap => {
            let comparator = cmp.expect("cmpswap comparator");
            ctx.b.emit_res(
                ctx.cur,
                op::ATOMIC_COMPARE_EXCHANGE,
                ty,
                &[ptr, mem_scope, sem, sem, val, comparator],
            )
        }
    }
}

pub(super) fn load_set0_image(
    ctx: &mut LowerCtx<'_>,
    binding: u32,
    key: ImageKey,
    slot: SpvId,
    non_uniform: bool,
) -> SpvId {
    let img_ty = ctx.b.ty(TypeKey::Image(key));
    let var = ctx.set0_var(binding, img_ty, storage::UNIFORM_CONSTANT, false);
    let idx = prepare_set0_index(ctx, binding, slot, non_uniform);
    let ptr_ty = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, ptr);
    }
    let val = ctx.b.emit_res(ctx.cur, op::LOAD, img_ty, &[ptr]);
    if non_uniform {
        decorate_non_uniform(ctx, val);
    }
    val
}

pub(super) fn set0_image_ptr(
    ctx: &mut LowerCtx<'_>,
    binding: u32,
    key: ImageKey,
    slot: SpvId,
    non_uniform: bool,
) -> SpvId {
    let img_ty = ctx.b.ty(TypeKey::Image(key));
    let var = ctx.set0_var(binding, img_ty, storage::UNIFORM_CONSTANT, false);
    let idx = prepare_set0_index(ctx, binding, slot, non_uniform);
    let ptr_ty = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
    let ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_ty, &[var, idx]);
    if non_uniform {
        decorate_non_uniform(ctx, ptr);
    }
    ptr
}

pub(super) fn load_texel_buffer(
    ctx: &mut LowerCtx<'_>,
    slot: SpvId,
    non_uniform: bool,
    elem: SpvId,
    scalar: ScalarTy,
    uav: bool,
) -> SpvId {
    let clamped = emit_umin_u32_c(ctx, elem, TYPED_ELEM_CLAMP);
    let coord = ctx.as_i32(clamped);
    let vec4_ty = ctx.b.ty_vec(scalar, 4);
    let key = ImageKey {
        sampled_ty: scalar,
        dim: dim::BUFFER,
        depth: 0,
        arrayed: false,
        ms: false,
        sampled: if uav { 2 } else { 1 },
        format: img_fmt::UNKNOWN,
    };
    if uav {
        ctx.b.require_cap(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        let img = load_set0_image(ctx, BIND_STORAGE_TEXEL, key, slot, non_uniform);
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_READ, vec4_ty, &[img, coord])
    } else {
        let img = load_set0_image(ctx, BIND_UNIFORM_TEXEL, key, slot, non_uniform);
        ctx.b
            .emit_res(ctx.cur, op::IMAGE_FETCH, vec4_ty, &[img, coord])
    }
}

pub(super) fn store_texel_buffer(
    ctx: &mut LowerCtx<'_>,
    slot: SpvId,
    non_uniform: bool,
    elem: SpvId,
    scalar: ScalarTy,
    vals: &[SpvId],
) {
    let clamped = emit_umin_u32_c(ctx, elem, TYPED_ELEM_CLAMP);
    let coord = ctx.as_i32(clamped);
    let vec4_ty = ctx.b.ty_vec(scalar, 4);
    let texel = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec4_ty, vals);
    let key = ImageKey {
        sampled_ty: scalar,
        dim: dim::BUFFER,
        depth: 0,
        arrayed: false,
        ms: false,
        sampled: 2,
        format: img_fmt::UNKNOWN,
    };
    ctx.b.require_cap(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    let img = load_set0_image(ctx, BIND_STORAGE_TEXEL, key, slot, non_uniform);
    ctx.b.emit(ctx.cur, op::IMAGE_WRITE, &[img, coord, texel]);
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::dxbc::Container;
    use crate::emit_spirv::tests::{minimal_osg1_dxbc, run_spirv_val, with_host_wave32};
    use crate::emit_spirv::{SpirvOptions, translate_spirv_built, validate_spirv};
    use crate::native::{ComputeIo, NativeProgram, RootParam, StageIo};

    fn build_b6_cs(words: &[u32]) -> NativeProgram {
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![
                RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 2,
                    slot: 0,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 0,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 0,
                    user_data: 2,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        }
    }

    #[test]
    fn b6_s_buffer_load_dwordx8_negative_offset_clamps_without_wrap() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe84_0300,
            0xbe85_0301,
            0xbe86_03c1,
            0xbe87_03ff,
            0x0002_7000,
            (0x3d << 26) | (0x0b << 18) | (8 << 6) | (4 >> 1),
            (125 << 25) | ((-16i32 as u32) & 0x1f_ffff),
            (0x25 << 25) | (1 << 17) | (0 << 9) | 8,
            (0x25 << 25) | (2 << 17) | (0 << 9) | 12,
            (0x37 << 26) | (0x1d << 18) | (2 << 14),
            (2 << 16) | (1 << 8),
            0xbf81_0000,
        ];
        for wave32 in [true, false] {
            with_host_wave32(wave32, || {
                let nat = build_b6_cs(words);
                let p = crate::spill::build(&nat).expect("build b6 neg offset ir");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate b6 neg offset shader");
                let spv = &sh.spirv;
                let mut void_ty = 0u32;
                let mut u32_ty = 0u32;
                let mut main_id = 0u32;
                let mut u32_consts: HashMap<u32, u32> = HashMap::new();
                let mut in_main = false;
                let mut load_calls = 0usize;
                let mut i = 5usize;
                while i < spv.len() {
                    let wc = (spv[i] >> 16) as usize;
                    let opc = (spv[i] & 0xffff) as u16;
                    if opc == op::TYPE_VOID && wc >= 2 {
                        void_ty = spv[i + 1];
                    } else if opc == op::TYPE_INT && wc >= 4 && spv[i + 2] == 32 && spv[i + 3] == 0
                    {
                        u32_ty = spv[i + 1];
                    } else if opc == op::CONSTANT && wc == 4 && spv[i + 1] == u32_ty {
                        u32_consts.insert(spv[i + 2], spv[i + 3]);
                    } else if opc == op::ENTRY_POINT && wc >= 3 {
                        main_id = spv[i + 2];
                    } else if opc == op::FUNCTION && wc >= 3 {
                        in_main = spv[i + 2] == main_id;
                    } else if opc == op::FUNCTION_END {
                        in_main = false;
                    } else if in_main && opc == op::FUNCTION_CALL && wc >= 7 && spv[i + 1] != void_ty
                    {
                        load_calls += 1;
                        assert_eq!(
                            u32_consts.get(&spv[i + 6]),
                            Some(&RAW_OFFSET_CLAMP),
                            "wave32={wave32}: s_buffer_load_dwordx8 at -16 must clamp all chunks to RAW_OFFSET_CLAMP without wrapping to 0"
                        );
                    }
                    i += wc;
                }
                assert!(load_calls >= 1, "expected at least one BDA load call in main");
                validate_spirv(spv).expect("self-validate b6 neg offset spirv");
                run_spirv_val(spv);
            });
        }

        let dyn_words: &[u32] = &[
            0xbe84_0300,
            0xbe85_0301,
            0xbe86_03c1,
            0xbe87_03ff,
            0x0002_7000,
            (0x3d << 26) | (0x08 << 18) | (16 << 6) | (4 >> 1),
            125 << 25,
            (0x3d << 26) | (0x0b << 18) | (8 << 6) | (4 >> 1),
            16 << 25,
            (0x25 << 25) | (1 << 17) | (0 << 9) | 8,
            (0x25 << 25) | (2 << 17) | (0 << 9) | 12,
            (0x37 << 26) | (0x1d << 18) | (2 << 14),
            (2 << 16) | (1 << 8),
            0xbf81_0000,
        ];
        with_host_wave32(true, || {
            let nat = build_b6_cs(dyn_words);
            let p = crate::spill::build(&nat).expect("build b6 dyn offset ir");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate b6 dyn offset shader");
            let spv = &sh.spirv;
            let mut void_ty = 0u32;
            let mut u32_ty = 0u32;
            let mut main_id = 0u32;
            let mut u32_consts: HashMap<u32, u32> = HashMap::new();
            let mut umin_args: HashMap<u32, (u32, u32)> = HashMap::new();
            let mut iadd_args: HashMap<u32, (u32, u32)> = HashMap::new();
            let mut in_main = false;
            let mut saw_clamped_chunk1 = false;
            let mut i = 5usize;
            while i < spv.len() {
                let wc = (spv[i] >> 16) as usize;
                let opc = (spv[i] & 0xffff) as u16;
                if opc == op::TYPE_VOID && wc >= 2 {
                    void_ty = spv[i + 1];
                } else if opc == op::TYPE_INT && wc >= 4 && spv[i + 2] == 32 && spv[i + 3] == 0 {
                    u32_ty = spv[i + 1];
                } else if opc == op::CONSTANT && wc == 4 && spv[i + 1] == u32_ty {
                    u32_consts.insert(spv[i + 2], spv[i + 3]);
                } else if opc == op::ENTRY_POINT && wc >= 3 {
                    main_id = spv[i + 2];
                } else if opc == op::FUNCTION && wc >= 3 {
                    in_main = spv[i + 2] == main_id;
                } else if opc == op::FUNCTION_END {
                    in_main = false;
                } else if in_main {
                    if opc == op::EXT_INST && wc == 7 && spv[i + 4] == glsl_op::U_MIN {
                        umin_args.insert(spv[i + 2], (spv[i + 5], spv[i + 6]));
                    } else if opc == op::I_ADD && wc == 5 {
                        iadd_args.insert(spv[i + 2], (spv[i + 3], spv[i + 4]));
                    } else if opc == op::FUNCTION_CALL && wc >= 7 && spv[i + 1] != void_ty {
                        let off_id = spv[i + 6];
                        if let Some(&(a, b)) = umin_args.get(&off_id) {
                            let inner = if u32_consts.get(&b) == Some(&RAW_OFFSET_CLAMP) {
                                Some(a)
                            } else if u32_consts.get(&a) == Some(&RAW_OFFSET_CLAMP) {
                                Some(b)
                            } else {
                                None
                            };
                            if let Some(add_id) = inner
                                && let Some(&(x, y)) = iadd_args.get(&add_id)
                            {
                                let base_is_clamped = (u32_consts.get(&y) == Some(&16)
                                    && umin_args.contains_key(&x))
                                    || (u32_consts.get(&x) == Some(&16)
                                        && umin_args.contains_key(&y));
                                assert!(
                                    base_is_clamped,
                                    "dynamic s_buffer_load_dwordx8 chunk 1 must add 16 to pre-clamped base"
                                );
                                saw_clamped_chunk1 = true;
                            }
                        }
                    }
                }
                i += wc;
            }
            assert!(
                saw_clamped_chunk1,
                "expected dynamic s_buffer_load_dwordx8 chunk 1 with pre-clamped base + 16"
            );
            validate_spirv(spv).expect("self-validate b6 dyn offset spirv");
            run_spirv_val(spv);
        });
    }
}
