use super::*;

pub(super) fn raw_buf_set0_var(ctx: &mut LowerCtx<'_>) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let rarr_ty = ctx.b.ty(TypeKey::RuntimeArray {
        elem: u32_ty,
        stride: Some(4),
    });
    let blk_ty = ctx.b.ty(TypeKey::Struct {
        fields: vec![rarr_ty],
        block: true,
        offsets: vec![0],
    });
    ctx.set0_var(BIND_STORAGE_BUFFER, blk_ty, storage::STORAGE_BUFFER, true)
}

pub(super) fn memory_lookup(ctx: &mut LowerCtx<'_>, addr64: SpvId, guard: Option<SpvId>) -> (SpvId, SpvId) {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let c16_64 = ctx.b.const_u64(16);
    let shifted = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u64_ty, &[addr64, c16_64]);
    let raw_page = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[shifted]);
    let last = ctx.b.const_u32(MEMORY_PAGES - 1);
    let page = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[raw_page, last]);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let dir_off = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[page, c3]);
    let dir_off4 = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[dir_off, c4]);

    if !ctx.root_srvs.contains(&SLOT_MEMORY) {
        ctx.root_srvs.push(SLOT_MEMORY);
    }
    let (mem_addr, mem_size) = ctx.bda_global(GLOBAL_OFF_MEMORY);
    let copy_idx = ctx.load_bda_u32_checked(mem_addr, mem_size, dir_off, true);
    let page_off = ctx.load_bda_u32_checked(mem_addr, mem_size, dir_off4, true);

    let zero = ctx.b.const_u32(0);
    let mut missing = ctx
        .b
        .emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[copy_idx, zero]);
    if let Some(g) = guard {
        missing = ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[missing, g]);
    }
    let (_, merge_blk) = ctx.begin_guarded(missing);
    let places = ctx.b.const_u32(MEMORY_FAULTS - 1);
    let rem = ctx.b.emit_res(ctx.cur, op::U_MOD, u32_ty, &[page, places]);
    let one = ctx.b.const_u32(1);
    let place = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[rem, one]);
    let c2 = ctx.b.const_u32(2);
    let place_byte = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[place, c2]);
    if !ctx.root_uavs.contains(&SLOT_FAULTS) {
        ctx.root_uavs.push(SLOT_FAULTS);
    }
    let (f_addr, f_size) = ctx.bda_global(GLOBAL_OFF_FAULTS);
    ctx.store_bda_u32_checked(f_addr, f_size, place_byte, page);
    ctx.end_guarded(merge_blk);

    let base = ctx.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
    let raw_slot = ctx
        .b
        .emit_res(ctx.cur, op::I_ADD, u32_ty, &[base, copy_idx]);
    let lim = ctx.b.const_u32(view_heap_limit());
    let slot = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[raw_slot, lim]);
    let lo32 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u32_ty, &[addr64]);
    let mask_64k = ctx.b.const_u32(0xFFFF);
    let within = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[lo32, mask_64k]);
    let byte = ctx
        .b
        .emit_res(ctx.cur, op::I_ADD, u32_ty, &[page_off, within]);
    (slot, byte)
}

pub(super) fn bvh_address(
    ctx: &mut LowerCtx<'_>,
    word0: SpvId,
    word1: SpvId,
    pointer: SpvId,
    pointer_high: Option<SpvId>,
) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let mask_ff = ctx.b.const_u32(0xff);
    let base_hi = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[word1, mask_ff]);
    let base_lo64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[word0]);
    let base_hi64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[base_hi]);
    let c32 = ctx.b.const_u64(32);
    let base_hi_sh = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[base_hi64, c32]);
    let base = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_OR, u64_ty, &[base_lo64, base_hi_sh]);
    let c8 = ctx.b.const_u64(8);
    let base = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[base, c8]);

    let p_lo64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[pointer]);
    let p = match pointer_high {
        Some(hi) => {
            let p_hi64 = ctx.b.emit_res(ctx.cur, op::U_CONVERT, u64_ty, &[hi]);
            let p_hi_sh = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[p_hi64, c32]);
            ctx.b
                .emit_res(ctx.cur, op::BITWISE_OR, u64_ty, &[p_lo64, p_hi_sh])
        }
        None => p_lo64,
    };
    let c3 = ctx.b.const_u64(3);
    let c6 = ctx.b.const_u64(6);
    let p = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u64_ty, &[p, c3]);
    let p = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u64_ty, &[p, c6]);
    ctx.b.emit_res(ctx.cur, op::I_ADD, u64_ty, &[base, p])
}

pub(super) fn resolve_resource_bvh(
    ctx: &mut LowerCtx<'_>,
    src: &Source,
    pointer: SpvId,
) -> Result<NodeAt, &'static str> {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let kind_mask = ctx.b.const_u32(!7u32);
    let c3 = ctx.b.const_u32(3);
    let masked = ctx
        .b
        .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[pointer, kind_mask]);
    let rel_byte = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[masked, c3]);

    let Source::Loaded { load, .. } = src else {
        return Err("unsupported BVH resource descriptor source");
    };
    let addr = ctx
        .scalar
        .get(load)
        .copied()
        .ok_or("an untracked BVH resource load")?;
    let rp = *ctx
        .native
        .layout
        .get(addr.param)
        .ok_or("a BVH resource parameter out of range")?;
    let mut off = ctx.b.const_u32(addr.offset);
    if let Some(dyn_v) = addr.dynamic {
        let d = ctx.u32_of(dyn_v)?;
        off = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[off, d]);
    }
    match rp.root {
        RootType::Table => {
            let ud_idx = u32::from(rp.user_data).saturating_sub(ctx.user_first);
            let ud = ctx.user_word(ud_idx, rp.slot, RootType::Table, 0);
            let total = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[ud, off]);
            let c5 = ctx.b.const_u32(5);
            let c2 = ctx.b.const_u32(2);
            let idx = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[total, c5]);
            let list_byte = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[idx, c2]);
            if !ctx.root_srvs.contains(&SLOT_TABLES) {
                ctx.root_srvs.push(SLOT_TABLES);
            }
            let (t_addr, t_size) = ctx.bda_global(GLOBAL_OFF_TABLES);
            let entry = ctx.load_bda_u32_checked(t_addr, t_size, list_byte, true);
            let heap_bit = ctx.b.const_u32(BYTES_IN_HEAP);
            let zero = ctx.b.const_u32(0);
            let masked_bit = ctx
                .b
                .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[entry, heap_bit]);
            let in_heap = ctx
                .b
                .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[masked_bit, zero]);
            let heap_slot = ctx.b.const_u32(heap_view_slot());
            let lim = ctx.b.const_u32(view_heap_limit());
            let clamped = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[entry, lim]);
            let slot = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[in_heap, heap_slot, clamped]);

            let low28 = ctx.b.const_u32(0x0fff_ffff);
            let c4 = ctx.b.const_u32(4);
            let heap_off0 = ctx
                .b
                .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[entry, low28]);
            let heap_base =
                ctx.b
                    .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[heap_off0, c4]);
            let heap_byte = ctx
                .b
                .emit_res(ctx.cur, op::I_ADD, u32_ty, &[heap_base, rel_byte]);

            if !ctx.root_srvs.contains(&SLOT_SHIFTS) {
                ctx.root_srvs.push(SLOT_SHIFTS);
            }
            let shift_off = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[clamped, c2]);
            let (s_addr, s_size) = ctx.bda_global(GLOBAL_OFF_SHIFTS);
            let shift = ctx.load_bda_u32_checked(s_addr, s_size, shift_off, true);
            let shifted = ctx
                .b
                .emit_res(ctx.cur, op::I_ADD, u32_ty, &[rel_byte, shift]);
            let wrapped = ctx
                .b
                .emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[shifted, rel_byte]);
            let clamp_c = ctx.b.const_u32(RAW_OFFSET_CLAMP);
            let view_byte =
                ctx.b
                    .emit_res(ctx.cur, op::SELECT, u32_ty, &[wrapped, clamp_c, shifted]);
            let byte = ctx.b.emit_res(
                ctx.cur,
                op::SELECT,
                u32_ty,
                &[in_heap, heap_byte, view_byte],
            );
            Ok(NodeAt::Buffer { slot, byte })
        }
        RootType::ResourceHeap => {
            let c5 = ctx.b.const_u32(5);
            let raw_idx = ctx
                .b
                .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[off, c5]);
            let lim = ctx.b.const_u32(view_title_limit());
            let slot = ctx
                .b
                .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[raw_idx, lim]);
            Ok(NodeAt::Buffer {
                slot,
                byte: rel_byte,
            })
        }
        _ => Err("unsupported BVH resource root type"),
    }
}

pub(super) fn bvh_node_words(
    ctx: &mut LowerCtx<'_>,
    at: NodeAt,
    base: Option<SpvId>,
    offset: u32,
    count: u32,
) -> Vec<SpvId> {
    ctx.b.require_cap(cap::SHADER_NON_UNIFORM);
    ctx.b
        .require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
    ctx.b
        .require_cap(cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

    let buf_var = raw_buf_set0_var(ctx);
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let ptr_u32 = ctx.b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
    let c0 = ctx.b.const_u32(0);
    let c2 = ctx.b.const_u32(2);
    let clamp_c = ctx.b.const_u32(RAW_OFFSET_CLAMP);

    let mut second: Option<(SpvId, SpvId)> = None;
    let mut out = Vec::with_capacity(count as usize);

    for k in 0..count {
        let node_byte = offset + 4 * k;
        let (slot, mut byte) = match at {
            NodeAt::Buffer { slot, byte } => (slot, byte),
            NodeAt::Memory { slot, byte, .. } if node_byte < 64 => (slot, byte),
            NodeAt::Memory { addr64, .. } => *second.get_or_insert_with(|| {
                let c64 = ctx.b.const_u64(64);
                let next_addr = ctx.b.emit_res(ctx.cur, op::I_ADD, u64_ty, &[addr64, c64]);
                let (s, b) = memory_lookup(ctx, next_addr, None);
                let c64_32 = ctx.b.const_u32(64);
                let adj = ctx.b.emit_res(ctx.cur, op::I_SUB, u32_ty, &[b, c64_32]);
                (s, adj)
            }),
        };
        if let Some(b_off) = base {
            byte = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[byte, b_off]);
        }
        if node_byte != 0 {
            let nb = ctx.b.const_u32(node_byte);
            byte = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[byte, nb]);
        }
        let clamped = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[byte, clamp_c]);
        let word_idx = ctx
            .b
            .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[clamped, c2]);
        let nu_slot = ctx.b.emit_res(ctx.cur, op::COPY_OBJECT, u32_ty, &[slot]);
        ctx.b.decorate(nu_slot, dec::NON_UNIFORM, &[]);
        let ptr = ctx.b.emit_res(
            ctx.cur,
            op::ACCESS_CHAIN,
            ptr_u32,
            &[buf_var, nu_slot, c0, word_idx],
        );
        ctx.b.decorate(ptr, dec::NON_UNIFORM, &[]);
        let val = ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[ptr]);
        out.push(val);
    }
    out
}

pub(super) fn bvh_boxes(
    ctx: &mut LowerCtx<'_>,
    at: NodeAt,
    kind: SpvId,
    ray: &BvhRay,
    sort: bool,
) -> [SpvId; 4] {
    let children = bvh_node_words(ctx, at, None, 0, 4);
    let bool_ty = ctx.b.ty_bool();
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let vec2_ty = ctx.b.ty_vec(ScalarTy::F32, 2);

    let head = ctx.cur;
    let c5 = ctx.b.const_u32(5);
    let is_wide = ctx.b.emit_res(head, op::I_EQUAL, bool_ty, &[kind, c5]);
    let wide_blk = ctx.b.new_block();
    let half_blk = ctx.b.new_block();
    let join_blk = ctx.b.new_block();
    ctx.b
        .terminate_selection(head, is_wide, wide_blk, half_blk, join_blk);

    ctx.cur = wide_blk;
    let wide_words = bvh_node_words(ctx, at, None, 16, 24);
    let floats: Vec<SpvId> = wide_words.iter().map(|&w| ctx.as_f32(w)).collect();
    let wide_end = ctx.cur;
    ctx.b.terminate_branch(wide_end, join_blk);

    ctx.cur = half_blk;
    let half_words = bvh_node_words(ctx, at, None, 16, 12);
    let mut halves = Vec::with_capacity(24);
    for &w in &half_words {
        let pair = ctx
            .b
            .emit_glsl(ctx.cur, glsl_op::UNPACK_HALF2X16, vec2_ty, &[w]);
        let lo = ctx
            .b
            .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, 0]);
        let hi = ctx
            .b
            .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[pair, 1]);
        halves.push(lo);
        halves.push(hi);
    }
    let half_end = ctx.cur;
    ctx.b.terminate_branch(half_end, join_blk);

    ctx.cur = join_blk;
    let mut coords = Vec::with_capacity(24);
    for n in 0..24 {
        let phi = ctx.b.emit_phi(join_blk, f32_ty);
        ctx.b.set_phi_operands(
            join_blk,
            phi,
            &[(floats[n], wide_end), (halves[n], half_end)],
        );
        coords.push(phi);
    }

    let most = ctx.b.const_f32(f32::MAX.to_bits());
    let least = ctx.b.const_f32((-f32::MAX).to_bits());
    let inverse = ray.inverse.map(|x| {
        let x = ctx
            .b
            .emit_glsl(join_blk, glsl_op::F_MAX, f32_ty, &[x, least]);
        ctx.b
            .emit_glsl(join_blk, glsl_op::F_MIN, f32_ty, &[x, most])
    });

    let none = ctx.b.const_u32(bvh::NONE);
    let inf = ctx.b.const_f32(f32::INFINITY.to_bits());
    let fzero = ctx.b.const_f32(0);
    let mut ids = [none; 4];
    let mut distances = [inf; 4];

    for n in 0..4 {
        let bx = &coords[6 * n..6 * n + 6];
        let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
        for a in 0..3 {
            let low = ctx
                .b
                .emit_res(join_blk, op::F_SUB, f32_ty, &[bx[a], ray.origin[a]]);
            let low = ctx
                .b
                .emit_res(join_blk, op::F_MUL, f32_ty, &[low, inverse[a]]);
            let high = ctx
                .b
                .emit_res(join_blk, op::F_SUB, f32_ty, &[bx[3 + a], ray.origin[a]]);
            let high = ctx
                .b
                .emit_res(join_blk, op::F_MUL, f32_ty, &[high, inverse[a]]);
            near[a] = ctx
                .b
                .emit_glsl(join_blk, glsl_op::F_MIN, f32_ty, &[low, high]);
            far[a] = ctx
                .b
                .emit_glsl(join_blk, glsl_op::F_MAX, f32_ty, &[low, high]);
        }
        let enter = ctx
            .b
            .emit_glsl(join_blk, glsl_op::F_MAX, f32_ty, &[near[0], near[1]]);
        let enter = ctx
            .b
            .emit_glsl(join_blk, glsl_op::F_MAX, f32_ty, &[enter, near[2]]);
        let leave = ctx
            .b
            .emit_glsl(join_blk, glsl_op::F_MIN, f32_ty, &[far[0], far[1]]);
        let leave = ctx
            .b
            .emit_glsl(join_blk, glsl_op::F_MIN, f32_ty, &[leave, far[2]]);
        let from = ctx
            .b
            .emit_glsl(join_blk, glsl_op::F_MAX, f32_ty, &[enter, fzero]);
        let through = ctx.b.emit_res(
            join_blk,
            op::F_ORD_GREATER_THAN_EQUAL,
            bool_ty,
            &[leave, from],
        );
        let before = ctx
            .b
            .emit_res(join_blk, op::F_ORD_LESS_THAN, bool_ty, &[enter, ray.extent]);
        let off = ctx.b.emit_res(join_blk, op::IS_NAN, bool_ty, &[bx[0]]);
        let on = ctx.b.emit_res(join_blk, op::LOGICAL_NOT, bool_ty, &[off]);
        let hit0 = ctx
            .b
            .emit_res(join_blk, op::LOGICAL_AND, bool_ty, &[through, before]);
        let hit = ctx
            .b
            .emit_res(join_blk, op::LOGICAL_AND, bool_ty, &[hit0, on]);
        ids[n] = ctx
            .b
            .emit_res(join_blk, op::SELECT, u32_ty, &[hit, children[n], none]);
        distances[n] = ctx
            .b
            .emit_res(join_blk, op::SELECT, f32_ty, &[hit, enter, inf]);
    }

    if sort {
        for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            let swap = ctx.b.emit_res(
                join_blk,
                op::F_ORD_LESS_THAN,
                bool_ty,
                &[distances[b], distances[a]],
            );
            let (da, db) = (distances[a], distances[b]);
            distances[a] = ctx
                .b
                .emit_res(join_blk, op::SELECT, f32_ty, &[swap, db, da]);
            distances[b] = ctx
                .b
                .emit_res(join_blk, op::SELECT, f32_ty, &[swap, da, db]);
            let (ia, ib) = (ids[a], ids[b]);
            ids[a] = ctx
                .b
                .emit_res(join_blk, op::SELECT, u32_ty, &[swap, ib, ia]);
            ids[b] = ctx
                .b
                .emit_res(join_blk, op::SELECT, u32_ty, &[swap, ia, ib]);
        }
    }
    ids
}

pub(super) fn bvh_triangle(ctx: &mut LowerCtx<'_>, at: NodeAt, kind: SpvId, ray: &BvhRay) -> [SpvId; 4] {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();

    let id_word = bvh_node_words(ctx, at, None, 60, 1)[0];
    let c = ctx.cur;
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c12 = ctx.b.const_u32(12);
    let c15 = ctx.b.const_u32(15);

    let shift = ctx
        .b
        .emit_res(c, op::SHIFT_LEFT_LOGICAL, u32_ty, &[kind, c3]);
    let id = ctx
        .b
        .emit_res(c, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[id_word, shift]);
    let i = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[id, c3]);
    let j = ctx
        .b
        .emit_res(c, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[id, c2]);
    let j = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[j, c3]);
    let first = ctx.b.emit_res(c, op::I_SUB, u32_ty, &[c3, i]);
    let first = ctx.b.emit_res(c, op::I_SUB, u32_ty, &[first, j]);
    let first = ctx.b.emit_res(c, op::BITWISE_AND, u32_ty, &[first, c3]);

    let maps: [SpvId; 4] = std::array::from_fn(|n| ctx.b.const_u32(bvh::vertex_map(n as u32)));
    let is0 = ctx.b.emit_res(c, op::I_EQUAL, bool_ty, &[kind, c0]);
    let is1 = ctx.b.emit_res(c, op::I_EQUAL, bool_ty, &[kind, c1]);
    let is2 = ctx.b.emit_res(c, op::I_EQUAL, bool_ty, &[kind, c2]);
    let map = ctx
        .b
        .emit_res(c, op::SELECT, u32_ty, &[is2, maps[2], maps[3]]);
    let map = ctx.b.emit_res(c, op::SELECT, u32_ty, &[is1, maps[1], map]);
    let map = ctx.b.emit_res(c, op::SELECT, u32_ty, &[is0, maps[0], map]);

    let mut p = Vec::with_capacity(3);
    for n in [first, i, j] {
        let nibble = ctx
            .b
            .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[n, c2]);
        let vertex = ctx
            .b
            .emit_res(ctx.cur, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[map, nibble]);
        let vertex = ctx
            .b
            .emit_res(ctx.cur, op::BITWISE_AND, u32_ty, &[vertex, c15]);
        let byte = ctx.b.emit_res(ctx.cur, op::I_MUL, u32_ty, &[vertex, c12]);
        let words = bvh_node_words(ctx, at, Some(byte), 0, 3);
        let cur = ctx.cur;
        let r: [SpvId; 3] = std::array::from_fn(|a| {
            let f = ctx.as_f32(words[a]);
            ctx.b.emit_res(cur, op::F_SUB, f32_ty, &[f, ray.origin[a]])
        });
        p.push(r);
    }

    let c = ctx.cur;
    let fzero = ctx.b.const_f32(0);
    let size = ray
        .direction
        .map(|d| ctx.b.emit_glsl(c, glsl_op::F_ABS, f32_ty, &[d]));
    let xy = ctx.b.emit_res(
        c,
        op::F_ORD_GREATER_THAN_EQUAL,
        bool_ty,
        &[size[0], size[1]],
    );
    let xz = ctx.b.emit_res(
        c,
        op::F_ORD_GREATER_THAN_EQUAL,
        bool_ty,
        &[size[0], size[2]],
    );
    let yz = ctx.b.emit_res(
        c,
        op::F_ORD_GREATER_THAN_EQUAL,
        bool_ty,
        &[size[1], size[2]],
    );
    let z0 = ctx.b.emit_res(c, op::LOGICAL_AND, bool_ty, &[xy, xz]);
    let not_xy = ctx.b.emit_res(c, op::LOGICAL_NOT, bool_ty, &[xy]);
    let z1 = ctx.b.emit_res(c, op::LOGICAL_AND, bool_ty, &[not_xy, yz]);

    let pick = |ctx: &mut LowerCtx<'_>, q: [SpvId; 3], n: usize| {
        let rest = ctx
            .b
            .emit_res(c, op::SELECT, f32_ty, &[z1, q[(1 + n) % 3], q[(2 + n) % 3]]);
        ctx.b.emit_res(c, op::SELECT, f32_ty, &[z0, q[n % 3], rest])
    };
    let dz = pick(ctx, ray.direction, 0);
    let backwards = ctx
        .b
        .emit_res(c, op::F_ORD_LESS_THAN, bool_ty, &[dz, fzero]);
    let axes = |ctx: &mut LowerCtx<'_>, q: [SpvId; 3]| {
        let (x, y) = (pick(ctx, q, 1), pick(ctx, q, 2));
        [
            ctx.b.emit_res(c, op::SELECT, f32_ty, &[backwards, y, x]),
            ctx.b.emit_res(c, op::SELECT, f32_ty, &[backwards, x, y]),
            pick(ctx, q, 0),
        ]
    };

    let d = axes(ctx, ray.direction);
    let sz = pick(ctx, ray.inverse, 0);
    let sx = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[d[0], sz]);
    let sy = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[d[1], sz]);

    let mut sheared = Vec::with_capacity(3);
    for r in p {
        let r = axes(ctx, r);
        let mx = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[sx, r[2]]);
        let x = ctx.b.emit_res(c, op::F_SUB, f32_ty, &[r[0], mx]);
        let my = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[sy, r[2]]);
        let y = ctx.b.emit_res(c, op::F_SUB, f32_ty, &[r[1], my]);
        let z = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[sz, r[2]]);
        sheared.push((x, y, z));
    }
    let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
        unreachable!()
    };

    let cross = |ctx: &mut LowerCtx<'_>, p0: SpvId, q0: SpvId, r0: SpvId, s0: SpvId| {
        let a = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[p0, q0]);
        let b = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[r0, s0]);
        ctx.b.emit_res(c, op::F_SUB, f32_ty, &[a, b])
    };
    let u = cross(ctx, cx, by, cy, bx);
    let v = cross(ctx, ax, cy, ay, cx);
    let w = cross(ctx, bx, ay, by, ax);

    let any_cmp = |ctx: &mut LowerCtx<'_>, cmp_op: u16| {
        let a = ctx.b.emit_res(c, cmp_op, bool_ty, &[u, fzero]);
        let b = ctx.b.emit_res(c, cmp_op, bool_ty, &[v, fzero]);
        let d = ctx.b.emit_res(c, cmp_op, bool_ty, &[w, fzero]);
        let ab = ctx.b.emit_res(c, op::LOGICAL_OR, bool_ty, &[a, b]);
        ctx.b.emit_res(c, op::LOGICAL_OR, bool_ty, &[ab, d])
    };
    let behind = any_cmp(ctx, op::F_ORD_LESS_THAN);
    let before = any_cmp(ctx, op::F_ORD_GREATER_THAN);
    let outside = ctx
        .b
        .emit_res(c, op::LOGICAL_AND, bool_ty, &[behind, before]);
    let inside = ctx.b.emit_res(c, op::LOGICAL_NOT, bool_ty, &[outside]);

    let det = ctx.b.emit_res(c, op::F_ADD, f32_ty, &[v, w]);
    let det = ctx.b.emit_res(c, op::F_ADD, f32_ty, &[u, det]);
    let t0 = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[u, az]);
    let t1 = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[v, bz]);
    let t = ctx.b.emit_res(c, op::F_ADD, f32_ty, &[t0, t1]);
    let t2 = ctx.b.emit_res(c, op::F_MUL, f32_ty, &[w, cz]);
    let t = ctx.b.emit_res(c, op::F_ADD, f32_ty, &[t, t2]);

    let front = ctx
        .b
        .emit_res(c, op::F_ORD_GREATER_THAN, bool_ty, &[det, fzero]);
    let front_ahead = ctx
        .b
        .emit_res(c, op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[t, fzero]);
    let front = ctx
        .b
        .emit_res(c, op::LOGICAL_AND, bool_ty, &[front, front_ahead]);
    let back = ctx
        .b
        .emit_res(c, op::F_ORD_LESS_THAN, bool_ty, &[det, fzero]);
    let back_ahead = ctx
        .b
        .emit_res(c, op::F_ORD_LESS_THAN_EQUAL, bool_ty, &[t, fzero]);
    let back = ctx
        .b
        .emit_res(c, op::LOGICAL_AND, bool_ty, &[back, back_ahead]);
    let ahead = ctx.b.emit_res(c, op::LOGICAL_OR, bool_ty, &[front, back]);
    let hit = ctx
        .b
        .emit_res(c, op::LOGICAL_AND, bool_ty, &[inside, ahead]);

    let miss = bvh::MISS.map(|f| ctx.b.const_f32(f.to_bits()));
    let out = [t, det, v, w];
    std::array::from_fn(|n| {
        let f = ctx
            .b
            .emit_res(c, op::SELECT, f32_ty, &[hit, out[n], miss[n]]);
        ctx.as_u32(f)
    })
}

pub(in crate::emit_spirv) fn lower_bvh_intersect(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
) -> Result<bool, &'static str> {
    let wide = match inst.name() {
        "image_bvh_intersect_ray" => false,
        "image_bvh64_intersect_ray" => true,
        _ => return Ok(false),
    };
    let Fields::Image {
        data,
        addr,
        rsrc,
        dmask,
        a16,
        d16,
        tfe,
        lwe,
        ..
    } = &inst.fields
    else {
        return Err("malformed BVH intersect instruction");
    };
    if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
        return Err("a ray-tracing node test with 16-bit operands or a partial result");
    }
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if regs.len() != if wide { 12 } else { 11 } {
        return Err("a ray-tracing node test's operands");
    }
    let Operand::Vector { reg: dst, .. } = *data else {
        return Err("a ray-tracing node test's result");
    };
    let site = (ctx.cur_ir, ctx.cur_inst);
    let nodes = ctx
        .res
        .bvh
        .iter()
        .find(|n| n.0 == site)
        .map(|n| n.1)
        .ok_or("an untracked ray-tracing structure")?;
    let (sort, barycentrics) = match nodes {
        BvhNodes::Resource => (true, true),
        BvhNodes::Memory { word1, word3 } => (
            word1 & bvh::BOX_SORT != 0,
            word3 & bvh::RETURN_BARYCENTRICS != 0,
        ),
    };
    if !barycentrics {
        return Err("a ray-tracing structure that returns triangle ids");
    }

    let guard = ctx.guard(ctx.cur_ir, ctx.cur_inst);
    let mut x = Vec::with_capacity(regs.len());
    for &r in &regs {
        let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
        x.push(ctx.u32_of(v)?);
    }
    let pointer = x[0];
    let pointer_high = wide.then(|| x[1]);
    let f: Vec<SpvId> = x[1 + usize::from(wide)..]
        .iter()
        .map(|&v| ctx.as_f32(v))
        .collect();
    let ray = BvhRay {
        extent: f[0],
        origin: [f[1], f[2], f[3]],
        direction: [f[4], f[5], f[6]],
        inverse: [f[7], f[8], f[9]],
    };

    let at = match nodes {
        BvhNodes::Resource => {
            let src = ctx
                .descriptors
                .get(&(site, false))
                .copied()
                .ok_or("an untracked ray-tracing structure")?;
            resolve_resource_bvh(ctx, src, pointer)?
        }
        BvhNodes::Memory { .. } => {
            let Operand::Scalar { code, .. } = *rsrc else {
                return Err("a ray-tracing structure descriptor not in SGPRs");
            };
            let mut words = [pointer; 2];
            for (k, w) in words.iter_mut().enumerate() {
                let v = inst
                    .read(Reg::S(code + k as u8))
                    .ok_or("an unread operand")?;
                *w = ctx.u32_of(v)?;
            }
            let addr64 = bvh_address(ctx, words[0], words[1], pointer, pointer_high);
            let (slot, byte) = memory_lookup(ctx, addr64, guard);
            NodeAt::Memory { slot, byte, addr64 }
        }
    };

    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let zero = ctx.b.const_u32(0);

    let pre_guard_blk = ctx.cur;
    let outer_merge = guard.map(|g| ctx.begin_guarded(g).1);

    let head = ctx.cur;
    let c4 = ctx.b.const_u32(4);
    let c6 = ctx.b.const_u32(6);
    let c7 = ctx.b.const_u32(7);
    let kind = ctx
        .b
        .emit_res(head, op::BITWISE_AND, u32_ty, &[pointer, c7]);
    let pair = ctx
        .b
        .emit_res(head, op::BITWISE_AND, u32_ty, &[pointer, c6]);
    let is_box = ctx.b.emit_res(head, op::I_EQUAL, bool_ty, &[pair, c4]);
    let is_tri = ctx.b.emit_res(head, op::U_LESS_THAN, bool_ty, &[kind, c4]);

    let box_blk = ctx.b.new_block();
    let leaf_blk = ctx.b.new_block();
    let tri_blk = ctx.b.new_block();
    let leaf_merge = ctx.b.new_block();
    let join_blk = ctx.b.new_block();

    // Nested selections require distinct merge blocks in structured SPIR-V.
    ctx.b
        .terminate_selection(head, is_box, box_blk, leaf_blk, join_blk);

    ctx.cur = box_blk;
    let boxes = bvh_boxes(ctx, at, kind, &ray, sort);
    let box_end = ctx.cur;
    ctx.b.terminate_branch(box_end, join_blk);

    ctx.cur = leaf_blk;
    ctx.b
        .terminate_selection(leaf_blk, is_tri, tri_blk, leaf_merge, leaf_merge);

    ctx.cur = tri_blk;
    let triangle = bvh_triangle(ctx, at, kind, &ray);
    let tri_end = ctx.cur;
    ctx.b.terminate_branch(tri_end, leaf_merge);

    ctx.cur = leaf_merge;
    let other = bvh::MISS.map(|f| ctx.b.const_u32(f.to_bits()));
    let mut leaf_res = [zero; 4];
    for k in 0..4 {
        let phi = ctx.b.emit_phi(leaf_merge, u32_ty);
        ctx.b.set_phi_operands(
            leaf_merge,
            phi,
            &[(triangle[k], tri_end), (other[k], leaf_blk)],
        );
        leaf_res[k] = phi;
    }
    ctx.b.terminate_branch(leaf_merge, join_blk);

    ctx.cur = join_blk;
    let mut joined = [zero; 4];
    for k in 0..4 {
        let phi = ctx.b.emit_phi(join_blk, u32_ty);
        ctx.b.set_phi_operands(
            join_blk,
            phi,
            &[(boxes[k], box_end), (leaf_res[k], leaf_merge)],
        );
        joined[k] = phi;
    }

    let final_res = if let Some(m) = outer_merge {
        ctx.end_guarded(m);
        std::array::from_fn(|k| {
            let phi = ctx.b.emit_phi(m, u32_ty);
            ctx.b
                .set_phi_operands(m, phi, &[(joined[k], join_blk), (zero, pre_guard_blk)]);
            phi
        })
    } else {
        joined
    };

    for (k, &r) in final_res.iter().enumerate() {
        ctx.write_guarded(inst, Reg::V(dst + k as u8), r, guard);
    }
    Ok(true)
}
