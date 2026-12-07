use crate::bvh;
use crate::emit::sites::{
    self, Commit, Kind, Meaning, RTAS_VIEWS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT,
    SITE_SAMPLES, SLOT_RT_COUNTS, SLOT_RTAS, SPARES, Synthetic, Tmin, USER_RTAS,
};
use crate::emit::{
    BYTES_IN_HEAP, MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_TABLES,
    USER_MEMORY_BASE, heap_view_slot, view_heap_limit, view_title_limit,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};
use crate::native::{HwStage, RootType};
use crate::resource::{BvhNodes, Source};

use super::LowerCtx;
use super::types::{
    BIND_STORAGE_BUFFER, BIND_TLAS, GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_RT_COUNTS,
    GLOBAL_OFF_SHIFTS, GLOBAL_OFF_TABLES, PC_OFF_PS_ROOT_BDA, PC_OFF_STAGE0_ROOT_BDA,
    RAW_OFFSET_CLAMP, ROOT_OFF_RTAS_SLOTS, SVal, ScalarTy, SpvId, TypeKey, cap, dec, glsl_op,
    mem_op, mem_sem, op, scope, storage,
};

pub(super) struct OpenQuery {
    pub rq_var: SpvId,
    pub traced_var: SpvId,
    pub ray_vars: [SpvId; 8],
}

struct SiteRay {
    tlas: SpvId,
    tmax: SpvId,
    origin: [SpvId; 3],
    direction: [SpvId; 3],
    tmin: SpvId,
    ray: [SpvId; 8],
}

struct Traced {
    hit: SpvId,
    t: Option<SpvId>,
}

#[derive(Clone, Copy)]
enum NodeAt {
    Buffer {
        slot: SpvId,
        byte: SpvId,
    },
    Memory {
        slot: SpvId,
        byte: SpvId,
        addr64: SpvId,
    },
}

struct BvhRay {
    extent: SpvId,
    origin: [SpvId; 3],
    direction: [SpvId; 3],
    inverse: [SpvId; 3],
}

fn root_bda(ctx: &mut LowerCtx<'_>) -> SpvId {
    if let Some(id) = ctx.root_bda {
        return id;
    }
    let off = match ctx.native.stage {
        HwStage::Ps => PC_OFF_PS_ROOT_BDA,
        _ => PC_OFF_STAGE0_ROOT_BDA,
    };
    let id = ctx.load_pc_u64(ctx.entry, off);
    ctx.root_bda = Some(id);
    id
}

fn load_tlas(ctx: &mut LowerCtx<'_>, k: u32) -> SpvId {
    let base = root_bda(ctx);
    let u64_ty = ctx.b.ty_u64();
    let u32_ty = ctx.b.ty_u32();
    let byte_off = ROOT_OFF_RTAS_SLOTS + 4 * k;
    let va = if byte_off == 0 {
        base
    } else {
        let off_c = ctx.b.const_u64(u64::from(byte_off));
        ctx.b.emit_res(ctx.cur, op::I_ADD, u64_ty, &[base, off_c])
    };
    let ptr_u32 = ctx.b.ty_psb_ptr(u32_ty, true);
    let p_slot = ctx
        .b
        .emit_res(ctx.cur, op::CONVERT_U_TO_PTR, ptr_u32, &[va]);
    let raw_slot = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, u32_ty, &[p_slot, mem_op::ALIGNED, 4]);
    let lim = ctx.b.const_u32(view_heap_limit());
    let slot = ctx
        .b
        .emit_glsl(ctx.cur, glsl_op::U_MIN, u32_ty, &[raw_slot, lim]);

    let as_ty = ctx.b.ty(TypeKey::AccelerationStructure);
    let arr_var = ctx.set0_var(BIND_TLAS, as_ty, storage::UNIFORM_CONSTANT, false);
    let ptr_as = ctx.b.ty_ptr(storage::UNIFORM_CONSTANT, as_ty);
    let tlas_ptr = ctx
        .b
        .emit_res(ctx.cur, op::ACCESS_CHAIN, ptr_as, &[arr_var, slot]);
    ctx.b.emit_res(ctx.cur, op::LOAD, as_ty, &[tlas_ptr])
}

fn rtas_view(ctx: &LowerCtx<'_>, offset: usize) -> Result<(u8, u32), &'static str> {
    let at = ctx
        .p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| {
            block
                .insts
                .iter()
                .position(|i| i.machine.offset == offset)
                .map(|i| (b, i))
        })
        .ok_or("a ray-query site's structure view load is gone")?;
    let a = ctx
        .scalar
        .get(&at)
        .copied()
        .ok_or("an untracked structure view load")?;
    let rp = *ctx
        .native
        .layout
        .get(a.param)
        .ok_or("a structure view not in a table")?;
    if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
        return Err("a structure view not at a fixed place of a table");
    }
    Ok((rp.slot, a.offset / 4))
}

fn site_ray(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    s: Synthetic,
    site: &sites::Site,
) -> Result<SiteRay, &'static str> {
    let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
    if k >= u32::from(RTAS_VIEWS) {
        return Err("more structure views in a program than structure slots");
    }
    let (slot, dword) = rtas_view(ctx, site.view)?;
    ctx.host_word(RootType::Other(USER_RTAS + k), slot, dword);
    ctx.rtas_mask |= 1u8 << k;
    let rtas_srv = SLOT_RTAS + k as u8;
    if !ctx.root_srvs.contains(&rtas_srv) {
        ctx.root_srvs.push(rtas_srv);
    }
    let tlas = load_tlas(ctx, k);

    let mut bits = Vec::with_capacity(8);
    for &r in &site.ray {
        let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
        bits.push(ctx.u32_of(v)?);
    }
    let tmin_bits = match site.tmin {
        Tmin::Const(f) => ctx.b.const_u32(f.to_bits()),
        Tmin::Reg { reg, .. } => {
            let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
            ctx.u32_of(v)?
        }
    };
    bits.push(tmin_bits);
    let x: Vec<SpvId> = bits.iter().map(|&b| ctx.as_f32(b)).collect();
    Ok(SiteRay {
        tlas,
        tmax: x[0],
        origin: [x[1], x[2], x[3]],
        direction: [x[4], x[5], x[6]],
        tmin: x[7],
        ray: [
            bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0],
        ],
    })
}

pub(super) fn ray_valid(
    ctx: &mut LowerCtx<'_>,
    tmin: SpvId,
    tmax: SpvId,
    origin: [SpvId; 3],
    direction: [SpvId; 3],
) -> SpvId {
    let bool_ty = ctx.b.ty_bool();
    let zero_f = ctx.b.const_f32(0);
    let non_neg = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_GREATER_THAN_EQUAL, bool_ty, &[tmin, zero_f]);
    let le_max = ctx
        .b
        .emit_res(ctx.cur, op::F_ORD_LESS_THAN_EQUAL, bool_ty, &[tmin, tmax]);
    let mut valid = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[non_neg, le_max]);
    for &v in origin.iter().chain(&direction) {
        let is_nan = ctx.b.emit_res(ctx.cur, op::IS_NAN, bool_ty, &[v]);
        let is_inf = ctx.b.emit_res(ctx.cur, op::IS_INF, bool_ty, &[v]);
        let bad = ctx.b.emit_res(ctx.cur, op::LOGICAL_OR, bool_ty, &[is_nan, is_inf]);
        let finite = ctx.b.emit_res(ctx.cur, op::LOGICAL_NOT, bool_ty, &[bad]);
        valid = ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[valid, finite]);
    }
    valid
}

fn alloc_ray_query(ctx: &mut LowerCtx<'_>) -> SpvId {
    let rq_ty = ctx.b.ty(TypeKey::RayQuery);
    let ptr_ty = ctx.b.ty_ptr(storage::FUNCTION, rq_ty);
    ctx.b.add_local_var(ptr_ty)
}

// SPIR-V RayFlagsSkipAABBsKHRMask (0x200); all BLASes are triangle-only so RT cores can skip AABB checks.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

fn emit_ray_init(ctx: &mut LowerCtx<'_>, rq_var: SpvId, ray: &SiteRay, flags: u32, mask: u32) {
    let vec3_ty = ctx.b.ty_vec(ScalarTy::F32, 3);
    let orig_v3 = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec3_ty, &ray.origin);
    let dir_v3 = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_CONSTRUCT, vec3_ty, &ray.direction);
    let flags_c = ctx.b.const_u32(flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
    let mask_c = ctx.b.const_u32(mask);
    ctx.b.emit(
        ctx.cur,
        op::RAY_QUERY_INITIALIZE_KHR,
        &[
            rq_var, ray.tlas, flags_c, mask_c, orig_v3, ray.tmin, dir_v3, ray.tmax,
        ],
    );
}

fn open_query(ctx: &LowerCtx<'_>, s: Synthetic) -> Result<OpenQuery, &'static str> {
    let &(rq_var, traced_var, ray_vars) = ctx
        .open_queries
        .get(&s.site)
        .ok_or("a ray query used before its trace")?;
    Ok(OpenQuery {
        rq_var,
        traced_var,
        ray_vars,
    })
}

fn query_fields(ctx: &mut LowerCtx<'_>, rq_var: SpvId, committed: bool) -> [SpvId; 5] {
    let u32_ty = ctx.b.ty_u32();
    let inter = ctx.b.const_u32(u32::from(committed));
    let id = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let contrib = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_INSTANCE_SHADER_BINDING_TABLE_RECORD_OFFSET_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let inst_idx = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let geom_raw = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    let c8 = ctx.b.const_u32(8);
    let geom = ctx
        .b
        .emit_res(ctx.cur, op::SHIFT_LEFT_LOGICAL, u32_ty, &[geom_raw, c8]);
    let prim = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
        u32_ty,
        &[rq_var, inter],
    );
    [id, contrib, inst_idx, geom, prim]
}

fn query_barycentrics(ctx: &mut LowerCtx<'_>, rq_var: SpvId, committed: bool) -> [SpvId; 2] {
    let vec2_ty = ctx.b.ty_vec(ScalarTy::F32, 2);
    let f32_ty = ctx.b.ty_f32();
    let inter = ctx.b.const_u32(u32::from(committed));
    let bary = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        vec2_ty,
        &[rq_var, inter],
    );
    let bi = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[bary, 0]);
    let bj = ctx
        .b
        .emit_res(ctx.cur, op::COMPOSITE_EXTRACT, f32_ty, &[bary, 1]);
    [bi, bj]
}

fn hit_kind(ctx: &mut LowerCtx<'_>, front: SpvId) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let f = ctx.b.const_u32(0xFE);
    let k = ctx.b.const_u32(0xFF);
    ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[front, f, k])
}

fn atomic_add_bda_u32_checked(
    ctx: &mut LowerCtx<'_>,
    addr: SpvId,
    size_bytes: SpvId,
    byte_off: SpvId,
    val: SpvId,
) -> SpvId {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let c4 = ctx.b.const_u32(4);
    let c0_64 = ctx.b.const_u64(0);
    let end_off = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[byte_off, c4]);
    let no_wrap = ctx.b.emit_res(
        ctx.cur,
        op::U_GREATER_THAN_EQUAL,
        bool_ty,
        &[end_off, byte_off],
    );
    let in_sz = ctx.b.emit_res(
        ctx.cur,
        op::U_LESS_THAN_EQUAL,
        bool_ty,
        &[end_off, size_bytes],
    );
    let non_null = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[addr, c0_64]);
    let ok0 = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[no_wrap, in_sz]);
    let ok = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[ok0, non_null]);

    let pre_blk = ctx.cur;
    let (then_blk, merge_blk) = ctx.begin_guarded(ok);
    let off64 = ctx.b.emit_res(then_blk, op::U_CONVERT, u64_ty, &[byte_off]);
    let va = ctx.b.emit_res(then_blk, op::I_ADD, u64_ty, &[addr, off64]);
    let ptr_u32 = ctx.b.ty_psb_ptr(u32_ty, true);
    let ptr = ctx
        .b
        .emit_res(then_blk, op::CONVERT_U_TO_PTR, ptr_u32, &[va]);
    let dev = ctx.b.const_u32(scope::DEVICE);
    let sem = ctx.b.const_u32(mem_sem::NONE);
    let old = ctx
        .b
        .emit_res(then_blk, op::ATOMIC_I_ADD, u32_ty, &[ptr, dev, sem, val]);
    ctx.end_guarded(merge_blk);
    let oob = ctx.b.const_u32(u32::MAX);
    let phi = ctx.b.emit_phi(merge_blk, u32_ty);
    ctx.b
        .set_phi_operands(merge_blk, phi, &[(old, then_blk), (oob, pre_blk)]);
    phi
}

fn rt_counts_bda(ctx: &mut LowerCtx<'_>) -> (SpvId, SpvId) {
    if !ctx.root_uavs.contains(&SLOT_RT_COUNTS) {
        ctx.root_uavs.push(SLOT_RT_COUNTS);
    }
    ctx.bda_global(GLOBAL_OFF_RT_COUNTS)
}

fn body_count(ctx: &mut LowerCtx<'_>, s: Synthetic, cell: u32) {
    let (addr, size) = rt_counts_bda(ctx);
    let byte_off = ctx.b.const_u32((s.site * 4 + cell) * 4);
    let one = ctx.b.const_u32(1);
    let _ = atomic_add_bda_u32_checked(ctx, addr, size, byte_off, one);
}

fn body_sample(ctx: &mut LowerCtx<'_>, s: Synthetic, hit: SpvId, record: &[SpvId]) {
    let (_, hit_merge) = ctx.begin_guarded(hit);
    let (addr, size) = rt_counts_bda(ctx);
    let area = SAMPLES_AT + s.site * SITE_SAMPLES;
    let counter_off = ctx.b.const_u32(area * 4);
    let one = ctx.b.const_u32(1);
    let n = atomic_add_bda_u32_checked(ctx, addr, size, counter_off, one);
    let bool_ty = ctx.b.ty_bool();
    let lim = ctx.b.const_u32(SAMPLES_KEPT);
    let room = ctx.b.emit_res(ctx.cur, op::U_LESS_THAN, bool_ty, &[n, lim]);
    let (_, room_merge) = ctx.begin_guarded(room);
    let u32_ty = ctx.b.ty_u32();
    let stride = ctx.b.const_u32(SAMPLE_DWORDS);
    let first = ctx.b.const_u32(area + 1);
    let c4 = ctx.b.const_u32(4);
    let scaled = ctx.b.emit_res(ctx.cur, op::I_MUL, u32_ty, &[n, stride]);
    let elem = ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[first, scaled]);
    let base_byte = ctx.b.emit_res(ctx.cur, op::I_MUL, u32_ty, &[elem, c4]);
    for (k, &word) in record.iter().enumerate() {
        let off = if k == 0 {
            base_byte
        } else {
            let ko = ctx.b.const_u32(4 * k as u32);
            ctx.b.emit_res(ctx.cur, op::I_ADD, u32_ty, &[base_byte, ko])
        };
        ctx.store_bda_u32_checked(addr, size, off, word);
    }
    ctx.end_guarded(room_merge);
    ctx.end_guarded(hit_merge);
}

fn lower_query_output(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    reg: u8,
    meaning: Meaning,
    hit: SpvId,
    t: Option<SpvId>,
) -> Result<SpvId, &'static str> {
    let u32_ty = ctx.b.ty_u32();
    let one = ctx.b.const_u32(1);
    let zero = ctx.b.const_u32(0);
    Ok(match meaning {
        Meaning::Hit => ctx
            .b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, one, zero]),
        Meaning::Zero => zero,
        Meaning::CommittedTOrEntry => {
            let entry = inst
                .read(Reg::V(reg))
                .ok_or("an unread committed-t output")?;
            let entry = ctx.u32_of(entry)?;
            let t = t.ok_or("a committed-t output without the query's t")?;
            let t_u32 = ctx.as_u32(t);
            ctx.b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, t_u32, entry])
        }
        _ => return Err("an output a query without a candidate body cannot give"),
    })
}

fn lower_ray_query(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    s: Synthetic,
    site: &sites::Site,
    guard: Option<SpvId>,
) -> Result<Traced, &'static str> {
    let ray = site_ray(ctx, inst, s, site)?;
    let rq_var = alloc_ray_query(ctx);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let fls = ctx.b.const_bool(false);
    let no_t = ctx.b.const_f32(0);

    let valid = ray_valid(ctx, ray.tmin, ray.tmax, ray.origin, ray.direction);
    let run = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, valid]),
        None => valid,
    };

    let pre_blk = ctx.cur;
    let trace_blk = ctx.b.new_block();
    let loop_hdr = ctx.b.new_block();
    let loop_cont = ctx.b.new_block();
    let done_blk = ctx.b.new_block();
    let merge_blk = ctx.b.new_block();

    ctx.b
        .terminate_selection(pre_blk, run, trace_blk, merge_blk, merge_blk);

    ctx.cur = trace_blk;
    emit_ray_init(ctx, rq_var, &ray, site.flags, site.mask);
    ctx.b.terminate_branch(trace_blk, loop_hdr);

    ctx.cur = loop_hdr;
    let more = ctx
        .b
        .emit_res(loop_hdr, op::RAY_QUERY_PROCEED_KHR, bool_ty, &[rq_var]);
    ctx.b.terminate_loop_branch(
        loop_hdr,
        done_blk,
        loop_cont,
        Some((more, loop_cont, done_blk)),
        None,
    );
    ctx.b.terminate_branch(loop_cont, loop_hdr);

    ctx.cur = done_blk;
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let status = ctx.b.emit_res(
        done_blk,
        op::RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        u32_ty,
        &[rq_var, c1],
    );
    let hit = ctx
        .b
        .emit_res(done_blk, op::I_NOT_EQUAL, bool_ty, &[status, c0]);
    let (t, done_end) = if site.needs_t() {
        let (hit_blk, hit_merge) = ctx.begin_guarded(hit);
        let tv = ctx.b.emit_res(
            hit_blk,
            op::RAY_QUERY_GET_INTERSECTION_T_KHR,
            f32_ty,
            &[rq_var, c1],
        );
        ctx.end_guarded(hit_merge);
        let tp = ctx.b.emit_phi(hit_merge, f32_ty);
        ctx.b
            .set_phi_operands(hit_merge, tp, &[(tv, hit_blk), (no_t, done_blk)]);
        (Some(tp), hit_merge)
    } else {
        (None, done_blk)
    };
    ctx.b.terminate_branch(done_end, merge_blk);

    ctx.cur = merge_blk;
    let phi_hit = ctx.b.emit_phi(merge_blk, bool_ty);
    ctx.b
        .set_phi_operands(merge_blk, phi_hit, &[(hit, done_end), (fls, pre_blk)]);
    let phi_t = t.map(|t_val| {
        let p = ctx.b.emit_phi(merge_blk, f32_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(t_val, done_end), (no_t, pre_blk)]);
        p
    });
    Ok(Traced {
        hit: phi_hit,
        t: phi_t,
    })
}

fn lower_ray_trace(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let guard = ctx.guard(b, i);
    let ray = site_ray(ctx, inst, s, site)?;
    let rq_var = alloc_ray_query(ctx);
    let bool_ty = ctx.b.ty_bool();
    let valid = ray_valid(ctx, ray.tmin, ray.tmax, ray.origin, ray.direction);
    let traced = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, valid]),
        None => valid,
    };
    let bool_ptr = ctx.b.ty_ptr(storage::FUNCTION, bool_ty);
    let traced_var = ctx.b.add_local_var(bool_ptr);
    let fls = ctx.b.const_bool(false);
    ctx.b.emit(ctx.entry, op::STORE, &[traced_var, fls]);
    ctx.b.emit(ctx.cur, op::STORE, &[traced_var, traced]);
    let u32_ty = ctx.b.ty_u32();
    let u32_ptr = ctx.b.ty_ptr(storage::FUNCTION, u32_ty);
    let zero_u32 = ctx.b.const_u32(0);
    let ray_vars: [SpvId; 8] = std::array::from_fn(|k| {
        let v = ctx.b.add_local_var(u32_ptr);
        ctx.b.emit(ctx.entry, op::STORE, &[v, zero_u32]);
        ctx.b.emit(ctx.cur, op::STORE, &[v, ray.ray[k]]);
        v
    });
    let (_, merge_blk) = ctx.begin_guarded(traced);
    emit_ray_init(ctx, rq_var, &ray, site.flags, site.mask);
    if sites::counted() {
        body_count(ctx, s, 0);
    }
    ctx.end_guarded(merge_blk);
    ctx.open_queries.insert(s.site, (rq_var, traced_var, ray_vars));
    Ok(())
}

fn lower_ray_proceed(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    s: Synthetic,
) -> Result<(), &'static str> {
    let oq = open_query(ctx, s)?;
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let fls = ctx.b.const_bool(false);

    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let pre_blk = ctx.cur;
    let (step_blk, merge_blk) = ctx.begin_guarded(traced);
    let more = ctx
        .b
        .emit_res(step_blk, op::RAY_QUERY_PROCEED_KHR, bool_ty, &[oq.rq_var]);
    if sites::counted() {
        let (_, cnt_merge) = ctx.begin_guarded(more);
        body_count(ctx, s, 1);
        ctx.end_guarded(cnt_merge);
    }
    let step_end = ctx.cur;
    ctx.end_guarded(merge_blk);

    let phi = ctx.b.emit_phi(merge_blk, bool_ty);
    ctx.b
        .set_phi_operands(merge_blk, phi, &[(fls, pre_blk), (more, step_end)]);
    let one = ctx.b.const_u32(1);
    let zero = ctx.b.const_u32(0);
    let flag = ctx
        .b
        .emit_res(merge_blk, op::SELECT, u32_ty, &[phi, one, zero]);
    ctx.write(inst, s.proceed(), SVal::U32(flag));
    Ok(())
}

fn lower_ray_candidate(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let body = site
        .body
        .as_ref()
        .ok_or("a candidate at a site without a body")?;
    let oq = open_query(ctx, s)?;
    let guard = ctx.guard(b, i);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let zero = ctx.b.const_u32(0);
    let one = ctx.b.const_u32(1);

    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let run = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, traced]),
        None => traced,
    };

    let pre_blk = ctx.cur;
    let (_, merge_blk) = ctx.begin_guarded(run);
    let t = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_T_KHR,
        f32_ty,
        &[oq.rq_var, zero],
    );
    let front = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        bool_ty,
        &[oq.rq_var, zero],
    );
    let bary = body
        .candidates
        .iter()
        .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
        .then(|| query_barycentrics(ctx, oq.rq_var, false));
    let mut regs = Vec::new();
    let mut values = Vec::new();
    for &(reg, meaning) in body.candidates {
        let v = match meaning {
            Meaning::T => ctx.as_u32(t),
            Meaning::HitKind => hit_kind(ctx, front),
            Meaning::Hit | Meaning::Instance => one,
            Meaning::BaryI | Meaning::BaryJ => {
                let [bi, bj] = bary.ok_or("barycentrics not read")?;
                ctx.as_u32(if meaning == Meaning::BaryI { bi } else { bj })
            }
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
        };
        regs.push(Reg::V(reg));
        values.push(v);
    }
    let fields = query_fields(ctx, oq.rq_var, false);
    for (reg, v) in s.candidate_fields().into_iter().zip(fields) {
        regs.push(reg);
        values.push(v);
    }
    let body_end = ctx.cur;
    ctx.end_guarded(merge_blk);
    let final_vals = values
        .into_iter()
        .map(|v| {
            let phi = ctx.b.emit_phi(merge_blk, u32_ty);
            ctx.b
                .set_phi_operands(merge_blk, phi, &[(v, body_end), (zero, pre_blk)]);
            phi
        })
        .collect::<Vec<_>>();

    for (reg, v) in regs.into_iter().zip(final_vals) {
        ctx.write_guarded(inst, reg, v, guard);
    }
    Ok(())
}

fn lower_ray_commit(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let body = site
        .body
        .as_ref()
        .ok_or("a commit at a site without a body")?;
    let oq = open_query(ctx, s)?;
    let guard = ctx.guard(b, i);
    let d_val = inst
        .read(Reg::V(body.decision))
        .ok_or("an unread decision register")?;
    let d = ctx.u32_of(d_val)?;
    let bool_ty = ctx.b.ty_bool();
    let (cmp_op, want_val) = match body.commit {
        Commit::Eq(k) => (op::I_EQUAL, k),
        Commit::Ne(k) => (op::I_NOT_EQUAL, k),
    };
    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let want = ctx.b.const_u32(want_val);
    let mut yes = ctx.b.emit_res(ctx.cur, cmp_op, bool_ty, &[d, want]);
    yes = ctx
        .b
        .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[traced, yes]);
    if let Some(g) = guard {
        yes = ctx.b.emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, yes]);
    }
    let (_, merge_blk) = ctx.begin_guarded(yes);
    ctx.b.emit(
        ctx.cur,
        op::RAY_QUERY_CONFIRM_INTERSECTION_KHR,
        &[oq.rq_var],
    );
    if sites::counted() {
        body_count(ctx, s, 2);
    }
    ctx.end_guarded(merge_blk);
    Ok(())
}

fn lower_ray_committed(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
    site: &sites::Site,
) -> Result<(), &'static str> {
    let oq = open_query(ctx, s)?;
    let guard = ctx.guard(b, i);
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let fls = ctx.b.const_bool(false);
    let zero = ctx.b.const_u32(0);
    let one = ctx.b.const_u32(1);
    let no_t = ctx.b.const_f32(0);

    let traced = ctx
        .b
        .emit_res(ctx.cur, op::LOAD, bool_ty, &[oq.traced_var]);
    let run = match guard {
        Some(g) => ctx
            .b
            .emit_res(ctx.cur, op::LOGICAL_AND, bool_ty, &[g, traced]),
        None => traced,
    };

    let pre_blk = ctx.cur;
    let (_, merge_blk) = ctx.begin_guarded(run);
    let status = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        u32_ty,
        &[oq.rq_var, one],
    );
    let raw_hit = ctx
        .b
        .emit_res(ctx.cur, op::I_NOT_EQUAL, bool_ty, &[status, zero]);
    let is_tri = ctx
        .b
        .emit_res(ctx.cur, op::I_EQUAL, bool_ty, &[status, one]);
    let needs_bary = site
        .outputs
        .iter()
        .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));

    let status_blk = ctx.cur;
    let (_, hit_merge) = ctx.begin_guarded(raw_hit);
    let hit_t = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_T_KHR,
        f32_ty,
        &[oq.rq_var, one],
    );
    let hit_fields = query_fields(ctx, oq.rq_var, true);
    let hit_geom = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        u32_ty,
        &[oq.rq_var, one],
    );
    let pre_tri = ctx.cur;
    let (_, tri_merge) = ctx.begin_guarded(is_tri);
    let tri_front = ctx.b.emit_res(
        ctx.cur,
        op::RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        bool_ty,
        &[oq.rq_var, one],
    );
    let tri_bary = needs_bary.then(|| query_barycentrics(ctx, oq.rq_var, true));
    let tri_end = ctx.cur;
    ctx.end_guarded(tri_merge);
    let hit_front = ctx.b.emit_phi(tri_merge, bool_ty);
    ctx.b
        .set_phi_operands(tri_merge, hit_front, &[(tri_front, tri_end), (fls, pre_tri)]);
    let hit_bary = tri_bary.map(|[bi, bj]| {
        let p0 = ctx.b.emit_phi(tri_merge, f32_ty);
        ctx.b
            .set_phi_operands(tri_merge, p0, &[(bi, tri_end), (no_t, pre_tri)]);
        let p1 = ctx.b.emit_phi(tri_merge, f32_ty);
        ctx.b
            .set_phi_operands(tri_merge, p1, &[(bj, tri_end), (no_t, pre_tri)]);
        [p0, p1]
    });
    let hit_end = ctx.cur;
    ctx.end_guarded(hit_merge);

    let raw_t = ctx.b.emit_phi(hit_merge, f32_ty);
    ctx.b
        .set_phi_operands(hit_merge, raw_t, &[(hit_t, hit_end), (no_t, status_blk)]);
    let raw_front = ctx.b.emit_phi(hit_merge, bool_ty);
    ctx.b.set_phi_operands(
        hit_merge,
        raw_front,
        &[(hit_front, hit_end), (fls, status_blk)],
    );
    let raw_geom = ctx.b.emit_phi(hit_merge, u32_ty);
    ctx.b.set_phi_operands(
        hit_merge,
        raw_geom,
        &[(hit_geom, hit_end), (zero, status_blk)],
    );
    let raw_bary = hit_bary.map(|[bi, bj]| {
        let p0 = ctx.b.emit_phi(hit_merge, f32_ty);
        ctx.b
            .set_phi_operands(hit_merge, p0, &[(bi, hit_end), (no_t, status_blk)]);
        let p1 = ctx.b.emit_phi(hit_merge, f32_ty);
        ctx.b
            .set_phi_operands(hit_merge, p1, &[(bj, hit_end), (no_t, status_blk)]);
        [p0, p1]
    });
    let raw_fields: [SpvId; 5] = std::array::from_fn(|k| {
        let p = ctx.b.emit_phi(hit_merge, u32_ty);
        ctx.b
            .set_phi_operands(hit_merge, p, &[(hit_fields[k], hit_end), (zero, status_blk)]);
        p
    });
    let d_end = ctx.cur;
    ctx.end_guarded(merge_blk);

    let phi_bool = |ctx: &mut LowerCtx<'_>, val: SpvId| {
        let p = ctx.b.emit_phi(merge_blk, bool_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(val, d_end), (fls, pre_blk)]);
        p
    };
    let phi_f32 = |ctx: &mut LowerCtx<'_>, val: SpvId| {
        let p = ctx.b.emit_phi(merge_blk, f32_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(val, d_end), (no_t, pre_blk)]);
        p
    };
    let phi_u32 = |ctx: &mut LowerCtx<'_>, val: SpvId| {
        let p = ctx.b.emit_phi(merge_blk, u32_ty);
        ctx.b
            .set_phi_operands(merge_blk, p, &[(val, d_end), (zero, pre_blk)]);
        p
    };

    let hit = phi_bool(ctx, raw_hit);
    let t_f32 = phi_f32(ctx, raw_t);
    let front = phi_bool(ctx, raw_front);
    let geometry = phi_u32(ctx, raw_geom);
    let bary_f32 = raw_bary.map(|[bi, bj]| [phi_f32(ctx, bi), phi_f32(ctx, bj)]);
    let raw_fields_phi: [SpvId; 5] = std::array::from_fn(|k| phi_u32(ctx, raw_fields[k]));

    let t = ctx.as_u32(t_f32);
    let bary: Option<[SpvId; 2]> = bary_f32.map(|[bi, bj]| [ctx.as_u32(bi), ctx.as_u32(bj)]);
    let fields: [SpvId; 5] = std::array::from_fn(|k| {
        ctx.b
            .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, raw_fields_phi[k], zero])
    });
    let kind = hit_kind(ctx, front);

    let mut regs = Vec::new();
    let mut vals = Vec::new();
    for &(reg, meaning) in site.outputs {
        let v = match meaning {
            Meaning::Hit | Meaning::Instance => {
                ctx.b
                    .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, one, zero])
            }
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let e = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                let e = ctx.u32_of(e)?;
                ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, t, e])
            }
            Meaning::HitKind => {
                let e = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                let e = ctx.u32_of(e)?;
                ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, kind, e])
            }
            Meaning::BaryI | Meaning::BaryJ => {
                let e = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                let e = ctx.u32_of(e)?;
                let [bi, bj] = bary.ok_or("barycentrics not read")?;
                let bv = if meaning == Meaning::BaryJ { bj } else { bi };
                ctx.b.emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, bv, e])
            }
            Meaning::T => return Err("an output the committed hit cannot give"),
        };
        regs.push(Reg::V(reg));
        vals.push(v);
    }
    regs.extend(s.committed_fields());
    vals.extend(fields);

    if sites::counted() {
        let (_, cnt_merge) = ctx.begin_guarded(hit);
        body_count(ctx, s, 3);
        ctx.end_guarded(cnt_merge);
        if s.site < SAMPLE_SITES {
            let front_u32 = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[front, one, zero]);
            let geom_sel = ctx
                .b
                .emit_res(ctx.cur, op::SELECT, u32_ty, &[hit, geometry, zero]);
            let [index, id, primitive] = [fields[2], fields[0], fields[4]];
            let mut record = Vec::with_capacity(16);
            for rv in oq.ray_vars {
                record.push(ctx.b.emit_res(ctx.cur, op::LOAD, u32_ty, &[rv]));
            }
            record.extend_from_slice(&[t, index, id, geom_sel, primitive, front_u32, zero, zero]);
            body_sample(ctx, s, hit, &record);
        }
    }

    for (reg, v) in regs.into_iter().zip(vals) {
        ctx.write_guarded(inst, reg, v, guard);
    }
    Ok(())
}

pub(super) fn lower_synthetic_rt(
    ctx: &mut LowerCtx<'_>,
    inst: &Inst,
    b: usize,
    i: usize,
    s: Synthetic,
) -> Result<(), &'static str> {
    let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
    match s.kind {
        Kind::Init => {
            let zero = ctx.b.const_u32(0);
            for k in 0..SPARES {
                ctx.write(inst, Reg::V(s.spare + k), SVal::U32(zero));
            }
            Ok(())
        }
        Kind::Query => {
            let guard = ctx.guard(b, i);
            let q = lower_ray_query(ctx, inst, s, site, guard)?;
            for &(reg, meaning) in site.outputs {
                let v = lower_query_output(ctx, inst, reg, meaning, q.hit, q.t)?;
                ctx.write_guarded(inst, Reg::V(reg), v, guard);
            }
            Ok(())
        }
        Kind::Trace => lower_ray_trace(ctx, inst, b, i, s, site),
        Kind::Proceed => lower_ray_proceed(ctx, inst, s),
        Kind::Candidate => lower_ray_candidate(ctx, inst, b, i, s, site),
        Kind::Commit => lower_ray_commit(ctx, inst, b, i, s, site),
        Kind::Committed => lower_ray_committed(ctx, inst, b, i, s, site),
    }
}

fn raw_buf_set0_var(ctx: &mut LowerCtx<'_>) -> SpvId {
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

fn memory_lookup(ctx: &mut LowerCtx<'_>, addr64: SpvId, guard: Option<SpvId>) -> (SpvId, SpvId) {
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

fn bvh_address(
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

fn resolve_resource_bvh(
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

fn bvh_node_words(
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

fn bvh_boxes(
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

fn bvh_triangle(ctx: &mut LowerCtx<'_>, at: NodeAt, kind: SpvId, ray: &BvhRay) -> [SpvId; 4] {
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

pub(super) fn lower_bvh_intersect(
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
