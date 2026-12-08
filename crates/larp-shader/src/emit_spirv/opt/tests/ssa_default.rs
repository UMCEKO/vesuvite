use super::*;
use super::super::{
    DomTree, OptTables, eliminate_dead_local_stores, opt_ssa_enabled, optimize_with_ssa,
    parse_ssa_flag,
};
use std::ffi::OsStr;

struct Ctx {
    b: SpvBuilder,
    u32_ty: u32,
    bool_ty: u32,
    fn_ptr: u32,
    wg: u32,
}

fn ctx() -> Ctx {
    let mut b = SpvBuilder::new_logical(5);
    b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();
    let fn_ptr = b.ty_ptr(storage::FUNCTION, u32_ty);
    let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
    let wg = b.add_global_var(wg_ptr, storage::WORKGROUP);
    Ctx {
        b,
        u32_ty,
        bool_ty,
        fn_ptr,
        wg,
    }
}

fn optimized(mut b: SpvBuilder, order: &[u32], ssa: bool) -> Vec<u32> {
    let order = optimize_with_ssa(&mut b, order, ssa);
    b.serialize(&order).0
}

fn stores_to(spv: &[u32], ptr: u32) -> usize {
    let mut n = 0;
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        if (spv[i] & 0xffff) as u16 == op::STORE && spv[i + 1] == ptr {
            n += 1;
        }
        i += wc;
    }
    n
}

fn phi_incoming_counts(spv: &[u32]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        if (spv[i] & 0xffff) as u16 == op::PHI {
            out.push((wc - 3) / 2);
        }
        i += wc;
    }
    out
}

fn emit_counter_loop(c: &mut Ctx, from: u32, order: &mut Vec<u32>) -> u32 {
    let i = c.b.add_local_var(c.fn_ptr);
    let c0 = c.b.const_u32(0);
    let c1 = c.b.const_u32(1);
    let c10 = c.b.const_u32(10);
    let hdr = c.b.new_block();
    let body = c.b.new_block();
    let cont = c.b.new_block();
    let exit = c.b.new_block();
    c.b.emit(from, op::STORE, &[i, c0]);
    c.b.terminate_branch(from, hdr);
    let iv = c.b.emit_res(hdr, op::LOAD, c.u32_ty, &[i]);
    let cond = c.b.emit_res(hdr, op::U_LESS_THAN, c.bool_ty, &[iv, c10]);
    c.b.terminate_loop_branch(hdr, exit, cont, Some((cond, body, exit)), None);
    c.b.emit(body, op::STORE, &[c.wg, iv]);
    c.b.terminate_branch(body, cont);
    let iv2 = c.b.emit_res(cont, op::LOAD, c.u32_ty, &[i]);
    let next = c.b.emit_res(cont, op::I_ADD, c.u32_ty, &[iv2, c1]);
    c.b.emit(cont, op::STORE, &[i, next]);
    c.b.terminate_branch(cont, hdr);
    order.extend([hdr, body, cont, exit]);
    exit
}

fn counter_loop_module() -> (SpvBuilder, Vec<u32>) {
    let mut c = ctx();
    let entry = c.b.new_block();
    let mut order = vec![entry];
    let exit = emit_counter_loop(&mut c, entry, &mut order);
    c.b.terminate_return(exit);
    (c.b, order)
}

#[test]
fn loop_counter_becomes_header_phi() {
    let (b, order) = counter_loop_module();
    let spv = optimized(b, &order, true);
    assert_eq!(count_fn_vars(&spv), 0);
    assert_eq!(phi_incoming_counts(&spv), vec![2]);
    validate_spirv(&spv).expect("self-validate promoted loop counter");
    run_spirv_val(&spv);
}

#[test]
fn structurally_kept_pred_gets_undef_phi_edge() {
    let mut c = ctx();
    let v = c.b.add_local_var(c.fn_ptr);
    let c0 = c.b.const_u32(0);
    let c1 = c.b.const_u32(1);
    let c5 = c.b.const_u32(5);
    let entry = c.b.new_block();
    let t_blk = c.b.new_block();
    let d_blk = c.b.new_block();
    let a_blk = c.b.new_block();
    let ret_blk = c.b.new_block();
    let p_blk = c.b.new_block();
    let u_blk = c.b.new_block();
    let j_blk = c.b.new_block();

    let x = c.b.emit_res(entry, op::LOAD, c.u32_ty, &[c.wg]);
    c.b.emit(entry, op::STORE, &[v, c0]);
    c.b.terminate_switch(entry, x, d_blk, &[(1, t_blk)], j_blk);
    c.b.emit(t_blk, op::STORE, &[v, c1]);
    c.b.terminate_branch(t_blk, j_blk);
    let cond = c.b.emit_res(d_blk, op::I_NOT_EQUAL, c.bool_ty, &[x, c5]);
    c.b.terminate_selection(d_blk, cond, a_blk, ret_blk, p_blk);
    c.b.terminate_branch(a_blk, j_blk);
    c.b.terminate_return(ret_blk);
    c.b.terminate_branch(p_blk, u_blk);
    c.b.terminate_branch(u_blk, j_blk);
    let lv = c.b.emit_res(j_blk, op::LOAD, c.u32_ty, &[v]);
    c.b.emit(j_blk, op::STORE, &[c.wg, lv]);
    c.b.terminate_return(j_blk);

    let order = [entry, t_blk, d_blk, a_blk, ret_blk, p_blk, u_blk, j_blk];
    let spv = optimized(c.b, &order, true);
    assert_eq!(count_fn_vars(&spv), 0);
    assert_eq!(phi_incoming_counts(&spv), vec![3]);
    assert_eq!(count_op(&spv, op::UNDEF), 1);
    validate_spirv(&spv).expect("self-validate F-D phi");
    run_spirv_val(&spv);
}

fn diamond_module(extra: impl FnOnce(&mut Ctx, u32, u32, u32, u32)) -> (Vec<u32>, u32) {
    let mut c = ctx();
    let v = c.b.add_local_var(c.fn_ptr);
    let c1 = c.b.const_u32(1);
    let c3 = c.b.const_u32(3);
    let entry = c.b.new_block();
    let then_blk = c.b.new_block();
    let merge = c.b.new_block();
    let x = c.b.emit_res(entry, op::LOAD, c.u32_ty, &[c.wg]);
    c.b.emit(entry, op::STORE, &[v, x]);
    let cond = c.b.emit_res(entry, op::I_NOT_EQUAL, c.bool_ty, &[x, c3]);
    c.b.terminate_selection(entry, cond, then_blk, merge, merge);
    let lv = c.b.emit_res(then_blk, op::LOAD, c.u32_ty, &[v]);
    let nv = c.b.emit_res(then_blk, op::I_ADD, c.u32_ty, &[lv, c1]);
    c.b.emit(then_blk, op::STORE, &[v, nv]);
    c.b.terminate_branch(then_blk, merge);
    extra(&mut c, v, entry, then_blk, merge);
    let r = c.b.emit_res(merge, op::LOAD, c.u32_ty, &[v]);
    c.b.emit(merge, op::STORE, &[c.wg, r]);
    c.b.terminate_return(merge);
    (optimized(c.b, &[entry, then_blk, merge], true), v)
}

#[test]
fn diamond_baseline_promotes() {
    let (spv, v) = diamond_module(|_, _, _, _, _| {});
    assert_eq!(count_fn_vars(&spv), 0);
    assert_eq!(stores_to(&spv, v), 0);
    run_spirv_val(&spv);
}

#[test]
fn escaping_vars_are_not_promoted() {
    let (spv, v) = diamond_module(|c, v, entry, _, _| {
        let ac = c.b.emit_res(entry, op::ACCESS_CHAIN, c.fn_ptr, &[v]);
        let al = c.b.emit_res(entry, op::LOAD, c.u32_ty, &[ac]);
        c.b.emit(entry, op::STORE, &[c.wg, al]);
    });
    assert!(stores_to(&spv, v) >= 1, "access chain");

    let (spv, v) = diamond_module(|c, v, entry, _, _| {
        let callee = c.b.const_u32(0xC0FFEE);
        let r = c.b.emit_res(entry, op::FUNCTION_CALL, c.u32_ty, &[callee, v]);
        c.b.emit(entry, op::STORE, &[c.wg, r]);
    });
    assert!(stores_to(&spv, v) >= 1, "call argument");

    let (spv, v) = diamond_module(|c, v, entry, _, _| {
        let pp_ty = c.b.ty_ptr(storage::FUNCTION, c.fn_ptr);
        let pv = c.b.add_local_var(pp_ty);
        c.b.emit(entry, op::STORE, &[pv, v]);
    });
    assert!(stores_to(&spv, v) >= 1, "stored as value");

    let (spv, v) = diamond_module(|c, v, entry, then_blk, merge| {
        let v2 = c.b.add_local_var(c.fn_ptr);
        let c7 = c.b.const_u32(7);
        c.b.emit(entry, op::STORE, &[v2, c7]);
        let sel = c.b.emit_phi(merge, c.fn_ptr);
        c.b.set_phi_operands(merge, sel, &[(v, entry), (v2, then_blk)]);
        let sl = c.b.emit_res(merge, op::LOAD, c.u32_ty, &[sel]);
        c.b.emit(merge, op::STORE, &[c.wg, sl]);
    });
    assert!(stores_to(&spv, v) >= 1, "phi operand");
}

#[test]
fn mismatched_store_type_is_not_promoted() {
    let (spv, v) = diamond_module(|c, v, _, then_blk, _| {
        let neg = c.b.const_i32(-5);
        c.b.emit(then_blk, op::STORE, &[v, neg]);
    });
    assert!(count_fn_vars(&spv) >= 1);
    assert!(stores_to(&spv, v) >= 1);
}

#[test]
fn decorated_var_or_load_is_not_promoted() {
    let (spv, v) = diamond_module(|c, v, _, _, _| {
        c.b.decorate(v, dec::NO_CONTRACTION, &[]);
    });
    assert!(stores_to(&spv, v) >= 1, "decorated var");

    let (spv, v) = diamond_module(|c, v, _, _, merge| {
        let dl = c.b.emit_res(merge, op::LOAD, c.u32_ty, &[v]);
        c.b.decorate(dl, dec::NO_CONTRACTION, &[]);
        c.b.emit(merge, op::STORE, &[c.wg, dl]);
    });
    assert!(stores_to(&spv, v) >= 1, "decorated load");
}

fn fan_in_module(dead_entry_store: bool) -> (SpvBuilder, Vec<u32>, u32) {
    let mut c = ctx();
    let w = c.b.add_local_var(c.fn_ptr);
    let c5 = c.b.const_u32(5);
    let c7 = c.b.const_u32(7);
    let c9 = c.b.const_u32(9);
    let entry = c.b.new_block();
    let mut order = vec![entry];
    let x = c.b.emit_res(entry, op::LOAD, c.u32_ty, &[c.wg]);
    let mut sw = entry;
    if dead_entry_store {
        c.b.emit(entry, op::STORE, &[w, x]);
        let side = c.b.new_block();
        let join = c.b.new_block();
        let cond = c.b.emit_res(entry, op::I_NOT_EQUAL, c.bool_ty, &[x, c5]);
        c.b.terminate_selection(entry, cond, side, join, join);
        c.b.emit(side, op::STORE, &[c.wg, c5]);
        c.b.terminate_branch(side, join);
        c.b.emit(join, op::STORE, &[w, c7]);
        order.extend([side, join]);
        sw = join;
    }
    let merge = c.b.new_block();
    let mut cases = Vec::new();
    let mut case_blocks = Vec::new();
    for k in 0..64u32 {
        let kb = c.b.new_block();
        if k == 0 {
            c.b.emit(kb, op::STORE, &[w, c9]);
        } else {
            cases.push((k, kb));
        }
        c.b.terminate_branch(kb, merge);
        case_blocks.push(kb);
    }
    c.b.terminate_switch(sw, x, case_blocks[0], &cases, merge);
    order.extend(case_blocks);
    order.push(merge);
    let r = c.b.emit_res(merge, op::LOAD, c.u32_ty, &[w]);
    c.b.emit(merge, op::STORE, &[c.wg, r]);
    let exit = emit_counter_loop(&mut c, merge, &mut order);
    c.b.terminate_return(exit);
    (c.b, order, w)
}

#[test]
fn cost_model_rejects_wide_fan_in_but_accepts_loop_var() {
    let (b, order, w) = fan_in_module(false);
    let spv = optimized(b, &order, true);
    assert_eq!(count_fn_vars(&spv), 1);
    assert_eq!(stores_to(&spv, w), 1);
    assert_eq!(phi_incoming_counts(&spv), vec![2]);
    validate_spirv(&spv).expect("self-validate fan-in");
    run_spirv_val(&spv);
}

#[test]
fn dead_cross_block_store_is_removed_from_unpromoted_var() {
    let (b, order, w) = fan_in_module(true);
    let spv = optimized(b, &order, false);
    assert_eq!(stores_to(&spv, w), 3, "escape hatch keeps every store");

    let (b, order, w) = fan_in_module(true);
    let spv = optimized(b, &order, true);
    assert_eq!(count_fn_vars(&spv), 1);
    assert_eq!(stores_to(&spv, w), 2);
    validate_spirv(&spv).expect("self-validate dead store elimination");
    run_spirv_val(&spv);
}

#[test]
fn dead_store_elimination_keeps_loop_carried_stores() {
    let mut c = ctx();
    let w = c.b.add_local_var(c.fn_ptr);
    let c0 = c.b.const_u32(0);
    let c1 = c.b.const_u32(1);
    let c3 = c.b.const_u32(3);
    let c10 = c.b.const_u32(10);
    let entry = c.b.new_block();
    let hdr = c.b.new_block();
    let body = c.b.new_block();
    let cont = c.b.new_block();
    let exit = c.b.new_block();
    c.b.emit(entry, op::STORE, &[w, c0]);
    c.b.terminate_branch(entry, hdr);
    let lv = c.b.emit_res(hdr, op::LOAD, c.u32_ty, &[w]);
    let cond = c.b.emit_res(hdr, op::U_LESS_THAN, c.bool_ty, &[lv, c10]);
    c.b.terminate_loop_branch(hdr, exit, cont, Some((cond, body, exit)), None);
    let next = c.b.emit_res(body, op::I_ADD, c.u32_ty, &[lv, c1]);
    c.b.emit(body, op::STORE, &[w, next]);
    c.b.terminate_branch(body, cont);
    c.b.terminate_branch(cont, hdr);
    c.b.emit(exit, op::STORE, &[c.wg, lv]);
    c.b.emit(exit, op::STORE, &[w, c3]);
    c.b.terminate_return(exit);
    let order = [entry, hdr, body, cont, exit];

    let mut t = OptTables::new(c.b.next_id as usize);
    for id in [c0, c1, c3, c10, lv, next] {
        t.val_ty[id as usize] = c.u32_ty;
    }
    let dom = DomTree::build(&c.b, entry);
    assert!(eliminate_dead_local_stores(&mut c.b, &dom, &order, &mut t));
    assert!(!eliminate_dead_local_stores(&mut c.b, &dom, &order, &mut t));
    let spv = c.b.serialize(&order).0;
    assert_eq!(stores_to(&spv, w), 2);
    validate_spirv(&spv).expect("self-validate loop-carried dse");
    run_spirv_val(&spv);
}

#[test]
fn twenty_thousand_block_if_chain_is_fast_and_bounded() {
    const N: u32 = 10_000;
    let mut c = ctx();
    let acc = c.b.add_local_var(c.fn_ptr);
    let once = c.b.add_local_var(c.fn_ptr);
    let c1 = c.b.const_u32(1);
    let entry = c.b.new_block();
    let x = c.b.emit_res(entry, op::LOAD, c.u32_ty, &[c.wg]);
    c.b.emit(entry, op::STORE, &[acc, x]);
    c.b.emit(entry, op::STORE, &[once, x]);
    let mut order = vec![entry];
    let mut cur = entry;
    for i in 0..N {
        let then_blk = c.b.new_block();
        let merge = c.b.new_block();
        let ci = c.b.const_u32(i + 100);
        let cond = c.b.emit_res(cur, op::I_NOT_EQUAL, c.bool_ty, &[x, ci]);
        c.b.terminate_selection(cur, cond, then_blk, merge, merge);
        let lv = c.b.emit_res(then_blk, op::LOAD, c.u32_ty, &[acc]);
        let nv = c.b.emit_res(then_blk, op::I_ADD, c.u32_ty, &[lv, c1]);
        c.b.emit(then_blk, op::STORE, &[acc, nv]);
        if i == N / 2 {
            c.b.emit(then_blk, op::STORE, &[once, ci]);
        }
        c.b.terminate_branch(then_blk, merge);
        order.extend([then_blk, merge]);
        cur = merge;
    }
    let ra = c.b.emit_res(cur, op::LOAD, c.u32_ty, &[acc]);
    let ro = c.b.emit_res(cur, op::LOAD, c.u32_ty, &[once]);
    let sum = c.b.emit_res(cur, op::I_ADD, c.u32_ty, &[ra, ro]);
    c.b.emit(cur, op::STORE, &[c.wg, sum]);
    c.b.terminate_return(cur);
    assert!(order.len() > 20_000);

    let b = c.b;
    // dom_gvn::walk recurses once per dominator-tree level, so a 10k-deep chain needs a big stack.
    let (spv, dt) = std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(move || {
            let t0 = std::time::Instant::now();
            let spv = optimized(b, &order, true);
            (spv, t0.elapsed())
        })
        .expect("spawn big-stack thread")
        .join()
        .expect("optimize 20k-block chain");
    assert_eq!(count_fn_vars(&spv), 0);
    assert_eq!(count_op(&spv, op::PHI), N as usize + 1);
    assert!(dt.as_secs() < 30, "optimize took {dt:?}");
    run_spirv_val(&spv);
}

#[test]
fn parse_ssa_flag_table() {
    assert!(parse_ssa_flag(None));
    for (s, want) in [
        ("", true),
        ("1", true),
        ("0", false),
        (" 0 ", false),
        ("off", false),
        ("OFF", false),
        ("false", false),
        ("no", false),
        ("yes", true),
        ("true", true),
    ] {
        assert_eq!(parse_ssa_flag(Some(OsStr::new(s))), want, "{s:?}");
    }
}

#[test]
fn default_optimize_promotes_without_env() {
    let env = std::env::var_os("LARP_SHADER_OPT_SSA");
    assert_eq!(opt_ssa_enabled(), parse_ssa_flag(env.as_deref()));
    if env.is_some() || std::env::var_os("LARP_SHADER_OPT").is_some_and(|v| v == "0") {
        return;
    }
    let (b, order) = counter_loop_module();
    let (spv, _) = b.finish(&order);
    assert_eq!(count_fn_vars(&spv), 0);
    assert_eq!(count_op(&spv, op::PHI), 1);
    run_spirv_val(&spv);
}
