use super::*;

    #[test]
    fn folds_bitcasts_identities_trivial_phis_and_local_stores() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let bool_ty = b.ty_bool();
        let v2u = b.ty_vec(ScalarTy::U32, 2);
        let ptr_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);

        let entry = b.new_block();
        let b1 = b.new_block();
        let merge = b.new_block();

        let v_live = b.add_local_var(ptr_u32);
        let v_dead = b.add_local_var(ptr_u32);
        let c0 = b.const_u32(0);
        let c7 = b.const_u32(7);
        let c_true = b.const_bool(true);

        let f = b.emit_res(entry, op::BITCAST, f32_ty, &[c7]);
        let u = b.emit_res(entry, op::BITCAST, u32_ty, &[f]);
        let add0 = b.emit_res(entry, op::I_ADD, u32_ty, &[u, c0]);
        let or0 = b.emit_res(entry, op::BITWISE_OR, u32_ty, &[add0, c0]);
        let sel = b.emit_res(entry, op::SELECT, u32_ty, &[c_true, or0, c0]);
        let vec = b.emit_res(entry, op::COMPOSITE_CONSTRUCT, v2u, &[sel, c0]);
        let ext = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[vec, 0]);
        let n1 = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[c_true]);
        let n2 = b.emit_res(entry, op::LOGICAL_NOT, bool_ty, &[n1]);
        b.emit(entry, op::STORE, &[v_live, c0]);
        b.emit(entry, op::STORE, &[v_live, ext]);
        let ld = b.emit_res(entry, op::LOAD, u32_ty, &[v_live]);
        b.emit(entry, op::STORE, &[v_dead, ld]);
        b.terminate_selection(entry, n2, b1, merge, merge);

        b.terminate_branch(b1, merge);
        let phi = b.emit_phi(merge, u32_ty);
        b.set_phi_operands(merge, phi, &[(ld, entry), (c7, b1)]);
        let _dead_sum = b.emit_res(merge, op::I_ADD, u32_ty, &[phi, c7]);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, b1, merge]);
        assert_eq!(count_op(&spv, op::BITCAST), 0);
        assert_eq!(count_op(&spv, op::I_ADD), 0);
        assert_eq!(count_op(&spv, op::BITWISE_OR), 0);
        assert_eq!(count_op(&spv, op::SELECT), 0);
        assert_eq!(count_op(&spv, op::COMPOSITE_CONSTRUCT), 0);
        assert_eq!(count_op(&spv, op::COMPOSITE_EXTRACT), 0);
        assert_eq!(count_op(&spv, op::LOGICAL_NOT), 0);
        assert_eq!(count_op(&spv, op::PHI), 0);
        assert_eq!(count_op(&spv, op::LOAD), 0);
        assert_eq!(count_op(&spv, op::STORE), 0);
        assert_eq!(count_op(&spv, op::VARIABLE), 0);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 0);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 0);
        validate_spirv(&spv).expect("self-validate optimized spirv");
    }

    #[test]
    fn folds_const_arithmetic_and_prunes_dead_branch_subtree() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let entry = b.new_block();
        let dead_arm = b.new_block();
        let live_arm = b.new_block();
        let merge = b.new_block();

        let c327680 = b.const_u32(327680);
        let c16 = b.const_u32(16);
        let c32 = b.const_u32(32);
        let sh = b.emit_res(entry, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[c327680, c16]);
        let ge = b.emit_res(entry, op::U_GREATER_THAN_EQUAL, bool_ty, &[sh, c32]);
        b.terminate_selection(entry, ge, dead_arm, live_arm, merge);

        let _dead_x = b.emit_res(dead_arm, op::I_ADD, u32_ty, &[c16, c32]);
        b.terminate_branch(dead_arm, merge);
        b.terminate_branch(live_arm, merge);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, dead_arm, live_arm, merge]);
        assert_eq!(count_op(&spv, op::SHIFT_RIGHT_LOGICAL), 0);
        assert_eq!(count_op(&spv, op::U_GREATER_THAN_EQUAL), 0);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 0);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 0);
        assert_eq!(count_op(&spv, op::LABEL), 1);
        validate_spirv(&spv).expect("self-validate const-branch pruned spirv");
    }

    #[test]
    fn branchless_bda_helpers_and_ro_cse_preserve_rw() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let entry = b.new_block();

        let addr = b.const_u64(0x1000);
        let size = b.const_u32(256);
        let off = b.const_u32(16);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);

        let ro1 = b.call_bda_load_u32(entry, addr, size, off, zero_va, true);
        let ro2 = b.call_bda_load_u32(entry, addr, size, off, zero_va, true);
        let rw1 = b.call_bda_load_u32(entry, addr, size, off, zero_va, false);
        let rw2 = b.call_bda_load_u32(entry, addr, size, off, zero_va, false);
        let sum_ro = b.emit_res(entry, op::I_ADD, u32_ty, &[ro1, ro2]);
        let sum_rw = b.emit_res(entry, op::I_ADD, u32_ty, &[rw1, rw2]);
        let total = b.emit_res(entry, op::I_ADD, u32_ty, &[sum_ro, sum_rw]);
        b.call_bda_store_u32(entry, addr, size, off, total, sink_va);
        b.terminate_return(entry);

        let (spv, _) = b.finish(&[entry]);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 0);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 0);
        assert_eq!(count_op(&spv, op::FUNCTION_CALL), 4);
        validate_spirv(&spv).expect("self-validate branchless bda spirv");
    }

    #[test]
    fn domtree_facts_and_single_store_var_forwarding() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let ptr_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);
        let entry = b.new_block();
        let then_blk = b.new_block();
        let inner_t = b.new_block();
        let inner_f = b.new_block();
        let inner_m = b.new_block();
        let merge = b.new_block();

        let addr = b.const_u64(0x1000);
        let size = b.const_u32(256);
        let off = b.const_u32(0);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);
        let x = b.call_bda_load_u32(entry, addr, size, off, zero_va, true);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let cond = b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[x, c0]);

        let v = b.add_local_var(ptr_u32);
        b.emit(entry, op::STORE, &[v, x]);
        b.terminate_selection(entry, cond, then_blk, merge, merge);

        let sel = b.emit_res(then_blk, op::SELECT, u32_ty, &[cond, c1, c2]);
        let ld = b.emit_res(then_blk, op::LOAD, u32_ty, &[v]);
        let sum = b.emit_res(then_blk, op::I_ADD, u32_ty, &[sel, ld]);
        b.terminate_selection(then_blk, cond, inner_t, inner_f, inner_m);

        b.call_bda_store_u32(inner_t, addr, size, off, sum, sink_va);
        b.terminate_branch(inner_t, inner_m);
        b.terminate_branch(inner_f, inner_m);
        b.terminate_branch(inner_m, merge);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, then_blk, inner_t, inner_f, inner_m, merge]);
        assert_eq!(count_op(&spv, op::VARIABLE), 0);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 1);
        assert_eq!(count_op(&spv, op::BRANCH_CONDITIONAL), 1);
        validate_spirv(&spv).expect("self-validate domtree facts spirv");
    }
