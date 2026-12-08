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

    fn result_tys(spv: &[u32], target: u16) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            if (spv[i] & 0xffff) as u16 == target && wc >= 3 {
                out.push(spv[i + 1]);
            }
            i += wc;
        }
        out
    }

    fn find_inst(spv: &[u32], target: u16, pred: impl Fn(&[u32]) -> bool) -> Option<Vec<u32>> {
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            if (spv[i] & 0xffff) as u16 == target && pred(&spv[i..i + wc]) {
                return Some(spv[i..i + wc].to_vec());
            }
            i += wc;
        }
        None
    }

    struct RetypeFixture {
        b: SpvBuilder,
        u32_ty: u32,
        f32_ty: u32,
        bool_ty: u32,
        addr: u32,
        size: u32,
        zero_va: u32,
        sink_va: u32,
    }

    fn retype_fixture() -> RetypeFixture {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let bool_ty = b.ty_bool();
        let addr = b.const_u64(0x1000);
        let size = b.const_u32(256);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);
        RetypeFixture {
            b,
            u32_ty,
            f32_ty,
            bool_ty,
            addr,
            size,
            zero_va,
            sink_va,
        }
    }

    impl RetypeFixture {
        fn load_f32(&mut self, blk: u32, byte_off: u32) -> (u32, u32) {
            let off = self.b.const_u32(byte_off);
            let raw =
                self.b.call_bda_load_u32(blk, self.addr, self.size, off, self.zero_va, true);
            let f = self.b.emit_res(blk, op::CONVERT_U_TO_F, self.f32_ty, &[raw]);
            (raw, f)
        }

        fn store_f32(&mut self, blk: u32, v: u32, byte_off: u32) {
            let off = self.b.const_u32(byte_off);
            let u = self.b.emit_res(blk, op::CONVERT_F_TO_U, self.u32_ty, &[v]);
            self.b.call_bda_store_u32(blk, self.addr, self.size, off, u, self.sink_va);
        }

        fn store_u32(&mut self, blk: u32, v: u32, byte_off: u32) {
            let off = self.b.const_u32(byte_off);
            self.b.call_bda_store_u32(blk, self.addr, self.size, off, v, self.sink_va);
        }
    }

    #[test]
    fn retypes_bitcast_phi_with_neg_zero_const_to_f32() {
        let mut fx = retype_fixture();
        let (u32_ty, f32_ty, bool_ty) = (fx.u32_ty, fx.f32_ty, fx.bool_ty);
        let entry = fx.b.new_block();
        let then_blk = fx.b.new_block();
        let merge = fx.b.new_block();
        let c0 = fx.b.const_u32(0);
        let neg0 = fx.b.const_u32(0x8000_0000);
        let (raw, xf) = fx.load_f32(entry, 0);
        let xu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[xf]);
        let cond = fx.b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[raw, c0]);
        fx.b.terminate_selection(entry, cond, then_blk, merge, merge);
        fx.b.terminate_branch(then_blk, merge);
        let phi = fx.b.emit_phi(merge, u32_ty);
        fx.b.set_phi_operands(merge, phi, &[(xu, entry), (neg0, then_blk)]);
        let pf = fx.b.emit_res(merge, op::BITCAST, f32_ty, &[phi]);
        let sum = fx.b.emit_res(merge, op::F_ADD, f32_ty, &[pf, xf]);
        fx.store_f32(merge, sum, 0);
        fx.b.terminate_return(merge);

        let (spv, _) = fx.b.finish(&[entry, then_blk, merge]);
        assert_eq!(count_op(&spv, op::BITCAST), 0);
        assert_eq!(result_tys(&spv, op::PHI), vec![f32_ty]);
        let neg0_f32 = |w: &[u32]| w.len() == 4 && w[1] == f32_ty && w[3] == 0x8000_0000;
        assert!(find_inst(&spv, op::CONSTANT, neg0_f32).is_some());
        validate_spirv(&spv).expect("self-validate retyped phi spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn retypes_loop_phi_and_select_cycle_to_f32() {
        let mut fx = retype_fixture();
        let (u32_ty, f32_ty, bool_ty) = (fx.u32_ty, fx.f32_ty, fx.bool_ty);
        let entry = fx.b.new_block();
        let hdr = fx.b.new_block();
        let body = fx.b.new_block();
        let cont = fx.b.new_block();
        let exit = fx.b.new_block();
        let c0 = fx.b.const_u32(0);
        let c1 = fx.b.const_u32(1);
        let c10 = fx.b.const_u32(10);
        let (_, xf) = fx.load_f32(entry, 0);
        let (_, yf) = fx.load_f32(entry, 4);
        let xu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[xf]);
        let yu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[yf]);
        fx.b.terminate_branch(entry, hdr);

        let i_phi = fx.b.emit_phi(hdr, u32_ty);
        let acc = fx.b.emit_phi(hdr, u32_ty);
        let lp_cond = fx.b.emit_res(hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c10]);
        fx.b.terminate_loop_branch(hdr, exit, cont, Some((lp_cond, body, exit)), None);

        let bit = fx.b.emit_res(body, op::BITWISE_AND, u32_ty, &[i_phi, c1]);
        let odd = fx.b.emit_res(body, op::I_NOT_EQUAL, bool_ty, &[bit, c0]);
        let sel = fx.b.emit_res(body, op::SELECT, u32_ty, &[odd, acc, yu]);
        fx.b.terminate_branch(body, cont);

        let i_next = fx.b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        fx.b.terminate_branch(cont, hdr);
        fx.b.set_phi_operands(hdr, i_phi, &[(c0, entry), (i_next, cont)]);
        fx.b.set_phi_operands(hdr, acc, &[(xu, entry), (sel, cont)]);

        let af = fx.b.emit_res(exit, op::BITCAST, f32_ty, &[acc]);
        fx.store_f32(exit, af, 0);
        fx.b.terminate_return(exit);

        let (spv, _) = fx.b.finish(&[entry, hdr, body, cont, exit]);
        assert_eq!(count_op(&spv, op::BITCAST), 0);
        let mut phi_tys = result_tys(&spv, op::PHI);
        phi_tys.sort_unstable();
        let mut want = vec![u32_ty, f32_ty];
        want.sort_unstable();
        assert_eq!(phi_tys, want);
        assert_eq!(result_tys(&spv, op::SELECT).iter().filter(|&&t| t == f32_ty).count(), 1);
        validate_spirv(&spv).expect("self-validate retyped loop spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn keeps_u32_phi_with_integer_use() {
        let mut fx = retype_fixture();
        let (u32_ty, f32_ty, bool_ty) = (fx.u32_ty, fx.f32_ty, fx.bool_ty);
        let entry = fx.b.new_block();
        let then_blk = fx.b.new_block();
        let merge = fx.b.new_block();
        let c0 = fx.b.const_u32(0);
        let c1 = fx.b.const_u32(1);
        let (raw, xf) = fx.load_f32(entry, 0);
        let xu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[xf]);
        let cond = fx.b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[raw, c0]);
        fx.b.terminate_selection(entry, cond, then_blk, merge, merge);
        fx.b.terminate_branch(then_blk, merge);
        let phi = fx.b.emit_phi(merge, u32_ty);
        fx.b.set_phi_operands(merge, phi, &[(xu, entry), (c1, then_blk)]);
        let pf = fx.b.emit_res(merge, op::BITCAST, f32_ty, &[phi]);
        fx.store_f32(merge, pf, 0);
        let inc = fx.b.emit_res(merge, op::I_ADD, u32_ty, &[phi, c1]);
        fx.store_u32(merge, inc, 4);
        fx.b.terminate_return(merge);

        let (spv, _) = fx.b.finish(&[entry, then_blk, merge]);
        assert_eq!(result_tys(&spv, op::PHI), vec![u32_ty]);
        assert_eq!(count_op(&spv, op::BITCAST), 2);
        validate_spirv(&spv).expect("self-validate kept phi spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn keeps_u32_phi_with_integer_input() {
        let mut fx = retype_fixture();
        let (u32_ty, f32_ty, bool_ty) = (fx.u32_ty, fx.f32_ty, fx.bool_ty);
        let entry = fx.b.new_block();
        let then_blk = fx.b.new_block();
        let merge = fx.b.new_block();
        let c0 = fx.b.const_u32(0);
        let c1 = fx.b.const_u32(1);
        let (raw, xf) = fx.load_f32(entry, 0);
        let xu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[xf]);
        let cond = fx.b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[raw, c0]);
        fx.b.terminate_selection(entry, cond, then_blk, merge, merge);
        let inc = fx.b.emit_res(then_blk, op::I_ADD, u32_ty, &[raw, c1]);
        fx.b.terminate_branch(then_blk, merge);
        let phi = fx.b.emit_phi(merge, u32_ty);
        fx.b.set_phi_operands(merge, phi, &[(xu, entry), (inc, then_blk)]);
        let pf = fx.b.emit_res(merge, op::BITCAST, f32_ty, &[phi]);
        fx.store_f32(merge, pf, 0);
        fx.b.terminate_return(merge);

        let (spv, _) = fx.b.finish(&[entry, then_blk, merge]);
        assert_eq!(result_tys(&spv, op::PHI), vec![u32_ty]);
        assert_eq!(count_op(&spv, op::BITCAST), 2);
        validate_spirv(&spv).expect("self-validate kept phi input spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn retypes_bitcast_select_and_keeps_bool_condition() {
        let mut fx = retype_fixture();
        let (u32_ty, f32_ty, bool_ty) = (fx.u32_ty, fx.f32_ty, fx.bool_ty);
        let entry = fx.b.new_block();
        let c0 = fx.b.const_u32(0);
        let (raw, xf) = fx.load_f32(entry, 0);
        let (_, yf) = fx.load_f32(entry, 4);
        let xu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[xf]);
        let yu = fx.b.emit_res(entry, op::BITCAST, u32_ty, &[yf]);
        let cond = fx.b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[raw, c0]);
        let sel = fx.b.emit_res(entry, op::SELECT, u32_ty, &[cond, xu, yu]);
        let sf = fx.b.emit_res(entry, op::BITCAST, f32_ty, &[sel]);
        let sum = fx.b.emit_res(entry, op::F_ADD, f32_ty, &[sf, yf]);
        fx.store_f32(entry, sum, 0);
        fx.b.terminate_return(entry);

        let (spv, _) = fx.b.finish(&[entry]);
        assert_eq!(count_op(&spv, op::BITCAST), 0);
        let sel_inst =
            find_inst(&spv, op::SELECT, |w| w.len() == 6 && w[3] == cond).expect("select kept");
        assert_eq!(sel_inst[1], f32_ty);
        assert_eq!(sel_inst[3], cond);
        assert_eq!(&sel_inst[4..], &[xf, yf]);
        validate_spirv(&spv).expect("self-validate retyped select spirv");
        run_spirv_val(&spv);
    }
