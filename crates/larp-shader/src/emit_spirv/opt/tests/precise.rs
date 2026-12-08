use super::*;

    fn no_contraction_targets(spv: &[u32]) -> std::collections::HashSet<u32> {
        let mut out = std::collections::HashSet::new();
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::DECORATE && wc >= 3 && spv[i + 2] == dec::NO_CONTRACTION {
                out.insert(spv[i + 1]);
            }
            i += wc;
        }
        out
    }

    fn fmul_ids(spv: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::F_MUL && wc >= 5 {
                out.push(spv[i + 2]);
            }
            i += wc;
        }
        out
    }

    struct PreciseFixture {
        spv: Vec<u32>,
        mul_a: u32,
        mul_b: u32,
    }

    fn build_straight_line(a_precise: bool, b_precise: bool) -> PreciseFixture {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let f32_ty = b.ty_f32();
        let wg_ptr = b.ty_ptr(storage::WORKGROUP, f32_ty);
        let wg_x = b.add_global_var(wg_ptr, storage::WORKGROUP);
        let wg_y = b.add_global_var(wg_ptr, storage::WORKGROUP);
        let wg_out = b.add_global_var(wg_ptr, storage::WORKGROUP);
        let entry = b.new_block();
        let x = b.emit_res(entry, op::LOAD, f32_ty, &[wg_x]);
        let y = b.emit_res(entry, op::LOAD, f32_ty, &[wg_y]);
        let mul_a = b.emit_res(entry, op::F_MUL, f32_ty, &[x, y]);
        if a_precise {
            b.decorate(mul_a, dec::NO_CONTRACTION, &[]);
        }
        let mul_b = b.emit_res(entry, op::F_MUL, f32_ty, &[x, y]);
        if b_precise {
            b.decorate(mul_b, dec::NO_CONTRACTION, &[]);
        }
        let sum = b.emit_res(entry, op::F_ADD, f32_ty, &[mul_a, mul_b]);
        b.emit(entry, op::STORE, &[wg_out, sum]);
        b.terminate_return(entry);
        let (spv, _) = b.finish(&[entry]);
        PreciseFixture {
            spv,
            mul_a,
            mul_b,
        }
    }

    #[test]
    fn gvn_keeps_no_contraction_mul_distinct_from_dominating_plain_mul() {
        let f = build_straight_line(false, true);
        let muls = fmul_ids(&f.spv);
        assert_eq!(muls.len(), 2, "plain and precise FMul must not be merged");
        let precise = no_contraction_targets(&f.spv);
        assert_eq!(precise.len(), 1, "NoContraction decoration must survive");
        assert!(precise.contains(&f.mul_b));
        assert!(!precise.contains(&f.mul_a));
        assert_eq!(count_op(&f.spv, op::F_MUL), 2);
        validate_spirv(&f.spv).expect("self-validate precise spirv");
        run_spirv_val(&f.spv);
    }

    #[test]
    fn gvn_keeps_plain_mul_distinct_from_dominating_no_contraction_mul() {
        let f = build_straight_line(true, false);
        let muls = fmul_ids(&f.spv);
        assert_eq!(muls.len(), 2, "precise and plain FMul must not be merged");
        let precise = no_contraction_targets(&f.spv);
        assert_eq!(precise.len(), 1, "NoContraction decoration must survive");
        assert!(precise.contains(&f.mul_a));
        assert!(!precise.contains(&f.mul_b));
        validate_spirv(&f.spv).expect("self-validate precise spirv");
        run_spirv_val(&f.spv);
    }

    #[test]
    fn gvn_merges_two_no_contraction_muls_and_keeps_decoration() {
        let f = build_straight_line(true, true);
        let muls = fmul_ids(&f.spv);
        assert_eq!(muls.len(), 1, "identical precise FMuls must merge");
        assert_eq!(muls[0], f.mul_a, "dominating id survives");
        let precise = no_contraction_targets(&f.spv);
        assert!(precise.contains(&f.mul_a), "survivor keeps NoContraction");
        assert!(
            !precise.contains(&f.mul_b),
            "decoration of the removed id must not dangle"
        );
        validate_spirv(&f.spv).expect("self-validate precise spirv");
        run_spirv_val(&f.spv);
    }

    #[test]
    fn licm_hoists_no_contraction_mul_feeding_invariant_bda_load() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let bool_ty = b.ty_bool();
        let wg_f_ptr = b.ty_ptr(storage::WORKGROUP, f32_ty);
        let wg_u_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg_x = b.add_global_var(wg_f_ptr, storage::WORKGROUP);
        let wg_y = b.add_global_var(wg_f_ptr, storage::WORKGROUP);
        let wg_out = b.add_global_var(wg_u_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let pre = b.new_block();
        let hdr = b.new_block();
        let body = b.new_block();
        let cont = b.new_block();
        let exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c8 = b.const_u32(8);
        let t_addr = b.const_u64(0x1000);
        let t_size = b.const_u32(256);
        let zero_va = b.const_u64(0x2000);

        let x = b.emit_res(entry, op::LOAD, f32_ty, &[wg_x]);
        let y = b.emit_res(entry, op::LOAD, f32_ty, &[wg_y]);
        b.terminate_branch(entry, pre);
        b.terminate_branch(pre, hdr);

        let i_phi = b.emit_phi(hdr, u32_ty);
        let acc_phi = b.emit_phi(hdr, u32_ty);
        b.terminate_loop_branch(hdr, exit, cont, None, Some(body));

        let inv_mul = b.emit_res(body, op::F_MUL, f32_ty, &[x, y]);
        b.decorate(inv_mul, dec::NO_CONTRACTION, &[]);
        let inv_off = b.emit_res(body, op::BITCAST, u32_ty, &[inv_mul]);
        let inv_ld = b.call_bda_load_u32(body, t_addr, t_size, inv_off, zero_va, true);
        let acc_next = b.emit_res(body, op::I_ADD, u32_ty, &[acc_phi, inv_ld]);
        b.terminate_branch(body, cont);

        let i_next = b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        let lp_cond = b.emit_res(cont, op::U_LESS_THAN, bool_ty, &[i_next, c8]);
        b.terminate_cond_branch(cont, lp_cond, hdr, exit);
        b.set_phi_operands(hdr, i_phi, &[(c0, pre), (i_next, cont)]);
        b.set_phi_operands(hdr, acc_phi, &[(c0, pre), (acc_next, cont)]);

        b.emit(exit, op::STORE, &[wg_out, acc_next]);
        b.terminate_return(exit);

        let (spv, _) = b.finish(&[entry, pre, hdr, body, cont, exit]);
        let blk_ops = main_block_ops(&spv);
        let count_in = |blk: u32, target: u16| {
            blk_ops
                .get(&blk)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == target).count())
        };
        assert_eq!(count_in(body, op::F_MUL), 0, "precise FMul must leave the loop body");
        assert_eq!(count_in(body, op::FUNCTION_CALL), 0, "invariant BDA load must leave the loop body");
        assert_eq!(
            count_in(entry, op::F_MUL) + count_in(pre, op::F_MUL),
            1,
            "precise FMul must land in the preheader"
        );
        assert_eq!(fmul_ids(&spv), vec![inv_mul], "hoisting keeps the result id");
        assert!(
            no_contraction_targets(&spv).contains(&inv_mul),
            "hoisted FMul keeps NoContraction"
        );
        validate_spirv(&spv).expect("self-validate precise licm spirv");
        run_spirv_val(&spv);
    }
