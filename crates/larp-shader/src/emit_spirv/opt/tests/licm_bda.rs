use super::*;

    #[test]
    fn b5_licm_hoists_invariant_checked_bda_table_loads_to_preheader() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg_out = b.add_global_var(wg_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let pre = b.new_block();
        let hdr = b.new_block();
        let body = b.new_block();
        let cont = b.new_block();
        let exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c5 = b.const_u32(5);
        let c8 = b.const_u32(8);
        let t_addr = b.const_u64(0x1000);
        let t_size = b.const_u32(256);
        let zero_va = b.const_u64(0x2000);

        let desc_raw = b.emit_res(entry, op::LOAD, u32_ty, &[wg_out]);
        b.terminate_branch(entry, pre);
        b.terminate_branch(pre, hdr);

        let i_phi = b.emit_phi(hdr, u32_ty);
        let acc_phi = b.emit_phi(hdr, u32_ty);
        let lp_cond = b.emit_res(hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c8]);
        b.terminate_loop_branch(hdr, exit, cont, Some((lp_cond, body, exit)), None);

        let idx = b.emit_res(body, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[desc_raw, c5]);
        let byte_inv = b.emit_res(body, op::SHIFT_LEFT_LOGICAL, u32_ty, &[idx, c2]);
        let inv_ld = b.call_bda_load_u32(body, t_addr, t_size, byte_inv, zero_va, true);
        let byte_var = b.emit_res(body, op::SHIFT_LEFT_LOGICAL, u32_ty, &[i_phi, c2]);
        let var_ld = b.call_bda_load_u32(body, t_addr, t_size, byte_var, zero_va, true);
        let s1 = b.emit_res(body, op::I_ADD, u32_ty, &[inv_ld, var_ld]);
        let acc_next = b.emit_res(body, op::I_ADD, u32_ty, &[acc_phi, s1]);
        b.terminate_branch(body, cont);

        let i_next = b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        b.terminate_branch(cont, hdr);
        b.set_phi_operands(hdr, i_phi, &[(c0, pre), (i_next, cont)]);
        b.set_phi_operands(hdr, acc_phi, &[(c0, pre), (acc_next, cont)]);

        b.emit(exit, op::STORE, &[wg_out, acc_phi]);
        b.terminate_return(exit);

        let (spv, _) = b.finish(&[entry, pre, hdr, body, cont, exit]);
        let blk_ops = main_block_ops(&spv);
        let pre_calls = blk_ops
            .get(&entry)
            .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count())
            + blk_ops
                .get(&pre)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
        let body_calls = blk_ops
            .get(&body)
            .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
        assert_eq!(pre_calls, 1, "invariant checked BDA table load must hoist to preheader");
        assert_eq!(body_calls, 1, "loop-variant checked BDA load must remain in loop body");
        assert_eq!(count_op(&spv, op::FUNCTION_CALL), 2);
        validate_spirv(&spv).expect("self-validate licm spirv");
        run_spirv_val(&spv);

        let mut b2 = SpvBuilder::new(5);
        b2.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b2.ty_u32();
        let bool_ty = b2.ty_bool();
        let wg_ptr = b2.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg2 = b2.add_global_var(wg_ptr, storage::WORKGROUP);
        let e2 = b2.new_block();
        let h2 = b2.new_block();
        let bd2 = b2.new_block();
        let ct2 = b2.new_block();
        let ex2 = b2.new_block();
        let aft2 = b2.new_block();
        let z0 = b2.const_u32(0);
        let z1 = b2.const_u32(1);
        let z2 = b2.const_u32(2);
        let z4 = b2.const_u32(4);
        let a2 = b2.const_u64(0x1000);
        let sz2 = b2.const_u32(64);
        let zv2 = b2.const_u64(0x2000);
        let raw2 = b2.emit_res(e2, op::LOAD, u32_ty, &[wg2]);
        let enter_c = b2.emit_res(e2, op::I_NOT_EQUAL, bool_ty, &[raw2, z0]);
        b2.terminate_selection(e2, enter_c, h2, aft2, aft2);
        let ip2 = b2.emit_phi(h2, u32_ty);
        let ap2 = b2.emit_phi(h2, u32_ty);
        let lc2 = b2.emit_res(h2, op::U_LESS_THAN, bool_ty, &[ip2, z4]);
        b2.terminate_loop_branch(h2, ex2, ct2, Some((lc2, bd2, ex2)), None);
        let b2_off = b2.emit_res(bd2, op::SHIFT_LEFT_LOGICAL, u32_ty, &[raw2, z2]);
        let ld2 = b2.call_bda_load_u32(bd2, a2, sz2, b2_off, zv2, true);
        let an2 = b2.emit_res(bd2, op::I_ADD, u32_ty, &[ap2, ld2]);
        b2.terminate_branch(bd2, ct2);
        let in2 = b2.emit_res(ct2, op::I_ADD, u32_ty, &[ip2, z1]);
        b2.terminate_branch(ct2, h2);
        b2.set_phi_operands(h2, ip2, &[(z0, e2), (in2, ct2)]);
        b2.set_phi_operands(h2, ap2, &[(z0, e2), (an2, ct2)]);
        b2.emit(ex2, op::STORE, &[wg2, ap2]);
        b2.terminate_branch(ex2, aft2);
        b2.terminate_return(aft2);
        let (spv2, _) = b2.finish(&[e2, h2, bd2, ct2, ex2, aft2]);
        let ops2 = main_block_ops(&spv2);
        assert_eq!(
            ops2.get(&bd2)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count()),
            0,
            "conditional-entry loop must split a dedicated preheader and hoist checked BDA load"
        );
        assert_eq!(count_op(&spv2, op::FUNCTION_CALL), 1);
        validate_spirv(&spv2).expect("self-validate split-preheader licm spirv");
        run_spirv_val(&spv2);
    }

    #[test]
    fn b5_licm_refuses_subgroup_mutable_bda_and_aliased_or_conditional_ssbo_loads() {
        let mut b = SpvBuilder::new(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        b.require_cap(cap::GROUP_NON_UNIFORM);
        b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let sg_scope = b.const_u32(super::super::super::types::scope::SUBGROUP);

        let rt_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let sb_blk = b.ty(TypeKey::Struct {
            fields: vec![rt_u32],
            block: true,
            offsets: vec![0],
        });
        let sb_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_blk);
        let sb_u32_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let rw_sb = b.add_global_var(sb_ptr, storage::STORAGE_BUFFER);
        b.decorate(rw_sb, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(rw_sb, dec::BINDING, &[0]);
        let ro_sb = b.add_global_var(sb_ptr, storage::STORAGE_BUFFER);
        b.decorate(ro_sb, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(ro_sb, dec::BINDING, &[1]);
        b.decorate(ro_sb, dec::NON_WRITABLE, &[]);

        let entry = b.new_block();
        let hdr = b.new_block();
        let body = b.new_block();
        let cond_blk = b.new_block();
        let cond_merge = b.new_block();
        let cont = b.new_block();
        let exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c4 = b.const_u32(4);
        let addr = b.const_u64(0x1000);
        let size = b.const_u32(64);
        let zero_va = b.const_u64(0x2000);
        let sink_va = b.const_u64(0x3000);

        let rw_el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[rw_sb, c0, c0]);
        let ro_el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[ro_sb, c0, c0]);
        let seed = b.emit_res(entry, op::LOAD, u32_ty, &[rw_el]);
        b.terminate_branch(entry, hdr);

        let i_phi = b.emit_phi(hdr, u32_ty);
        let acc_phi = b.emit_phi(hdr, u32_ty);
        let lp_cond = b.emit_res(hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c4]);
        b.terminate_loop_branch(hdr, exit, cont, Some((lp_cond, body, exit)), None);

        let sg_val = b.emit_res(
            body,
            op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
            u32_ty,
            &[sg_scope, seed],
        );
        let rw_bda = b.call_bda_load_u32(body, addr, size, c0, zero_va, false);
        let aliased_ld = b.emit_res(body, op::LOAD, u32_ty, &[rw_el]);
        let sum0 = b.emit_res(body, op::I_ADD, u32_ty, &[sg_val, rw_bda]);
        let sum1 = b.emit_res(body, op::I_ADD, u32_ty, &[sum0, aliased_ld]);
        b.emit(body, op::STORE, &[rw_el, sum1]);
        b.call_bda_store_u32(body, addr, size, c0, sum1, sink_va);
        let take_if = b.emit_res(body, op::I_NOT_EQUAL, bool_ty, &[i_phi, c0]);
        b.terminate_selection(body, take_if, cond_blk, cond_merge, cond_merge);

        let cond_ro_ld = b.emit_res(cond_blk, op::LOAD, u32_ty, &[ro_el]);
        b.terminate_branch(cond_blk, cond_merge);

        let picked = b.emit_phi(cond_merge, u32_ty);
        b.set_phi_operands(cond_merge, picked, &[(cond_ro_ld, cond_blk), (c0, body)]);
        let acc_next = b.emit_res(cond_merge, op::I_ADD, u32_ty, &[acc_phi, picked]);
        b.terminate_branch(cond_merge, cont);

        let i_next = b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        b.terminate_branch(cont, hdr);
        b.set_phi_operands(hdr, i_phi, &[(c0, entry), (i_next, cont)]);
        b.set_phi_operands(hdr, acc_phi, &[(c0, entry), (acc_next, cont)]);

        b.emit(exit, op::STORE, &[rw_el, acc_phi]);
        b.terminate_return(exit);

        let (spv, _) = b.finish(&[entry, hdr, body, cond_blk, cond_merge, cont, exit]);
        let blk_ops = main_block_ops(&spv);
        let entry_ops = blk_ops.get(&entry).expect("entry block");
        assert!(
            !entry_ops.contains(&op::GROUP_NON_UNIFORM_BROADCAST_FIRST),
            "subgroup op must NEVER be hoisted out of loop"
        );
        assert!(
            !entry_ops.contains(&op::FUNCTION_CALL),
            "mutable RW BDA load must NEVER be hoisted out of loop"
        );
        assert_eq!(
            entry_ops.iter().filter(|&&o| o == op::LOAD).count(),
            1,
            "only entry's original seed load may be in entry (neither aliased nor conditional SSBO load hoisted)"
        );
        let body_ops = blk_ops.get(&body).expect("body block");
        assert!(body_ops.contains(&op::GROUP_NON_UNIFORM_BROADCAST_FIRST));
        assert!(body_ops.contains(&op::LOAD));
        assert_eq!(
            body_ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count(),
            2
        );
        let cond_ops = blk_ops.get(&cond_blk).expect("cond block");
        assert!(cond_ops.contains(&op::LOAD));
        validate_spirv(&spv).expect("self-validate licm negative guards spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn b6_bda_dwordxn_helpers_single_range_check_partial_oob_and_cse() {
        for count in [2u32, 3, 4] {
            let mut b = SpvBuilder::new(5);
            b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
            let u32_ty = b.ty_u32();
            let vec_ty = b.ty_vec(ScalarTy::U32, count as u8);
            let entry = b.new_block();
            let addr = b.const_u64(0x1000);
            let size = b.const_u32(12);
            let off = b.const_u32(4);
            let zero_va = b.const_u64(0x2000);
            let sink_va = b.const_u64(0x3000);

            let ro1 = b.call_bda_load_vec(entry, addr, size, off, zero_va, true, count);
            let ro2 = b.call_bda_load_vec(entry, addr, size, off, zero_va, true, count);
            let rw1 = b.call_bda_load_vec(entry, addr, size, off, zero_va, false, count);
            let mut elems = Vec::with_capacity(count as usize);
            for k in 0..count {
                let a = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[ro1, k]);
                let c = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[ro2, k]);
                let d = b.emit_res(entry, op::COMPOSITE_EXTRACT, u32_ty, &[rw1, k]);
                let s1 = b.emit_res(entry, op::I_ADD, u32_ty, &[a, c]);
                let s2 = b.emit_res(entry, op::I_ADD, u32_ty, &[s1, d]);
                elems.push(s2);
            }
            let out_v = b.emit_res(entry, op::COMPOSITE_CONSTRUCT, vec_ty, &elems);
            b.call_bda_store_vec(entry, addr, size, off, out_v, sink_va, count);
            b.terminate_return(entry);

            let (spv, _) = b.finish(&[entry]);
            let blk_ops = main_block_ops(&spv);
            let main_calls = blk_ops
                .get(&entry)
                .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
            assert_eq!(main_calls, 3, "count={count}: RO duplicate CSE'd, 1 RO + 1 RW + 1 store");
            assert_eq!(
                count_op(&spv, op::SELECTION_MERGE),
                3,
                "count={count}: 1 single-range-check fast/slow selection per helper (RO, RW, store)"
            );
            assert!(
                count_op(&spv, op::SELECT) >= 3 * count as usize,
                "count={count}: partial-OOB fallback must keep per-dword OpSelect to zero_va/sink_va"
            );
            validate_spirv(&spv).expect("self-validate dwordxN bda spirv");
            run_spirv_val(&spv);
        }
    }
