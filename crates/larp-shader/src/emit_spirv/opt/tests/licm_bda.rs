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
        b.terminate_loop_branch(hdr, exit, cont, None, Some(body));

        let idx = b.emit_res(body, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[desc_raw, c5]);
        let byte_inv = b.emit_res(body, op::SHIFT_LEFT_LOGICAL, u32_ty, &[idx, c2]);
        let inv_ld = b.call_bda_load_u32(body, t_addr, t_size, byte_inv, zero_va, true);
        let byte_var = b.emit_res(body, op::SHIFT_LEFT_LOGICAL, u32_ty, &[i_phi, c2]);
        let var_ld = b.call_bda_load_u32(body, t_addr, t_size, byte_var, zero_va, true);
        let s1 = b.emit_res(body, op::I_ADD, u32_ty, &[inv_ld, var_ld]);
        let acc_next = b.emit_res(body, op::I_ADD, u32_ty, &[acc_phi, s1]);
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
        b2.terminate_loop_branch(h2, ex2, ct2, None, Some(bd2));
        let b2_off = b2.emit_res(bd2, op::SHIFT_LEFT_LOGICAL, u32_ty, &[raw2, z2]);
        let ld2 = b2.call_bda_load_u32(bd2, a2, sz2, b2_off, zv2, true);
        let an2 = b2.emit_res(bd2, op::I_ADD, u32_ty, &[ap2, ld2]);
        b2.terminate_branch(bd2, ct2);
        let in2 = b2.emit_res(ct2, op::I_ADD, u32_ty, &[ip2, z1]);
        let lc2 = b2.emit_res(ct2, op::U_LESS_THAN, bool_ty, &[in2, z4]);
        b2.terminate_cond_branch(ct2, lc2, h2, ex2);
        b2.set_phi_operands(h2, ip2, &[(z0, e2), (in2, ct2)]);
        b2.set_phi_operands(h2, ap2, &[(z0, e2), (an2, ct2)]);
        b2.emit(ex2, op::STORE, &[wg2, an2]);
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

    #[test]
    fn b5_licm_blocks_bda_ro_hoist_on_loop_sb_or_psb_writes_and_unguaranteed_paths() {
        #[derive(Clone, Copy)]
        enum Case {
            LoopSbStore,
            LoopBdaStore,
            LoopPsbStore,
            LoopSbAtomic,
            LoopImageWrite,
            LoopImageWriteVec,
            ReadOnlyUnguaranteed,
            ReadOnlyGuaranteedWithPostLoopWrites,
        }

        for case in [
            Case::LoopSbStore,
            Case::LoopBdaStore,
            Case::LoopPsbStore,
            Case::LoopSbAtomic,
            Case::LoopImageWrite,
            Case::LoopImageWriteVec,
            Case::ReadOnlyUnguaranteed,
            Case::ReadOnlyGuaranteedWithPostLoopWrites,
        ] {
            let mut b = SpvBuilder::new(5);
            b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
            let u32_ty = b.ty_u32();
            let bool_ty = b.ty_bool();
            let psb_u32_ptr = b.ty_psb_ptr(u32_ty, true);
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

            let entry = b.new_block();
            let pre = b.new_block();
            let hdr = b.new_block();
            let body = b.new_block();
            let cont = b.new_block();
            let exit = b.new_block();

            let c0 = b.const_u32(0);
            let c1 = b.const_u32(1);
            let c4 = b.const_u32(4);
            let addr = b.const_u64(0x1000);
            let size = b.const_u32(64);
            let zero_va = b.const_u64(0x2000);
            let sink_va = b.const_u64(0x3000);
            let dev_scope = b.const_u32(super::super::super::types::scope::DEVICE);
            let sem_none = b.const_u32(0);

            let rw_el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[rw_sb, c0, c0]);
            b.terminate_branch(entry, pre);
            b.terminate_branch(pre, hdr);

            let i_phi = b.emit_phi(hdr, u32_ty);
            let acc_phi = b.emit_phi(hdr, u32_ty);
            if matches!(case, Case::ReadOnlyUnguaranteed) {
                let enter_c = b.emit_res(hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c4]);
                b.terminate_loop_branch(hdr, exit, cont, Some((enter_c, body, exit)), None);
            } else {
                b.terminate_loop_branch(hdr, exit, cont, None, Some(body));
            }

            let ro_ld = if matches!(case, Case::LoopImageWriteVec) {
                let v = b.call_bda_load_vec(body, addr, size, c0, zero_va, true, 4);
                b.emit_res(body, op::COMPOSITE_EXTRACT, u32_ty, &[v, 0])
            } else {
                b.call_bda_load_u32(body, addr, size, c0, zero_va, true)
            };
            let mut acc_next = b.emit_res(body, op::I_ADD, u32_ty, &[acc_phi, ro_ld]);
            match case {
                Case::LoopSbStore => {
                    b.emit(body, op::STORE, &[rw_el, acc_next]);
                }
                Case::LoopBdaStore => {
                    b.call_bda_store_u32(body, addr, size, c0, acc_next, sink_va);
                }
                Case::LoopPsbStore => {
                    let psb_p = b.emit_res(body, op::CONVERT_U_TO_PTR, psb_u32_ptr, &[addr]);
                    b.emit(
                        body,
                        op::STORE,
                        &[psb_p, acc_next, super::super::super::types::mem_op::ALIGNED, 4],
                    );
                }
                Case::LoopSbAtomic => {
                    let prev = b.emit_res(
                        body,
                        op::ATOMIC_I_ADD,
                        u32_ty,
                        &[rw_el, dev_scope, sem_none, c1],
                    );
                    acc_next = b.emit_res(body, op::I_ADD, u32_ty, &[acc_next, prev]);
                }
                Case::LoopImageWrite | Case::LoopImageWriteVec => {
                    let img_ty = b.ty(TypeKey::Image(super::super::super::types::ImageKey {
                        sampled_ty: ScalarTy::U32,
                        dim: super::super::super::types::dim::BUFFER,
                        depth: 0,
                        arrayed: false,
                        ms: false,
                        sampled: 2,
                        format: super::super::super::types::img_fmt::UNKNOWN,
                    }));
                    b.require_cap(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
                    let img_ptr_ty = b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
                    let img_var = b.add_global_var(img_ptr_ty, storage::UNIFORM_CONSTANT);
                    b.decorate(img_var, dec::DESCRIPTOR_SET, &[0]);
                    b.decorate(img_var, dec::BINDING, &[1]);
                    let img = b.emit_res(body, op::LOAD, img_ty, &[img_var]);
                    let i0 = b.const_i32(0);
                    let uvec4_ty = b.ty_vec(ScalarTy::U32, 4);
                    let texel = b.emit_res(
                        body,
                        op::COMPOSITE_CONSTRUCT,
                        uvec4_ty,
                        &[acc_next, acc_next, acc_next, acc_next],
                    );
                    b.emit(body, op::IMAGE_WRITE, &[img, i0, texel]);
                }
                Case::ReadOnlyUnguaranteed | Case::ReadOnlyGuaranteedWithPostLoopWrites => {}
            }
            b.terminate_branch(body, cont);

            let i_next = b.emit_res(cont, op::I_ADD, u32_ty, &[i_phi, c1]);
            if matches!(case, Case::ReadOnlyUnguaranteed) {
                b.terminate_branch(cont, hdr);
            } else {
                let lp_cond = b.emit_res(cont, op::U_LESS_THAN, bool_ty, &[i_next, c4]);
                b.terminate_cond_branch(cont, lp_cond, hdr, exit);
            }
            b.set_phi_operands(hdr, i_phi, &[(c0, pre), (i_next, cont)]);
            b.set_phi_operands(hdr, acc_phi, &[(c0, pre), (acc_next, cont)]);

            let final_val = if matches!(case, Case::ReadOnlyUnguaranteed) {
                acc_phi
            } else {
                acc_next
            };
            b.emit(exit, op::STORE, &[rw_el, final_val]);
            if matches!(case, Case::ReadOnlyGuaranteedWithPostLoopWrites) {
                b.call_bda_store_u32(exit, addr, size, c0, final_val, sink_va);
            }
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
            match case {
                Case::ReadOnlyGuaranteedWithPostLoopWrites => {
                    assert_eq!(pre_calls, 1, "guaranteed BDA ro-load in read-only loop must hoist");
                    assert_eq!(body_calls, 0, "hoisted BDA ro-load must leave loop body");
                }
                Case::LoopBdaStore => {
                    assert_eq!(pre_calls, 0, "BDA ro-load must NOT hoist past loop BDA store");
                    assert_eq!(body_calls, 2, "BDA ro-load and store must remain in loop body");
                }
                _ => {
                    assert_eq!(pre_calls, 0, "BDA ro-load must NOT hoist when unguaranteed or loop writes SB/PSB");
                    assert_eq!(body_calls, 1, "BDA ro-load must remain in loop body");
                }
            }
            validate_spirv(&spv).expect("self-validate bda ro licm soundness spirv");
            run_spirv_val(&spv);
        }
    }

    #[test]
    fn b5_dom_gvn_bda_ro_respects_clobbers_and_reuses_when_safe() {
        use super::super::super::types::{ImageKey, dim, img_fmt, mem_sem, scope};

        #[derive(Clone, Copy)]
        enum Clobber {
            BdaStore,
            SbStore,
            ControlBarrier,
            ImageWrite,
        }

        let emit_ro_load = |b: &mut SpvBuilder,
                            blk: u32,
                            u32_ty: u32,
                            addr: u32,
                            size: u32,
                            off: u32,
                            zero_va: u32,
                            use_vec: bool| {
            if use_vec {
                let v = b.call_bda_load_vec(blk, addr, size, off, zero_va, true, 4);
                b.emit_res(blk, op::COMPOSITE_EXTRACT, u32_ty, &[v, 0])
            } else {
                b.call_bda_load_u32(blk, addr, size, off, zero_va, true)
            }
        };

        let emit_clobber = |b: &mut SpvBuilder,
                            blk: u32,
                            u32_ty: u32,
                            c0: u32,
                            addr: u32,
                            size: u32,
                            sink_va: u32,
                            val: u32,
                            clobber: Clobber| match clobber {
            Clobber::BdaStore => {
                b.call_bda_store_u32(blk, addr, size, c0, val, sink_va);
            }
            Clobber::SbStore => {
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
                let rw_el = b.emit_res(blk, op::ACCESS_CHAIN, sb_u32_ptr, &[rw_sb, c0, c0]);
                b.emit(blk, op::STORE, &[rw_el, val]);
            }
            Clobber::ControlBarrier => {
                let wg_scope = b.const_u32(scope::WORKGROUP);
                let dev_scope = b.const_u32(scope::DEVICE);
                let bar_sem = b.const_u32(
                    mem_sem::ACQUIRE_RELEASE
                        | mem_sem::WORKGROUP_MEMORY
                        | mem_sem::UNIFORM_MEMORY
                        | mem_sem::IMAGE_MEMORY,
                );
                b.emit(blk, op::CONTROL_BARRIER, &[wg_scope, dev_scope, bar_sem]);
            }
            Clobber::ImageWrite => {
                let img_ty = b.ty(TypeKey::Image(ImageKey {
                    sampled_ty: ScalarTy::U32,
                    dim: dim::BUFFER,
                    depth: 0,
                    arrayed: false,
                    ms: false,
                    sampled: 2,
                    format: img_fmt::UNKNOWN,
                }));
                b.require_cap(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
                let img_ptr_ty = b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
                let img_var = b.add_global_var(img_ptr_ty, storage::UNIFORM_CONSTANT);
                b.decorate(img_var, dec::DESCRIPTOR_SET, &[0]);
                b.decorate(img_var, dec::BINDING, &[1]);
                let img = b.emit_res(blk, op::LOAD, img_ty, &[img_var]);
                let i0 = b.const_i32(0);
                let uvec4_ty = b.ty_vec(ScalarTy::U32, 4);
                let texel = b.emit_res(blk, op::COMPOSITE_CONSTRUCT, uvec4_ty, &[val, val, val, val]);
                b.emit(blk, op::IMAGE_WRITE, &[img, i0, texel]);
            }
        };

        for use_vec in [false, true] {
            for clobber in [
                Clobber::BdaStore,
                Clobber::SbStore,
                Clobber::ControlBarrier,
                Clobber::ImageWrite,
            ] {
                let mut b = SpvBuilder::new(5);
                b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
                let u32_ty = b.ty_u32();
                let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
                let wg_out = b.add_global_var(wg_ptr, storage::WORKGROUP);
                let entry = b.new_block();
                let c0 = b.const_u32(0);
                let addr = b.const_u64(0x1000);
                let size = b.const_u32(64);
                let zero_va = b.const_u64(0x2000);
                let sink_va = b.const_u64(0x3000);

                let a1 = emit_ro_load(&mut b, entry, u32_ty, addr, size, c0, zero_va, use_vec);
                let a2 = emit_ro_load(&mut b, entry, u32_ty, addr, size, c0, zero_va, use_vec);
                let pre_sum = b.emit_res(entry, op::I_ADD, u32_ty, &[a1, a2]);
                emit_clobber(&mut b, entry, u32_ty, c0, addr, size, sink_va, pre_sum, clobber);
                let b1 = emit_ro_load(&mut b, entry, u32_ty, addr, size, c0, zero_va, use_vec);
                let b2 = emit_ro_load(&mut b, entry, u32_ty, addr, size, c0, zero_va, use_vec);
                let post_sum = b.emit_res(entry, op::I_ADD, u32_ty, &[b1, b2]);
                let total = b.emit_res(entry, op::I_ADD, u32_ty, &[pre_sum, post_sum]);
                b.emit(entry, op::STORE, &[wg_out, total]);
                b.terminate_return(entry);

                let (spv, _) = b.finish(&[entry]);
                let blk_ops = main_block_ops(&spv);
                let entry_calls = blk_ops
                    .get(&entry)
                    .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
                let expected = if matches!(clobber, Clobber::BdaStore) { 3 } else { 2 };
                assert_eq!(
                    entry_calls, expected,
                    "use_vec={use_vec}: same-block BDA ro-load must CSE within non-clobbered stretches and NOT across clobber"
                );
                validate_spirv(&spv).expect("self-validate same-block bda gvn spirv");
                run_spirv_val(&spv);

                let mut b2 = SpvBuilder::new(5);
                b2.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
                let u32_ty = b2.ty_u32();
                let bool_ty = b2.ty_bool();
                let wg_ptr = b2.ty_ptr(storage::WORKGROUP, u32_ty);
                let wg_out = b2.add_global_var(wg_ptr, storage::WORKGROUP);
                let entry = b2.new_block();
                let then_blk = b2.new_block();
                let merge = b2.new_block();
                let c0 = b2.const_u32(0);
                let addr = b2.const_u64(0x1000);
                let size = b2.const_u32(64);
                let zero_va = b2.const_u64(0x2000);
                let sink_va = b2.const_u64(0x3000);

                let a1 = emit_ro_load(&mut b2, entry, u32_ty, addr, size, c0, zero_va, use_vec);
                let cond = b2.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[a1, c0]);
                b2.terminate_selection(entry, cond, then_blk, merge, merge);
                emit_clobber(&mut b2, then_blk, u32_ty, c0, addr, size, sink_va, a1, clobber);
                b2.terminate_branch(then_blk, merge);
                let b1 = emit_ro_load(&mut b2, merge, u32_ty, addr, size, c0, zero_va, use_vec);
                let total = b2.emit_res(merge, op::I_ADD, u32_ty, &[a1, b1]);
                b2.emit(merge, op::STORE, &[wg_out, total]);
                b2.terminate_return(merge);

                let (spv2, _) = b2.finish(&[entry, then_blk, merge]);
                let ops2 = main_block_ops(&spv2);
                let e_calls = ops2
                    .get(&entry)
                    .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
                let m_calls = ops2
                    .get(&merge)
                    .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count());
                assert_eq!(e_calls, 1, "use_vec={use_vec}: entry BDA ro-load must remain");
                assert_eq!(
                    m_calls, 1,
                    "use_vec={use_vec}: merge BDA ro-load must NOT CSE across conditional clobber"
                );
                validate_spirv(&spv2).expect("self-validate cross-block bda gvn spirv");
                run_spirv_val(&spv2);
            }

            let mut b_ro = SpvBuilder::new(5);
            b_ro.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
            let u32_ty = b_ro.ty_u32();
            let bool_ty = b_ro.ty_bool();
            let wg_ptr = b_ro.ty_ptr(storage::WORKGROUP, u32_ty);
            let wg_out = b_ro.add_global_var(wg_ptr, storage::WORKGROUP);
            let entry = b_ro.new_block();
            let then_blk = b_ro.new_block();
            let merge = b_ro.new_block();
            let c0 = b_ro.const_u32(0);
            let addr = b_ro.const_u64(0x1000);
            let size = b_ro.const_u32(64);
            let zero_va = b_ro.const_u64(0x2000);

            let a1 = emit_ro_load(&mut b_ro, entry, u32_ty, addr, size, c0, zero_va, use_vec);
            let cond = b_ro.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[a1, c0]);
            b_ro.terminate_selection(entry, cond, then_blk, merge, merge);
            let a2 = emit_ro_load(&mut b_ro, then_blk, u32_ty, addr, size, c0, zero_va, use_vec);
            let sum = b_ro.emit_res(then_blk, op::I_ADD, u32_ty, &[a1, a2]);
            b_ro.emit(then_blk, op::STORE, &[wg_out, sum]);
            b_ro.terminate_branch(then_blk, merge);
            b_ro.terminate_return(merge);

            let (spv_ro, _) = b_ro.finish(&[entry, then_blk, merge]);
            let ops_ro = main_block_ops(&spv_ro);
            assert_eq!(
                ops_ro
                    .get(&then_blk)
                    .map_or(0, |ops| ops.iter().filter(|&&o| o == op::FUNCTION_CALL).count()),
                0,
                "use_vec={use_vec}: read-only shader must still CSE BDA ro-load across dominated blocks"
            );
            assert_eq!(count_op(&spv_ro, op::FUNCTION_CALL), 1);
            validate_spirv(&spv_ro).expect("self-validate read-only cross-block bda gvn spirv");
            run_spirv_val(&spv_ro);
        }
    }
