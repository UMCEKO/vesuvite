use super::*;

    #[test]
    fn merges_unconditional_chains_and_preserves_structured_targets() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg = b.add_global_var(wg_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let mid1 = b.new_block();
        let mid2 = b.new_block();
        let sel_hdr = b.new_block();
        let then_blk = b.new_block();
        let then_tail = b.new_block();
        let else_blk = b.new_block();
        let merge = b.new_block();
        let loop_hdr = b.new_block();
        let loop_body = b.new_block();
        let loop_cont = b.new_block();
        let loop_exit = b.new_block();

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c10 = b.const_u32(10);

        let x = b.emit_res(entry, op::LOAD, u32_ty, &[wg]);
        b.terminate_branch(entry, mid1);

        let y = b.emit_res(mid1, op::I_ADD, u32_ty, &[x, c1]);
        b.terminate_branch(mid1, mid2);

        let z = b.emit_res(mid2, op::I_ADD, u32_ty, &[y, c2]);
        b.terminate_branch(mid2, sel_hdr);

        let cond = b.emit_res(sel_hdr, op::I_NOT_EQUAL, bool_ty, &[z, c0]);
        b.terminate_selection(sel_hdr, cond, then_blk, else_blk, merge);

        let t1 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[z, c1]);
        b.terminate_branch(then_blk, then_tail);

        let t2 = b.emit_res(then_tail, op::I_ADD, u32_ty, &[t1, c2]);
        b.terminate_branch(then_tail, merge);

        let e1 = b.emit_res(else_blk, op::I_ADD, u32_ty, &[z, c2]);
        b.terminate_branch(else_blk, merge);

        let phi = b.emit_phi(merge, u32_ty);
        b.set_phi_operands(merge, phi, &[(t2, then_tail), (e1, else_blk)]);
        b.terminate_branch(merge, loop_hdr);

        let i_phi = b.emit_phi(loop_hdr, u32_ty);
        let lp_cond = b.emit_res(loop_hdr, op::U_LESS_THAN, bool_ty, &[i_phi, c10]);
        b.terminate_loop_branch(
            loop_hdr,
            loop_exit,
            loop_cont,
            Some((lp_cond, loop_body, loop_exit)),
            None,
        );

        b.emit(loop_body, op::STORE, &[wg, i_phi]);
        b.terminate_branch(loop_body, loop_cont);

        let i_next = b.emit_res(loop_cont, op::I_ADD, u32_ty, &[i_phi, c1]);
        b.terminate_branch(loop_cont, loop_hdr);
        b.set_phi_operands(loop_hdr, i_phi, &[(phi, merge), (i_next, loop_cont)]);

        b.terminate_return(loop_exit);

        let order = [
            entry, mid1, mid2, sel_hdr, then_blk, then_tail, else_blk, merge, loop_hdr, loop_body,
            loop_cont, loop_exit,
        ];
        let (spv, _) = b.finish(&order);
        assert_eq!(count_op(&spv, op::LABEL), 8);
        assert_eq!(count_op(&spv, op::SELECTION_MERGE), 1);
        assert_eq!(count_op(&spv, op::LOOP_MERGE), 1);
        assert_eq!(count_op(&spv, op::PHI), 2);
        validate_spirv(&spv).expect("self-validate merged structured cfg spirv");
    }

    #[test]
    fn reuses_dominating_immutable_ssbo_and_push_constant_loads() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        b.require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);

        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let c0 = b.const_u32(0);

        let pc_struct = b.ty(TypeKey::Struct {
            fields: vec![u32_ty],
            block: true,
            offsets: vec![0],
        });
        let pc_ptr_ty = b.ty_ptr(storage::PUSH_CONSTANT, pc_struct);
        let pc_u32_ptr = b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
        let pc_var = b.add_global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

        let rt_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let sb_blk = b.ty(TypeKey::Struct {
            fields: vec![rt_u32],
            block: true,
            offsets: vec![0],
        });
        let sb_arr = b.ty(TypeKey::RuntimeArray {
            elem: sb_blk,
            stride: None,
        });
        let sb_arr_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_arr);
        let sb_blk_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_blk);
        let sb_u32_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let sb_var = b.add_global_var(sb_arr_ptr, storage::STORAGE_BUFFER);
        b.decorate(sb_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(sb_var, dec::BINDING, &[2]);
        b.decorate(sb_var, dec::NON_WRITABLE, &[]);

        let in_u32_ptr = b.ty_ptr(storage::INPUT, u32_ty);
        let lid_var = b.add_global_var(in_u32_ptr, storage::INPUT);
        b.decorate(lid_var, dec::BUILTIN, &[builtin::LOCAL_INVOCATION_INDEX]);

        let wg_ptr = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg_out = b.add_global_var(wg_ptr, storage::WORKGROUP);

        let entry = b.new_block();
        let then_blk = b.new_block();
        let merge = b.new_block();

        let pc_p1 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc1 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p1]);
        let pc_p2 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc2 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p2]);
        let lid1 = b.emit_res(entry, op::LOAD, u32_ty, &[lid_var]);
        let buf1 = b.emit_res(entry, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el1 = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[buf1, c0, lid1]);
        let sb1 = b.emit_res(entry, op::LOAD, u32_ty, &[el1]);
        let buf2 = b.emit_res(entry, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el2 = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[buf2, c0, lid1]);
        let sb2 = b.emit_res(entry, op::LOAD, u32_ty, &[el2]);
        let cond = b.emit_res(entry, op::I_NOT_EQUAL, bool_ty, &[pc1, c0]);
        b.terminate_selection(entry, cond, then_blk, merge, merge);

        let pc_p3 = b.emit_res(then_blk, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc3 = b.emit_res(then_blk, op::LOAD, u32_ty, &[pc_p3]);
        let lid2 = b.emit_res(then_blk, op::LOAD, u32_ty, &[lid_var]);
        let buf3 = b.emit_res(then_blk, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el3 = b.emit_res(then_blk, op::ACCESS_CHAIN, sb_u32_ptr, &[buf3, c0, lid2]);
        let sb3 = b.emit_res(then_blk, op::LOAD, u32_ty, &[el3]);
        let s1 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[pc1, pc2]);
        let s2 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s1, pc3]);
        let s3 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s2, sb1]);
        let s4 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s3, sb2]);
        let s5 = b.emit_res(then_blk, op::I_ADD, u32_ty, &[s4, sb3]);
        b.emit(then_blk, op::STORE, &[wg_out, s5]);
        b.terminate_branch(then_blk, merge);
        b.terminate_return(merge);

        let (spv, _) = b.finish(&[entry, then_blk, merge]);
        assert_eq!(count_op(&spv, op::LOAD), 3);
        validate_spirv(&spv).expect("self-validate immutable load reuse spirv");
    }

    #[test]
    fn preserves_ssbo_loads_across_writes_and_reuses_within_block() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        b.require_cap(cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);

        let u32_ty = b.ty_u32();
        let c0 = b.const_u32(0);

        let pc_struct = b.ty(TypeKey::Struct {
            fields: vec![u32_ty],
            block: true,
            offsets: vec![0],
        });
        let pc_ptr_ty = b.ty_ptr(storage::PUSH_CONSTANT, pc_struct);
        let pc_u32_ptr = b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
        let pc_var = b.add_global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

        let rt_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let sb_blk = b.ty(TypeKey::Struct {
            fields: vec![rt_u32],
            block: true,
            offsets: vec![0],
        });
        let sb_arr = b.ty(TypeKey::RuntimeArray {
            elem: sb_blk,
            stride: None,
        });
        let sb_arr_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_arr);
        let sb_blk_ptr = b.ty_ptr(storage::STORAGE_BUFFER, sb_blk);
        let sb_u32_ptr = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let sb_var = b.add_global_var(sb_arr_ptr, storage::STORAGE_BUFFER);
        b.decorate(sb_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(sb_var, dec::BINDING, &[2]);

        let entry = b.new_block();
        let pc_p1 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc1 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p1]);
        let buf = b.emit_res(entry, op::ACCESS_CHAIN, sb_blk_ptr, &[sb_var, c0]);
        let el = b.emit_res(entry, op::ACCESS_CHAIN, sb_u32_ptr, &[buf, c0, c0]);
        let a1 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let a2 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let sum_pre = b.emit_res(entry, op::I_ADD, u32_ty, &[a1, a2]);
        b.emit(entry, op::STORE, &[el, sum_pre]);
        let pc_p2 = b.emit_res(entry, op::ACCESS_CHAIN, pc_u32_ptr, &[pc_var, c0]);
        let pc2 = b.emit_res(entry, op::LOAD, u32_ty, &[pc_p2]);
        let b1 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let b2 = b.emit_res(entry, op::LOAD, u32_ty, &[el]);
        let s1 = b.emit_res(entry, op::I_ADD, u32_ty, &[b1, b2]);
        let s2 = b.emit_res(entry, op::I_ADD, u32_ty, &[s1, pc1]);
        let s3 = b.emit_res(entry, op::I_ADD, u32_ty, &[s2, pc2]);
        b.emit(entry, op::STORE, &[el, s3]);
        b.terminate_return(entry);

        let (spv, _) = b.finish(&[entry]);
        assert_eq!(count_op(&spv, op::LOAD), 3);
        assert_eq!(count_op(&spv, op::STORE), 2);
        validate_spirv(&spv).expect("self-validate store-invalidated ssbo load reuse spirv");
    }

    #[test]
    fn promotes_multi_store_scalar_locals_with_pruned_ssa_and_respects_phi_budget() {
        let mut b = SpvBuilder::new_logical(5);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let fn_ptr_u32 = b.ty_ptr(storage::FUNCTION, u32_ty);
        let wg_ptr_u32 = b.ty_ptr(storage::WORKGROUP, u32_ty);
        let wg = b.add_global_var(wg_ptr_u32, storage::WORKGROUP);

        let v_ok = b.add_local_var(fn_ptr_u32);
        let v_big = b.add_local_var(fn_ptr_u32);
        let c1 = b.const_u32(1);

        let entry = b.new_block();
        let x = b.emit_res(entry, op::LOAD, u32_ty, &[wg]);
        b.emit(entry, op::STORE, &[v_ok, x]);
        b.emit(entry, op::STORE, &[v_big, x]);

        let mut order = vec![entry];
        let mut cur = entry;
        for i in 0..14u32 {
            let then_blk = b.new_block();
            let merge_blk = b.new_block();
            order.push(then_blk);
            order.push(merge_blk);

            let ci = b.const_u32(i + 1);
            let cond = b.emit_res(cur, op::I_NOT_EQUAL, bool_ty, &[x, ci]);
            b.terminate_selection(cur, cond, then_blk, merge_blk, merge_blk);

            if i == 0 {
                let cur_ok = b.emit_res(then_blk, op::LOAD, u32_ty, &[v_ok]);
                let next_ok = b.emit_res(then_blk, op::I_ADD, u32_ty, &[cur_ok, c1]);
                b.emit(then_blk, op::STORE, &[v_ok, next_ok]);
            }
            let cur_big = b.emit_res(then_blk, op::LOAD, u32_ty, &[v_big]);
            let next_big = b.emit_res(then_blk, op::I_ADD, u32_ty, &[cur_big, ci]);
            b.emit(then_blk, op::STORE, &[v_big, next_big]);
            b.terminate_branch(then_blk, merge_blk);
            cur = merge_blk;
        }

        let res_ok = b.emit_res(cur, op::LOAD, u32_ty, &[v_ok]);
        let res_big = b.emit_res(cur, op::LOAD, u32_ty, &[v_big]);
        let total = b.emit_res(cur, op::I_ADD, u32_ty, &[res_ok, res_big]);
        b.emit(cur, op::STORE, &[wg, total]);
        b.terminate_return(cur);

        let order = super::super::optimize_with_ssa(&mut b, &order, true);
        let (spv, _) = b.finish(&order);
        assert_eq!(count_fn_vars(&spv), 0);
        assert_eq!(count_op(&spv, op::PHI), 15);
        validate_spirv(&spv).expect("self-validate budgeted pruned ssa spirv");
    }
