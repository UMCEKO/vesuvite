use super::*;

impl SpvBuilder {
    pub fn call_bda_load_vec(
        &mut self,
        block: BlockId,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        zero_va: SpvId,
        read_only: bool,
        count: u32,
    ) -> SpvId {
        debug_assert!(matches!(count, 2..=4));
        let idx = (count - 2) as usize;
        let vec_ty = self.ty_vec(ScalarTy::U32, count as u8);
        let slot = if read_only {
            self.fn_bda_load_ro_vec[idx]
        } else {
            self.fn_bda_load_rw_vec[idx]
        };
        let fn_id = if let Some(id) = slot {
            id
        } else {
            let u32_ty = self.ty_u32();
            let u64_ty = self.ty_u64();
            let bool_ty = self.ty_bool();
            let ptr_u32 = self.ty_psb_ptr(u32_ty, true);
            let ptr_vec = if count != 3 {
                Some(self.ty_psb_ptr(vec_ty, true))
            } else {
                None
            };
            let fn_ty = self.ty(TypeKey::Function {
                ret: vec_ty,
                params: vec![u64_ty, u32_ty, u32_ty, u64_ty],
            });
            let c_align = self.const_u32(!3u32);
            let c_bytes = self.const_u32(4 * count);
            let c4 = self.const_u32(4);
            let c_offs: [SpvId; 4] = [
                self.const_u32(0),
                c4,
                self.const_u32(8),
                self.const_u32(12),
            ];
            let c4_64 = self.const_u64(4);
            let c8_64 = self.const_u64(8);
            let c0_64 = self.const_u64(0);
            let fid = self.alloc_id();
            let p_addr = self.alloc_id();
            let p_size = self.alloc_id();
            let p_off = self.alloc_id();
            let p_zero = self.alloc_id();
            let l_entry = self.alloc_id();
            let l_fast = self.alloc_id();
            let l_slow = self.alloc_id();
            let l_merge = self.alloc_id();
            let aligned_off = self.alloc_id();
            let end_all = self.alloc_id();
            let no_wrap = self.alloc_id();
            let in_sz_all = self.alloc_id();
            let non_null = self.alloc_id();
            let ok0 = self.alloc_id();
            let all_ok = self.alloc_id();
            let mut w = Vec::new();
            push_inst(&mut w, op::FUNCTION, &[vec_ty, fid, Self::bda_fn_control(), fn_ty]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_addr]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_size]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_off]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_zero]);
            push_inst(&mut w, op::LABEL, &[l_entry]);
            push_inst(&mut w, op::BITWISE_AND, &[u32_ty, aligned_off, p_off, c_align]);
            push_inst(&mut w, op::I_ADD, &[u32_ty, end_all, aligned_off, c_bytes]);
            push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, no_wrap, end_all, aligned_off]);
            push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_sz_all, end_all, p_size]);
            push_inst(&mut w, op::I_NOT_EQUAL, &[bool_ty, non_null, p_addr, c0_64]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok0, no_wrap, in_sz_all]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, all_ok, ok0, non_null]);
            push_inst(&mut w, op::SELECTION_MERGE, &[l_merge, sel_ctrl::NONE]);
            push_inst(&mut w, op::BRANCH_CONDITIONAL, &[all_ok, l_fast, l_slow]);
            push_inst(&mut w, op::LABEL, &[l_fast]);
            let off64_fast = self.alloc_id();
            let va_fast = self.alloc_id();
            push_inst(&mut w, op::U_CONVERT, &[u64_ty, off64_fast, aligned_off]);
            push_inst(&mut w, op::I_ADD, &[u64_ty, va_fast, p_addr, off64_fast]);
            let vec_fast = if let Some(pv_ty) = ptr_vec {
                let ptr_v = self.alloc_id();
                let loaded_v = self.alloc_id();
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[pv_ty, ptr_v, va_fast]);
                push_inst(&mut w, op::LOAD, &[vec_ty, loaded_v, ptr_v, mem_op::ALIGNED, 4]);
                loaded_v
            } else {
                let p0 = self.alloc_id();
                let v0 = self.alloc_id();
                let va1 = self.alloc_id();
                let p1 = self.alloc_id();
                let v1 = self.alloc_id();
                let va2 = self.alloc_id();
                let p2 = self.alloc_id();
                let v2 = self.alloc_id();
                let cons = self.alloc_id();
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p0, va_fast]);
                push_inst(&mut w, op::LOAD, &[u32_ty, v0, p0, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va1, va_fast, c4_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p1, va1]);
                push_inst(&mut w, op::LOAD, &[u32_ty, v1, p1, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va2, va_fast, c8_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p2, va2]);
                push_inst(&mut w, op::LOAD, &[u32_ty, v2, p2, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::COMPOSITE_CONSTRUCT, &[vec_ty, cons, v0, v1, v2]);
                cons
            };
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_slow]);
            let mut slow_vals = Vec::with_capacity(count as usize);
            for k in 0..count as usize {
                let (off_k, ok_k) = if k == 0 {
                    let end_k = self.alloc_id();
                    let nw_k = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, aligned_off, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw_k, end_k, aligned_off]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw_k, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_a, non_null]);
                    (aligned_off, ok_f)
                } else {
                    let off_k = self.alloc_id();
                    let nw1 = self.alloc_id();
                    let end_k = self.alloc_id();
                    let nw2 = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_b = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, off_k, aligned_off, c_offs[k]]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw1, off_k, aligned_off]);
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, off_k, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw2, end_k, off_k]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw1, nw2]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_b, ok_a, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_b, non_null]);
                    (off_k, ok_f)
                };
                let off_k64 = self.alloc_id();
                let addr_k = self.alloc_id();
                let va_k = self.alloc_id();
                let ptr_k = self.alloc_id();
                let val_k = self.alloc_id();
                push_inst(&mut w, op::U_CONVERT, &[u64_ty, off_k64, off_k]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, addr_k, p_addr, off_k64]);
                push_inst(&mut w, op::SELECT, &[u64_ty, va_k, ok_k, addr_k, p_zero]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, ptr_k, va_k]);
                push_inst(&mut w, op::LOAD, &[u32_ty, val_k, ptr_k, mem_op::ALIGNED, 4]);
                slow_vals.push(val_k);
            }
            let vec_slow = self.alloc_id();
            push_inst_with_prefix(
                &mut w,
                op::COMPOSITE_CONSTRUCT,
                &[vec_ty, vec_slow],
                &slow_vals,
            );
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_merge]);
            let res_id = self.alloc_id();
            push_inst(&mut w, op::PHI, &[vec_ty, res_id, vec_fast, l_fast, vec_slow, l_slow]);
            push_inst(&mut w, op::RETURN_VALUE, &[res_id]);
            push_inst(&mut w, op::FUNCTION_END, &[]);
            self.helper_funcs.extend_from_slice(&w);
            if read_only {
                self.fn_bda_load_ro_vec[idx] = Some(fid);
            } else {
                self.fn_bda_load_rw_vec[idx] = Some(fid);
            }
            fid
        };
        self.emit_res(
            block,
            op::FUNCTION_CALL,
            vec_ty,
            &[fn_id, addr, size_bytes, byte_off, zero_va],
        )
    }

    pub fn call_bda_store_vec(
        &mut self,
        block: BlockId,
        addr: SpvId,
        size_bytes: SpvId,
        byte_off: SpvId,
        val_vec: SpvId,
        sink_va: SpvId,
        count: u32,
    ) {
        debug_assert!(matches!(count, 2..=4));
        let idx = (count - 2) as usize;
        let void_ty = self.ty_void();
        let fn_id = if let Some(id) = self.fn_bda_store_vec[idx] {
            id
        } else {
            let u32_ty = self.ty_u32();
            let u64_ty = self.ty_u64();
            let bool_ty = self.ty_bool();
            let vec_ty = self.ty_vec(ScalarTy::U32, count as u8);
            let ptr_u32 = self.ty_psb_ptr(u32_ty, true);
            let ptr_vec = if count != 3 {
                Some(self.ty_psb_ptr(vec_ty, true))
            } else {
                None
            };
            let fn_ty = self.ty(TypeKey::Function {
                ret: void_ty,
                params: vec![u64_ty, u32_ty, u32_ty, vec_ty, u64_ty],
            });
            let c_align = self.const_u32(!3u32);
            let c_bytes = self.const_u32(4 * count);
            let c4 = self.const_u32(4);
            let c_offs: [SpvId; 4] = [
                self.const_u32(0),
                c4,
                self.const_u32(8),
                self.const_u32(12),
            ];
            let c4_64 = self.const_u64(4);
            let c8_64 = self.const_u64(8);
            let c0_64 = self.const_u64(0);
            let fid = self.alloc_id();
            let p_addr = self.alloc_id();
            let p_size = self.alloc_id();
            let p_off = self.alloc_id();
            let p_val = self.alloc_id();
            let p_sink = self.alloc_id();
            let l_entry = self.alloc_id();
            let l_fast = self.alloc_id();
            let l_slow = self.alloc_id();
            let l_merge = self.alloc_id();
            let aligned_off = self.alloc_id();
            let end_all = self.alloc_id();
            let no_wrap = self.alloc_id();
            let in_sz_all = self.alloc_id();
            let non_null = self.alloc_id();
            let ok0 = self.alloc_id();
            let all_ok = self.alloc_id();
            let mut w = Vec::new();
            push_inst(&mut w, op::FUNCTION, &[void_ty, fid, Self::bda_fn_control(), fn_ty]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_addr]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_size]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u32_ty, p_off]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[vec_ty, p_val]);
            push_inst(&mut w, op::FUNCTION_PARAMETER, &[u64_ty, p_sink]);
            push_inst(&mut w, op::LABEL, &[l_entry]);
            push_inst(&mut w, op::BITWISE_AND, &[u32_ty, aligned_off, p_off, c_align]);
            push_inst(&mut w, op::I_ADD, &[u32_ty, end_all, aligned_off, c_bytes]);
            push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, no_wrap, end_all, aligned_off]);
            push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_sz_all, end_all, p_size]);
            push_inst(&mut w, op::I_NOT_EQUAL, &[bool_ty, non_null, p_addr, c0_64]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok0, no_wrap, in_sz_all]);
            push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, all_ok, ok0, non_null]);
            push_inst(&mut w, op::SELECTION_MERGE, &[l_merge, sel_ctrl::NONE]);
            push_inst(&mut w, op::BRANCH_CONDITIONAL, &[all_ok, l_fast, l_slow]);
            push_inst(&mut w, op::LABEL, &[l_fast]);
            let off64_fast = self.alloc_id();
            let va_fast = self.alloc_id();
            push_inst(&mut w, op::U_CONVERT, &[u64_ty, off64_fast, aligned_off]);
            push_inst(&mut w, op::I_ADD, &[u64_ty, va_fast, p_addr, off64_fast]);
            if let Some(pv_ty) = ptr_vec {
                let ptr_v = self.alloc_id();
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[pv_ty, ptr_v, va_fast]);
                push_inst(&mut w, op::STORE, &[ptr_v, p_val, mem_op::ALIGNED, 4]);
            } else {
                let e0 = self.alloc_id();
                let e1 = self.alloc_id();
                let e2 = self.alloc_id();
                let p0 = self.alloc_id();
                let va1 = self.alloc_id();
                let p1 = self.alloc_id();
                let va2 = self.alloc_id();
                let p2 = self.alloc_id();
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, e0, p_val, 0]);
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, e1, p_val, 1]);
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, e2, p_val, 2]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p0, va_fast]);
                push_inst(&mut w, op::STORE, &[p0, e0, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va1, va_fast, c4_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p1, va1]);
                push_inst(&mut w, op::STORE, &[p1, e1, mem_op::ALIGNED, 4]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, va2, va_fast, c8_64]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, p2, va2]);
                push_inst(&mut w, op::STORE, &[p2, e2, mem_op::ALIGNED, 4]);
            }
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_slow]);
            for k in 0..count as usize {
                let (off_k, ok_k) = if k == 0 {
                    let end_k = self.alloc_id();
                    let nw_k = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, aligned_off, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw_k, end_k, aligned_off]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw_k, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_a, non_null]);
                    (aligned_off, ok_f)
                } else {
                    let off_k = self.alloc_id();
                    let nw1 = self.alloc_id();
                    let end_k = self.alloc_id();
                    let nw2 = self.alloc_id();
                    let in_k = self.alloc_id();
                    let ok_a = self.alloc_id();
                    let ok_b = self.alloc_id();
                    let ok_f = self.alloc_id();
                    push_inst(&mut w, op::I_ADD, &[u32_ty, off_k, aligned_off, c_offs[k]]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw1, off_k, aligned_off]);
                    push_inst(&mut w, op::I_ADD, &[u32_ty, end_k, off_k, c4]);
                    push_inst(&mut w, op::U_GREATER_THAN_EQUAL, &[bool_ty, nw2, end_k, off_k]);
                    push_inst(&mut w, op::U_LESS_THAN_EQUAL, &[bool_ty, in_k, end_k, p_size]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_a, nw1, nw2]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_b, ok_a, in_k]);
                    push_inst(&mut w, op::LOGICAL_AND, &[bool_ty, ok_f, ok_b, non_null]);
                    (off_k, ok_f)
                };
                let off_k64 = self.alloc_id();
                let addr_k = self.alloc_id();
                let va_k = self.alloc_id();
                let ptr_k = self.alloc_id();
                let elem_k = self.alloc_id();
                push_inst(&mut w, op::U_CONVERT, &[u64_ty, off_k64, off_k]);
                push_inst(&mut w, op::I_ADD, &[u64_ty, addr_k, p_addr, off_k64]);
                push_inst(&mut w, op::SELECT, &[u64_ty, va_k, ok_k, addr_k, p_sink]);
                push_inst(&mut w, op::CONVERT_U_TO_PTR, &[ptr_u32, ptr_k, va_k]);
                push_inst(&mut w, op::COMPOSITE_EXTRACT, &[u32_ty, elem_k, p_val, k as u32]);
                push_inst(&mut w, op::STORE, &[ptr_k, elem_k, mem_op::ALIGNED, 4]);
            }
            push_inst(&mut w, op::BRANCH, &[l_merge]);
            push_inst(&mut w, op::LABEL, &[l_merge]);
            push_inst(&mut w, op::RETURN, &[]);
            push_inst(&mut w, op::FUNCTION_END, &[]);
            self.helper_funcs.extend_from_slice(&w);
            self.fn_bda_store_vec[idx] = Some(fid);
            fid
        };
        let _ = self.emit_res(
            block,
            op::FUNCTION_CALL,
            void_ty,
            &[fn_id, addr, size_bytes, byte_off, val_vec, sink_va],
        );
    }
}
