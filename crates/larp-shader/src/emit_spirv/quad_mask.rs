use super::*;

pub fn quad_mask_ps_spirv(first: &[u8]) -> Result<SpirvShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => crate::emit::signature(part.data)?,
        None => Vec::new(),
    };
    let position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed(
            "a first stage that writes no position",
        ))?;

    let mut b = SpvBuilder::new(exec_model::FRAGMENT);
    b.add_exec_mode(exec_mode::ORIGIN_UPPER_LEFT, &[]);
    b.require_cap(cap::DEMOTE_TO_HELPER_INVOCATION);

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();
    let v4_f32 = b.ty_vec(ScalarTy::F32, 4);

    let arr_ty = b.ty(TypeKey::ArrayStrided(u32_ty, PUSH_CONSTANTS_SIZE / 4, 4));
    let st_ty = b.ty(TypeKey::Struct {
        fields: vec![arr_ty],
        block: true,
        offsets: vec![0],
    });
    let pc_ptr_ty = b.ty_ptr(storage::PUSH_CONSTANT, st_ty);
    let pc_var = b.add_global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

    let fc_ptr_ty = b.ty_ptr(storage::INPUT, v4_f32);
    let fc_var = b.add_global_var(fc_ptr_ty, storage::INPUT);
    b.decorate(fc_var, dec::BUILTIN, &[builtin::FRAG_COORD]);

    let entry = b.new_block();
    let then_blk = b.new_block();
    let merge_blk = b.new_block();

    let ptr_pc_u32 = b.ty_ptr(storage::PUSH_CONSTANT, u32_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let ud_idx = b.const_u32(PC_OFF_PS_UD / 4);
    let mask_ptr = b.emit_res(entry, op::ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, ud_idx]);
    let mask = b.emit_res(entry, op::LOAD, u32_ty, &[mask_ptr]);

    let fc = b.emit_res(entry, op::LOAD, v4_f32, &[fc_var]);
    let fx = b.emit_res(entry, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 0]);
    let fy = b.emit_res(entry, op::COMPOSITE_EXTRACT, f32_ty, &[fc, 1]);
    let ix = b.emit_res(entry, op::CONVERT_F_TO_U, u32_ty, &[fx]);
    let iy = b.emit_res(entry, op::CONVERT_F_TO_U, u32_ty, &[fy]);
    let px = b.emit_res(entry, op::BITWISE_AND, u32_ty, &[ix, c1]);
    let py = b.emit_res(entry, op::BITWISE_AND, u32_ty, &[iy, c1]);
    let py_sh = b.emit_res(entry, op::SHIFT_LEFT_LOGICAL, u32_ty, &[py, c1]);
    let bit = b.emit_res(entry, op::BITWISE_OR, u32_ty, &[px, py_sh]);
    let shifted = b.emit_res(entry, op::SHIFT_RIGHT_LOGICAL, u32_ty, &[mask, bit]);
    let keep = b.emit_res(entry, op::BITWISE_AND, u32_ty, &[shifted, c1]);
    let kill = b.emit_res(entry, op::I_EQUAL, bool_ty, &[keep, c0]);

    b.terminate_selection(entry, kill, then_blk, merge_blk, merge_blk);
    b.emit(then_blk, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
    b.terminate_branch(then_blk, merge_blk);
    b.terminate_return(merge_blk);

    let rpo = lower_cfg::linearize_rpo(&b, entry);
    let (spirv, capabilities) = b.finish(&rpo);
    validate::validate_spirv(&spirv)
        .map_err(|_| ShaderError::Malformed("quad_mask_ps_spirv self-validation failed"))?;

    let pos_sem = IoSemantic {
        name: position.name,
        index: position.index,
        kind: position.kind,
        comp: position.comp,
        row: position.row.unwrap_or(0),
        col: position.col,
        cols: position.cols,
        location: position.row.unwrap_or(0),
        component: position.col,
        per_primitive: false,
        var_id: fc_var,
    };

    Ok(SpirvShader {
        stage: HwStage::Ps,
        spirv,
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: None,
        mesh_info: None,
        uses_bda_user_data: false,
        uses_globals_table: false,
        rtas_mask: 0,
        rt_instances_mask: 0,
        capabilities,
        user_data: vec![UserData {
            index: 0,
            slot: 0,
            root: RootType::Other(crate::emit::USER_QUAD_MASK),
            dword: 0,
        }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        input_semantics: vec![pos_sem],
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
    })
}
