    use super::*;
    use crate::emit_spirv::builder::SpvBuilder;
    use crate::emit_spirv::types::{ImageKey, ScalarTy, TypeKey, exec_mode, exec_model};

    fn minimal_compute_spv() -> Vec<u32> {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let entry = b.new_block();
        b.terminate_return(entry);
        b.finish(&[entry]).0
    }

    #[test]
    fn validates_minimal_compute_module() {
        let spv = minimal_compute_spv();
        assert_eq!(validate_spirv(&spv), Ok(()));
    }

    #[test]
    fn rejects_bad_header_fields() {
        assert!(validate_spirv(&[SPIRV_MAGIC, SPIRV_VERSION_1_6]).is_err());

        let mut spv = minimal_compute_spv();
        spv[0] = 0x1234_5678;
        assert!(validate_spirv(&spv).is_err());

        let mut spv = minimal_compute_spv();
        spv[1] = 0x0001_0700;
        assert!(validate_spirv(&spv).is_err());

        let mut spv = minimal_compute_spv();
        spv[3] = 0;
        assert!(validate_spirv(&spv).is_err());

        let mut spv = minimal_compute_spv();
        spv[4] = 1;
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn rejects_truncated_instruction() {
        let mut spv = minimal_compute_spv();
        spv.pop();
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn rejects_texel_pointer_on_unknown_format() {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let img_ty = b.ty(TypeKey::Image(ImageKey {
            sampled_ty: ScalarTy::U32,
            dim: dim::DIM_2D,
            depth: 0,
            arrayed: false,
            ms: false,
            sampled: 2,
            format: img_fmt::UNKNOWN,
        }));
        let ptr_img = b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
        let var = b.add_global_var(ptr_img, storage::UNIFORM_CONSTANT);
        let u32_ty = b.ty_u32();
        let ptr_u32 = b.ty_ptr(storage::UNIFORM_CONSTANT, u32_ty);
        let v2u = b.ty_vec(ScalarTy::U32, 2);
        let c0 = b.const_u32(0);
        let coord = b.const_composite(v2u, &[c0, c0]);
        let entry = b.new_block();
        b.emit_res(entry, op::IMAGE_TEXEL_POINTER, ptr_u32, &[var, coord, c0]);
        b.terminate_return(entry);
        let spv = b.finish(&[entry]).0;
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn rejects_psb_load_without_aligned() {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let u32_ty = b.ty_u32();
        let ptr_psb = b.ty_psb_ptr(u32_ty, false);
        let addr = b.const_u64(0x1000);
        let entry = b.new_block();
        let p = b.emit_res(entry, op::CONVERT_U_TO_PTR, ptr_psb, &[addr]);
        b.emit_res(entry, op::LOAD, u32_ty, &[p]);
        b.terminate_return(entry);
        let spv = b.finish(&[entry]).0;
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn remaps_dxc_bindings_ud_and_bda() {
        let mut b = SpvBuilder::new_logical(exec_model::GL_COMPUTE);
        b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);

        let u32_ty = b.ty_u32();
        let v4u_ty = b.ty_vec(ScalarTy::U32, 4);
        let ud_arr = b.ty(TypeKey::Array(v4u_ty, 2));
        b.decorate(ud_arr, dec::ARRAY_STRIDE, &[16]);
        let ud_st = b.ty(TypeKey::Struct {
            fields: vec![ud_arr],
            block: true,
            offsets: vec![0],
        });
        let ud_ptr = b.ty_ptr(storage::UNIFORM, ud_st);
        let ud_var = b.add_global_var(ud_ptr, storage::UNIFORM);
        b.decorate(ud_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(ud_var, dec::BINDING, &[100]);

        let samp_ty = b.ty(TypeKey::Sampler);
        let samp_ptr = b.ty_ptr(storage::UNIFORM_CONSTANT, samp_ty);
        let s0_var = b.add_global_var(samp_ptr, storage::UNIFORM_CONSTANT);
        b.decorate(s0_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(s0_var, dec::BINDING, &[200]);

        let rarr_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let bab_st = b.ty(TypeKey::Struct {
            fields: vec![rarr_u32],
            block: true,
            offsets: vec![0],
        });
        let bab_ptr = b.ty_ptr(storage::STORAGE_BUFFER, bab_st);
        let t252_var = b.add_global_var(bab_ptr, storage::STORAGE_BUFFER);
        b.decorate(t252_var, dec::DESCRIPTOR_SET, &[1]);
        b.decorate(t252_var, dec::BINDING, &[252]);

        let img_ty = b.ty(TypeKey::Image(ImageKey {
            sampled_ty: ScalarTy::F32,
            dim: dim::DIM_2D,
            depth: 0,
            arrayed: false,
            ms: false,
            sampled: 2,
            format: img_fmt::R32F,
        }));
        let rarr_img = b.ty(TypeKey::RuntimeArray {
            elem: img_ty,
            stride: None,
        });
        let ptr_heap = b.ty_ptr(storage::UNIFORM_CONSTANT, rarr_img);
        let heap_var = b.add_global_var(ptr_heap, storage::UNIFORM_CONSTANT);
        b.decorate(heap_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(heap_var, dec::BINDING, &[0]);

        let entry = b.new_block();
        let c0 = b.const_u32(0);
        let ptr_ud_v4 = b.ty_ptr(storage::UNIFORM, v4u_ty);
        let ud_p = b.emit_res(entry, op::ACCESS_CHAIN, ptr_ud_v4, &[ud_var, c0, c0]);
        let _ud_v = b.emit_res(entry, op::LOAD, v4u_ty, &[ud_p]);

        let ptr_sb_u32 = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let tab_p = b.emit_res(entry, op::ACCESS_CHAIN, ptr_sb_u32, &[t252_var, c0, c0]);
        let _tab_v = b.emit_res(entry, op::LOAD, u32_ty, &[tab_p]);
        b.terminate_return(entry);

        let raw = b.finish(&[entry]).0;
        let remapped = remap_dxc_spirv(&raw, HwStage::Cs).expect("remap succeeds");
        assert_eq!(validate_spirv(&remapped), Ok(()));
    }
