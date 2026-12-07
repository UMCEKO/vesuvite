use super::*;

    #[test]
    fn wave64_cs_readfirstlane_enables_split_wave64_on_wave32() {
        crate::emit::set_host_max_wave(32);
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[0x7e00_0500, 0xbf81_0000];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build readfirstlane ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate readfirstlane cs");
        assert_eq!(sh.required_subgroup_size, Some(32));
        let mut has_barrier = false;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::CONTROL_BARRIER {
                has_barrier = true;
            }
            i += wc;
        }
        assert!(has_barrier, "wave64 CS with non-waterfall v_readfirstlane_b32 must emit split_wave64 barrier");
        validate_spirv(&sh.spirv).expect("self-validate readfirstlane cs");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn buffer_load_format_with_int_use_emits_uint_texel_buffer() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xe000_2000,
            0x8001_0200,
            0x4a04_0481,
            0xf020_0f08,
            0x0003_0200,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build texel buffer ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate texel buffer shader");
        let mut uint_ids = std::collections::HashSet::new();
        let mut float_ids = std::collections::HashSet::new();
        let mut uint_buf_imgs = 0usize;
        let mut float_buf_imgs = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_INT && wc >= 4 && sh.spirv[i + 2] == 32 && sh.spirv[i + 3] == 0 {
                uint_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_FLOAT && wc >= 3 && sh.spirv[i + 2] == 32 {
                float_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_IMAGE && wc >= 9 && sh.spirv[i + 3] == types::dim::BUFFER {
                if uint_ids.contains(&sh.spirv[i + 2]) {
                    uint_buf_imgs += 1;
                } else if float_ids.contains(&sh.spirv[i + 2]) {
                    float_buf_imgs += 1;
                }
            }
            i += wc;
        }
        assert!(uint_buf_imgs > 0, "expected OpTypeImage %uint Buffer for integer buffer_load_format_x");
        assert_eq!(float_buf_imgs, 0, "buffer_load_format_x with integer use must not emit %float Buffer");
        validate_spirv(&sh.spirv).expect("self-validate texel buffer spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn image_load_direct_u32_use_beats_phi_f32_use() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xf000_0108,
            0x0001_0200,
            0x3606_048f,
            0xbf06_8002,
            0xbf84_0001,
            0x7e04_02f2,
            0x0604_0502,
            0x4a06_0702,
            0xf020_0f08,
            0x0003_0300,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build phi image ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate phi image shader");
        let mut uint_ids = std::collections::HashSet::new();
        let mut float_ids = std::collections::HashSet::new();
        let mut sampled_uint_2d = 0usize;
        let mut sampled_float_2d = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_INT && wc >= 4 && sh.spirv[i + 2] == 32 && sh.spirv[i + 3] == 0 {
                uint_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_FLOAT && wc >= 3 && sh.spirv[i + 2] == 32 {
                float_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_IMAGE
                && wc >= 9
                && sh.spirv[i + 3] == types::dim::DIM_2D
                && sh.spirv[i + 7] == 1
            {
                if uint_ids.contains(&sh.spirv[i + 2]) {
                    sampled_uint_2d += 1;
                } else if float_ids.contains(&sh.spirv[i + 2]) {
                    sampled_float_2d += 1;
                }
            }
            i += wc;
        }
        assert!(sampled_uint_2d > 0, "expected OpTypeImage %uint 2D for direct u32 image_load");
        assert_eq!(sampled_float_2d, 0, "PHI float use must not override direct u32 image_load");
        validate_spirv(&sh.spirv).expect("self-validate phi image spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn image_load_to_ds_or_b32_and_ds_read_to_image_store_emit_uint_images() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xf000_0108,
            0x0001_0200,
            0xd828_0000,
            0x0000_0200,
            0xbf8a_0000,
            0xd8d8_0000,
            0x0300_0000,
            0xf020_0f08,
            0x0003_0300,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 1 << 15,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build lds image ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate lds image shader");
        let mut uint_ids = std::collections::HashSet::new();
        let mut float_ids = std::collections::HashSet::new();
        let mut sampled_uint = 0usize;
        let mut storage_uint = 0usize;
        let mut any_float = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_INT && wc >= 4 && sh.spirv[i + 2] == 32 && sh.spirv[i + 3] == 0 {
                uint_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_FLOAT && wc >= 3 && sh.spirv[i + 2] == 32 {
                float_ids.insert(sh.spirv[i + 1]);
            } else if opc == op::TYPE_IMAGE && wc >= 9 && sh.spirv[i + 3] == types::dim::DIM_2D {
                if uint_ids.contains(&sh.spirv[i + 2]) {
                    if sh.spirv[i + 7] == 1 {
                        sampled_uint += 1;
                    } else if sh.spirv[i + 7] == 2 {
                        storage_uint += 1;
                    }
                } else if float_ids.contains(&sh.spirv[i + 2]) {
                    any_float += 1;
                }
            }
            i += wc;
        }
        assert!(sampled_uint > 0, "image_load -> ds_or_b32 must emit OpTypeImage %uint (sampled=1)");
        assert!(storage_uint > 0, "ds_read_b32 -> image_store must emit OpTypeImage %uint (sampled=2)");
        assert_eq!(any_float, 0, "LDS integer bitmask load/store must not emit %float OpTypeImage");
        validate_spirv(&sh.spirv).expect("self-validate lds image spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn barrier_before_uav_store_in_rpo_emits_workgroup_uav_memory_semantics() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0300,
            0xfa00_0000,
            0xbf8a_0000,
            0xf020_0f08,
            0x0003_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build barrier ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate barrier shader");
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut found_uav_barrier = false;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::CONSTANT && wc >= 4 {
                const_u32.insert(sh.spirv[i + 2], sh.spirv[i + 3]);
            } else if opc == op::CONTROL_BARRIER && wc >= 4 {
                let mem_scope = const_u32.get(&sh.spirv[i + 2]).copied();
                let sem = const_u32.get(&sh.spirv[i + 3]).copied().unwrap_or(0);
                let want_sem = types::mem_sem::UNIFORM_MEMORY | types::mem_sem::IMAGE_MEMORY;
                if mem_scope == Some(types::scope::WORKGROUP) && (sem & want_sem) == want_sem {
                    found_uav_barrier = true;
                }
            }
            i += wc;
        }
        assert!(found_uav_barrier, "s_barrier before non-coherent UAV store must emit WORKGROUP scope + UNIFORM_MEMORY | IMAGE_MEMORY");
        validate_spirv(&sh.spirv).expect("self-validate barrier spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn image_sample_c_emits_depth_image_and_passes_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe81_0380,
            0xf40c_0100,
            0xfa00_0000,
            0xf408_0300,
            0xfa00_0020,
            0xf40c_0500,
            0xfa00_0030,
            0xf0bc_0108,
            0x0061_0200,
            0xf020_0f08,
            0x0005_0200,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![crate::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Sampler,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                crate::native::UsedResource {
                    kind: crate::native::ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 12,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build sample_c ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate sample_c shader");
        let mut depth_imgs = 0usize;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::TYPE_IMAGE
                && wc >= 9
                && sh.spirv[i + 3] == types::dim::DIM_2D
                && sh.spirv[i + 4] == 1
                && sh.spirv[i + 7] == 1
            {
                depth_imgs += 1;
            }
            i += wc;
        }
        assert!(depth_imgs > 0, "image_sample_c_lz must emit OpTypeImage with Depth=1");
        validate_spirv(&sh.spirv).expect("self-validate sample_c spirv");
        run_spirv_val(&sh.spirv);
    }

