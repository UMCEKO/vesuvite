use super::*;

    #[test]
    fn b1_wave32_readfirstlane_elision_scalar_made_uniform_and_divergent() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let build_cs = |words: &[u32]| NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![
                crate::RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 4,
                    slot: 0,
                },
            ],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 0,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code: words_to_bytes(words),
        };

        let store_v2: [u32; 2] = [
            (0x37 << 26) | (0x1c << 18) | (2 << 14),
            (4 << 16) | (2 << 8),
        ];
        let made_unguarded: &[u32] = &[
            0x7e02_0200,
            0x7e0c_0501,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];
        let made_guarded: &[u32] = &[
            (0x35 << 26) | (0x0d2 << 16),
            (128 << 9) | 256,
            (0x35 << 26) | (0x103 << 16) | 1,
            (1 << 9),
            0x7e0c_0501,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];
        let uniform_non_plain: &[u32] = &[
            (0x35 << 26) | (0x157 << 16) | 1,
            (2 << 18) | (1 << 9),
            0x7e0c_0501,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];
        let divergent: &[u32] = &[
            0x7e0c_0500,
            0x4a04_0006,
            store_v2[0],
            store_v2[1],
            0xbf81_0000,
        ];

        with_host_wave32(true, || {
            let nat = build_cs(made_unguarded);
            let p = crate::spill::build(&nat).expect("build made unguarded");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate made unguarded wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
            assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 1);
            validate_spirv(&sh.spirv).expect("self-validate made unguarded wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_cs(made_guarded);
            let p = crate::spill::build(&nat).expect("build made guarded");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate made guarded wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 2);
            validate_spirv(&sh.spirv).expect("self-validate made guarded wave32");
            run_spirv_val(&sh.spirv);

            crate::emit::lower::with_console_branches(|| {
                let nat = build_cs(made_unguarded);
                let p = crate::spill::build(&nat).expect("build made unguarded cb");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate made unguarded wave32 cb");
                assert_eq!(sh.required_subgroup_size, Some(32));
                assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
                assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 0);
                validate_spirv(&sh.spirv).expect("self-validate made unguarded wave32 cb");
                run_spirv_val(&sh.spirv);

                let nat = build_cs(made_guarded);
                let p = crate::spill::build(&nat).expect("build made guarded cb");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate made guarded wave32 cb");
                assert_eq!(sh.required_subgroup_size, Some(32));
                assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
                assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 0);
                validate_spirv(&sh.spirv).expect("self-validate made guarded wave32 cb");
                run_spirv_val(&sh.spirv);
            });

            let nat = build_cs(uniform_non_plain);
            let p = crate::spill::build(&nat).expect("build uniform non-plain");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate uniform non-plain wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
            assert_eq!(count_spv_op(&sh.spirv, op::GROUP_NON_UNIFORM_BROADCAST_FIRST), 1);
            validate_spirv(&sh.spirv).expect("self-validate uniform non-plain wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_cs(divergent);
            let p = crate::spill::build(&nat).expect("build divergent");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate divergent wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 2);
            validate_spirv(&sh.spirv).expect("self-validate divergent wave32");
            run_spirv_val(&sh.spirv);
        });

        with_host_wave32(false, || {
            for words in [made_unguarded, made_guarded, uniform_non_plain, divergent] {
                let nat = build_cs(words);
                let p = crate::spill::build(&nat).expect("build wave64 case");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate wave64 case");
                assert_eq!(sh.required_subgroup_size, Some(64));
                assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
                validate_spirv(&sh.spirv).expect("self-validate wave64 case");
                run_spirv_val(&sh.spirv);
            }
        });
    }

    #[test]
    fn b2_wave32_lds_left_elides_consecutive_read_barriers_and_keeps_hazards() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let build_lds_cs = |words: &[u32]| NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 1 << 15,
            }),
            code: words_to_bytes(words),
        };
        let multi_read: &[u32] = &[
            0xd828_0000,
            0x0000_0200,
            0xd8d8_0000,
            0x0300_0000,
            0xd8d8_0000,
            0x0400_0000,
            0xd8d8_0000,
            0x0500_0000,
            0xbf81_0000,
        ];
        let alternating: &[u32] = &[
            0xd834_0000,
            0x0000_0200,
            0xd8d8_0000,
            0x0300_0000,
            0xd834_0000,
            0x0000_0300,
            0xd8d8_0000,
            0x0400_0000,
            0xbf81_0000,
        ];

        with_host_wave32(true, || {
            let nat = build_lds_cs(multi_read);
            let p = crate::spill::build(&nat).expect("build lds multi_read");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate lds multi_read wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(sh.lds_meetings, [2, 2]);
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 2);
            validate_spirv(&sh.spirv).expect("self-validate lds multi_read wave32");
            run_spirv_val(&sh.spirv);

            let nat = build_lds_cs(alternating);
            let p = crate::spill::build(&nat).expect("build lds alternating");
            let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                .expect("translate lds alternating wave32");
            assert_eq!(sh.required_subgroup_size, Some(32));
            assert_eq!(sh.lds_meetings, [4, 0]);
            assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 4);
            validate_spirv(&sh.spirv).expect("self-validate lds alternating wave32");
            run_spirv_val(&sh.spirv);
        });

        with_host_wave32(false, || {
            for words in [multi_read, alternating] {
                let nat = build_lds_cs(words);
                let p = crate::spill::build(&nat).expect("build lds wave64");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate lds wave64");
                assert_eq!(sh.required_subgroup_size, Some(64));
                assert_eq!(sh.lds_meetings, [0, 0]);
                assert_eq!(count_spv_op(&sh.spirv, op::CONTROL_BARRIER), 0);
                validate_spirv(&sh.spirv).expect("self-validate lds wave64");
                run_spirv_val(&sh.spirv);
            }
        });
    }

    #[test]
    fn b3_s_barrier_narrows_to_workgroup_and_keeps_device_for_cross_group_ops() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let uav_mem = types::mem_sem::UNIFORM_MEMORY | types::mem_sem::IMAGE_MEMORY;

        let pure_lds_words: &[u32] = &[
            0xd834_0000,
            0x0000_0200,
            0xbf8a_0000,
            0xd8d8_0000,
            0x0300_0000,
            0xbf81_0000,
        ];
        for wave32 in [true, false] {
            with_host_wave32(wave32, || {
                let nat = NativeProgram {
                    stage: HwStage::Cs,
                    wave64: false,
                    vgprs: 8,
                    layout: Vec::new(),
                    used: Vec::new(),
                    io: StageIo::Cs(crate::native::ComputeIo {
                        threads: [32, 1, 1],
                        rsrc2: 1 << 15,
                    }),
                    code: words_to_bytes(pure_lds_words),
                };
                let p = crate::spill::build(&nat).expect("build pure lds barrier");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate pure lds barrier");
                let bars = collect_barriers(&sh.spirv);
                assert_eq!(bars.len(), 1);
                let (exec, mem, sem) = bars[0];
                assert_eq!(exec, Some(types::scope::WORKGROUP));
                assert_eq!(mem, Some(types::scope::WORKGROUP));
                assert_eq!(
                    sem,
                    Some(types::mem_sem::ACQUIRE_RELEASE | types::mem_sem::WORKGROUP_MEMORY)
                );
                validate_spirv(&sh.spirv).expect("self-validate pure lds barrier");
                run_spirv_val(&sh.spirv);
            });
        }

        let uav_prelude: &[u32] = &[0xbe81_0380, 0xf408_0100, 0xfa00_0000];
        let build_uav_cs = |tail: &[u32]| {
            let mut words = uav_prelude.to_vec();
            words.extend_from_slice(tail);
            words.push(0xbf81_0000);
            NativeProgram {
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
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                }],
                io: StageIo::Cs(crate::native::ComputeIo {
                    threads: [32, 1, 1],
                    rsrc2: 0,
                }),
                code: words_to_bytes(&words),
            }
        };

        let atomic_tail: &[u32] = &[
            (0x38 << 26) | (0x32 << 18),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            0xbf8a_0000,
        ];
        let glc_store_tail: &[u32] = &[
            (0x38 << 26) | (0x1c << 18) | (1 << 14),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            0xbf8a_0000,
        ];
        let gl0_inv_tail: &[u32] = &[
            (0x38 << 26) | (0x1c << 18),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            (0x38 << 26) | (0x71 << 18),
            (0x80 << 24) | (1 << 16),
            0xbf8a_0000,
        ];
        let vscnt_tail: &[u32] = &[
            (0x38 << 26) | (0x1c << 18),
            (0x80 << 24) | (1 << 16) | (1 << 8),
            (0xB << 28) | (0x17 << 23) | (0x7d << 16),
            0xbf8a_0000,
        ];

        for (label, tail) in [
            ("buffer_atomic_add", atomic_tail),
            ("glc_store", glc_store_tail),
            ("buffer_gl0_inv", gl0_inv_tail),
            ("s_waitcnt_vscnt", vscnt_tail),
        ] {
            for wave32 in [true, false] {
                with_host_wave32(wave32, || {
                    let nat = build_uav_cs(tail);
                    let p = crate::spill::build(&nat).expect(label);
                    let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                        .expect(label);
                    let bars = collect_barriers(&sh.spirv);
                    assert!(
                        bars.iter().any(|&(exec, mem, sem)| {
                            exec == Some(types::scope::WORKGROUP)
                                && mem == Some(types::scope::DEVICE)
                                && sem.is_some_and(|s| (s & uav_mem) == uav_mem)
                        }),
                        "{label} (wave32={wave32}) must keep DEVICE memory scope: {bars:?}"
                    );
                    validate_spirv(&sh.spirv).expect(label);
                    run_spirv_val(&sh.spirv);
                });
            }
        }
    }

    #[test]
    fn b6_dwordxn_root_bda_emits_single_helper_call_per_vector_op_wave32_and_wave64() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbe84_0300,
            0xbe85_0301,
            0xbe86_03c1,
            0xbe87_03ff,
            0x0002_7000,
            (0x3d << 26) | (0x0a << 18) | (8 << 6) | (4 >> 1),
            125 << 25,
            (0x38 << 26) | (0x0e << 18),
            (0x80 << 24) | ((4 >> 2) << 16) | (10 << 8),
            (0x37 << 26) | (0x0d << 18) | (2 << 14),
            (1 << 24),
            (0x37 << 26) | (0x0f << 18) | (2 << 14) | 16,
            (3 << 24),
            (0x37 << 26) | (0x0e << 18) | (2 << 14) | 32,
            (6 << 24),
            (0x25 << 25) | (6 << 17) | (6 << 9) | 8,
            (0x25 << 25) | (7 << 17) | (7 << 9) | (256 + 10),
            (0x25 << 25) | (8 << 17) | (8 << 9) | (256 + 3),
            (0x25 << 25) | (9 << 17) | (9 << 9) | (256 + 5),
            (0x37 << 26) | (0x1d << 18) | (2 << 14),
            (2 << 16) | (1 << 8),
            (0x37 << 26) | (0x1f << 18) | (2 << 14) | 16,
            (2 << 16) | (3 << 8),
            (0x37 << 26) | (0x1e << 18) | (2 << 14) | 32,
            (2 << 16) | (6 << 8),
            0xbf81_0000,
        ];
        for wave32 in [true, false] {
            with_host_wave32(wave32, || {
                let nat = NativeProgram {
                    stage: HwStage::Cs,
                    wave64: true,
                    vgprs: 16,
                    layout: vec![
                        crate::RootParam {
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            sgprs: 2,
                            base_register: 0,
                            user_data: 0,
                            slot: 0,
                        },
                        crate::RootParam {
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            sgprs: 2,
                            base_register: 0,
                            user_data: 2,
                            slot: 0,
                        },
                    ],
                    used: vec![
                        crate::native::UsedResource {
                            kind: crate::native::ResourceType::Srv,
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            lower_bound: 0,
                            stride: 0,
                            dwords: 0,
                            user_data: 0,
                            slot: 0,
                        },
                        crate::native::UsedResource {
                            kind: crate::native::ResourceType::Uav,
                            root: RootType::Descriptor,
                            table_offset_dwords: 0,
                            lower_bound: 0,
                            stride: 0,
                            dwords: 0,
                            user_data: 2,
                            slot: 0,
                        },
                    ],
                    io: StageIo::Cs(crate::native::ComputeIo {
                        threads: [64, 1, 1],
                        rsrc2: 0,
                    }),
                    code: words_to_bytes(words),
                };
                let p = crate::spill::build(&nat).expect("build b6 dwordxn ir");
                let sh = translate_spirv_built(&c, &nat, &p, &SpirvOptions::default())
                    .expect("translate b6 dwordxn shader");
                let calls = count_spv_op_in_entry(&sh.spirv, op::FUNCTION_CALL);
                assert_eq!(
                    calls, 7,
                    "expected 7 vector helper calls (5 loads + 3 stores with RO CSE deduping identical x4 load, vs 26 scalar calls), got {calls}"
                );
                let helper_fns = count_spv_op(&sh.spirv, op::FUNCTION) - 1;
                assert_eq!(helper_fns, 6, "expected 3 RO load + 3 store vector helpers");
                validate_spirv(&sh.spirv).expect("self-validate b6 dwordxn spirv");
                run_spirv_val(&sh.spirv);
            });
        }
    }

    #[test]
    #[ignore]
    fn verify_wave20_gate1k_real_shaders() {
        crate::emit::set_host_max_wave(32);
        let bin_path = "/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin";
        let data = std::fs::read(bin_path).expect("read created-shaders.bin");
        assert!(data.starts_with(b"VICPSHD1"));
        let val_14 = |words: &[u32]| -> Result<(), String> {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let mut child = std::process::Command::new("/usr/bin/spirv-val")
                .args(["--target-env", "vulkan1.4"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("spawn spirv-val");
            {
                use std::io::Write;
                child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
            }
            let out = child.wait_with_output().unwrap();
            if out.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8_lossy(&out.stderr).into_owned())
            }
        };
        let inspect_images = |words: &[u32]| -> Vec<(String, u32, u32, u32)> {
            let mut ty_names: HashMap<u32, String> = HashMap::new();
            let mut out = Vec::new();
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let opc = (words[i] & 0xffff) as u16;
                if opc == op::TYPE_INT && wc >= 4 {
                    ty_names.insert(words[i + 1], if words[i + 3] == 0 { "uint".into() } else { "int".into() });
                } else if opc == op::TYPE_FLOAT && wc >= 3 {
                    ty_names.insert(words[i + 1], format!("f{}", words[i + 2]));
                } else if opc == op::TYPE_IMAGE && wc >= 9 {
                    let st = ty_names.get(&words[i + 2]).cloned().unwrap_or_else(|| format!("id({})", words[i + 2]));
                    out.push((st, words[i + 3], words[i + 4], words[i + 7]));
                }
                i += wc;
            }
            out
        };
        let targets = [0xbad01f53f53248e5u64, 0xfea2b7d3f17b504fu64];
        let mut found_targets = 0usize;
        let mut sweep_total = 0usize;
        let mut sweep_tr_ok = 0usize;
        let mut sweep_val_ok = 0usize;
        let mut sweep_val_errs: Vec<(u64, String)> = Vec::new();
        let mut depth_cmp_ok = 0usize;
        let mut off = 8usize;
        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + len > data.len() {
                break;
            }
            let slice = &data[off..off + len];
            off += len;
            let Ok(c) = Container::parse(slice) else {
                continue;
            };
            let h = u64::from_le_bytes(slice[4..12].try_into().unwrap());
            let hash_alt = by_hash::hash(&c);
            let matched = targets.iter().copied().find(|&t| t == h || t == hash_alt);
            if let Some(th) = matched {
                found_targets += 1;
                let sh = translate_spirv(slice).expect("translate target shader");
                let imgs = inspect_images(&sh.spirv);
                eprintln!("TARGET {:016x} images (sampled_ty, dim, depth, sampled): {:?}", th, imgs);
                val_14(&sh.spirv).unwrap_or_else(|e| panic!("spirv-val failed for {:016x}: {}", th, e));
                let mut child = std::process::Command::new("/usr/bin/spirv-dis")
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .spawn()
                    .expect("spawn spirv-dis");
                {
                    use std::io::Write;
                    child.stdin.as_mut().unwrap().write_all(&sh.spirv_bytes()).unwrap();
                }
                let out = child.wait_with_output().unwrap();
                let dis = String::from_utf8_lossy(&out.stdout);
                let mut id_ty: HashMap<String, String> = HashMap::new();
                for line in dis.lines() {
                    let t = line.trim();
                    if t.contains("= OpTypeImage ") || t.contains("= OpLoad ") {
                        if let Some((lhs, rhs)) = t.split_once(" = ") {
                            id_ty.insert(lhs.trim().to_string(), rhs.to_string());
                        }
                    }
                    if t.contains("= OpTypeImage ") {
                        eprintln!("  DIS[{th:016x}]: {t}");
                    }
                    if t.starts_with("OpImageWrite ") || t.contains("= OpImageFetch ") || t.contains("= OpImageRead ") {
                        let toks: Vec<&str> = t.split_whitespace().collect();
                        let img_id = if t.starts_with("OpImageWrite ") { toks.get(1) } else { toks.get(4) };
                        let load_info = img_id.and_then(|id| id_ty.get(*id)).cloned().unwrap_or_default();
                        eprintln!("  OP [{th:016x}]: {t}  <-- {load_info}");
                    }
                }
            } else if sweep_total < 600 || depth_cmp_ok < 20 {
                if sweep_total < 600 {
                    sweep_total += 1;
                }
                if let Ok(sh) = translate_spirv(slice) {
                    let imgs = inspect_images(&sh.spirv);
                    let has_depth = imgs.iter().any(|(_, _, d, _)| *d == 1);
                    if sweep_total <= 600 || has_depth {
                        if sweep_total <= 600 {
                            sweep_tr_ok += 1;
                        }
                        match val_14(&sh.spirv) {
                            Ok(()) => {
                                if sweep_total <= 600 {
                                    sweep_val_ok += 1;
                                }
                                if has_depth {
                                    depth_cmp_ok += 1;
                                }
                            }
                            Err(e) => {
                                if sweep_val_errs.len() < 10 {
                                    sweep_val_errs.push((hash_alt, e));
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "SWEEP total={} tr_ok={} val_ok={} val_errs={} depth_cmp_ok={}",
            sweep_total,
            sweep_tr_ok,
            sweep_val_ok,
            sweep_val_errs.len(),
            depth_cmp_ok
        );
        for (h, e) in &sweep_val_errs {
            eprintln!("VAL ERR {:016x}: {}", h, e);
        }
        assert_eq!(found_targets, 2, "both target shaders must be found");
        assert!(sweep_val_errs.is_empty(), "zero spirv-val regressions expected");
    }
