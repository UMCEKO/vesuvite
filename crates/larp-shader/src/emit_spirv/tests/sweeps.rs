use super::*;

    #[test]
    #[ignore]
    fn sweep_wave12a_created_shaders() {
        crate::emit::set_host_max_wave(32);
        let bin_path = "/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin";
        let data = std::fs::read(bin_path).expect("read created-shaders.bin");
        assert!(data.starts_with(b"VICPSHD1"));

        let target_cs: HashSet<u64> = [
            0xbe6ce5d849d51127, 0x922e1d0ee1e19a85, 0xce2378e5e8711aad, 0x2b17036bf3a1d615,
            0xf8a6133bfedc5759, 0x9d1d228b02e56a96, 0xb7953a05b189dfc1, 0x8dd8d739047fe557,
            0xb4db8c3785b6fbc5, 0x45f0c5430e25b956, 0x0bf394f8aa729a58, 0xbfad8c6743ac5977,
            0x2809db6c31de483d, 0x40bc5fd052acfdf4, 0xa953d5b93efe8424, 0xa53a7977fe762268,
            0xbad01f53f53248e5, 0x92c12c7a7d607a9a, 0xa14c1da4be7b9837, 0xc9da71da40af2e28,
            0x14264103296aa43a, 0xa1f6cdf8874960a9, 0x2cfa4a6ad9ef005a, 0xcf0742ec8079a6eb,
            0xfd6e1cbec58e93a9, 0xc6a4ca484a40cc64, 0xe07a678d3f79d4cd, 0xa26a38d61f256901,
            0xb22a16a178976e1b, 0x9bdd33d77fb8ca0f, 0x20b78ee12ecdb57d, 0xf133e35efed2a48a,
            0x17af15c4015cb4b6, 0xfdd56d97a806bcca, 0xf83f0ca30c60c3ac, 0x445c61b3089eb8f0,
            0xf8f712930c606707, 0x294e7cdd91ebd1f1, 0xa893b565f10994b2, 0xbe14e72d86362031,
            0xec34a3f2e09aed11, 0x904e1f56f1746c7a, 0xe7ba950e6f1e07a1,
        ]
        .into_iter()
        .collect();
        let bink_ps = 0x3bfe730f7e24ee1au64;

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

        let mut off = 8usize;
        let mut cs_found = 0usize;
        let mut cs_tr_ok = 0usize;
        let mut cs_val_ok = 0usize;
        let mut ms_total = 0usize;
        let mut ms_tr_ok = 0usize;
        let mut ms_val_ok = 0usize;
        let mut ms_tr_errs: HashMap<String, usize> = HashMap::new();
        let mut ms_val_errs: Vec<(u64, String)> = Vec::new();
        let mut bink_checked = false;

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
            let is_bink = h == bink_ps || hash_alt == bink_ps;
            let is_cs = target_cs.contains(&h) || target_cs.contains(&hash_alt);

            if is_bink {
                let sh = translate_spirv(slice).expect("translate bink ps");
                val_14(&sh.spirv).expect("spirv-val bink ps");
                let _ = std::fs::create_dir_all("/projects/.hz-tmp/larp-vk/wave12a");
                std::fs::write(
                    "/projects/.hz-tmp/larp-vk/wave12a/ps_3bfe730f7e24ee1a.spv",
                    sh.spirv_bytes(),
                )
                .expect("write bink spv");
                bink_checked = true;
            }
            if is_cs {
                cs_found += 1;
                match translate_spirv(slice) {
                    Ok(sh) => {
                        cs_tr_ok += 1;
                        match val_14(&sh.spirv) {
                            Ok(()) => cs_val_ok += 1,
                            Err(e) => eprintln!("CS VAL FAIL {h:016x}/{hash_alt:016x}: {e}"),
                        }
                    }
                    Err(e) => eprintln!("CS TR FAIL {h:016x}/{hash_alt:016x}: {e}"),
                }
            }
            if let Ok(native) = crate::emit::translated_program(&c)
                && native.stage == HwStage::Ms
            {
                ms_total += 1;
                match translate_spirv(slice) {
                    Ok(sh) => {
                        ms_tr_ok += 1;
                        match val_14(&sh.spirv) {
                            Ok(()) => ms_val_ok += 1,
                            Err(e) => {
                                if ms_val_errs.len() < 10 {
                                    ms_val_errs.push((hash_alt, e));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        *ms_tr_errs.entry(format!("{e}")).or_default() += 1;
                    }
                }
            }
        }
        eprintln!(
            "WAVE12A SWEEP: bink_checked={bink_checked} | CS {cs_val_ok}/{cs_tr_ok}/{cs_found} | MS {ms_val_ok}/{ms_tr_ok}/{ms_total}"
        );
        for (k, v) in &ms_tr_errs {
            eprintln!("  MS TR ERR ({v}): {k}");
        }
        for (h, e) in &ms_val_errs {
            eprintln!("  MS VAL ERR {h:016x}: {e}");
        }
        assert!(bink_checked, "bink ps 3bfe730f7e24ee1a not found");
        assert_eq!(cs_val_ok, cs_found, "all target CS must pass spirv-val");
        assert_eq!(ms_val_ok, ms_tr_ok, "all translated MS must pass spirv-val");
    }

    #[test]
    fn mesh_skips_divergent_gs_alloc_barrier_and_uses_console_lane_id() {
        crate::emit::set_host_max_wave(32);
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0x7d04_0080,
            0xbe82_246a,
            0xbf88_0002,
            0xbf90_0009,
            0xbf8a_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 256,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build mesh ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate mesh shader");
        let mut has_barrier = false;
        let mut has_sg_lane = false;
        let mut i = 5usize;
        while i < sh.spirv.len() {
            let wc = (sh.spirv[i] >> 16) as usize;
            let opc = (sh.spirv[i] & 0xffff) as u16;
            if opc == op::CONTROL_BARRIER {
                has_barrier = true;
            }
            if opc == op::DECORATE
                && wc >= 4
                && sh.spirv[i + 2] == dec::BUILTIN
                && sh.spirv[i + 3] == builtin::SUBGROUP_LOCAL_INVOCATION_ID
            {
                has_sg_lane = true;
            }
            i += wc;
        }
        assert!(!has_barrier, "s_barrier dominated by GS_ALLOC_REQ must be omitted");
        assert!(!has_sg_lane, "wave64 mesh shader must use LocalInvocationIndex & 63, not SubgroupLocalInvocationId");
        validate_spirv(&sh.spirv).expect("self-validate mesh spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn routed_dag_uses_single_route_var_pooled_phis_and_is_deterministic() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xbf06_8000,
            0xbf85_0003,
            0xbf06_8101,
            0xbf85_0002,
            0xbe82_0381,
            0xbf82_0002,
            0xbf06_8202,
            0xbf85_0001,
            0xbe82_0382,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(crate::native::ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build dag ir");
        let sh1 = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate dag 1");
        let sh2 = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate dag 2");
        assert_eq!(sh1.spirv, sh2.spirv, "SPIR-V output must be deterministic");
        let mut switches = 0usize;
        let mut i = 5usize;
        while i < sh1.spirv.len() {
            let wc = (sh1.spirv[i] >> 16) as usize;
            let opc = (sh1.spirv[i] & 0xffff) as u16;
            if opc == op::SWITCH {
                switches += 1;
            }
            i += wc;
        }
        assert_eq!(switches, 0, "pure selection routing should not emit OpSwitch");
        validate_spirv(&sh1.spirv).expect("self-validate dag spirv");
        run_spirv_val(&sh1.spirv);
    }

    #[test]
    fn invariant_position_no_contraction_and_unique_mesh_exec_modes() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let vs_words: &[u32] = &[
            0x7e00_0d00,
            0x1000_00f4,
            0x0600_00f0,
            0xf800_08cf,
            0x0000_0000,
            0xbf81_0000,
        ];
        let mut vs_code = Vec::with_capacity(vs_words.len() * 4);
        for &w in vs_words {
            vs_code.extend_from_slice(&w.to_le_bytes());
        }
        let vs_native = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Vs {
                inputs: Vec::new(),
                outputs: Vec::new(),
            },
            code: vs_code,
        };
        let vs_p = crate::spill::build(&vs_native).expect("build vs ir");
        let vs_sh = translate_spirv_built(&c, &vs_native, &vs_p, &SpirvOptions::default())
            .expect("translate vs shader");
        let mut pos_id = None;
        let mut invariant_ids = HashSet::new();
        let mut no_contraction_ids = HashSet::new();
        let mut fmul_ids = HashSet::new();
        let mut fadd_ids = HashSet::new();
        let mut i = 5usize;
        while i < vs_sh.spirv.len() {
            let wc = (vs_sh.spirv[i] >> 16) as usize;
            let opc = (vs_sh.spirv[i] & 0xffff) as u16;
            if opc == op::DECORATE && wc >= 3 {
                let target = vs_sh.spirv[i + 1];
                let d = vs_sh.spirv[i + 2];
                if d == dec::BUILTIN && wc >= 4 && vs_sh.spirv[i + 3] == builtin::POSITION {
                    pos_id = Some(target);
                } else if d == dec::INVARIANT {
                    invariant_ids.insert(target);
                } else if d == dec::NO_CONTRACTION {
                    no_contraction_ids.insert(target);
                }
            } else if opc == op::F_MUL && wc >= 3 {
                fmul_ids.insert(vs_sh.spirv[i + 2]);
            } else if opc == op::F_ADD && wc >= 3 {
                fadd_ids.insert(vs_sh.spirv[i + 2]);
            }
            i += wc;
        }
        let pos = pos_id.expect("VS must emit BuiltIn Position");
        assert!(invariant_ids.contains(&pos), "VS Position must be decorated Invariant");
        assert!(!fmul_ids.is_empty() && fmul_ids.iter().all(|id| no_contraction_ids.contains(id)));
        assert!(!fadd_ids.is_empty() && fadd_ids.iter().all(|id| no_contraction_ids.contains(id)));
        validate_spirv(&vs_sh.spirv).expect("self-validate vs spirv");
        run_spirv_val(&vs_sh.spirv);

        let ms_words: &[u32] = &[0xf800_08cf, 0x0000_0000, 0xbf81_0000];
        let mut ms_code = Vec::with_capacity(ms_words.len() * 4);
        for &w in ms_words {
            ms_code.extend_from_slice(&w.to_le_bytes());
        }
        let ms_native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 64,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 0,
            }),
            code: ms_code,
        };
        let ms_p = crate::spill::build(&ms_native).expect("build ms ir");
        let ms_sh = translate_spirv_built(&c, &ms_native, &ms_p, &SpirvOptions::default())
            .expect("translate ms shader");
        let mut ms_pos_id = None;
        let mut ms_inv_ids = HashSet::new();
        let mut exec_modes = HashSet::new();
        let mut i = 5usize;
        while i < ms_sh.spirv.len() {
            let wc = (ms_sh.spirv[i] >> 16) as usize;
            let opc = (ms_sh.spirv[i] & 0xffff) as u16;
            if opc == op::EXECUTION_MODE && wc >= 3 {
                assert!(
                    exec_modes.insert((ms_sh.spirv[i + 1], ms_sh.spirv[i + 2])),
                    "duplicate mesh OpExecutionMode {}",
                    ms_sh.spirv[i + 2]
                );
            } else if opc == op::DECORATE && wc >= 3 {
                let target = ms_sh.spirv[i + 1];
                let d = ms_sh.spirv[i + 2];
                if d == dec::BUILTIN && wc >= 4 && ms_sh.spirv[i + 3] == builtin::POSITION {
                    ms_pos_id = Some(target);
                } else if d == dec::INVARIANT {
                    ms_inv_ids.insert(target);
                }
            }
            i += wc;
        }
        let ms_pos = ms_pos_id.expect("MS must emit BuiltIn Position");
        assert!(ms_inv_ids.contains(&ms_pos), "MS Position must be decorated Invariant");
        validate_spirv(&ms_sh.spirv).expect("self-validate ms spirv");
        run_spirv_val(&ms_sh.spirv);
    }

    #[test]
    fn integer_image_load_and_store_emit_typed_image_types() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let check_case = |alu_word: u32, want_signed: u32| {
            let words: &[u32] = &[
                0xbe81_0380,
                0xf40c_0100,
                0xfa00_0000,
                0xf40c_0300,
                0xfa00_0020,
                0xf000_0108,
                0x0001_0200,
                alu_word,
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
            let p = crate::spill::build(&native).expect("build image ir");
            let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
                .expect("translate image shader");
            let mut int_types = HashMap::new();
            let mut sampled_int_imgs = 0usize;
            let mut storage_int_imgs = 0usize;
            let mut i = 5usize;
            while i < sh.spirv.len() {
                let wc = (sh.spirv[i] >> 16) as usize;
                let opc = (sh.spirv[i] & 0xffff) as u16;
                if opc == op::TYPE_INT && wc >= 4 {
                    int_types.insert(sh.spirv[i + 1], (sh.spirv[i + 2], sh.spirv[i + 3]));
                } else if opc == op::TYPE_IMAGE && wc >= 9 {
                    if let Some(&(32, signed)) = int_types.get(&sh.spirv[i + 2]) {
                        if signed == want_signed {
                            if sh.spirv[i + 7] == 1 {
                                sampled_int_imgs += 1;
                            } else if sh.spirv[i + 7] == 2 {
                                storage_int_imgs += 1;
                            }
                        }
                    }
                }
                i += wc;
            }
            assert!(sampled_int_imgs > 0, "expected OpTypeImage with int sampled_ty (signed={want_signed}) for image_load");
            assert!(storage_int_imgs > 0, "expected OpTypeImage with int sampled_ty (signed={want_signed}) for image_store");
            validate_spirv(&sh.spirv).expect("self-validate int image spirv");
            run_spirv_val(&sh.spirv);
        };
        check_case(0x4a04_0481, 0);
        check_case(0x3004_0481, 1);
    }

