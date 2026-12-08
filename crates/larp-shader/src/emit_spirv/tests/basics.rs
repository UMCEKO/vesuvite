use super::*;

    #[test]
    fn quad_mask_ps_spirv_passes_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let shader = quad_mask_ps_spirv(&dxbc).expect("quad_mask_ps_spirv");
        assert_eq!(shader.stage, HwStage::Ps);
        assert_eq!(shader.user_data.len(), 1);
        validate_spirv(&shader.spirv).expect("self-validate quad_mask_ps_spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn rect_list_gs_spirv_passes_spirv_val() {
        let outputs = vec![
            IoSemantic {
                name: "SV_Position".to_string(),
                index: 0,
                kind: 3,
                comp: 9,
                row: 0,
                col: 0,
                cols: 4,
                location: 0,
                component: 0,
                per_primitive: false,
                var_id: 0,
            },
            IoSemantic {
                name: "TEXCOORD".to_string(),
                index: 0,
                kind: 0,
                comp: 9,
                row: 1,
                col: 0,
                cols: 2,
                location: 1,
                component: 0,
                per_primitive: false,
                var_id: 0,
            },
        ];
        let spirv = rect_list_gs_spirv(&outputs).expect("rect_list_gs_spirv");
        validate_spirv(&spirv).expect("self-validate rect_list_gs_spirv");
        run_spirv_val(&spirv);
    }

    #[test]
    fn rect_list_gs_spirv_multi_attrs_passes_spirv_val() {
        let sem = |name: &str, index, kind, comp, row, col, cols| IoSemantic {
            name: name.to_string(),
            index,
            kind,
            comp,
            row,
            col,
            cols,
            location: row,
            component: col,
            per_primitive: false,
            var_id: 0,
        };
        let outputs = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("COLOR", 0, 0, 9, 1, 0, 4),
            sem("TEXCOORD", 0, 0, 9, 2, 0, 2),
            sem("TEXCOORD", 1, 0, 5, 2, 2, 1),
            sem("TEXCOORD", 2, 0, 4, 3, 0, 2),
            sem("SV_ClipDistance", 0, 6, 9, 6, 0, 2),
            sem("SV_ClipDistance", 1, 6, 9, 7, 0, 1),
        ];
        let spirv = rect_list_gs_spirv(&outputs).expect("rect_list_gs_spirv multi-attr");
        validate_spirv(&spirv).expect("self-validate multi-attr rect_list_gs_spirv");
        run_spirv_val(&spirv);
        let with_layer = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("SV_RenderTargetArrayIndex", 0, 4, 5, 1, 0, 1),
        ];
        assert!(rect_list_gs_spirv(&with_layer).is_err());
    }

    #[test]
    #[ignore]
    fn verify_real_gta_spirv() {
        let paths = [
            "/home/umceko/Downloads/torrents/GTA6.Xbox.v1.0.2.1-CYBERLEEK/XboxBvhBuilder.dll",
            "/home/umceko/Downloads/torrents/GTA6.Xbox.v1.0.2.1-CYBERLEEK/game_scarlett_master.exe",
        ];
        for path in paths {
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            let mut off = 0usize;
            let mut emitted = 0usize;
            let mut validated = 0usize;
            let mut failed_val = 0usize;
            let mut failed_tr = 0usize;
            while off + 32 <= data.len() {
                if &data[off..off + 4] == b"DXBC" {
                    let size = u32::from_le_bytes(data[off + 24..off + 28].try_into().unwrap())
                        as usize;
                    if size >= 32 && off + size <= data.len() {
                        let slice = &data[off..off + size];
                        if Container::parse(slice).is_ok() {
                            match translate_spirv(slice) {
                                Ok(sh) => {
                                    emitted += 1;
                                    let mut bytes = Vec::with_capacity(sh.spirv.len() * 4);
                                    for &w in &sh.spirv {
                                        bytes.extend_from_slice(&w.to_le_bytes());
                                    }
                                    let mut child = std::process::Command::new("/usr/bin/spirv-val")
                                        .args(["--target-env", "vulkan1.3"])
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
                                        validated += 1;
                                    } else {
                                        failed_val += 1;
                                        let err = String::from_utf8_lossy(&out.stderr);
                                        eprintln!("{path}@0x{off:x}: {err}");
                                        if failed_val == 1 {
                                            let _ = std::fs::write(
                                                "/projects/.hz-tmp/larp-vk/fail.spv",
                                                &bytes,
                                            );
                                        }
                                    }
                                }
                                Err(e) => {
                                    failed_tr += 1;
                                    eprintln!("{path}@0x{off:x}: translate err: {e}");
                                }
                            }
                            off += size;
                            continue;
                        }
                    }
                }
                off += 4;
            }
            eprintln!(
                "{path}: emitted={emitted} validated={validated} failed_val={failed_val} failed_tr={failed_tr}"
            );
            assert_eq!(failed_val, 0, "{path} had spirv-val failures");
        }
    }

    #[test]
    fn structured_cfg_handles_multi_exit_loop_and_overlapping_dag() {
        let exits = vec![
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 1,
                not_taken: 6,
            },
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 2,
                not_taken: 4,
            },
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 5,
                not_taken: 3,
            },
            crate::structure::LaneExit::Jump(1),
            crate::structure::LaneExit::Branch {
                when: Bool::TRUE,
                taken: 6,
                not_taken: 5,
            },
            crate::structure::LaneExit::Jump(6),
            crate::structure::LaneExit::End,
        ];
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let entry = b.new_block();
        let cfg = lower_cfg::analyze_exits(&exits, &mut b, &|_, _| None);
        assert!(
            cfg.dispatch.is_none(),
            "reducible multi-exit loop must not use dispatch fallback"
        );
        b.terminate_branch(entry, cfg.ir_block(0).expect("entry ir block"));
        let cond = b.const_bool(true);
        let c0 = b.const_u32(0);
        for (&h, lp) in &cfg.loops {
            let hdr = cfg.ir_block(h).expect("loop hdr");
            let body = b.new_block();
            let guard = lp.guard.expect("uncounted loop keeps its guard");
            b.emit(entry, op::STORE, &[guard.counter_var, c0]);
            b.terminate_loop_branch(hdr, lp.merge_block, lp.latch_block, None, Some(body));
            if let Some(sel) = cfg.selection_merges.get(&h) {
                let t = b.new_block();
                if let Some((v, code)) = sel.true_edge.set_var {
                    let cc = b.const_u32(code);
                    b.emit(t, op::STORE, &[v, cc]);
                }
                b.terminate_branch(t, sel.true_edge.target);
                let f = b.new_block();
                if let Some((v, code)) = sel.false_edge.set_var {
                    let cc = b.const_u32(code);
                    b.emit(f, op::STORE, &[v, cc]);
                }
                b.terminate_branch(f, sel.false_edge.target);
                b.terminate_selection(body, cond, t, f, sel.merge_block);
            }
        }
        for &u in &cfg.rpo_order {
            if cfg.loops.contains_key(&u) {
                continue;
            }
            let blk = cfg.ir_block(u).expect("ir blk");
            match exits[u] {
                crate::structure::LaneExit::End => b.terminate_return(blk),
                crate::structure::LaneExit::Jump(_) => {
                    let step = cfg.jump_edges[&u];
                    if let Some((v, code)) = step.set_var {
                        let cc = b.const_u32(code);
                        b.emit(blk, op::STORE, &[v, cc]);
                    }
                    b.terminate_branch(blk, step.target);
                }
                crate::structure::LaneExit::Branch { .. } => {
                    let sel = cfg.selection_merges[&u];
                    let t = b.new_block();
                    if let Some((v, code)) = sel.true_edge.set_var {
                        let cc = b.const_u32(code);
                        b.emit(t, op::STORE, &[v, cc]);
                    }
                    b.terminate_branch(t, sel.true_edge.target);
                    let f = b.new_block();
                    if let Some((v, code)) = sel.false_edge.set_var {
                        let cc = b.const_u32(code);
                        b.emit(f, op::STORE, &[v, cc]);
                    }
                    b.terminate_branch(f, sel.false_edge.target);
                    b.terminate_selection(blk, cond, t, f, sel.merge_block);
                }
                crate::structure::LaneExit::Indirect => unreachable!(),
            }
        }
        let rpo = lower_cfg::linearize_rpo(&b, entry);
        b.demote_non_dominated_ssa(&rpo);
        let (words, _) = b.finish(&rpo);
        validate_spirv(&words).expect("self-validate structured multi-exit loop");
        run_spirv_val(&words);
    }

    #[test]
    fn emit_res_front_orders_load_before_self_loop_store() {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let u32_ty = b.ty_u32();
        let ptr_ty = b.ty_ptr(storage::FUNCTION, u32_ty);
        let var = b.add_local_var(ptr_ty);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let entry = b.new_block();
        let body = b.new_block();
        b.emit(entry, op::STORE, &[var, c0]);
        b.terminate_branch(entry, body);
        b.emit(body, op::STORE, &[var, c1]);
        let loaded = b.emit_res_front(body, op::LOAD, u32_ty, &[var]);
        let _sum = b.emit_res(body, op::I_ADD, u32_ty, &[loaded, c1]);
        b.terminate_return(body);
        let rpo = lower_cfg::linearize_rpo(&b, entry);
        let (words, _) = b.finish(&rpo);
        validate_spirv(&words).expect("self-validate emit_res_front");
        run_spirv_val(&words);
    }

    #[test]
    fn mesh_stage_user_sgpr_and_exports_pass_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0x7e00_0208,
            0xbefc_03ff,
            (1u32 << 12) | 3,
            0xbf90_0009,
            0xf800_08cf,
            0x0000_0000,
            0xf800_0141,
            0x0000_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: vec![crate::RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build mesh ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate mesh shader");
        assert_eq!(shader.stage, HwStage::Ms);
        assert!(
            shader
                .user_data
                .iter()
                .any(|u| u.index == 0 && u.slot == 0 && u.root == RootType::Constants),
            "expected root constant user_data entry for s8 (user_data 0 + 8)"
        );
        validate_spirv(&shader.spirv).expect("self-validate mesh spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn spirv_constants_min_lod_and_derivatives() {
        assert_eq!(cap::MIN_LOD, 42);
        assert_eq!(op::FWIDTH_FINE, 212);
        assert_eq!(op::DPDX_COARSE, 213);
        assert_eq!(op::DPDY_COARSE, 214);
    }

    #[test]
    fn mesh_clip_distance_param_export_passes_spirv_val() {
        let mut osg1 = Vec::new();
        let names_off = 8u32 + 3 * 32;
        let name_pos = names_off;
        let name_clip = name_pos + 12;
        osg1.extend_from_slice(&3u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        let push_el = |buf: &mut Vec<u8>, name_off: u32, sem_idx: u32, kind: u32, reg: u32, mask: u8| {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&name_off.to_le_bytes());
            buf.extend_from_slice(&sem_idx.to_le_bytes());
            buf.extend_from_slice(&kind.to_le_bytes());
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&reg.to_le_bytes());
            buf.extend_from_slice(&[mask, mask, 0, 0]);
            buf.extend_from_slice(&0u32.to_le_bytes());
        };
        push_el(&mut osg1, name_pos, 0, 1, 0, 0x0f);
        push_el(&mut osg1, name_clip, 0, 2, 1, 0x01);
        push_el(&mut osg1, name_clip, 1, 2, 2, 0x01);
        osg1.extend_from_slice(b"SV_Position\0");
        osg1.extend_from_slice(b"SV_ClipDistance\0");

        let mut dxbc = Vec::new();
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        let part_off = 36u32;
        let total = part_off + 8 + osg1.len() as u32;
        dxbc.extend_from_slice(&total.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_off.to_le_bytes());
        dxbc.extend_from_slice(b"OSG1");
        dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&osg1);

        let c = Container::parse(&dxbc).expect("parse clip dxbc");
        let words: &[u32] = &[
            0xbefc_03ff,
            (1u32 << 12) | 3,
            0xbf90_0009,
            0xf800_08cf,
            0x0000_0000,
            0xf800_0211,
            0x0000_0000,
            0xf800_0221,
            0x0000_0000,
            0xf800_0141,
            0x0000_0000,
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![
                    crate::native::VsOutput {
                        param: 1,
                        usage: crate::native::Usage::ClipDistance,
                        row: 1,
                        fp16: false,
                        pack2: false,
                    },
                    crate::native::VsOutput {
                        param: 2,
                        usage: crate::native::Usage::ClipDistance,
                        row: 2,
                        fp16: false,
                        pack2: false,
                    },
                ],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build mesh clip ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate mesh clip shader");
        validate_spirv(&shader.spirv).expect("self-validate mesh clip spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn fragment_subgroup_lane_id_is_decorated_flat() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0xbf81_0000,
        ];
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code,
        };
        let p = crate::spill::build(&native).expect("build ps ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate ps shader");
        let mut lane_var = None;
        let mut has_flat = false;
        let mut i = 5usize;
        while i < shader.spirv.len() {
            let wc = (shader.spirv[i] >> 16) as usize;
            let opc = (shader.spirv[i] & 0xffff) as u16;
            if opc == op::DECORATE && wc >= 4 && shader.spirv[i + 2] == dec::BUILTIN
                && shader.spirv[i + 3] == builtin::SUBGROUP_LOCAL_INVOCATION_ID
            {
                lane_var = Some(shader.spirv[i + 1]);
            }
            i += wc;
        }
        let lane_var = lane_var.expect("SubgroupLocalInvocationId builtin var");
        i = 5;
        while i < shader.spirv.len() {
            let wc = (shader.spirv[i] >> 16) as usize;
            let opc = (shader.spirv[i] & 0xffff) as u16;
            if opc == op::DECORATE
                && wc >= 3
                && shader.spirv[i + 1] == lane_var
                && shader.spirv[i + 2] == dec::FLAT
            {
                has_flat = true;
            }
            i += wc;
        }
        assert!(has_flat, "SubgroupLocalInvocationId must have Flat in PS");
        validate_spirv(&shader.spirv).expect("self-validate ps flat spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn bfe_and_v_mad_i64_i32_pass_spirv_val() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0x8000_0000 | (0x27 << 23),
            0xd548_0000,
            256 | (128 << 9) | (132 << 18),
            0xd577_6a00,
            256 | (256 << 9) | (256 << 18),
            0xbf87_0001,
            0xbf8a_0000,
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
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build cs ir");
        let shader = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate cs bfe/mad_i64");
        let mut has_s_lt = false;
        let mut i = 5usize;
        while i < shader.spirv.len() {
            let wc = (shader.spirv[i] >> 16) as usize;
            let opc = (shader.spirv[i] & 0xffff) as u16;
            if opc == op::S_LESS_THAN {
                has_s_lt = true;
            }
            i += wc;
        }
        assert!(has_s_lt, "v_mad_i64_i32 should emit signed overflow check");
        validate_spirv(&shader.spirv).expect("self-validate bfe/mad_i64 spirv");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn eval_bool_respects_bdd_polarity_and_compound_predicates() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let run_branch = |cbranch_word: u32| -> Vec<u32> {
            let words: &[u32] = &[
                0xbf06_8000,
                cbranch_word,
                0xbe81_0381,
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
                layout: vec![crate::native::RootParam {
                    root: RootType::Constants,
                    slot: 0,
                    user_data: 0,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                }],
                used: Vec::new(),
                io: StageIo::Cs(crate::native::ComputeIo {
                    threads: [32, 1, 1],
                    rsrc2: 0,
                }),
                code,
            };
            let p = crate::spill::build(&native).expect("build branch ir");
            let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
                .expect("translate branch shader");
            validate_spirv(&sh.spirv).expect("self-validate branch spirv");
            run_spirv_val(&sh.spirv);
            sh.spirv
        };

        let count_op = |spv: &[u32], target: u16| -> usize {
            let mut n = 0;
            let mut i = 5usize;
            while i < spv.len() {
                let wc = (spv[i] >> 16) as usize;
                let opc = (spv[i] & 0xffff) as u16;
                if opc == target {
                    n += 1;
                }
                i += wc;
            }
            n
        };

        let scc1_spv = run_branch(0xbf85_0001);
        let scc0_spv = run_branch(0xbf84_0001);
        assert_eq!(count_op(&scc1_spv, op::LOGICAL_NOT), 0);
        assert_eq!(count_op(&scc0_spv, op::LOGICAL_NOT), 1);

        let compound_words: &[u32] = &[
            0xd765_0000,
            193 | (128 << 9),
            0x7d04_0080,
            0xbe82_036a,
            0x7d04_0081,
            0x876a_6a02,
            0xbf87_0001,
            0xbf8a_0000,
            0xbf81_0000,
        ];
        let mut compound_code = Vec::with_capacity(compound_words.len() * 4);
        for &w in compound_words {
            compound_code.extend_from_slice(&w.to_le_bytes());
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
            code: compound_code,
        };
        let p = crate::spill::build(&native).expect("build compound ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("translate compound bdd shader");
        assert!(count_op(&sh.spirv, op::LOGICAL_AND) >= 1);
        assert_eq!(count_op(&sh.spirv, op::LOGICAL_NOT), 0);
        validate_spirv(&sh.spirv).expect("self-validate compound bdd spirv");
        run_spirv_val(&sh.spirv);
    }

    #[test]
    fn ray_valid_rejects_inf_and_nan() {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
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
            code: 0xbf81_0000u32.to_le_bytes().to_vec(),
        };
        let p = crate::spill::build(&native).expect("build ir");
        let st = crate::structure::structure(&p).expect("structure");
        let io = crate::io::raise(&p, &native).expect("io");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("res");
        let mut ctx = LowerCtx::new(
            &native,
            &p,
            &st,
            &io,
            &res,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            SpirvOptions::default(),
            by_hash::rules(&c),
        );
        ctx.b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        ctx.set_cur(ctx.entry);
        let z = ctx.b.const_f32(0);
        let one = ctx.b.const_f32(1.0f32.to_bits());
        let o0 = ctx.b.const_f32(2.0f32.to_bits());
        let o1 = ctx.b.const_f32(3.0f32.to_bits());
        let o2 = ctx.b.const_f32(4.0f32.to_bits());
        let d0 = ctx.b.const_f32(5.0f32.to_bits());
        let d1 = ctx.b.const_f32(6.0f32.to_bits());
        let d2 = ctx.b.const_f32(7.0f32.to_bits());
        let valid = lower_rt::ray_valid(&mut ctx, z, one, [o0, o1, o2], [d0, d1, d2]);
        let then_blk = ctx.b.new_block();
        let merge_blk = ctx.b.new_block();
        ctx.b
            .terminate_selection(ctx.cur, valid, then_blk, merge_blk, merge_blk);
        ctx.b.terminate_branch(then_blk, merge_blk);
        ctx.b.terminate_return(merge_blk);
        let (spv, _) = ctx.b.finish(&[ctx.entry, then_blk, merge_blk]);
        let mut nans = 0usize;
        let mut infs = 0usize;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::IS_NAN {
                nans += 1;
            } else if opc == op::IS_INF {
                infs += 1;
            }
            i += wc;
        }
        assert_eq!(nans, 6, "ray_valid must check OpIsNan on all 6 origin/dir components");
        assert_eq!(infs, 6, "ray_valid must check OpIsInf on all 6 origin/dir components");
        validate_spirv(&spv).expect("self-validate ray_valid spirv");
        run_spirv_val(&spv);
    }

    #[test]
    fn wave64_on_wave32_retry_succeeds_for_divergent_lane_read() {
        crate::emit::set_host_max_wave(32);
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let words: &[u32] = &[
            0x7d04_0080,
            0xbe82_246a,
            0xbf88_0002,
            0xd760_0000,
            256 | (128 << 9),
            0xbf81_0000,
        ];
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
        let p = crate::spill::build(&native).expect("build wave64 ir");
        let sh = translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
            .expect("wave64-on-wave32 retry should succeed");
        assert_ne!(sh.required_subgroup_size, Some(64));
        validate_spirv(&sh.spirv).expect("self-validate wave64 retry spirv");
        run_spirv_val(&sh.spirv);
    }


    fn loop_ps_demotes(body: &[u32], wave32: bool) -> usize {
        let dxbc = minimal_osg1_dxbc();
        let c = Container::parse(&dxbc).expect("parse minimal dxbc");
        let mut words = vec![0xb000_0000];
        words.extend_from_slice(body);
        words.extend_from_slice(&[0x7e00_02f2, 0xf800_0801, 0, 0xbf81_0000]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: !wave32,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: words_to_bytes(&words),
        };
        let p = crate::spill::build(&native).expect("build loop ps ir");
        let sh = with_host_wave32(wave32, || {
            translate_spirv_built(&c, &native, &p, &SpirvOptions::default())
        })
        .expect("translate loop ps");
        validate_spirv(&sh.spirv).expect("self-validate loop ps");
        run_spirv_val(&sh.spirv);
        count_spv_op(&sh.spirv, op::DEMOTE_TO_HELPER_INVOCATION)
    }

    #[test]
    fn ps_loop_counting_to_a_literal_keeps_no_iteration_guard() {
        let counted = [0x8100_8100, 0xb180_0400, 0xbf84_fffd];
        for wave32 in [true, false] {
            assert_eq!(loop_ps_demotes(&counted, wave32), 0, "wave32={wave32}");
        }
    }

    #[test]
    fn ps_loop_ending_on_data_keeps_its_iteration_guard() {
        let on_data = [0x8100_8100, 0xbf00_0100, 0xbf84_fffd];
        let never_met = [0x8200_8200, 0xb180_0001, 0xbf84_fffd];
        for wave32 in [true, false] {
            assert_eq!(loop_ps_demotes(&on_data, wave32), 1, "data, wave32={wave32}");
            assert_eq!(loop_ps_demotes(&never_met, wave32), 1, "never met, wave32={wave32}");
        }
    }

    #[test]
    fn dispatch_plan_drops_counted_loop_guard_and_scales_global_budget() {
        use crate::structure::LaneExit::{Branch, End};
        let exits = vec![
            Branch { when: Bool::TRUE, taken: 1, not_taken: 2 },
            Branch { when: Bool::TRUE, taken: 2, not_taken: 3 },
            Branch { when: Bool::TRUE, taken: 1, not_taken: 3 },
            Branch { when: Bool::TRUE, taken: 3, not_taken: 4 },
            End,
        ];
        let plan = |passes: Option<u32>| {
            let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
            lower_cfg::analyze_exits(&exits, &mut b, &|h, _| passes.filter(|_| h == 3))
        };
        let guarded = plan(None);
        let d = guarded.dispatch.as_ref().expect("irreducible cycle uses dispatch");
        assert!(d.loop_counters.contains_key(&3));
        assert_eq!(d.counted_scale, 1);
        let counted = plan(Some(1024));
        let d = counted.dispatch.as_ref().expect("irreducible cycle uses dispatch");
        assert!(!d.loop_counters.contains_key(&3));
        assert_eq!(d.counted_scale, 1024);

        let siblings = vec![
            Branch { when: Bool::TRUE, taken: 1, not_taken: 2 },
            Branch { when: Bool::TRUE, taken: 2, not_taken: 3 },
            Branch { when: Bool::TRUE, taken: 1, not_taken: 3 },
            Branch { when: Bool::TRUE, taken: 3, not_taken: 4 },
            Branch { when: Bool::TRUE, taken: 4, not_taken: 5 },
            End,
        ];
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        let sp = lower_cfg::analyze_exits(&siblings, &mut b, &|h, _| {
            matches!(h, 3 | 4).then_some(1024)
        });
        assert_eq!(sp.dispatch.as_ref().unwrap().counted_scale, 2048);

        let nested = vec![
            Branch { when: Bool::TRUE, taken: 1, not_taken: 2 },
            Branch { when: Bool::TRUE, taken: 2, not_taken: 3 },
            Branch { when: Bool::TRUE, taken: 1, not_taken: 3 },
            Branch { when: Bool::TRUE, taken: 4, not_taken: 5 },
            Branch { when: Bool::TRUE, taken: 4, not_taken: 3 },
            End,
        ];
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        let np = lower_cfg::analyze_exits(&nested, &mut b, &|h, _| match h {
            3 => Some(1024),
            4 => Some(4),
            _ => None,
        });
        assert_eq!(np.dispatch.as_ref().unwrap().counted_scale, 4096);
    }
