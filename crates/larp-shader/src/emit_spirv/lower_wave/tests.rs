    use super::*;
    use crate::emit_spirv::SpirvOptions;
    use crate::native::{ComputeIo, NativeProgram};

    fn with_host_wave32<R>(wave32: bool, f: impl FnOnce() -> R) -> R {
        let was = dxil_lower::TEST_HOST_WAVE32.replace(Some(wave32));
        let r = f();
        dxil_lower::TEST_HOST_WAVE32.set(was);
        r
    }

    fn plan_cs(words: &[u32], wave64: bool, threads: [u32; 3], rsrc2: u32) -> (crate::ir::Program, WavePlan) {
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { threads, rsrc2 }),
            code,
        };
        let p = crate::spill::build(&native).expect("build cs ir");
        let st = crate::structure::structure(&p).expect("structure cs");
        let io = crate::io::raise(&p, &native).expect("raise cs io");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("track cs resources");
        let ctx = LowerCtx::new(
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
            by_hash::Rules::default(),
        );
        let plan = plan_wave(&ctx);
        (p, plan)
    }

    #[test]
    fn split_facts_populated_for_wave32_split_and_empty_for_wave64() {
        let words: &[u32] = &[0x7e02_0200, 0x7e02_0501, 0xbf81_0000];
        with_host_wave32(false, || {
            let (_, plan) = plan_cs(words, true, [64, 1, 1], 0);
            assert!(!plan.split_wave64);
            assert_eq!(plan.required_subgroup_size, Some(64));
            assert!(plan.split_facts.uniform.is_empty());
            assert!(plan.split_facts.own_alike.is_empty());
            assert!(plan.split_facts.lds_left.reads.is_empty());
        });
        with_host_wave32(true, || {
            let (_, small) = plan_cs(words, true, [32, 1, 1], 0);
            assert!(small.split_wave64);
            assert!(small.split_facts.uniform.is_empty());
            assert!(small.split_facts.own_alike.is_empty());
            let (p, plan) = plan_cs(words, true, [64, 1, 1], 0);
            assert!(plan.split_wave64);
            assert_eq!(plan.required_subgroup_size, Some(32));
            let v1 = p.blocks[0].insts[0].write(Reg::V(1)).expect("v_mov_b32 writes v1");
            assert!(plan.split_facts.uniform.contains(&v1));
            let st = crate::structure::structure(&p).expect("structure");
            let made = dxil_lower::scalar_made(&p, &st, &plan.all_lanes, &[]);
            assert!(made.makes.contains(&v1));
            assert!(made.reads.contains(&(0, 1)));
        });
    }

    #[test]
    fn split_facts_computes_lds_left_only_when_split_lds() {
        let words: &[u32] = &[
            0xd828_0000,
            0x0000_0200,
            0xd8d8_0000,
            0x0300_0000,
            0xd8d8_0000,
            0x0400_0000,
            0xbf81_0000,
        ];
        with_host_wave32(false, || {
            let (_, plan) = plan_cs(words, true, [64, 1, 1], 1 << 15);
            assert!(!plan.split_lds);
            assert!(plan.split_facts.lds_left.reads.is_empty());
        });
        with_host_wave32(true, || {
            let (_, plan) = plan_cs(words, true, [64, 1, 1], 1 << 15);
            assert!(plan.split_lds);
            assert!(plan.split_facts.uniform.is_empty());
            assert!(!plan.split_facts.lds_left.reads.contains(&(0, 1)));
            assert!(plan.split_facts.lds_left.reads.contains(&(0, 2)));
        });
    }

    #[test]
    fn split_facts_made_of_requires_console_branches() {
        let unguarded: &[u32] = &[0x7e02_0200, 0x7e02_0501, 0xbf81_0000];
        let guarded: &[u32] = &[
            (0x35 << 26) | (0x0d2 << 16),
            (128 << 9) | 256,
            (0x35 << 26) | (0x103 << 16) | 1,
            1 << 9,
            0x7e0c_0501,
            0xbf81_0000,
        ];
        with_host_wave32(true, || {
            let (p_u, plan_u_off) = plan_cs(unguarded, true, [64, 1, 1], 0);
            assert!(plan_u_off.split_wave64);
            assert!(plan_u_off.split_facts.made_of.makes.is_empty());
            assert!(plan_u_off.split_facts.made_of.reads.is_empty());
            assert!(plan_u_off.split_facts.made_of.evals.is_empty());

            let (_, plan_g_off) = plan_cs(guarded, true, [64, 1, 1], 0);
            assert!(plan_g_off.split_wave64);
            assert!(plan_g_off.split_facts.made_of.makes.is_empty());
            assert!(plan_g_off.split_facts.made_of.reads.is_empty());
            assert!(plan_g_off.split_facts.made_of.evals.is_empty());

            let v1_u = p_u.blocks[0].insts[0].write(Reg::V(1)).expect("v_mov_b32 writes v1");
            dxil_lower::with_console_branches(|| {
                let (_, plan_u_on) = plan_cs(unguarded, true, [64, 1, 1], 0);
                assert!(plan_u_on.split_wave64);
                assert!(plan_u_on.split_facts.made_of.makes.contains(&v1_u));
                assert!(plan_u_on.split_facts.made_of.reads.contains(&(0, 1)));
                assert!(plan_u_on.split_facts.made_of.evals.contains(&(0, 0)));

                let (p_g, plan_g_on) = plan_cs(guarded, true, [64, 1, 1], 0);
                let v1_g = p_g.blocks[0].insts[1].write(Reg::V(1)).expect("guarded write to v1");
                assert!(plan_g_on.split_wave64);
                assert!(plan_g_on.split_facts.made_of.makes.contains(&v1_g));
                assert!(plan_g_on.split_facts.made_of.reads.contains(&(0, 2)));
                assert!(plan_g_on.split_facts.made_of.evals.contains(&(0, 1)));
            });
        });
    }

    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    }
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }
    const fn sopp_branch(op: u32, at: i32, to: i32) -> u32 {
        let rel = ((to - at - 4) / 4) as i16 as u16 as u32;
        0xBF80_0000 | (op << 16) | rel
    }
    const fn smem(op: u32, sdata: u32, sbase: u32, soffset: u32) -> [u32; 2] {
        [
            (0x3D << 26) | (op << 18) | (sdata << 6) | (sbase >> 1),
            soffset << 25,
        ]
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
    }
    const fn int(n: u32) -> u32 {
        128 + n
    }
    const fn v(n: u32) -> u32 {
        256 + n
    }

    const VCC: u32 = 106;
    const NULL_CODE: u32 = 125;
    const EXEC_LO: u32 = 126;
    const S_ADD_U32: u32 = 0x00;
    const S_MOV_B32: u32 = 0x03;
    const S_MOV_B64: u32 = 0x04;
    const S_AND_B64: u32 = 0x0f;
    const S_OR_B64: u32 = 0x11;
    const S_AND_SAVEEXEC_B64: u32 = 0x24;
    const S_CMP_EQ_U32: u32 = 0x06;
    const S_CMP_LT_U32: u32 = 0x0a;
    const S_BRANCH: u32 = 0x02;
    const S_CBRANCH_SCC1: u32 = 0x05;
    const S_CBRANCH_EXECZ: u32 = 0x08;
    const S_CBRANCH_EXECNZ: u32 = 0x09;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_LOAD_DWORD: u32 = 0x00;
    const V_MOV_B32: u32 = 0x01;
    const V_READFIRSTLANE_B32: u32 = 0x02;
    const V_ADD_NC_U32: u32 = 0x25;
    const V_CMP_GT_U32: u32 = 0xc4;

    fn assert_disasm(words: &[u32], expected: &[&str]) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let text: Vec<String> = crate::gfx10::decode(&code)
            .expect("decode words")
            .iter()
            .map(|i| i.text(true))
            .collect();
        assert_eq!(text, expected);
    }

    fn block_at(p: &crate::ir::Program, offset: usize) -> usize {
        p.blocks
            .iter()
            .position(|b| b.offset == offset)
            .expect("block at offset")
    }

    fn written(p: &crate::ir::Program, offset: usize, reg: Reg) -> Value {
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.machine.offset == offset)
            .and_then(|i| i.write(reg))
            .expect("written value at offset")
    }

    fn phi_at(p: &crate::ir::Program, offset: usize, reg: Reg) -> Value {
        p.blocks[block_at(p, offset)]
            .phis
            .iter()
            .find(|phi| phi.reg == reg)
            .map(|phi| phi.value)
            .expect("phi at offset")
    }

    fn plan_cs_with(
        words: &[u32],
        layout: Vec<crate::native::RootParam>,
        patch_res: impl FnOnce(&crate::ir::Program, &mut crate::resource::Resources),
    ) -> (crate::ir::Program, Structured, WavePlan) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build cs ir");
        let st = crate::structure::structure(&p).expect("structure cs");
        let io = crate::io::raise(&p, &native).expect("raise cs io");
        let mut res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("track cs resources");
        patch_res(&p, &mut res);
        let ctx = LowerCtx::new(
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
            by_hash::Rules::default(),
        );
        let plan = plan_wave(&ctx);
        (p, st, plan)
    }

    #[test]
    fn divergent_sgpr_phi_and_non_all_lanes_readfirstlane_not_uniform() {
        let words = [
            sop1(S_MOV_B32, 4, int(0)),
            sop1(S_MOV_B32, 5, int(0)),
            vopc(V_CMP_GT_U32, int(4), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC),
            sopp_branch(S_CBRANCH_EXECZ, 0x10, 0x20),
            sop1(S_MOV_B32, 4, int(1)),
            vop1(V_READFIRSTLANE_B32, 5, v(0)),
            vop1(V_MOV_B32, 3, 5),
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            vop1(V_MOV_B32, 1, 4),
            vop1(V_MOV_B32, 2, 5),
            vop1(V_READFIRSTLANE_B32, 6, v(1)),
            vop1(V_READFIRSTLANE_B32, 7, v(2)),
            S_ENDPGM,
        ];
        assert_disasm(
            &words,
            &[
                "s_mov_b32 s4, 0",
                "s_mov_b32 s5, 0",
                "v_cmp_gt_u32 vcc, 4, v0",
                "s_and_saveexec_b64 s[0:1], vcc",
                "s_cbranch_execz label_0020",
                "s_mov_b32 s4, 1",
                "v_readfirstlane_b32 s5, v0",
                "v_mov_b32 v3, s5",
                "s_or_b64 exec, exec, s[0:1]",
                "v_mov_b32 v1, s4",
                "v_mov_b32 v2, s5",
                "v_readfirstlane_b32 s6, v1",
                "v_readfirstlane_b32 s7, v2",
                "s_endpgm",
            ],
        );
        with_host_wave32(true, || {
            let (p, st, plan) = plan_cs_with(&words, Vec::new(), |_, _| {});
            assert!(plan.split_wave64);
            let then_b = block_at(&p, 0x14);
            assert!(!plan.all_lanes[then_b]);
            let s4_then = written(&p, 0x14, Reg::S(4));
            let s5_then = written(&p, 0x18, Reg::S(5));
            let v3_then = written(&p, 0x1c, Reg::V(3));
            let s4_phi = phi_at(&p, 0x20, Reg::S(4));
            let s5_phi = phi_at(&p, 0x20, Reg::S(5));
            let v1 = written(&p, 0x24, Reg::V(1));
            let v2 = written(&p, 0x28, Reg::V(2));
            for val in [s4_then, s5_then, v3_then, s4_phi, s5_phi, v1, v2] {
                assert!(!plan.split_facts.uniform.contains(&val));
            }
            let made = dxil_lower::scalar_made(&p, &st, &plan.all_lanes, &[]);
            assert!(!made.makes.contains(&v3_then));
            assert!(!made.makes.contains(&v1));
            assert!(!made.makes.contains(&v2));
            assert!(made.reads.is_empty());

            dxil_lower::with_console_branches(|| {
                let (p_cb, _, plan_cb) = plan_cs_with(&words, Vec::new(), |_, _| {});
                assert!(!plan_cb.split_facts.made_of.makes.contains(&written(&p_cb, 0x24, Reg::V(1))));
                assert!(!plan_cb.split_facts.made_of.makes.contains(&written(&p_cb, 0x28, Reg::V(2))));
                assert!(plan_cb.split_facts.made_of.reads.is_empty());
            });
        });
    }

    #[test]
    fn per_lane_loop_sgpr_and_vgpr_phis_not_uniform_without_console_branches() {
        let self_loop = [
            sop1(S_MOV_B64, 0, EXEC_LO),
            sop1(S_MOV_B32, 4, int(0)),
            vop1(V_MOV_B32, 1, int(0)),
            sop2(S_ADD_U32, 4, 4, int(1)),
            vop2(V_ADD_NC_U32, 1, int(1), 1),
            vopc(V_CMP_GT_U32, v(0), 1),
            sop2(S_AND_B64, EXEC_LO, EXEC_LO, VCC),
            sopp_branch(S_CBRANCH_EXECNZ, 0x1c, 0x0c),
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            vop1(V_MOV_B32, 2, 4),
            vop1(V_READFIRSTLANE_B32, 6, v(2)),
            S_ENDPGM,
        ];
        assert_disasm(
            &self_loop,
            &[
                "s_mov_b64 s[0:1], exec",
                "s_mov_b32 s4, 0",
                "v_mov_b32 v1, 0",
                "s_add_u32 s4, s4, 1",
                "v_add_nc_u32 v1, 1, v1",
                "v_cmp_gt_u32 vcc, v0, v1",
                "s_and_b64 exec, exec, vcc",
                "s_cbranch_execnz label_000C",
                "s_or_b64 exec, exec, s[0:1]",
                "v_mov_b32 v2, s4",
                "v_readfirstlane_b32 s6, v2",
                "s_endpgm",
            ],
        );

        let while_loop = [
            sop1(S_MOV_B64, 0, EXEC_LO),
            sop1(S_MOV_B32, 4, int(0)),
            vop1(V_MOV_B32, 1, int(0)),
            vopc(V_CMP_GT_U32, v(0), 1),
            sop2(S_AND_B64, EXEC_LO, EXEC_LO, VCC),
            sopp_branch(S_CBRANCH_EXECZ, 0x14, 0x24),
            sop2(S_ADD_U32, 4, 4, int(1)),
            vop2(V_ADD_NC_U32, 1, int(1), 1),
            sopp_branch(S_BRANCH, 0x20, 0x0c),
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            vop1(V_MOV_B32, 2, 4),
            vop1(V_READFIRSTLANE_B32, 6, v(2)),
            S_ENDPGM,
        ];
        assert_disasm(
            &while_loop,
            &[
                "s_mov_b64 s[0:1], exec",
                "s_mov_b32 s4, 0",
                "v_mov_b32 v1, 0",
                "v_cmp_gt_u32 vcc, v0, v1",
                "s_and_b64 exec, exec, vcc",
                "s_cbranch_execz label_0024",
                "s_add_u32 s4, s4, 1",
                "v_add_nc_u32 v1, 1, v1",
                "s_branch label_000C",
                "s_or_b64 exec, exec, s[0:1]",
                "v_mov_b32 v2, s4",
                "v_readfirstlane_b32 s6, v2",
                "s_endpgm",
            ],
        );

        with_host_wave32(true, || {
            let (p, st, plan) = plan_cs_with(&self_loop, Vec::new(), |_, _| {});
            assert!(plan.split_wave64);
            let h = block_at(&p, 0x0c);
            assert!(plan.all_lanes[h]);
            assert!(dxil_lower::own_loop_tests(&st).expect("own loop tests")[h]);
            let s4_phi = phi_at(&p, 0x0c, Reg::S(4));
            let v1_phi = phi_at(&p, 0x0c, Reg::V(1));
            let s4_next = written(&p, 0x0c, Reg::S(4));
            let v1_next = written(&p, 0x10, Reg::V(1));
            let v2 = written(&p, 0x24, Reg::V(2));
            for val in [s4_phi, v1_phi, s4_next, v1_next, v2] {
                assert!(!plan.split_facts.uniform.contains(&val));
            }
            let made = dxil_lower::scalar_made(&p, &st, &plan.all_lanes, &[]);
            assert!(!made.makes.contains(&v1_phi));
            assert!(!made.makes.contains(&v1_next));
            assert!(!made.makes.contains(&v2));
            assert!(made.reads.is_empty());

            let (p, st, plan) = plan_cs_with(&while_loop, Vec::new(), |_, _| {});
            assert!(plan.split_wave64);
            let h = block_at(&p, 0x0c);
            let body = block_at(&p, 0x18);
            assert!(plan.all_lanes[h]);
            assert!(!plan.all_lanes[body]);
            assert!(dxil_lower::own_loop_tests(&st).expect("own loop tests")[h]);
            let s4_phi = phi_at(&p, 0x0c, Reg::S(4));
            let v1_phi = phi_at(&p, 0x0c, Reg::V(1));
            let s4_next = written(&p, 0x18, Reg::S(4));
            let v1_next = written(&p, 0x1c, Reg::V(1));
            let v2 = written(&p, 0x28, Reg::V(2));
            for val in [s4_phi, v1_phi, s4_next, v1_next, v2] {
                assert!(!plan.split_facts.uniform.contains(&val));
            }
            let made = dxil_lower::scalar_made(&p, &st, &plan.all_lanes, &[]);
            assert!(!made.makes.contains(&v1_phi));
            assert!(!made.makes.contains(&v1_next));
            assert!(!made.makes.contains(&v2));
            assert!(made.reads.is_empty());
        });
    }

    #[test]
    fn waterfall_and_own_bits_per_lane_values_not_uniform() {
        let wf_words = [
            vop1(V_READFIRSTLANE_B32, 4, v(0)),
            sop2(S_ADD_U32, 5, 4, int(1)),
            vop1(V_MOV_B32, 1, 5),
            vop1(V_READFIRSTLANE_B32, 6, v(1)),
            S_ENDPGM,
        ];
        assert_disasm(
            &wf_words,
            &[
                "v_readfirstlane_b32 s4, v0",
                "s_add_u32 s5, s4, 1",
                "v_mov_b32 v1, s5",
                "v_readfirstlane_b32 s6, v1",
                "s_endpgm",
            ],
        );

        let own_words = [
            sop1(S_MOV_B32, 6, int(0)),
            vop1(V_MOV_B32, 2, 0),
            vop1(V_READFIRSTLANE_B32, 4, v(2)),
            sop2(S_ADD_U32, 5, 4, int(1)),
            vop1(V_MOV_B32, 1, 5),
            sopc(S_CMP_EQ_U32, 1, int(0)),
            sopp_branch(S_CBRANCH_SCC1, 0x18, 0x20),
            sop1(S_MOV_B32, 6, int(1)),
            vop1(V_MOV_B32, 3, 6),
            vop1(V_READFIRSTLANE_B32, 7, v(3)),
            S_ENDPGM,
        ];
        assert_disasm(
            &own_words,
            &[
                "s_mov_b32 s6, 0",
                "v_mov_b32 v2, s0",
                "v_readfirstlane_b32 s4, v2",
                "s_add_u32 s5, s4, 1",
                "v_mov_b32 v1, s5",
                "s_cmp_eq_u32 s1, 0",
                "s_cbranch_scc1 label_0020",
                "s_mov_b32 s6, 1",
                "v_mov_b32 v3, s6",
                "v_readfirstlane_b32 s7, v3",
                "s_endpgm",
            ],
        );

        with_host_wave32(true, || {
            let (p, _, plain) = plan_cs_with(&wf_words, Vec::new(), |_, _| {});
            assert!(plain.split_wave64);
            let s4 = written(&p, 0x00, Reg::S(4));
            let s5 = written(&p, 0x04, Reg::S(5));
            let v1 = written(&p, 0x08, Reg::V(1));
            assert!(plain.split_facts.uniform.contains(&s4));
            assert!(plain.split_facts.uniform.contains(&s5));
            assert!(plain.split_facts.uniform.contains(&v1));

            dxil_lower::with_console_branches(|| {
                let (p_wf, _, wf_plan) = plan_cs_with(&wf_words, Vec::new(), |p, res| {
                    res.waterfall.reads.push(written(p, 0x00, Reg::S(4)));
                });
                assert!(wf_plan.split_wave64);
                let wf_s4 = written(&p_wf, 0x00, Reg::S(4));
                let wf_s5 = written(&p_wf, 0x04, Reg::S(5));
                let wf_v1 = written(&p_wf, 0x08, Reg::V(1));
                assert!(!wf_plan.split_facts.uniform.contains(&wf_s4));
                assert!(!wf_plan.split_facts.uniform.contains(&wf_s5));
                assert!(!wf_plan.split_facts.uniform.contains(&wf_v1));
                assert!(!wf_plan.split_facts.made_of.makes.contains(&wf_v1));
                assert!(wf_plan.split_facts.made_of.reads.is_empty());
            });

            let (p, st, plan) = plan_cs_with(&own_words, Vec::new(), |_, _| {});
            let s1_in = p
                .inputs
                .iter()
                .find(|&&(r, _)| r == Reg::S(1))
                .expect("s1 input")
                .1;
            let v2_alike = written(&p, 0x04, Reg::V(2));
            let s4 = written(&p, 0x08, Reg::S(4));
            let s5 = written(&p, 0x0c, Reg::S(5));
            let v1 = written(&p, 0x10, Reg::V(1));
            let s6_phi = phi_at(&p, 0x20, Reg::S(6));
            let v3 = written(&p, 0x20, Reg::V(3));
            for val in [v2_alike, s4, s5, v1, s6_phi, v3] {
                assert!(plan.split_facts.uniform.contains(&val));
            }
            let per_lane = [v2_alike, s1_in];
            let u = dxil_lower::lane_uniform(&p, &st, &plan.all_lanes, &per_lane);
            for val in [v2_alike, s1_in, s4, s5, v1, s6_phi, v3] {
                assert!(!u.contains(&val));
            }
            let made = dxil_lower::scalar_made(&p, &st, &plan.all_lanes, &per_lane);
            let merge_b = block_at(&p, 0x20);
            assert!(!made.makes.contains(&v2_alike));
            assert!(!made.makes.contains(&v1));
            assert!(!made.makes.contains(&v3));
            assert!(!made.reads.contains(&(merge_b, 1)));
            assert!(made.reads.is_empty());
        });
    }

    #[test]
    fn truly_uniform_sgprs_and_uniform_loop_remain_uniform() {
        let load = smem(S_LOAD_DWORD, 5, 0, NULL_CODE);
        let words = [
            sop2(S_ADD_U32, 4, 2, int(1)),
            load[0],
            load[1],
            sopc(S_CMP_EQ_U32, 2, int(0)),
            sopp_branch(S_CBRANCH_SCC1, 0x10, 0x18),
            sop1(S_MOV_B32, 4, 5),
            sop1(S_MOV_B32, 7, int(0)),
            sop2(S_ADD_U32, 7, 7, int(1)),
            sopc(S_CMP_LT_U32, 7, 2),
            sopp_branch(S_CBRANCH_SCC1, 0x24, 0x1c),
            vop1(V_MOV_B32, 1, 4),
            vop1(V_MOV_B32, 2, 5),
            vop1(V_MOV_B32, 3, 7),
            vop1(V_READFIRSTLANE_B32, 8, v(1)),
            vop1(V_READFIRSTLANE_B32, 9, v(2)),
            vop1(V_READFIRSTLANE_B32, 10, v(3)),
            S_ENDPGM,
        ];
        assert_disasm(
            &words,
            &[
                "s_add_u32 s4, s2, 1",
                "s_load_dword s5, s[0:1], null",
                "s_cmp_eq_u32 s2, 0",
                "s_cbranch_scc1 label_0018",
                "s_mov_b32 s4, s5",
                "s_mov_b32 s7, 0",
                "s_add_u32 s7, s7, 1",
                "s_cmp_lt_u32 s7, s2",
                "s_cbranch_scc1 label_001C",
                "v_mov_b32 v1, s4",
                "v_mov_b32 v2, s5",
                "v_mov_b32 v3, s7",
                "v_readfirstlane_b32 s8, v1",
                "v_readfirstlane_b32 s9, v2",
                "v_readfirstlane_b32 s10, v3",
                "s_endpgm",
            ],
        );
        let layout = vec![crate::native::RootParam {
            root: crate::native::RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        with_host_wave32(true, || {
            dxil_lower::with_console_branches(|| {
                let (p, _, plan) = plan_cs_with(&words, layout.clone(), |_, _| {});
                assert!(plan.split_wave64);
                let s2_in = p
                    .inputs
                    .iter()
                    .find(|&&(r, _)| r == Reg::S(2))
                    .expect("s2 input")
                    .1;
                let s4_init = written(&p, 0x00, Reg::S(4));
                let s5_load = written(&p, 0x04, Reg::S(5));
                let s4_phi = phi_at(&p, 0x18, Reg::S(4));
                let s7_phi = phi_at(&p, 0x1c, Reg::S(7));
                let s7_next = written(&p, 0x1c, Reg::S(7));
                let v1 = written(&p, 0x28, Reg::V(1));
                let v2 = written(&p, 0x2c, Reg::V(2));
                let v3 = written(&p, 0x30, Reg::V(3));
                for val in [s2_in, s4_init, s5_load, s4_phi, s7_phi, s7_next, v1, v2, v3] {
                    assert!(plan.split_facts.uniform.contains(&val));
                }
                let exit_b = block_at(&p, 0x28);
                assert!(plan.split_facts.made_of.makes.contains(&v1));
                assert!(plan.split_facts.made_of.makes.contains(&v2));
                assert!(plan.split_facts.made_of.makes.contains(&v3));
                assert!(plan.split_facts.made_of.reads.contains(&(exit_b, 3)));
                assert!(plan.split_facts.made_of.reads.contains(&(exit_b, 4)));
                assert!(plan.split_facts.made_of.reads.contains(&(exit_b, 5)));
            });
        });
    }

    #[test]
    fn lower_made_instruction_keeps_old_val_in_read_vals() {
        let guarded: &[u32] = &[
            (0x35 << 26) | (0x0d2 << 16),
            (128 << 9) | 256,
            (0x35 << 26) | (0x103 << 16) | 1,
            1 << 9,
            0x7e0c_0501,
            0xbf81_0000,
        ];
        let code: Vec<u8> = guarded.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                threads: [64, 1, 1],
                rsrc2: 0,
            }),
            code,
        };
        let p = crate::spill::build(&native).expect("build guarded cs");
        let st = crate::structure::structure(&p).expect("structure guarded cs");
        let io = crate::io::raise(&p, &native).expect("raise guarded cs io");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("track guarded cs resources");
        let old_v1 = p.blocks[0].insts[1]
            .read(Reg::V(1))
            .expect("guarded write reads old v1");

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
            by_hash::Rules::default(),
        );
        let c0 = ctx.b.const_u32(0);
        for &(_, v) in &p.inputs {
            ctx.vals.insert(v, SVal::U32(c0));
        }
        super::super::instruction::lower_instruction(&mut ctx, 0, 0).expect("lower v_cmpx");
        assert!(!ctx.read_vals.contains(&old_v1));
        ctx.cur_inst = 1;
        super::super::instruction::lower_made_instruction(&mut ctx, 0, 1).expect("lower made");
        assert!(ctx.read_vals.contains(&old_v1));

        let mut ctx_miss = LowerCtx::new(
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
            by_hash::Rules::default(),
        );
        let c0 = ctx_miss.b.const_u32(0);
        for &(_, v) in &p.inputs {
            if v != old_v1 {
                ctx_miss.vals.insert(v, SVal::U32(c0));
            }
        }
        super::super::instruction::lower_instruction(&mut ctx_miss, 0, 0).expect("lower v_cmpx");
        assert!(!ctx_miss.read_vals.contains(&old_v1));
        ctx_miss.cur_inst = 1;
        super::super::instruction::lower_made_instruction(&mut ctx_miss, 0, 1).expect("lower made");
        assert!(!ctx_miss.read_vals.contains(&old_v1));
    }

    fn emit_cs_words(words: &[u32], threads: [u32; 3], rsrc2: u32) -> Result<crate::emit_spirv::SpirvShader, crate::ShaderError> {
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { threads, rsrc2 }),
            code,
        };
        let p = crate::spill::build(&native).expect("build cs ir");
        let st = crate::structure::structure(&p).expect("structure cs");
        let io = crate::io::raise(&p, &native).expect("raise cs io");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("track cs resources");
        let dxbc = crate::emit_spirv::tests::minimal_osg1_dxbc();
        let c = crate::Container::parse(&dxbc).expect("parse minimal dxbc");
        crate::emit_spirv::program::emit_spirv_program(&c, &native, &p, &st, &io, &res, &SpirvOptions::default())
    }

    #[test]
    fn local_waves_refuses_cndmask_on_numeric_mask() {
        let words: &[u32] = &[
            sop1(S_MOV_B32, 4, int(5)),
            sop1(S_MOV_B32, 5, int(0)),
            0xd501_0001,
            (4 << 18) | (v(0) << 9) | int(1),
            sop1(0x10, 6, EXEC_LO),
            vop1(V_MOV_B32, 2, 6),
            0xd834_0000,
            0x0000_0102,
            S_ENDPGM,
        ];
        assert_disasm(
            words,
            &[
                "s_mov_b32 s4, 5",
                "s_mov_b32 s5, 0",
                "v_cndmask_b32 v1, 1, v0, s[4:5]",
                "s_bcnt1_i32_b64 s6, exec",
                "v_mov_b32 v2, s6",
                "ds_write_b32 v2, v1",
                "s_endpgm",
            ],
        );
        with_host_wave32(true, || {
            let err = dxil_lower::with_local_waves(|| emit_cs_words(words, [64, 1, 1], 1 << 15))
                .expect_err("numeric mask v_cndmask must fail under local_waves");
            match err {
                crate::ShaderError::Unsupported { what, .. } => {
                    assert_eq!(what, "a constant lane mask in a half-wave");
                }
                other => panic!("unexpected error: {other:?}"),
            }
        });
    }

    #[test]
    fn local_waves_refuses_cached_ballot_read_by_disallowed_op() {
        let words: &[u32] = &[
            vopc(V_CMP_GT_U32, int(4), 0),
            sop1(0x10, 4, VCC),
            sop2(0x0e, 5, VCC, 4),
            vop1(V_MOV_B32, 1, 5),
            vop1(V_MOV_B32, 2, int(0)),
            0xd834_0000,
            0x0000_0102,
            S_ENDPGM,
        ];
        assert_disasm(
            words,
            &[
                "v_cmp_gt_u32 vcc, 4, v0",
                "s_bcnt1_i32_b64 s4, vcc",
                "s_and_b32 s5, vcc_lo, s4",
                "v_mov_b32 v1, s5",
                "v_mov_b32 v2, 0",
                "ds_write_b32 v2, v1",
                "s_endpgm",
            ],
        );
        with_host_wave32(true, || {
            let err = dxil_lower::with_local_waves(|| emit_cs_words(words, [64, 1, 1], 1 << 15))
                .expect_err("cached ballot read by s_and_b32 must fail under local_waves");
            match err {
                crate::ShaderError::Unsupported { what, .. } => {
                    assert_eq!(what, "a lane mask read as data in a half-wave");
                }
                other => panic!("unexpected error: {other:?}"),
            }
            let ok = dxil_lower::with_local_waves_any(|| emit_cs_words(words, [64, 1, 1], 1 << 15))
                .expect("local_waves_any allows mask data reads");
            assert_eq!(ok.required_subgroup_size, Some(32));
        });
    }

    #[test]
    fn non_waterfall_readfirstlane_only_with_unbarriered_lds_does_not_stick_at_64() {
        let words: &[u32] = &[
            vopc(V_CMP_GT_U32, int(4), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC),
            sopp_branch(S_CBRANCH_EXECZ, 0x08, 0x20),
            vop1(V_MOV_B32, 2, int(0)),
            0xd834_0000,
            0x0000_0002,
            0xd8d8_0000,
            0x0300_0002,
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            vop1(V_READFIRSTLANE_B32, 4, v(0)),
            S_ENDPGM,
        ];
        with_host_wave32(true, || {
            let (_, plan) = plan_cs(words, true, [128, 1, 1], 1 << 15);
            assert!(!plan.split_wave64);
            assert_eq!(plan.required_subgroup_size, None);
        });
    }
