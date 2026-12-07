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
