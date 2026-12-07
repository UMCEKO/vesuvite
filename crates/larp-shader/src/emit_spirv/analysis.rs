use super::*;

pub(super) fn program_writes_uavs(p: &Program) -> bool {
    p.blocks.iter().any(|blk| {
        blk.insts.iter().any(|inst| {
            let name = inst.name();
            name.starts_with("image_store")
                || name.starts_with("image_atomic")
                || name.starts_with("buffer_store")
                || name.starts_with("buffer_atomic")
                || name.starts_with("tbuffer_store")
                || name.starts_with("global_store")
                || name.starts_with("global_atomic")
                || name.starts_with("flat_store")
                || name.starts_with("flat_atomic")
        })
    })
}

pub(super) fn program_needs_device_barrier(p: &Program, native: &NativeProgram) -> bool {
    let mut has_barrier = false;
    for blk in &p.blocks {
        for inst in &blk.insts {
            let name = inst.name();
            if name == "s_barrier" {
                has_barrier = true;
            }
            if name.starts_with("image_atomic")
                || name.starts_with("buffer_atomic")
                || name.starts_with("global_atomic")
                || name.starts_with("flat_atomic")
                || matches!(
                    name,
                    "buffer_gl0_inv"
                        | "buffer_gl1_inv"
                        | "s_gl1_inv"
                        | "s_dcache_inv"
                        | "s_dcache_wb"
                        | "ds_gws_barrier"
                )
                || name.starts_with("s_dcache_discard")
            {
                return true;
            }
            let coherent = match &inst.fields {
                Fields::Buffer { cache, .. }
                | Fields::Image { cache, .. }
                | Fields::Flat { cache, .. }
                | Fields::Smem { cache, .. } => {
                    cache.glc || cache.dlc || (cache.slc && name.contains("store"))
                }
                Fields::Ds { gds, .. } => *gds,
                _ => false,
            };
            if coherent {
                return true;
            }
        }
    }
    if has_barrier
        && let Ok(raw) = crate::gfx10::decode(&native.patched_code())
        && raw
            .iter()
            .any(|inst| matches!(inst.name(), Some("s_waitcnt_vscnt" | "s_wait_idle")))
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, ExportPatch};

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn b3_device_barrier_detects_s_wait_idle_and_uses_patched_code() {
        let s_nop = 0xbf80_0000u32;
        let s_endpgm = 0xbf81_0000u32;
        let s_barrier = 0xbf8a_0000u32;
        let s_wait_idle = 0xbfa2_0000u32;

        let cs_plain = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                threads: [32, 1, 1],
                rsrc2: 0,
            }),
            code: words_to_bytes(&[s_barrier, s_endpgm]),
        };
        let p_plain = crate::spill::build(&cs_plain).expect("build plain barrier cs");
        assert!(
            !program_needs_device_barrier(&p_plain, &cs_plain),
            "plain s_barrier without waitcnt_vscnt/wait_idle must not force device barrier"
        );

        let cs_wait_idle = NativeProgram {
            code: words_to_bytes(&[s_wait_idle, s_barrier, s_endpgm]),
            ..cs_plain
        };
        let p_wait_idle = crate::spill::build(&cs_wait_idle).expect("build wait_idle cs");
        assert!(
            program_needs_device_barrier(&p_wait_idle, &cs_wait_idle),
            "s_wait_idle with s_barrier must require device barrier"
        );

        let ps_patched = NativeProgram {
            stage: HwStage::Ps,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![ExportPatch {
                    mrt: 0,
                    offset: 0,
                    code: vec![s_wait_idle],
                }],
            },
            code: words_to_bytes(&[s_nop, s_barrier, s_endpgm]),
        };
        let p_patched = crate::spill::build(&ps_patched).expect("build patched ps");
        assert!(
            program_needs_device_barrier(&p_patched, &ps_patched),
            "program_needs_device_barrier must decode native.patched_code()"
        );
    }
}
