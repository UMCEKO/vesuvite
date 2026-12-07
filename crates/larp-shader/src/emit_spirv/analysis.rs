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
        && let Ok(raw) = crate::gfx10::decode(&native.code)
        && raw.iter().any(|inst| inst.name() == Some("s_waitcnt_vscnt"))
    {
        return true;
    }
    false
}
