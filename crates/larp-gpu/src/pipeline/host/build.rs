#[allow(unused_imports)]
use super::*;

/// How a graphics pipeline's warm ended: already resident, compiled now (with its fingerprint if known), or failed.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmOutcome {
    Resident,
    Warmed(Option<[u8; 16]>),
    Failed,
}

#[cfg(target_os = "linux")]
impl WarmOutcome {
    pub(crate) fn ok(self) -> bool {
        !matches!(self, Self::Failed)
    }
}

#[cfg(target_os = "linux")]
pub(crate) static STAGE_LINKS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(target_os = "linux")]
pub(crate) static WARM_LIBS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(target_os = "linux")]
pub(crate) static WARM_DRIVER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LinkOutcome {
    Linked,
    Unchanged,
    Skipped,
    Failed(String),
}

/// Relocates `ps_bc`'s inputs onto the producer's output locations, the same way for live draws and prewarm.
#[cfg(target_os = "linux")]
pub(super) fn link_pixel_stage(
    first_bc: &larp_gpu_abi::ShaderBytecode,
    first_spv: Option<&larp_shader::emit_spirv::SpirvShader>,
    ps_bc: &mut larp_gpu_abi::ShaderBytecode,
    ps_spv: Option<&larp_shader::emit_spirv::SpirvShader>,
) -> LinkOutcome {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(prod) = first_spv else { return LinkOutcome::Skipped };
    if ps_bc.bytes.len() < 20 || !ps_bc.bytes.len().is_multiple_of(4) {
        return LinkOutcome::Skipped;
    }
    let prod_outs: std::borrow::Cow<'_, [larp_shader::emit_spirv::IoSemantic]> = if prod.prim_output_semantics.is_empty() {
        std::borrow::Cow::Borrowed(&prod.output_semantics)
    } else {
        let mut all = Vec::with_capacity(prod.output_semantics.len() + prod.prim_output_semantics.len());
        all.extend_from_slice(&prod.output_semantics);
        all.extend_from_slice(&prod.prim_output_semantics);
        std::borrow::Cow::Owned(all)
    };
    let ps_inputs = ps_spv.map_or(&[][..], |s| &s.input_semantics[..]);
    let linked = larp_shader::emit_spirv::link_stage_io(
        &spirv_words(&first_bc.bytes),
        &prod_outs,
        &spirv_words(&ps_bc.bytes),
        ps_inputs,
    );
    match linked {
        Ok(Some(linked)) => {
            let bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
            let h = blake3::hash(&bytes);
            ps_bc.hash = u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default());
            ps_bc.bytes = Arc::from(bytes);
            STAGE_LINKS[0].fetch_add(1, Relaxed);
            LinkOutcome::Linked
        }
        Ok(None) => {
            STAGE_LINKS[1].fetch_add(1, Relaxed);
            LinkOutcome::Unchanged
        }
        Err(e) => {
            STAGE_LINKS[2].fetch_add(1, Relaxed);
            LinkOutcome::Failed(e.to_string())
        }
    }
}

#[cfg(target_os = "linux")]
impl HostPipeline {
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        super::super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse("only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        let host = host()?;
        let backend = host.backend();
        let caps = host.caps();
        if mesh.is_some() && !caps.mesh_shaders {
            return refuse("the host GPU has no mesh shaders", shaders);
        }
        let hash_key = |name: &str| {
            let h = blake3::hash(name.as_bytes());
            u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
        };
        if let Some(cs) = compute {
            let translated = cs.translated()?;
            let (bc, spv) = spirv_bytecode(cs, translated, larp_gpu_abi::ShaderStage::Compute, false)?;
            let schema = stage_schema(&translated.host, spv.as_deref(), 0, true);
            let stage_meta = build_stage_meta(cs, translated, spv.as_deref(), false, true);
            let name = super::super::blobs::name("compute-spv", &[], &[&bc.bytes], "");
            let desc = larp_gpu_abi::ComputePipelineDesc {
                cs: bc,
                schema,
                cache_key: hash_key(&name),
            };
            let id = match super::super::blobs::pipeline(&name, "compute", || backend.create_compute_pipeline(&desc)) {
                Ok(id) => id,
                Err(_) if super::super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host compute pipeline: refused");
                    backend.flush_debug_messages();
                    return None;
                }
            };
            backend.set_pipeline_debug_name(id, &format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                id,
                stages: vec![stage_meta],
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                card_name: std::sync::OnceLock::new(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = g.depth_bounds && caps.depth_bounds;
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        let (first_shader, first_stage) = match (mesh, find("vertex")) {
            (Some(ms), _) => (ms, larp_gpu_abi::ShaderStage::Mesh),
            (None, Some(vs)) => (vs, larp_gpu_abi::ShaderStage::Vertex),
            (None, None) => return refuse("no vertex or mesh shader", shaders),
        };
        let first_tr = first_shader.translated()?;
        let (first_bc, first_spv) = spirv_bytecode(first_shader, first_tr, first_stage, false)?;
        let stage0_schema = stage_schema(&first_tr.host, first_spv.as_deref(), 1, false);
        let mut bound = vec![build_stage_meta(first_shader, first_tr, first_spv.as_deref(), false, false)];
        let (ps_bc, ps_spv, ps_schema, quad_stage_added) = if let Some(ps) = find("pixel") {
            let ps_tr = if quad { ps.quad_translated()? } else { ps.translated()? };
            let (mut bc, spv) = spirv_bytecode(ps, ps_tr, larp_gpu_abi::ShaderStage::Pixel, quad)?;
            if let LinkOutcome::Failed(e) = link_pixel_stage(&first_bc, first_spv.as_deref(), &mut bc, spv.as_deref()) {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "stage IO linking failed, using unlinked pixel SPIR-V"
                );
            }
            let schema = stage_schema(&ps_tr.host, spv.as_deref(), 5, false);
            bound.push(build_stage_meta(ps, ps_tr, spv.as_deref(), quad, false));
            (Some(bc), spv, schema, false)
        } else if quad {
            match larp_shader::emit_spirv::quad_mask_ps_spirv(&first_shader.container) {
                Ok(spv) => {
                    let bc = larp_gpu_abi::ShaderBytecode {
                        target: larp_gpu_abi::ShaderTarget::Spirv,
                        stage: larp_gpu_abi::ShaderStage::Pixel,
                        bytes: Arc::from(spv.spirv_bytes()),
                        hash: first_bc.hash ^ 0x51a4_0001,
                        required_subgroup_size: spv.required_subgroup_size,
                    };
                    (Some(bc), None, larp_gpu_abi::StageBindingSchema::default(), true)
                }
                Err(_) => (None, None, larp_gpu_abi::StageBindingSchema::default(), false),
            }
        } else {
            (None, None, larp_gpu_abi::StageBindingSchema::default(), false)
        };
        let rect_gs = if mesh.is_none() && g.topology == RECTANGLES as u32 {
            first_spv.as_deref().and_then(|vs_spv| {
                match larp_shader::emit_spirv::rect_list_gs_for_spirv(vs_spv, ps_spv.as_deref()) {
                    Ok(words) => {
                        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let h = blake3::hash(&bytes);
                        let hash = u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default());
                        Some(larp_gpu_abi::ShaderBytecode {
                            target: larp_gpu_abi::ShaderTarget::Spirv,
                            stage: larp_gpu_abi::ShaderStage::Geometry,
                            bytes: Arc::from(bytes),
                            hash,
                            required_subgroup_size: None,
                        })
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back");
                        None
                    }
                }
            })
        } else {
            None
        };
        let topology_type = match g.topology {
            1 => larp_gpu_abi::PrimitiveTopologyType::Point,
            2 => larp_gpu_abi::PrimitiveTopologyType::Line,
            3 | 19 | 32 => larp_gpu_abi::PrimitiveTopologyType::Triangle,
            4 => larp_gpu_abi::PrimitiveTopologyType::Patch,
            _ => larp_gpu_abi::PrimitiveTopologyType::Undefined,
        };
        let kind = if mesh.is_some() { "mesh" } else { "graphics" };
        let ps_bytes: &[u8] = ps_bc.as_ref().map_or(&[], |b| &b.bytes);
        let fallback_name = super::super::blobs::name(kind, &[], &[&first_bc.bytes, ps_bytes], &state);
        let name = match rect_gs.as_ref() {
            Some(gs) => super::super::blobs::name("graphics rectangles", &[], &[&first_bc.bytes, ps_bytes, &gs.bytes], &state),
            None => fallback_name.clone(),
        };
        let (vs, ms) = if mesh.is_some() { (None, Some(first_bc)) } else { (Some(first_bc), None) };
        let had_gs = rect_gs.is_some();
        let mut desc = larp_gpu_abi::GraphicsPipelineDesc {
            vs,
            ms,
            ps: ps_bc,
            gs: rect_gs,
            stage0_schema,
            ps_schema,
            blend: host_blend_abi(&g.blend, &g.targets),
            sample_mask,
            rasterizer: g.rasterizer,
            depth_stencil: g.depth1(depth_bounds),
            input_layout: if mesh.is_some() {
                Vec::new()
            } else {
                let sems = first_spv.as_deref().map_or(&[][..], |s| &s.input_semantics[..]);
                match_input_layout(&g.inputs, sems)
            },
            strip_cut: g.strip_cut,
            topology_type,
            rt_formats: g.targets,
            dsv_format: g.depth_format,
            sample_desc: g.samples,
            quad_mask: quad.then_some(0xff),
            cache_key: hash_key(&name),
        };
        let mut made = super::super::blobs::pipeline(&name, kind, || backend.create_graphics_pipeline(&desc));
        if made.is_err() && !super::super::blobs::passed_over() && desc.gs.is_some() {
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            backend.flush_debug_messages();
            desc.gs = None;
            desc.cache_key = hash_key(&fallback_name);
            made = super::super::blobs::pipeline(&fallback_name, kind, || backend.create_graphics_pipeline(&desc));
        }
        let id = match made {
            Ok(id) => id,
            Err(_) if super::super::blobs::passed_over() => return None,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, kind, "host pipeline: refused");
                backend.flush_debug_messages();
                return None;
            }
        };
        if let Some((pre, frag)) = warm_stage_keys(shaders, g, quad) {
            let ffp = frag_fp(&desc);
            if desc.gs.is_some() == had_gs {
                record_lib_fps(Some(&pre), &frag, Some(pre_fp(&desc)), ffp);
                record_warmed_stages(Some(pre), frag);
            } else {
                record_lib_fps(None, &frag, None, ffp);
                record_warmed_stages(None, frag);
            }
        }
        backend.set_pipeline_debug_name(id, &format!("{shaders:?}"));
        Some(HostPipeline {
            compute: false,
            mesh: mesh.is_some(),
            id,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: if mesh.is_some() { 0 } else { g.slots() },
            inputs: if mesh.is_some() { Vec::new() } else { g.elements() },
            rects: desc.gs.is_some(),
            state: String::new(),
            samples: g.samples.count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage_added,
            card_name: std::sync::OnceLock::new(),
        })
    }

    #[allow(dead_code)]
    pub(crate) fn warm_fingerprint(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<[u8; 16]> {
        if let [cs] = shaders
            && cs.stage == "compute"
        {
            let mut hasher = blake3::Hasher::new();
            let (bc, _) = spirv_bytecode(cs, cs.translated()?, larp_gpu_abi::ShaderStage::Compute, false)?;
            hasher.update(b"compute");
            hasher.update(&(bc.bytes.len() as u64).to_le_bytes());
            hasher.update(&bc.bytes);
            hasher.update(format!("{:?}", bc.required_subgroup_size).as_bytes());
            let mut fp = [0u8; 16];
            fp.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
            return Some(fp);
        }
        let g = g?;
        let (pre, frag) = warm_stage_keys(shaders, g, quad)?;
        if let Some(fp) = Self::resident_fingerprint(&pre, &frag) {
            return Some(fp);
        }
        let desc = Self::warm_desc(shaders, g, quad)?;
        let (a, b) = (pre_fp(&desc), frag_fp(&desc));
        record_lib_fps(Some(&pre), &frag, Some(a), b);
        Some(combine_fp(a, b))
    }

    pub(crate) fn warm_graphics(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> WarmOutcome {
        Self::warm_graphics_pinned(shaders, g, quad, false)
    }

    pub(crate) fn warm_graphics_pinned(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        pin: bool,
    ) -> WarmOutcome {
        use std::sync::atomic::Ordering::Relaxed;
        let _zone = larp_tracy::zone!("host pipeline warm", "{shaders:?}");
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return WarmOutcome::Failed;
        }
        let mesh = find("mesh");
        let Some(host) = host() else { return WarmOutcome::Failed };
        let backend = host.backend();
        let caps = host.caps();
        if mesh.is_some() && !caps.mesh_shaders {
            return WarmOutcome::Failed;
        }
        let Some(g) = g else { return WarmOutcome::Failed };
        let Some((pre_rast_key, frag_key)) = warm_stage_keys(shaders, g, quad) else {
            return WarmOutcome::Failed;
        };
        if stages_already_warmed(&pre_rast_key, &frag_key) {
            return WarmOutcome::Resident;
        }
        let Some(mut desc) = Self::warm_desc(shaders, g, quad) else { return WarmOutcome::Failed };
        let warm = |desc: &larp_gpu_abi::GraphicsPipelineDesc| {
            let start = std::time::Instant::now();
            let ok = backend.warm_graphics_pipeline_pinned(desc, pin).is_ok();
            WARM_DRIVER_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            ok
        };
        let (pfp, ffp) = (pre_fp(&desc), frag_fp(&desc));
        if warm(&desc) {
            record_lib_fps(Some(&pre_rast_key), &frag_key, Some(pfp), ffp);
            record_warmed_stages(Some(pre_rast_key), frag_key);
            WARM_LIBS[0].fetch_add(1, Relaxed);
            return WarmOutcome::Warmed(Some(combine_fp(pfp, ffp)));
        }
        if desc.gs.is_some() {
            desc.gs = None;
            if warm(&desc) {
                let (pfp2, ffp2) = (pre_fp(&desc), frag_fp(&desc));
                record_lib_fps(None, &frag_key, None, ffp2);
                record_warmed_stages(None, frag_key);
                WARM_LIBS[0].fetch_add(1, Relaxed);
                return WarmOutcome::Warmed(Some(combine_fp(pfp2, ffp2)));
            }
        }
        if !super::super::blobs::linux_probing() {
            WARM_LIBS[1].fetch_add(1, Relaxed);
        }
        WarmOutcome::Failed
    }

    /// The fingerprint of an already recorded library pair: a memory lookup that never touches SPIR-V.
    pub(crate) fn resident_fingerprint(pre: &WarmPreRastKey, frag: &WarmFragKey) -> Option<[u8; 16]> {
        lib_fps(pre, frag).map(|(a, b)| combine_fp(a, b))
    }

    pub(crate) fn trim_pipeline_libraries() -> (usize, usize) {
        host().map_or((0, 0), |h| h.backend().trim_pipeline_libraries())
    }

    fn warm_desc(shaders: &[Arc<Shader>], g: &GraphicsState, quad: bool) -> Option<larp_gpu_abi::GraphicsPipelineDesc> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let mesh = find("mesh");
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let (first_shader, first_stage) = match (mesh, find("vertex")) {
            (Some(ms), _) => (ms, larp_gpu_abi::ShaderStage::Mesh),
            (None, Some(vs)) => (vs, larp_gpu_abi::ShaderStage::Vertex),
            (None, None) => return None,
        };
        let first_tr = first_shader.translated()?;
        let (first_bc, first_spv) = spirv_bytecode(first_shader, first_tr, first_stage, false)?;
        let stage0_schema = stage_schema_warm(&first_tr.host, 1);
        let (ps_bc, ps_spv, ps_schema) = if let Some(ps) = find("pixel") {
            let ps_tr = if quad { ps.quad_translated()? } else { ps.translated()? };
            let (mut bc, spv) = spirv_bytecode(ps, ps_tr, larp_gpu_abi::ShaderStage::Pixel, quad)?;
            let _ = link_pixel_stage(&first_bc, first_spv.as_deref(), &mut bc, spv.as_deref());
            let schema = stage_schema_warm(&ps_tr.host, 5);
            (Some(bc), spv, schema)
        } else if quad {
            match larp_shader::emit_spirv::quad_mask_ps_spirv(&first_shader.container) {
                Ok(spv) => {
                    let bc = larp_gpu_abi::ShaderBytecode {
                        target: larp_gpu_abi::ShaderTarget::Spirv,
                        stage: larp_gpu_abi::ShaderStage::Pixel,
                        bytes: Arc::from(spv.spirv_bytes()),
                        hash: first_bc.hash ^ 0x51a4_0001,
                        required_subgroup_size: spv.required_subgroup_size,
                    };
                    (Some(bc), None, larp_gpu_abi::StageBindingSchema::default())
                }
                Err(_) => (None, None, larp_gpu_abi::StageBindingSchema::default()),
            }
        } else {
            (None, None, larp_gpu_abi::StageBindingSchema::default())
        };
        let rect_gs = if mesh.is_none() && g.topology == RECTANGLES as u32 {
            first_spv.as_deref().and_then(|vs_spv| {
                larp_shader::emit_spirv::rect_list_gs_for_spirv(vs_spv, ps_spv.as_deref()).ok().map(|words| {
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let h = blake3::hash(&bytes);
                    let hash = u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default());
                    larp_gpu_abi::ShaderBytecode {
                        target: larp_gpu_abi::ShaderTarget::Spirv,
                        stage: larp_gpu_abi::ShaderStage::Geometry,
                        bytes: Arc::from(bytes),
                        hash,
                        required_subgroup_size: None,
                    }
                })
            })
        } else {
            None
        };
        let topology_type = match g.topology {
            1 => larp_gpu_abi::PrimitiveTopologyType::Point,
            2 => larp_gpu_abi::PrimitiveTopologyType::Line,
            3 | 19 | 32 => larp_gpu_abi::PrimitiveTopologyType::Triangle,
            4 => larp_gpu_abi::PrimitiveTopologyType::Patch,
            _ => larp_gpu_abi::PrimitiveTopologyType::Undefined,
        };
        let (vs, ms) = if mesh.is_some() { (None, Some(first_bc)) } else { (Some(first_bc), None) };
        Some(larp_gpu_abi::GraphicsPipelineDesc {
            vs,
            ms,
            ps: ps_bc,
            gs: rect_gs,
            stage0_schema,
            ps_schema,
            blend: larp_gpu_abi::BlendDesc {
                alpha_to_coverage_enable: g.blend.alpha_to_coverage_enable,
                ..Default::default()
            },
            sample_mask,
            rasterizer: g.rasterizer,
            depth_stencil: Default::default(),
            input_layout: Vec::new(),
            strip_cut: g.strip_cut,
            topology_type,
            rt_formats: g.targets,
            dsv_format: g.depth_format,
            sample_desc: g.samples,
            quad_mask: quad.then_some(0xff),
            cache_key: 0,
        })
    }
}

#[cfg(target_os = "linux")]
fn hash_stage(h: &mut blake3::Hasher, tag: u8, bc: Option<&larp_gpu_abi::ShaderBytecode>) {
    let Some(bc) = bc else {
        h.update(&[tag, 0]);
        return;
    };
    h.update(&[tag, 1, bc.stage as u8]);
    h.update(&(bc.bytes.len() as u64).to_le_bytes());
    h.update(&bc.bytes);
    match bc.required_subgroup_size {
        Some(n) => h.update(&[1]).update(&n.to_le_bytes()),
        None => h.update(&[0]),
    };
}

#[cfg(target_os = "linux")]
fn hash_static_samplers(h: &mut blake3::Hasher, samplers: &[larp_gpu_abi::StaticSamplerDesc]) {
    h.update(&(samplers.len() as u64).to_le_bytes());
    for s in samplers {
        for word in [
            s.filter,
            s.address_u,
            s.address_v,
            s.address_w,
            s.mip_lod_bias.to_bits(),
            s.max_anisotropy,
            s.comparison_func,
            s.border_color,
            s.min_lod.to_bits(),
            s.max_lod.to_bits(),
            s.shader_register,
            s.register_space,
            s.shader_visibility,
        ] {
            h.update(&word.to_le_bytes());
        }
    }
}

#[cfg(target_os = "linux")]
fn finish_fp(h: &blake3::Hasher) -> [u8; 16] {
    let mut fp = [0u8; 16];
    fp.copy_from_slice(&h.finalize().as_bytes()[..16]);
    fp
}

/// What the backend's pre-rasterization library is built from: stage 0, the geometry stage, its rasterizer key and samplers.
#[cfg(target_os = "linux")]
fn pre_fp(desc: &larp_gpu_abi::GraphicsPipelineDesc) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-gpl-pre-v1");
    let is_mesh = desc.ms.is_some();
    h.update(&[u8::from(is_mesh)]);
    hash_stage(&mut h, b's', if is_mesh { desc.ms.as_ref() } else { desc.vs.as_ref() });
    hash_stage(&mut h, b'g', desc.gs.as_ref());
    h.update(&desc.rasterizer.fill_mode.to_le_bytes());
    h.update(&[u8::from(desc.rasterizer.depth_clip_enable != 0)]);
    hash_static_samplers(&mut h, &desc.stage0_schema.static_samplers);
    finish_fp(&h)
}

/// What the backend's fragment-shader library is built from: the linked pixel stage, depth format, samples and samplers.
#[cfg(target_os = "linux")]
fn frag_fp(desc: &larp_gpu_abi::GraphicsPipelineDesc) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-gpl-frag-v1");
    hash_stage(&mut h, b'p', desc.ps.as_ref());
    let sample_count = desc.sample_desc.count.max(1);
    h.update(&desc.dsv_format.0.to_le_bytes());
    h.update(&sample_count.to_le_bytes());
    h.update(&normalized_sample_mask(desc.sample_mask, sample_count).to_le_bytes());
    h.update(&[u8::from(desc.blend.alpha_to_coverage_enable != 0)]);
    hash_static_samplers(&mut h, &desc.ps_schema.static_samplers);
    finish_fp(&h)
}

#[cfg(target_os = "linux")]
fn combine_fp(pre: [u8; 16], frag: [u8; 16]) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-gpl-fp-v2");
    h.update(&pre);
    h.update(&frag);
    finish_fp(&h)
}

#[cfg(all(test, target_os = "linux"))]
mod fp_tests {
    use std::sync::Arc;

    use larp_gpu_abi::{GraphicsPipelineDesc, ShaderBytecode, ShaderStage, ShaderTarget};
    use larp_shader::emit_spirv::{IoSemantic, SpirvCapabilities, SpirvShader};

    use super::{LinkOutcome, combine_fp, frag_fp, link_pixel_stage, pre_fp};

    const HEADER: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 16, 0];

    fn bytes_of(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn bc(stage: ShaderStage, bytes: Vec<u8>) -> ShaderBytecode {
        ShaderBytecode { target: ShaderTarget::Spirv, stage, bytes: Arc::from(bytes), hash: 1, required_subgroup_size: None }
    }

    fn desc() -> GraphicsPipelineDesc {
        GraphicsPipelineDesc {
            vs: Some(bc(ShaderStage::Vertex, bytes_of(&HEADER))),
            ms: None,
            ps: Some(bc(ShaderStage::Pixel, bytes_of(&[HEADER[0], HEADER[1], 0, 8, 0]))),
            gs: None,
            stage0_schema: Default::default(),
            ps_schema: Default::default(),
            blend: Default::default(),
            sample_mask: u32::MAX,
            rasterizer: Default::default(),
            depth_stencil: Default::default(),
            input_layout: Vec::new(),
            strip_cut: Default::default(),
            topology_type: Default::default(),
            rt_formats: Default::default(),
            dsv_format: Default::default(),
            sample_desc: Default::default(),
            quad_mask: None,
            cache_key: 0,
        }
    }

    fn semantic(location: u32, var_id: u32) -> IoSemantic {
        IoSemantic {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 0,
            row: 0,
            col: 0,
            cols: 4,
            location,
            component: 0,
            per_primitive: false,
            var_id,
        }
    }

    fn spv(inputs: Vec<IoSemantic>, outputs: Vec<IoSemantic>) -> SpirvShader {
        SpirvShader {
            stage: larp_shader::HwStage::Vs,
            spirv: Vec::new(),
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            uses_bda_user_data: false,
            uses_globals_table: false,
            rtas_mask: 0,
            rt_instances_mask: 0,
            capabilities: SpirvCapabilities::default(),
            user_data: Vec::new(),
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
            input_semantics: inputs,
            output_semantics: outputs,
            prim_output_semantics: Vec::new(),
        }
    }

    #[test]
    fn library_fps_ignore_state_outside_backend_keys() {
        let base = desc();
        let (pre, frag) = (pre_fp(&base), frag_fp(&base));
        let mut d = desc();
        d.blend.render_target[0].blend_enable = 1;
        d.blend.render_target[0].render_target_write_mask = 0x3;
        d.blend.independent_blend_enable = 1;
        d.rt_formats.rt_formats[0] = larp_gpu_abi::DxgiFormat(28);
        d.rt_formats.num_render_targets = 1;
        d.rasterizer.cull_mode = 3;
        d.rasterizer.depth_bias = 7;
        d.depth_stencil.base.depth_enable = 1;
        d.cache_key = 99;
        assert_eq!(pre_fp(&d), pre);
        assert_eq!(frag_fp(&d), frag);
        let mut d = desc();
        d.sample_mask = 1;
        assert_eq!(frag_fp(&d), frag, "bits past the sample count are normalized away");
    }

    #[test]
    fn library_fps_follow_their_backend_keys() {
        let base = desc();
        let (pre, frag) = (pre_fp(&base), frag_fp(&base));
        let frag_only: [fn(&mut GraphicsPipelineDesc); 4] = [
            |d| d.dsv_format = larp_gpu_abi::DxgiFormat(40),
            |d| d.sample_mask = 0,
            |d| d.blend.alpha_to_coverage_enable = 1,
            |d| d.ps = Some(bc(ShaderStage::Pixel, bytes_of(&[HEADER[0], HEADER[1], 0, 9, 0]))),
        ];
        for change in frag_only {
            let mut d = desc();
            change(&mut d);
            assert_eq!(pre_fp(&d), pre);
            assert_ne!(frag_fp(&d), frag);
        }
        let pre_only: [fn(&mut GraphicsPipelineDesc); 4] = [
            |d| d.rasterizer.fill_mode = 2,
            |d| d.rasterizer.depth_clip_enable = 1,
            |d| d.vs = Some(bc(ShaderStage::Vertex, bytes_of(&[HEADER[0], HEADER[1], 0, 17, 0]))),
            |d| d.gs = Some(bc(ShaderStage::Geometry, bytes_of(&HEADER))),
        ];
        for change in pre_only {
            let mut d = desc();
            change(&mut d);
            assert_ne!(pre_fp(&d), pre);
            assert_eq!(frag_fp(&d), frag);
        }
        let mut d = desc();
        d.ps = None;
        assert_ne!(frag_fp(&d), frag);
    }

    #[test]
    fn combine_fp_is_deterministic_and_sensitive_to_both_halves() {
        let (a, b) = ([1u8; 16], [2u8; 16]);
        assert_eq!(combine_fp(a, b), combine_fp(a, b));
        assert_ne!(combine_fp(a, b), combine_fp([3; 16], b));
        assert_ne!(combine_fp(a, b), combine_fp(a, [3; 16]));
        assert_ne!(combine_fp(a, b), combine_fp(b, a));
    }

    #[test]
    fn link_pixel_stage_skips_without_producer_or_valid_words() {
        let producer = spv(Vec::new(), vec![semantic(0, 0)]);
        let first = bc(ShaderStage::Vertex, bytes_of(&HEADER));
        let mut ps = bc(ShaderStage::Pixel, bytes_of(&HEADER));
        assert_eq!(link_pixel_stage(&first, None, &mut ps, None), LinkOutcome::Skipped);
        let mut short = bc(ShaderStage::Pixel, bytes_of(&HEADER[..4]));
        assert_eq!(link_pixel_stage(&first, Some(&producer), &mut short, None), LinkOutcome::Skipped);
        let mut ragged = bc(ShaderStage::Pixel, [bytes_of(&HEADER), vec![0, 0]].concat());
        assert_eq!(link_pixel_stage(&first, Some(&producer), &mut ragged, None), LinkOutcome::Skipped);
        let mut bad = bc(ShaderStage::Pixel, bytes_of(&[0, 0, 0, 0, 0]));
        assert!(matches!(link_pixel_stage(&first, Some(&producer), &mut bad, None), LinkOutcome::Failed(_)));
        assert_eq!(bad.bytes.as_ref(), bytes_of(&[0, 0, 0, 0, 0]).as_slice());
    }

    #[test]
    fn link_pixel_stage_gives_live_and_warm_the_same_pixel_stage() {
        let producer = spv(Vec::new(), vec![semantic(0, 0)]);
        let consumer = spv(vec![semantic(1, 10)], Vec::new());
        let first = bc(ShaderStage::Vertex, bytes_of(&HEADER));
        let unlinked = bc(ShaderStage::Pixel, bytes_of(&[HEADER[0], HEADER[1], 0, 16, 0, (4 << 16) | 71, 10, 30, 1]));
        let mut live_ps = unlinked.clone();
        let mut warm_ps = unlinked.clone();
        assert_eq!(link_pixel_stage(&first, Some(&producer), &mut live_ps, Some(&consumer)), LinkOutcome::Linked);
        assert_eq!(link_pixel_stage(&first, Some(&producer), &mut warm_ps, Some(&consumer)), LinkOutcome::Linked);
        assert_ne!(live_ps.bytes, unlinked.bytes);
        assert_ne!(live_ps.hash, unlinked.hash);
        assert_eq!(live_ps, warm_ps);
        let mut live = desc();
        live.ps = Some(live_ps);
        live.blend.render_target[0].blend_enable = 1;
        live.rt_formats.num_render_targets = 1;
        let mut warm = desc();
        warm.ps = Some(warm_ps);
        assert_eq!(frag_fp(&live), frag_fp(&warm));
        let mut same = unlinked.clone();
        let matching = spv(vec![semantic(0, 10)], Vec::new());
        assert_eq!(link_pixel_stage(&first, Some(&producer), &mut same, Some(&matching)), LinkOutcome::Unchanged);
        assert_eq!(same, unlinked);
    }
}
