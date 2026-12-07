#[allow(unused_imports)]
use super::*;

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
            if let Some(prod) = first_spv.as_deref()
                && bc.bytes.len() >= 20
                && bc.bytes.len() % 4 == 0
            {
                let prod_outs: std::borrow::Cow<'_, [larp_shader::emit_spirv::IoSemantic]> =
                    if prod.prim_output_semantics.is_empty() {
                        std::borrow::Cow::Borrowed(&prod.output_semantics)
                    } else {
                        let mut all = Vec::with_capacity(
                            prod.output_semantics.len() + prod.prim_output_semantics.len(),
                        );
                        all.extend_from_slice(&prod.output_semantics);
                        all.extend_from_slice(&prod.prim_output_semantics);
                        std::borrow::Cow::Owned(all)
                    };
                let ps_inputs = spv.as_deref().map_or(&[][..], |s| &s.input_semantics[..]);
                let ps_words: std::borrow::Cow<'_, [u32]> = match spv.as_deref() {
                    Some(s) if !s.spirv.is_empty() => std::borrow::Cow::Borrowed(&s.spirv),
                    _ => std::borrow::Cow::Owned(
                        bc.bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect(),
                    ),
                };
                match larp_shader::emit_spirv::link_stage_io(
                    &prod.spirv,
                    &prod_outs,
                    &ps_words,
                    ps_inputs,
                ) {
                    Ok(Some(linked)) => {
                        let bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let h = blake3::hash(&bytes);
                        bc.hash =
                            u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default());
                        bc.bytes = Arc::from(bytes);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            ?shaders,
                            "stage IO linking failed, using unlinked pixel SPIR-V"
                        );
                    }
                }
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
        let mut hasher = blake3::Hasher::new();
        if let [cs] = shaders
            && cs.stage == "compute"
        {
            let (bc, _) = spirv_bytecode(cs, cs.translated()?, larp_gpu_abi::ShaderStage::Compute, false)?;
            hasher.update(b"compute");
            hasher.update(&(bc.bytes.len() as u64).to_le_bytes());
            hasher.update(&bc.bytes);
            hasher.update(format!("{:?}", bc.required_subgroup_size).as_bytes());
        } else {
            if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
                return None;
            }
            hash_warm_desc(&mut hasher, &Self::warm_desc(shaders, g?, quad)?);
        }
        let mut fp = [0u8; 16];
        fp.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        Some(fp)
    }

    pub(crate) fn warm_graphics(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> bool {
        let _zone = larp_tracy::zone!("host pipeline warm", "{shaders:?}");
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return false;
        }
        let mesh = find("mesh");
        let Some(host) = host() else { return false };
        let backend = host.backend();
        let caps = host.caps();
        if mesh.is_some() && !caps.mesh_shaders {
            return false;
        }
        let Some(g) = g else { return false };
        let Some((pre_rast_key, frag_key)) = warm_stage_keys(shaders, g, quad) else {
            return false;
        };
        if stages_already_warmed(&pre_rast_key, &frag_key) {
            return true;
        }
        let Some(mut desc) = Self::warm_desc(shaders, g, quad) else { return false };
        if backend.warm_graphics_pipeline(&desc).is_ok() {
            record_warmed_stages(Some(pre_rast_key), frag_key);
            return true;
        }
        if desc.gs.is_some() {
            desc.gs = None;
            if backend.warm_graphics_pipeline(&desc).is_ok() {
                record_warmed_stages(None, frag_key);
                return true;
            }
        }
        false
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
            let (bc, spv) = spirv_bytecode(ps, ps_tr, larp_gpu_abi::ShaderStage::Pixel, quad)?;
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
fn hash_warm_desc(hasher: &mut blake3::Hasher, desc: &larp_gpu_abi::GraphicsPipelineDesc) {
    for (tag, stage) in [(b'v', &desc.vs), (b'm', &desc.ms), (b'p', &desc.ps), (b'g', &desc.gs)] {
        hasher.update(&[tag]);
        if let Some(bc) = stage {
            hasher.update(&(bc.bytes.len() as u64).to_le_bytes());
            hasher.update(&bc.bytes);
            hasher.update(format!("{:?}{:?}", bc.stage, bc.required_subgroup_size).as_bytes());
        }
    }
    let state = (
        &desc.stage0_schema,
        &desc.ps_schema,
        &desc.blend,
        desc.sample_mask,
        &desc.rasterizer,
        &desc.strip_cut,
        &desc.topology_type,
        &desc.rt_formats,
        &desc.dsv_format,
        &desc.sample_desc,
        &desc.quad_mask,
    );
    hasher.update(format!("{state:?}").as_bytes());
}
