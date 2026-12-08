#[allow(unused_imports)]
use super::*;

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
#[cfg(windows)]
pub(super) fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
#[cfg(windows)]
pub(super) fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[cfg(windows)]
#[repr(C, align(8))]
pub(super) struct Sub<T>(pub(super) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, pub(super) T);

#[cfg(windows)]
pub(super) fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
#[cfg(windows)]
pub(super) fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
#[cfg(windows)]
pub(super) fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage).
#[cfg(windows)]
pub(super) fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

#[cfg(windows)]
pub(super) fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

#[cfg(target_os = "linux")]
pub(super) fn spirv_bytecode(
    shader: &Shader,
    translated: &Translated,
    stage: larp_gpu_abi::ShaderStage,
    quad: bool,
) -> Option<(larp_gpu_abi::ShaderBytecode, Option<Arc<larp_shader::emit_spirv::SpirvShader>>)> {
    let mut hash = u64::from_str_radix(&shader.hash, 16).unwrap_or(0);
    if quad {
        hash ^= 0x51a4_0002;
    }
    if !quad && translated.replaced {
        crate::descriptor::host::probe_view_limit();
        let heap_limit = larp_shader::emit::view_heap_limit();
        let title_limit = larp_shader::emit::view_title_limit();
        let heap_view_slot = larp_shader::emit::heap_view_slot();
        let raw = translated.code(shader)?;
        let bytes = if heap_limit != 0 && heap_limit != 999_999 && raw.len() >= 20 && raw.len() % 4 == 0 {
            let words = spirv_words(&raw);
            let patched = crate::shader_replace::patch_replaced_spirv_heap_limits(
                &words,
                heap_view_slot,
                title_limit,
                heap_limit,
            );
            if patched[..] != *words {
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    tracing::info!(
                        heap_view_slot,
                        title_limit,
                        heap_limit,
                        "shader replacement: remapped SPIR-V 1M-heap constants to live view heap limits"
                    );
                });
            }
            let out: Vec<u8> = patched.into_iter().flat_map(u32::to_le_bytes).collect();
            Arc::from(out)
        } else {
            raw
        };
        return Some((
            larp_gpu_abi::ShaderBytecode {
                target: larp_gpu_abi::ShaderTarget::Spirv,
                stage,
                bytes,
                hash,
                required_subgroup_size: None,
            },
            None,
        ));
    }
    let spv = translated.spirv.as_ref()?.clone();
    let bytes = translated.code(shader)?;
    Some((
        larp_gpu_abi::ShaderBytecode {
            target: larp_gpu_abi::ShaderTarget::Spirv,
            stage,
            bytes,
            hash,
            required_subgroup_size: spv.required_subgroup_size,
        },
        Some(spv),
    ))
}

/// SPIR-V words of little-endian `bytes`, borrowed in place when aligned on a little-endian host.
#[cfg(target_os = "linux")]
pub(super) fn spirv_words(bytes: &[u8]) -> std::borrow::Cow<'_, [u32]> {
    if cfg!(target_endian = "little") {
        // SAFETY: every bit pattern is a valid u32 and align_to only reinterprets the aligned middle.
        let (prefix, words, suffix) = unsafe { bytes.align_to::<u32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return std::borrow::Cow::Borrowed(words);
        }
    }
    std::borrow::Cow::Owned(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[cfg(target_os = "linux")]
pub(super) fn stage_schema_warm(t: &larp_shader::emit::HostShader, visibility: u32) -> larp_gpu_abi::StageBindingSchema {
    let static_samplers = t
        .static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| larp_gpu_abi::StaticSamplerDesc {
            filter: s.filter,
            address_u: s.address[0],
            address_v: s.address[1],
            address_w: s.address[2],
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison,
            border_color: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            shader_register: n as u32,
            register_space: 0,
            shader_visibility: visibility,
        })
        .collect();
    larp_gpu_abi::StageBindingSchema { static_samplers, ..Default::default() }
}

#[cfg(target_os = "linux")]
pub(super) fn stage_schema(
    t: &larp_shader::emit::HostShader,
    spv: Option<&larp_shader::emit_spirv::SpirvShader>,
    visibility: u32,
    compute: bool,
) -> larp_gpu_abi::StageBindingSchema {
    let ud = t.user_data_dwords();
    let inline_limit = if compute { larp_gpu_abi::INLINE_USER_DATA_CS } else { larp_gpu_abi::INLINE_USER_DATA_GFX };
    let rtas_slots: Vec<u32> = t
        .root_srvs
        .iter()
        .copied()
        .filter(|&s| larp_shader::emit::sites::is_rtas_slot(s))
        .map(u32::from)
        .collect();
    let uses_rt_instances = t.root_uavs.iter().any(|&s| crate::rt::is_positions_slot(s));
    let static_samplers = t
        .static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| larp_gpu_abi::StaticSamplerDesc {
            filter: s.filter,
            address_u: s.address[0],
            address_v: s.address[1],
            address_w: s.address[2],
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison,
            border_color: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            shader_register: n as u32,
            register_space: 0,
            shader_visibility: visibility,
        })
        .collect();
    larp_gpu_abi::StageBindingSchema {
        user_data_dwords: ud,
        uses_bda_user_data: spv.map_or(ud > inline_limit, |s| s.uses_bda_user_data),
        root_cbv_slots: t.root_cbvs.iter().copied().map(u32::from).collect(),
        root_srv_slots: t.root_srvs.iter().copied().map(u32::from).collect(),
        root_uav_slots: t.root_uavs.iter().copied().map(u32::from).collect(),
        rtas_slots,
        uses_rt_instances,
        static_samplers,
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn parse_spirv_local_size(bytes: &[u8]) -> Option<[u32; 3]> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let word = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(i * 4..i * 4 + 4)?.try_into().ok()?))
    };
    if word(0)? != 0x0723_0203 {
        return None;
    }
    let total = bytes.len() / 4;
    let mut pos = 5usize;
    while pos < total {
        let header = word(pos)?;
        let count = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        if count == 0 || pos + count > total {
            break;
        }
        if opcode == 16 && count >= 6 && word(pos + 2)? == 17 {
            let wg = [word(pos + 3)?, word(pos + 4)?, word(pos + 5)?];
            if wg[0] > 0 && wg[1] > 0 && wg[2] > 0 {
                return Some(wg);
            }
        }
        pos += count;
    }
    None
}

#[cfg(target_os = "linux")]
pub(super) fn build_stage_meta(
    shader: &Arc<Shader>,
    translated: &Translated,
    spv: Option<&larp_shader::emit_spirv::SpirvShader>,
    quad: bool,
    compute: bool,
) -> Stage {
    let t = &translated.host;
    let mut param = 0u32;
    let dwords = spv.map_or_else(|| t.user_data_dwords(), |s| s.user_data_dwords());
    let inline_limit = if compute {
        larp_gpu_abi::INLINE_USER_DATA_CS
    } else {
        larp_gpu_abi::INLINE_USER_DATA_GFX
    };
    let user_data = if dwords > 0 {
        let p = param;
        param += 1;
        Some((p, dwords))
    } else {
        None
    };
    let mut root_cbvs = Vec::new();
    for &slot in &t.root_cbvs {
        root_cbvs.push((slot, param));
        param += 1;
    }
    let mut root_srvs = Vec::new();
    for &slot in &t.root_srvs {
        root_srvs.push((slot, param));
        param += 1;
    }
    let mut root_uavs = Vec::new();
    for &slot in &t.root_uavs {
        root_uavs.push((slot, param));
        param += 1;
    }
    let fallback_rtas = t.root_srvs.iter().fold(0u8, |m, &s| {
        if larp_shader::emit::sites::is_rtas_slot(s) {
            m | (1u8 << (s - larp_shader::emit::sites::SLOT_RTAS))
        } else {
            m
        }
    });
    let fallback_instances = t.root_uavs.iter().fold(0u8, |m, &s| {
        if let Some(k) = crate::rt::instances_view(s) { m | (1u8 << k) } else { m }
    });
    let fallback_root_bindings = || {
        use larp_shader::emit_spirv::{RootBinding, RootDescKind};
        let mut out = Vec::with_capacity(t.root_cbvs.len() + t.root_srvs.len() + t.root_uavs.len());
        for &slot in &t.root_cbvs {
            out.push(RootBinding { kind: RootDescKind::Cbv, slot });
        }
        for &slot in &t.root_srvs {
            if !larp_shader::emit::sites::is_rtas_slot(slot) {
                out.push(RootBinding { kind: RootDescKind::Srv, slot });
            }
        }
        for &slot in &t.root_uavs {
            if crate::rt::instances_view(slot).is_none() {
                out.push(RootBinding { kind: RootDescKind::Uav, slot });
            }
        }
        out
    };
    let spv_meta = SpirvStageMeta {
        user_data: spv.map_or_else(|| t.user_data.clone(), |s| s.user_data.clone()),
        user_data_dwords: dwords,
        uses_bda_user_data: spv.map_or(dwords > inline_limit, |s| s.uses_bda_user_data),
        root_bindings: spv.map_or_else(fallback_root_bindings, |s| s.root_bindings.clone()),
        rtas_mask: spv.map_or(fallback_rtas, |s| s.rtas_mask),
        rt_instances_mask: spv.map_or(fallback_instances, |s| s.rt_instances_mask),
        is_pixel: shader.stage == "pixel",
        workgroup_size: spv
            .and_then(|s| s.workgroup_size)
            .or_else(|| translated.threads.filter(|&w| w[0] > 0 && w[1] > 0 && w[2] > 0))
            .or_else(|| {
                compute
                    .then(|| translated.code(shader))
                    .flatten()
                    .and_then(|bytes| parse_spirv_local_size(&bytes))
            }),
    };
    Stage {
        shader: shader.clone(),
        user_data,
        root_cbvs,
        root_srvs,
        root_uavs,
        walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
            && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
        heap_structures: crate::shader_replace::heap_structures(&shader.hash),
        quad,
        plan: Plan::of(translated),
        spv: spv_meta,
    }
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WarmPreRastKey {
    pub(crate) stage0_hash: String,
    pub(crate) is_mesh: bool,
    pub(crate) is_rect_topo: bool,
    pub(crate) rect_ps_hash: Option<String>,
    pub(crate) rect_quad: bool,
    pub(crate) fill_mode: u32,
    pub(crate) depth_clip_enable: bool,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WarmFragKey {
    pub(crate) ps_hash: Option<String>,
    pub(crate) producer: Option<String>,
    pub(crate) ps_from_stage0: bool,
    pub(crate) quad: bool,
    pub(crate) dsv_format_raw: u32,
    pub(crate) sample_count: u32,
    pub(crate) sample_mask: u32,
    pub(crate) alpha_to_coverage: bool,
}

#[cfg(target_os = "linux")]
pub(super) static WARMED_PRE_RAST: std::sync::OnceLock<std::sync::RwLock<std::collections::HashSet<WarmPreRastKey>>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
pub(super) static WARMED_FRAG: std::sync::OnceLock<std::sync::RwLock<std::collections::HashSet<WarmFragKey>>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
pub(super) fn warmed_pre_rast() -> &'static std::sync::RwLock<std::collections::HashSet<WarmPreRastKey>> {
    WARMED_PRE_RAST.get_or_init(|| std::sync::RwLock::new(std::collections::HashSet::new()))
}

#[cfg(target_os = "linux")]
pub(super) fn warmed_frag() -> &'static std::sync::RwLock<std::collections::HashSet<WarmFragKey>> {
    WARMED_FRAG.get_or_init(|| std::sync::RwLock::new(std::collections::HashSet::new()))
}

#[cfg(target_os = "linux")]
pub(crate) fn warm_stage_keys(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    quad: bool,
) -> Option<(WarmPreRastKey, WarmFragKey)> {
    if shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
        return None;
    }
    let find = |stage| shaders.iter().find(|s| s.stage == stage);
    let mesh = find("mesh");
    let (first_shader, is_mesh) = match (mesh, find("vertex")) {
        (Some(ms), _) => (ms, true),
        (None, Some(vs)) => (vs, false),
        (None, None) => return None,
    };
    let ps = find("pixel");
    let is_rect_topo = !is_mesh && g.topology == RECTANGLES as u32;
    let pre_rast = WarmPreRastKey {
        stage0_hash: first_shader.hash.clone(),
        is_mesh,
        is_rect_topo,
        rect_ps_hash: if is_rect_topo { ps.map(|s| s.hash.clone()) } else { None },
        rect_quad: is_rect_topo && quad,
        fill_mode: g.rasterizer.fill_mode,
        depth_clip_enable: g.rasterizer.depth_clip_enable != 0,
    };
    let sample_count = g.samples.count.max(1);
    let raw_mask = if quad { u32::MAX } else { g.sample_mask };
    let (ps_hash, producer, ps_from_stage0) = match ps {
        Some(p) => (Some(p.hash.clone()), Some(first_shader.hash.clone()), false),
        None if quad => (Some(first_shader.hash.clone()), None, true),
        None => (None, None, false),
    };
    let frag = WarmFragKey {
        ps_hash,
        producer,
        ps_from_stage0,
        quad,
        dsv_format_raw: g.depth_format.0,
        sample_count,
        sample_mask: normalized_sample_mask(raw_mask, sample_count),
        alpha_to_coverage: g.blend.alpha_to_coverage_enable != 0,
    };
    Some((pre_rast, frag))
}

/// `mask` limited to the bits of `sample_count` samples, as the backend's fragment library key keeps it.
#[cfg(target_os = "linux")]
pub(super) fn normalized_sample_mask(mask: u32, sample_count: u32) -> u32 {
    mask & if sample_count >= 32 { u32::MAX } else { (1u32 << sample_count) - 1 }
}

#[cfg(target_os = "linux")]
type FpMap<K> = std::sync::RwLock<std::collections::HashMap<K, [u8; 16]>>;

#[cfg(target_os = "linux")]
static PRE_FPS: std::sync::OnceLock<FpMap<WarmPreRastKey>> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
static FRAG_FPS: std::sync::OnceLock<FpMap<WarmFragKey>> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn fp_map<K>(cell: &'static std::sync::OnceLock<FpMap<K>>) -> &'static FpMap<K> {
    cell.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

/// The recorded pre-rasterization and fragment library fingerprints of `pre` and `frag`, when both are known.
#[cfg(target_os = "linux")]
pub(super) fn lib_fps(pre: &WarmPreRastKey, frag: &WarmFragKey) -> Option<([u8; 16], [u8; 16])> {
    let a = *fp_map(&PRE_FPS).read().unwrap_or_else(|e| e.into_inner()).get(pre)?;
    let b = *fp_map(&FRAG_FPS).read().unwrap_or_else(|e| e.into_inner()).get(frag)?;
    Some((a, b))
}

#[cfg(target_os = "linux")]
pub(super) fn record_lib_fps(
    pre: Option<&WarmPreRastKey>,
    frag: &WarmFragKey,
    pre_fp: Option<[u8; 16]>,
    frag_fp: [u8; 16],
) {
    fn record<K: Clone + Eq + std::hash::Hash>(map: &FpMap<K>, key: &K, fp: [u8; 16]) {
        if map.read().unwrap_or_else(|e| e.into_inner()).get(key) != Some(&fp) {
            map.write().unwrap_or_else(|e| e.into_inner()).insert(key.clone(), fp);
        }
    }
    if let (Some(key), Some(fp)) = (pre, pre_fp) {
        record(fp_map(&PRE_FPS), key, fp);
    }
    record(fp_map(&FRAG_FPS), frag, frag_fp);
}

#[cfg(target_os = "linux")]
pub(crate) fn stages_already_warmed(pre_rast: &WarmPreRastKey, frag: &WarmFragKey) -> bool {
    let pre_ok = warmed_pre_rast().read().unwrap_or_else(|e| e.into_inner()).contains(pre_rast);
    pre_ok && warmed_frag().read().unwrap_or_else(|e| e.into_inner()).contains(frag)
}

#[cfg(target_os = "linux")]
pub(super) fn record_warmed_stages(pre_rast: Option<WarmPreRastKey>, frag: WarmFragKey) {
    if let Some(key) = pre_rast {
        let set = warmed_pre_rast();
        if !set.read().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            set.write().unwrap_or_else(|e| e.into_inner()).insert(key);
        }
    }
    let set = warmed_frag();
    if !set.read().unwrap_or_else(|e| e.into_inner()).contains(&frag) {
        set.write().unwrap_or_else(|e| e.into_inner()).insert(frag);
    }
}

#[cfg(target_os = "linux")]
type WarmedSets = (
    Option<&'static std::sync::RwLock<std::collections::HashSet<WarmPreRastKey>>>,
    Option<&'static std::sync::RwLock<std::collections::HashSet<WarmFragKey>>>,
);

#[cfg(target_os = "linux")]
fn clear_sets(sets: WarmedSets) {
    if let Some(set) = sets.0 {
        *set.write().unwrap_or_else(|e| e.into_inner()) = std::collections::HashSet::new();
    }
    if let Some(set) = sets.1 {
        *set.write().unwrap_or_else(|e| e.into_inner()) = std::collections::HashSet::new();
    }
}

#[cfg(target_os = "linux")]
fn forget_after_trim(evicted: usize, clear: impl FnOnce()) {
    if evicted > 0 {
        clear();
    }
}

/// Forgets every warmed stage key and frees the sets' tables, never allocating a set that was not started.
#[cfg(target_os = "linux")]
pub(crate) fn clear_warmed_stages() {
    clear_sets((WARMED_PRE_RAST.get(), WARMED_FRAG.get()));
}

/// The warmed keys name libraries a trim that evicted some may have dropped.
#[cfg(target_os = "linux")]
pub(crate) fn forget_warmed_after_trim(evicted: usize) {
    forget_after_trim(evicted, clear_warmed_stages);
}

#[cfg(all(test, target_os = "linux"))]
mod warmed_clear_tests {
    use super::{WarmFragKey, WarmPreRastKey, clear_sets, forget_after_trim};
    use std::collections::HashSet;
    use std::sync::RwLock;

    fn leaked_sets() -> (&'static RwLock<HashSet<WarmPreRastKey>>, &'static RwLock<HashSet<WarmFragKey>>) {
        let pre = WarmPreRastKey {
            stage0_hash: "clear_vs".to_owned(),
            is_mesh: false,
            is_rect_topo: false,
            rect_ps_hash: None,
            rect_quad: false,
            fill_mode: 3,
            depth_clip_enable: true,
        };
        let frag = WarmFragKey {
            ps_hash: Some("clear_ps".to_owned()),
            producer: Some("clear_vs".to_owned()),
            ps_from_stage0: false,
            quad: false,
            dsv_format_raw: 0,
            sample_count: 1,
            sample_mask: u32::MAX,
            alpha_to_coverage: false,
        };
        (
            Box::leak(Box::new(RwLock::new(HashSet::from([pre])))),
            Box::leak(Box::new(RwLock::new(HashSet::from([frag])))),
        )
    }

    fn lens(pre: &RwLock<HashSet<WarmPreRastKey>>, frag: &RwLock<HashSet<WarmFragKey>>) -> (usize, usize) {
        (pre.read().unwrap().len(), frag.read().unwrap().len())
    }

    #[test]
    fn an_eviction_clears_both_sets_and_none_keeps_them() {
        let (pre, frag) = leaked_sets();
        forget_after_trim(0, || clear_sets((Some(pre), Some(frag))));
        assert_eq!(lens(pre, frag), (1, 1));
        forget_after_trim(2, || clear_sets((Some(pre), Some(frag))));
        assert_eq!(lens(pre, frag), (0, 0));
    }

    #[test]
    fn clearing_skips_sets_that_were_never_started() {
        let (pre, frag) = leaked_sets();
        clear_sets((None, Some(frag)));
        assert_eq!(lens(pre, frag), (1, 0));
        clear_sets((Some(pre), None));
        assert_eq!(lens(pre, frag), (0, 0));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod lib_fp_tests {
    use std::borrow::Cow;
    use std::sync::{Arc, OnceLock};

    use super::{GraphicsState, Shader, lib_fps, record_lib_fps, spirv_words, warm_stage_keys};

    fn shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: Vec::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
        })
    }

    #[test]
    fn frag_key_producer_tracks_the_linked_stage0() {
        let g = GraphicsState::default();
        let vs1 = shader("vertex", "lib_fp_vs_1");
        let vs2 = shader("vertex", "lib_fp_vs_2");
        let ps = shader("pixel", "lib_fp_ps");
        let (_, f1) = warm_stage_keys(&[vs1.clone(), ps.clone()], &g, false).unwrap();
        let (_, f2) = warm_stage_keys(&[vs2.clone(), ps.clone()], &g, false).unwrap();
        assert_ne!(f1, f2);
        assert_eq!(f1.producer.as_deref(), Some("lib_fp_vs_1"));
        let (_, depth_only) = warm_stage_keys(std::slice::from_ref(&vs1), &g, false).unwrap();
        assert_eq!(depth_only.producer, None);
        let (_, quad_only) = warm_stage_keys(std::slice::from_ref(&vs1), &g, true).unwrap();
        assert!(quad_only.ps_from_stage0);
        assert_eq!(quad_only.producer, None);
    }

    #[test]
    fn lib_fps_round_trip() {
        let g = GraphicsState::default();
        let vs = shader("vertex", "lib_fp_rt_vs");
        let ps = shader("pixel", "lib_fp_rt_ps");
        let (pre, frag) = warm_stage_keys(&[vs, ps], &g, false).unwrap();
        assert_eq!(lib_fps(&pre, &frag), None);
        record_lib_fps(None, &frag, None, [2; 16]);
        assert_eq!(lib_fps(&pre, &frag), None);
        record_lib_fps(Some(&pre), &frag, Some([1; 16]), [2; 16]);
        assert_eq!(lib_fps(&pre, &frag), Some(([1; 16], [2; 16])));
        record_lib_fps(Some(&pre), &frag, None, [3; 16]);
        assert_eq!(lib_fps(&pre, &frag), Some(([1; 16], [3; 16])));
    }

    #[test]
    fn spirv_words_borrows_aligned_and_copies_misaligned() {
        let words: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 7, 0xdead_beef, 0];
        let mut backing: Vec<u32> = vec![0; words.len() + 2];
        let raw = words_as_bytes(&mut backing);
        let le: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        raw[..le.len()].copy_from_slice(&le);
        let aligned = spirv_words(&raw[..le.len()]);
        assert!(matches!(aligned, Cow::Borrowed(_)));
        assert_eq!(&*aligned, &words[..]);
        raw[1..1 + le.len()].copy_from_slice(&le);
        let misaligned = spirv_words(&raw[1..1 + le.len()]);
        assert!(matches!(misaligned, Cow::Owned(_)));
        assert_eq!(&*misaligned, &words[..]);
    }

    fn words_as_bytes(words: &mut [u32]) -> &mut [u8] {
        // SAFETY: u8 has no alignment or validity requirements and the length covers exactly the words.
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 4) }
    }
}
