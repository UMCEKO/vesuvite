use super::*;

pub(super) const SPIRV_MAGIC: u32 = 0x0723_0203;

pub(super) fn should_validate_spirv() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_VK_VALIDATE_SPIRV").as_deref() == Ok("1"))
}

pub(super) fn validate_spirv_with_tool(bytes: &[u8], hash: u64) -> BackendResult<()> {
    let mut child = Command::new("/usr/bin/spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| BackendError::Other(format!("failed to spawn /usr/bin/spirv-val: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(bytes);
    }
    let output = child
        .wait_with_output()
        .map_err(|e| BackendError::Other(format!("failed waiting on /usr/bin/spirv-val: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let msg = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(BackendError::InvalidArgument(format!(
            "spirv-val failed (hash={hash:#018x}): {msg}"
        )));
    }
    Ok(())
}

pub(super) fn spirv_workgroup_size_x(words: &[u32]) -> Option<u32> {
    if words.len() < 5 {
        return None;
    }
    let mut local_size_x_id: Option<u32> = None;
    let mut i = 5;
    while i < words.len() {
        let head = words[i];
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == 16 && wc >= 6 && words[i + 2] == 17 {
            return Some(words[i + 3]);
        }
        if op == 331 && wc >= 6 && words[i + 2] == 38 {
            local_size_x_id = Some(words[i + 3]);
        }
        i += wc;
    }
    let target_id = local_size_x_id?;
    let mut j = 5;
    while j < words.len() {
        let head = words[j];
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if wc == 0 || j + wc > words.len() {
            break;
        }
        if op == 43 && wc == 4 && words[j + 2] == target_id {
            return Some(words[j + 3]);
        }
        j += wc;
    }
    None
}

pub(super) fn spirv_words(shader: &ShaderBytecode) -> BackendResult<Vec<u32>> {
    let bytes = &shader.bytes;
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(BackendError::InvalidArgument(format!(
            "invalid SPIR-V byte length: {} (hash={:#018x})",
            bytes.len(),
            shader.hash,
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != SPIRV_MAGIC {
        return Err(BackendError::InvalidArgument(format!(
            "invalid SPIR-V magic: {magic:#010x} (expected {SPIRV_MAGIC:#010x}, len={}, hash={:#018x})",
            bytes.len(),
            shader.hash,
        )));
    }
    if should_validate_spirv() {
        validate_spirv_with_tool(bytes, shader.hash)?;
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) fn create_shader_module(
    device: &VkDevice,
    bytecode: &ShaderBytecode,
) -> BackendResult<vk::ShaderModule> {
    create_shader_module_with_wg_x(device, bytecode).map(|(m, _)| m)
}

pub(super) fn create_shader_module_with_wg_x(
    device: &VkDevice,
    bytecode: &ShaderBytecode,
) -> BackendResult<(vk::ShaderModule, Option<u32>)> {
    let words = spirv_words(bytecode)?;
    let wg_x = spirv_workgroup_size_x(&words);
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    let module = unsafe {
        device
            .raw
            .create_shader_module(&info, None)
            .map_err(|e| vk_err("create shader module", e))?
    };
    Ok((module, wg_x))
}

pub(super) fn build_vertex_input(
    elements: &[InputElement],
) -> (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
    Vec<vk::VertexInputBindingDivisorDescriptionKHR>,
) {
    let mut bindings_map: FxHashMap<u32, vk::VertexInputBindingDescription> = FxHashMap::default();
    let mut divisors_map: FxHashMap<u32, u32> = FxHashMap::default();
    let mut running_offsets: FxHashMap<u32, u32> = FxHashMap::default();
    let mut attrs = Vec::with_capacity(elements.len());

    for (idx, elem) in elements.iter().enumerate() {
        if elem.format == DxgiFormat::UNKNOWN {
            continue;
        }
        let fmt_bytes = dxgi_format_bytes(elem.format);
        let offset = if elem.aligned_byte_offset == u32::MAX {
            *running_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        running_offsets.insert(elem.input_slot, offset.saturating_add(fmt_bytes));

        bindings_map.entry(elem.input_slot).or_insert_with(|| {
            let input_rate = if elem.input_slot_class == 1 {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            };
            vk::VertexInputBindingDescription::default()
                .binding(elem.input_slot)
                .stride(0)
                .input_rate(input_rate)
        });
        if elem.input_slot_class == 1 && elem.instance_data_step_rate != 1 {
            divisors_map
                .entry(elem.input_slot)
                .or_insert(elem.instance_data_step_rate);
        }

        attrs.push(
            vk::VertexInputAttributeDescription::default()
                .location(idx as u32)
                .binding(elem.input_slot)
                .format(dxgi_to_vk_format(elem.format, false))
                .offset(offset),
        );
    }

    let mut bindings: Vec<vk::VertexInputBindingDescription> = bindings_map.into_values().collect();
    bindings.sort_by_key(|b| b.binding);
    let mut divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = divisors_map
        .into_iter()
        .map(|(binding, divisor)| {
            vk::VertexInputBindingDivisorDescriptionKHR::default()
                .binding(binding)
                .divisor(divisor)
        })
        .collect();
    divisors.sort_by_key(|d| d.binding);
    (bindings, attrs, divisors)
}

pub(super) fn resolve_ia_topology(
    topology_type: PrimitiveTopologyType,
    strip_cut: bool,
) -> (vk::PrimitiveTopology, bool) {
    if strip_cut {
        match topology_type {
            PrimitiveTopologyType::Line => (vk::PrimitiveTopology::LINE_STRIP, true),
            PrimitiveTopologyType::Triangle => (vk::PrimitiveTopology::TRIANGLE_STRIP, true),
            _ => (d3d12_topology_type(topology_type), false),
        }
    } else {
        (d3d12_topology_type(topology_type), false)
    }
}

pub(super) fn build_rasterizer<'a>(
    r: &RasterizerDesc,
    has_depth_clip: bool,
) -> vk::PipelineRasterizationStateCreateInfo<'a> {
    let cull_mode = match r.cull_mode {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    };
    let front_face = if r.front_counter_clockwise != 0 {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    };
    let depth_bias_enable = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
    vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(if has_depth_clip {
            true
        } else {
            r.depth_clip_enable == 0
        })
        .rasterizer_discard_enable(false)
        .polygon_mode(d3d12_polygon_mode(r.fill_mode))
        .cull_mode(cull_mode)
        .front_face(front_face)
        .depth_bias_enable(depth_bias_enable)
        .depth_bias_constant_factor(r.depth_bias as f32)
        .depth_bias_clamp(r.depth_bias_clamp)
        .depth_bias_slope_factor(r.slope_scaled_depth_bias)
        .line_width(1.0)
}

pub(super) fn d3d12_polygon_mode(fill_mode: u32) -> vk::PolygonMode {
    if fill_mode == 2 {
        vk::PolygonMode::LINE
    } else {
        vk::PolygonMode::FILL
    }
}

pub(super) fn rasterizer_key(r: &RasterizerDesc, eds3: crate::device::Eds3Caps) -> RasterizerKey {
    RasterizerKey {
        fill_mode: if eds3.polygon_mode { 0 } else { r.fill_mode },
        depth_clip_enable: !eds3.depth_clip && r.depth_clip_enable != 0,
    }
}

pub(super) fn pre_rast_key(
    stage0_hash: u64,
    stage0_subgroup: Option<u32>,
    is_mesh: bool,
    gs_hash: Option<u64>,
    r: &RasterizerDesc,
    eds3: crate::device::Eds3Caps,
    layout_raw: u64,
    retains_lto: bool,
) -> PreRastKey {
    PreRastKey {
        stage0_hash,
        stage0_subgroup: stage0_subgroup.filter(|&s| s > 0),
        is_mesh,
        gs_hash,
        rasterizer: rasterizer_key(r, eds3),
        layout_raw,
        retains_lto,
    }
}

pub(super) fn build_depth_stencil(
    ds: &DepthStencilDesc1,
    device_depth_bounds: bool,
) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    let base = &ds.base;
    vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(base.depth_enable != 0)
        .depth_write_enable(base.depth_write_mask != 0)
        .depth_compare_op(d3d12_compare_op(base.depth_func))
        .depth_bounds_test_enable(ds.depth_bounds_test_enable != 0 && device_depth_bounds)
        .stencil_test_enable(base.stencil_enable != 0)
        .front(d3d12_stencil_op_state(
            &base.front_face,
            base.stencil_read_mask,
            base.stencil_write_mask,
        ))
        .back(d3d12_stencil_op_state(
            &base.back_face,
            base.stencil_read_mask,
            base.stencil_write_mask,
        ))
}

pub(super) fn d3d12_stencil_op_state(
    op: &DepthStencilOpDesc,
    read_mask: u8,
    write_mask: u8,
) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(d3d12_stencil_op(op.stencil_fail_op))
        .pass_op(d3d12_stencil_op(op.stencil_pass_op))
        .depth_fail_op(d3d12_stencil_op(op.stencil_depth_fail_op))
        .compare_op(d3d12_compare_op(op.stencil_func))
        .compare_mask(read_mask as u32)
        .write_mask(write_mask as u32)
        .reference(0)
}

pub(super) fn build_blend_attachments(
    blend: &BlendDesc,
    num_rts: usize,
) -> Vec<vk::PipelineColorBlendAttachmentState> {
    (0..num_rts)
        .map(|i| {
            let rt = if blend.independent_blend_enable != 0 {
                &blend.render_target[i]
            } else {
                &blend.render_target[0]
            };
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(rt.blend_enable != 0)
                .src_color_blend_factor(d3d12_blend_factor(rt.src_blend))
                .dst_color_blend_factor(d3d12_blend_factor(rt.dest_blend))
                .color_blend_op(d3d12_blend_op(rt.blend_op))
                .src_alpha_blend_factor(d3d12_blend_factor(rt.src_blend_alpha))
                .dst_alpha_blend_factor(d3d12_blend_factor(rt.dest_blend_alpha))
                .alpha_blend_op(d3d12_blend_op(rt.blend_op_alpha))
                .color_write_mask(vk::ColorComponentFlags::from_raw(
                    (rt.render_target_write_mask & 0xF) as u32,
                ))
        })
        .collect()
}

pub(super) fn build_color_blend_state<'a>(
    blend: &BlendDesc,
    attachments: &'a [vk::PipelineColorBlendAttachmentState],
) -> vk::PipelineColorBlendStateCreateInfo<'a> {
    let logic_op_enable = !attachments.is_empty() && blend.render_target[0].logic_op_enable != 0;
    vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(logic_op_enable)
        .logic_op(d3d12_logic_op(blend.render_target[0].logic_op))
        .attachments(attachments)
}

pub(super) fn resolve_dsv_formats(dsv: DxgiFormat) -> (vk::Format, vk::Format) {
    if dsv == DxgiFormat::UNKNOWN || !is_depth_dxgi(dsv) {
        return (vk::Format::UNDEFINED, vk::Format::UNDEFINED);
    }
    let fmt = dxgi_to_vk_format(dsv, true);
    let aspect = vk_format_aspect(fmt);
    let stencil = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
        fmt
    } else {
        vk::Format::UNDEFINED
    };
    (fmt, stencil)
}

pub(super) fn normalize_sample_mask(sample_mask: u32, sample_count: u32) -> u32 {
    let mask_bits = if sample_count >= 32 {
        u32::MAX
    } else {
        (1u32 << sample_count) - 1
    };
    sample_mask & mask_bits
}

pub(super) fn ms_key(desc: &GraphicsPipelineDesc) -> MsKey {
    let sample_count = desc.sample_desc.count.max(1);
    MsKey {
        sample_count,
        sample_mask: normalize_sample_mask(desc.sample_mask, sample_count),
        alpha_to_coverage: desc.blend.alpha_to_coverage_enable != 0,
    }
}

pub(super) fn frag_shader_key(
    desc: &GraphicsPipelineDesc,
    layout_raw: u64,
    retains_lto: bool,
) -> FragShaderKey {
    FragShaderKey {
        ps_hash: desc.ps.as_ref().map(|s| s.hash),
        ps_subgroup: desc
            .ps
            .as_ref()
            .and_then(|s| s.required_subgroup_size)
            .filter(|&s| s > 0),
        ms: desc
            .ps
            .as_ref()
            .is_some_and(|ps| spirv_requires_sample_shading(&ps.bytes))
            .then(|| ms_key(desc)),
        layout_raw,
        retains_lto,
    }
}

pub(super) fn normalize_blend(blend: &BlendDesc, num_rts: u32) -> BlendDesc {
    let n = (num_rts as usize).min(8);
    let mut out = BlendDesc::default();
    out.independent_blend_enable = i32::from(n > 0);
    for i in 0..n {
        let src = if blend.independent_blend_enable != 0 {
            &blend.render_target[i]
        } else {
            &blend.render_target[0]
        };
        let dst = &mut out.render_target[i];
        dst.render_target_write_mask = src.render_target_write_mask & 0xF;
        if src.blend_enable != 0 {
            dst.blend_enable = 1;
            dst.src_blend = src.src_blend;
            dst.dest_blend = src.dest_blend;
            dst.blend_op = src.blend_op;
            dst.src_blend_alpha = src.src_blend_alpha;
            dst.dest_blend_alpha = src.dest_blend_alpha;
            dst.blend_op_alpha = src.blend_op_alpha;
        }
        if i == 0 && src.logic_op_enable != 0 {
            dst.logic_op_enable = 1;
            dst.logic_op = src.logic_op;
        }
    }
    out
}

pub(super) fn frag_out_key(desc: &GraphicsPipelineDesc, retains_lto: bool) -> FragOutputKey {
    let num_rts = desc.rt_formats.num_render_targets.min(8);
    let mut color_formats = [DxgiFormat::UNKNOWN; 8];
    let n = num_rts as usize;
    color_formats[..n].copy_from_slice(&desc.rt_formats.rt_formats[..n]);
    let dsv_format = if is_depth_dxgi(desc.dsv_format) {
        desc.dsv_format
    } else {
        DxgiFormat::UNKNOWN
    };
    FragOutputKey {
        color_formats,
        num_rts,
        dsv_format,
        blend: normalize_blend(&desc.blend, num_rts),
        ms: ms_key(desc),
        retains_lto,
    }
}

pub(super) fn all_flags_retain_lto(flags: impl IntoIterator<Item = bool>) -> bool {
    let mut any = false;
    for f in flags {
        if !f {
            return false;
        }
        any = true;
    }
    any
}

pub(super) fn all_libs_retain_lto(libs: &[Arc<GplLib>]) -> bool {
    all_flags_retain_lto(libs.iter().map(|l| l.retains_lto))
}

pub(super) fn parse_trim_libs_env(val: Option<&str>) -> bool {
    val.map(str::trim).is_none_or(|t| {
        !(t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no"))
    })
}

fn spirv_word(bytes: &[u8], i: usize) -> Option<u32> {
    let b = bytes.get(i * 4..i * 4 + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

pub(super) fn spirv_requires_sample_shading(bytes: &[u8]) -> bool {
    const OP_CAPABILITY: u32 = 17;
    const OP_FUNCTION: u32 = 54;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const CAP_SAMPLE_RATE_SHADING: u32 = 35;
    const DECORATION_BUILTIN: u32 = 11;
    const DECORATION_SAMPLE: u32 = 17;
    const BUILTIN_SAMPLE_ID: u32 = 40;
    const BUILTIN_SAMPLE_POSITION: u32 = 41;
    if bytes.len() < 20 || bytes.len() % 4 != 0 || spirv_word(bytes, 0) != Some(SPIRV_MAGIC) {
        return false;
    }
    let total = bytes.len() / 4;
    let is_sample_builtin = |w: Option<u32>| matches!(w, Some(BUILTIN_SAMPLE_ID | BUILTIN_SAMPLE_POSITION));
    let mut i = 5;
    while i < total {
        let Some(head) = spirv_word(bytes, i) else {
            return false;
        };
        let op = head & 0xFFFF;
        let wc = (head >> 16) as usize;
        if op == OP_FUNCTION || wc == 0 || i + wc > total {
            return false;
        }
        let w = |k: usize| spirv_word(bytes, i + k);
        let hit = match op {
            OP_CAPABILITY => wc >= 2 && w(1) == Some(CAP_SAMPLE_RATE_SHADING),
            OP_DECORATE => {
                (wc >= 3 && w(2) == Some(DECORATION_SAMPLE))
                    || (wc >= 4 && w(2) == Some(DECORATION_BUILTIN) && is_sample_builtin(w(3)))
            }
            OP_MEMBER_DECORATE => {
                (wc >= 4 && w(3) == Some(DECORATION_SAMPLE))
                    || (wc >= 5 && w(3) == Some(DECORATION_BUILTIN) && is_sample_builtin(w(4)))
            }
            _ => false,
        };
        if hit {
            return true;
        }
        i += wc;
    }
    false
}

pub(super) fn sample_count_flags(count: u32) -> vk::SampleCountFlags {
    match count {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

pub(super) fn d3d12_topology_type(t: PrimitiveTopologyType) -> vk::PrimitiveTopology {
    match t {
        PrimitiveTopologyType::Point => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopologyType::Line => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopologyType::Patch => vk::PrimitiveTopology::PATCH_LIST,
        PrimitiveTopologyType::Triangle
        | PrimitiveTopologyType::Rectangles
        | PrimitiveTopologyType::Undefined => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

pub(super) fn d3d12_compare_op(func: u32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::ALWAYS,
    }
}

pub(super) fn d3d12_stencil_op(op: u32) -> vk::StencilOp {
    match op {
        1 => vk::StencilOp::KEEP,
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

pub(super) fn d3d12_blend_factor(b: u32) -> vk::BlendFactor {
    match b {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        20 => vk::BlendFactor::CONSTANT_ALPHA,
        21 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

pub(super) fn d3d12_blend_op(op: u32) -> vk::BlendOp {
    match op {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

pub(super) fn d3d12_logic_op(op: u32) -> vk::LogicOp {
    match op {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::SET,
        2 => vk::LogicOp::COPY,
        3 => vk::LogicOp::COPY_INVERTED,
        4 => vk::LogicOp::NO_OP,
        5 => vk::LogicOp::INVERT,
        6 => vk::LogicOp::AND,
        7 => vk::LogicOp::NAND,
        8 => vk::LogicOp::OR,
        9 => vk::LogicOp::NOR,
        10 => vk::LogicOp::XOR,
        11 => vk::LogicOp::EQUIVALENT,
        12 => vk::LogicOp::AND_REVERSE,
        13 => vk::LogicOp::AND_INVERTED,
        14 => vk::LogicOp::OR_REVERSE,
        15 => vk::LogicOp::OR_INVERTED,
        _ => vk::LogicOp::NO_OP,
    }
}

pub(super) fn dxgi_format_bytes(fmt: DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        19..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        67..=69 => 4,
        85..=86 => 2,
        87..=93 => 4,
        115 => 2,
        116..=117 => 4,
        189 => 4,
        190 => 1,
        191 => 4,
        _ => 4,
    }
}

pub(super) fn vk_cache_header_valid(
    header: &[u8; 32],
    file_len: u64,
    expected_vendor_id: u32,
    expected_device_id: u32,
    expected_uuid: &[u8; 16],
) -> bool {
    let header_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let vendor = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    let dev_id = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let uuid = &header[16..32];
    header_size >= 32
        && u64::from(header_size) <= file_len
        && ver == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && vendor == expected_vendor_id
        && dev_id == expected_device_id
        && uuid == expected_uuid
}

pub(super) fn read_valid_pipeline_cache(
    path: &Path,
    expected_vendor_id: u32,
    expected_device_id: u32,
    expected_uuid: &[u8; 16],
) -> Option<MappedCacheFile> {
    let mapped = match MappedCacheFile::open(path) {
        Ok(mapped) => mapped,
        Err(e) => {
            if !matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::UnexpectedEof) {
                tracing::warn!(path = %path.display(), error = %e, "failed to map Vulkan pipeline cache");
            }
            return None;
        }
    };
    let bytes = mapped.as_bytes();
    let header: &[u8; 32] = bytes.get(..32)?.try_into().ok()?;
    if !vk_cache_header_valid(
        header,
        bytes.len() as u64,
        expected_vendor_id,
        expected_device_id,
        expected_uuid,
    ) {
        let header_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let vendor = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let dev_id = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        tracing::warn!(
            path = %path.display(),
            header_size,
            ver,
            vendor = format_args!("{vendor:#x}"),
            dev_id = format_args!("{dev_id:#x}"),
            "discarding mismatched Vulkan pipeline cache header"
        );
        return None;
    }
    Some(mapped)
}

pub(super) fn uuid_hex(uuid: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for &b in uuid {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheMode {
    pub maintenance8: bool,
    pub descriptor_buffer: bool,
    pub eds3_depth_clip: bool,
    pub eds3_polygon_mode: bool,
    pub gpl_lto: bool,
}

impl CacheMode {
    pub(super) fn of(device: &VkDevice) -> Self {
        Self {
            maintenance8: device.has_maintenance8,
            descriptor_buffer: device.uses_descriptor_buffer(),
            eds3_depth_clip: device.eds3.depth_clip,
            eds3_polygon_mode: device.eds3.polygon_mode,
            gpl_lto: device.gpl_lto,
        }
    }

    fn is_legacy(self) -> bool {
        !(self.maintenance8
            || self.descriptor_buffer
            || self.eds3_depth_clip
            || self.eds3_polygon_mode
            || self.gpl_lto)
    }
}

pub(super) fn pipeline_cache_key(uuid: &[u8; 16], mode: CacheMode) -> String {
    let mut key = uuid_hex(uuid);
    for (on, suffix) in [
        (mode.maintenance8, "-maint8"),
        (mode.descriptor_buffer, "-descbuf"),
        (mode.eds3_depth_clip, "-eds3dc"),
        (mode.eds3_polygon_mode, "-eds3pm"),
        (mode.gpl_lto, "-lto"),
    ] {
        if on {
            key.push_str(suffix);
        }
    }
    key
}

pub(super) fn pipeline_cache_path(dir: &Path, uuid: &[u8; 16], mode: CacheMode) -> PathBuf {
    let key = pipeline_cache_key(uuid, mode);
    dir.join(format!("vk-pipeline-cache-{key}.bin"))
}

pub(super) fn load_initial_pipeline_cache(
    dir: &Path,
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
    mode: CacheMode,
) -> (PathBuf, Option<MappedCacheFile>) {
    let path = pipeline_cache_path(dir, uuid, mode);
    let legacy_path = dir.join("vk-pipeline-cache.bin");
    let initial = read_valid_pipeline_cache(&path, vendor_id, device_id, uuid).or_else(|| {
        if !mode.is_legacy() {
            return None;
        }
        read_valid_pipeline_cache(&legacy_path, vendor_id, device_id, uuid)
    });
    (path, initial)
}

pub(super) fn should_skip_cache_shrink(loaded_bytes: u64, disk_bytes: u64, new_bytes: u64) -> bool {
    loaded_bytes > 0 && disk_bytes > 0 && new_bytes < loaded_bytes.max(disk_bytes)
}

pub(super) fn default_compile_limit(cpus: usize) -> usize {
    cpus.clamp(4, 32)
}

pub(super) fn compile_limit(env: Option<&str>, cpus: usize) -> usize {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| default_compile_limit(cpus))
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

// Every GPL library and the link must carry this flag when descriptor buffers are used (VUID 12355/12356).
pub(super) fn desc_create_flags_for(descbuf: bool) -> vk::PipelineCreateFlags {
    if descbuf {
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

pub(super) fn desc_create_flags(device: &VkDevice) -> vk::PipelineCreateFlags {
    desc_create_flags_for(device.uses_descriptor_buffer())
}

pub(super) fn gpl_lib_flags(descbuf: bool, probe: bool, retain: bool) -> vk::PipelineCreateFlags {
    let mut flags = vk::PipelineCreateFlags::LIBRARY_KHR | desc_create_flags_for(descbuf);
    if probe {
        flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    }
    if retain {
        flags |= vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
    }
    flags
}

pub(super) fn lto_link_flags(descbuf: bool) -> vk::PipelineCreateFlags {
    vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT | desc_create_flags_for(descbuf)
}
