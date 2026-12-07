#[allow(unused_imports)]
use super::*;

#[cfg(windows)]
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
}

#[cfg(windows)]
impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
#[cfg(windows)]
pub(super) fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
#[cfg(windows)]
pub(super) fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

#[cfg(windows)]
impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    pub(super) fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    pub(super) fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    pub(super) fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

#[cfg(target_os = "linux")]
pub(crate) struct GraphicsState {
    pub(super) blend: larp_gpu_abi::BlendDesc,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: larp_gpu_abi::RasterizerDesc,
    pub(super) depth: larp_gpu_abi::DepthStencilDesc,
    pub(super) depth_bounds: bool,
    pub(super) inputs: Vec<larp_gpu_abi::InputElement>,
    pub(super) strip_cut: larp_gpu_abi::IndexStripCut,
    pub(crate) topology: u32,
    pub(crate) targets: larp_gpu_abi::RtFormatArray,
    pub(super) depth_format: larp_gpu_abi::DxgiFormat,
    pub(super) samples: larp_gpu_abi::SampleDesc,
}

#[cfg(target_os = "linux")]
impl Default for GraphicsState {
    fn default() -> Self {
        let target = larp_gpu_abi::RenderTargetBlendDesc {
            src_blend: 2,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 4,
            render_target_write_mask: 0xf,
            ..Default::default()
        };
        let keep = larp_gpu_abi::DepthStencilOpDesc {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 1,
            stencil_func: 8,
        };
        GraphicsState {
            blend: larp_gpu_abi::BlendDesc {
                render_target: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: larp_gpu_abi::RasterizerDesc {
                fill_mode: 3,
                cull_mode: 3,
                depth_clip_enable: 1,
                ..Default::default()
            },
            depth: larp_gpu_abi::DepthStencilDesc {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 2,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front_face: keep,
                back_face: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            strip_cut: larp_gpu_abi::IndexStripCut::Disabled,
            topology: 0,
            targets: larp_gpu_abi::RtFormatArray::default(),
            depth_format: larp_gpu_abi::DxgiFormat(0),
            samples: larp_gpu_abi::SampleDesc { count: 1, quality: 0 },
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn integer_format_raw(f: u32) -> bool {
    matches!(f, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64)
}

#[cfg(target_os = "linux")]
pub(super) fn dxgi_input_format_bytes(fmt: larp_gpu_abi::DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 67..=69 | 87..=93 | 116..=117 | 189 | 191 => 4,
        48..=59 | 85..=86 | 115 => 2,
        60..=65 | 190 => 1,
        _ => 4,
    }
}

#[cfg(target_os = "linux")]
pub(super) fn match_input_layout(
    inputs: &[larp_gpu_abi::InputElement],
    semantics: &[larp_shader::emit_spirv::IoSemantic],
) -> Vec<larp_gpu_abi::InputElement> {
    if inputs.is_empty() || semantics.is_empty() {
        return inputs.to_vec();
    }
    let mut running = std::collections::HashMap::<u32, u32>::new();
    let resolved: Vec<larp_gpu_abi::InputElement> = inputs
        .iter()
        .map(|e| {
            let offset = if e.aligned_byte_offset == u32::MAX {
                *running.get(&e.input_slot).unwrap_or(&0)
            } else {
                e.aligned_byte_offset
            };
            running.insert(e.input_slot, offset.saturating_add(dxgi_input_format_bytes(e.format)));
            let mut copy = e.clone();
            copy.aligned_byte_offset = offset;
            copy
        })
        .collect();
    let Some(max_loc) = semantics.iter().filter(|s| !s.per_primitive).map(|s| s.location).max() else {
        return resolved;
    };
    let mut out = vec![larp_gpu_abi::InputElement::default(); (max_loc as usize) + 1];
    let mut matched = 0usize;
    for sem in semantics {
        if sem.per_primitive {
            continue;
        }
        let loc = sem.location as usize;
        if out[loc].format != larp_gpu_abi::DxgiFormat::UNKNOWN {
            continue;
        }
        if let Some(elem) = resolved
            .iter()
            .find(|e| e.semantic_name.eq_ignore_ascii_case(&sem.name) && e.semantic_index == sem.index)
        {
            out[loc] = elem.clone();
            matched += 1;
        }
    }
    if matched == 0 {
        resolved
    } else {
        out
    }
}

#[cfg(target_os = "linux")]
pub(super) fn host_blend_abi(
    blend: &larp_gpu_abi::BlendDesc,
    targets: &larp_gpu_abi::RtFormatArray,
) -> larp_gpu_abi::BlendDesc {
    let count = (targets.num_render_targets as usize).min(8);
    let per_target = blend.independent_blend_enable != 0;
    let blends = |i: usize| blend.render_target[if per_target { i } else { 0 }].blend_enable != 0;
    if !(0..count).any(|i| integer_format_raw(targets.rt_formats[i].0) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.independent_blend_enable = 1;
        host.render_target = [blend.render_target[0]; 8];
    }
    for i in 0..count {
        if integer_format_raw(targets.rt_formats[i].0) {
            host.render_target[i].blend_enable = 0;
        }
    }
    host
}

#[cfg(target_os = "linux")]
impl GraphicsState {
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        #[repr(C)]
        struct InputLayoutDesc {
            elements: *const larp_gpu_abi::InputElementDesc,
            num_elements: u32,
        }
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<larp_gpu_abi::BlendDesc>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<larp_gpu_abi::RasterizerDesc>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<larp_gpu_abi::DepthStencilDesc>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<larp_gpu_abi::DepthStencilDesc1>().read_unaligned();
                    self.depth_bounds = d.depth_bounds_test_enable != 0;
                    self.depth = d.base;
                }
                12 => {
                    let layout = at.add(8).cast::<InputLayoutDesc>().read_unaligned();
                    if layout.elements.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(layout.elements, layout.num_elements as usize);
                    self.inputs = elements
                        .iter()
                        .map(|e| larp_gpu_abi::InputElement {
                            semantic_name: CStr::from_ptr(e.semantic_name.cast()).to_string_lossy().into_owned(),
                            semantic_index: e.semantic_index,
                            format: larp_gpu_abi::DxgiFormat(crate::resource::pc_format(e.format.0)),
                            input_slot: e.input_slot,
                            aligned_byte_offset: e.aligned_byte_offset,
                            input_slot_class: e.input_slot_class,
                            instance_data_step_rate: e.instance_data_step_rate,
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut = match data.cast::<u32>().read_unaligned() {
                        1 => larp_gpu_abi::IndexStripCut::Ffff,
                        2 => larp_gpu_abi::IndexStripCut::Ffffffff,
                        _ => larp_gpu_abi::IndexStripCut::Disabled,
                    };
                }
                14 => self.topology = data.cast::<u32>().read_unaligned(),
                15 => {
                    self.targets = data.cast::<larp_gpu_abi::RtFormatArray>().read_unaligned();
                    for f in &mut self.targets.rt_formats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(f.0));
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = larp_gpu_abi::DxgiFormat(crate::resource::pc_format(f));
                }
                17 => self.samples = data.cast::<larp_gpu_abi::SampleDesc>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .map(|e| {
                format!(
                    "{:?} {} {} {} {} {} {}",
                    e.semantic_name,
                    e.semantic_index,
                    e.format.0,
                    e.input_slot,
                    e.aligned_byte_offset,
                    e.input_slot_class,
                    e.instance_data_step_rate
                )
            })
            .collect();
        let bounds = if self.depth_bounds { " depth-bounds" } else { "" };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut as u32,
            self.topology,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    pub(crate) fn target_set(&self) -> String {
        format!("{:?} {}", self.targets, self.depth_format.0)
    }

    pub(super) fn depth1(&self, enable_bounds: bool) -> larp_gpu_abi::DepthStencilDesc1 {
        larp_gpu_abi::DepthStencilDesc1 {
            base: self.depth,
            depth_bounds_test_enable: i32::from(enable_bounds),
        }
    }

    pub(super) fn slots(&self) -> u32 {
        self.inputs.iter().fold(0, |m, e| m | 1 << e.input_slot.min(31))
    }

    pub(super) fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.input_slot.min(31) as usize;
                let format = e.format.0;
                let offset = if e.aligned_byte_offset == u32::MAX {
                    next[slot]
                } else {
                    e.aligned_byte_offset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.input_slot_class == 1,
                }
            })
            .collect()
    }
}
