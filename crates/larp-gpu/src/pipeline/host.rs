//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::CStr;
#[cfg(windows)]
use std::ffi::CString;
use std::sync::Arc;

#[cfg(windows)]
use larp_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D::ID3DBlob;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;
#[cfg(windows)]
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

#[cfg(windows)]
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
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
fn integer_format(f: DXGI_FORMAT) -> bool {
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
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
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

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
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
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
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
    blend: larp_gpu_abi::BlendDesc,
    sample_mask: u32,
    rasterizer: larp_gpu_abi::RasterizerDesc,
    depth: larp_gpu_abi::DepthStencilDesc,
    depth_bounds: bool,
    inputs: Vec<larp_gpu_abi::InputElement>,
    strip_cut: larp_gpu_abi::IndexStripCut,
    pub(crate) topology: u32,
    pub(crate) targets: larp_gpu_abi::RtFormatArray,
    depth_format: larp_gpu_abi::DxgiFormat,
    samples: larp_gpu_abi::SampleDesc,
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
fn integer_format_raw(f: u32) -> bool {
    matches!(f, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64)
}

#[cfg(target_os = "linux")]
fn dxgi_input_format_bytes(fmt: larp_gpu_abi::DxgiFormat) -> u32 {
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
fn match_input_layout(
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
fn host_blend_abi(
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

    fn depth1(&self, enable_bounds: bool) -> larp_gpu_abi::DepthStencilDesc1 {
        larp_gpu_abi::DepthStencilDesc1 {
            base: self.depth,
            depth_bounds_test_enable: i32::from(enable_bounds),
        }
    }

    fn slots(&self) -> u32 {
        self.inputs.iter().fold(0, |m, e| m | 1 << e.input_slot.min(31))
    }

    fn elements(&self) -> Vec<Input> {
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

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

#[cfg(target_os = "linux")]
pub(crate) struct SpirvStageMeta {
    pub(crate) user_data: Vec<larp_shader::emit::UserData>,
    pub(crate) user_data_dwords: u32,
    pub(crate) uses_bda_user_data: bool,
    pub(crate) root_bindings: Vec<larp_shader::emit_spirv::RootBinding>,
    pub(crate) rtas_mask: u8,
    pub(crate) rt_instances_mask: u8,
    pub(crate) is_pixel: bool,
    pub(crate) workgroup_size: Option<[u32; 3]>,
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
    #[cfg(target_os = "linux")]
    pub(crate) spv: SpirvStageMeta,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if self.quad { self.shader.quad_translated() } else { self.shader.translated() }
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    #[cfg(windows)]
    pub(crate) pso: ID3D12PipelineState,
    #[cfg(windows)]
    pub(crate) root: ID3D12RootSignature,
    #[cfg(target_os = "linux")]
    pub(crate) id: larp_gpu_abi::PipelineId,
    pub(crate) stages: Vec<Stage>,
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    pub(crate) rects: bool,
    pub(crate) name: String,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    pub(crate) quad_stage: bool,
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
}

#[cfg(target_os = "linux")]
impl Drop for HostPipeline {
    fn drop(&mut self) {
        if let Some(h) = host() {
            h.retire_pipeline(self.id);
        } else if let Some(b) = crate::backend::backend() {
            b.destroy_pipeline(self.id);
        }
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

#[cfg(windows)]
impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        fn translation(s: &Shader, quad: bool) -> Option<&Translated> {
            if quad { s.quad_translated() } else { s.translated() }
        }
        for &(s, _, quad) in &stages {
            translation(s, quad)?;
        }
        let host = host()?;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        for &(shader, visibility, quad) in &stages {
            let translated = translation(shader, quad)?;
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                    && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
                heap_structures: crate::shader_replace::heap_structures(&shader.hash),
                quad,
                plan: Plan::of(translated),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // A one-view table: the title's root UAVs, a view of
                    // the buffer's host copy whose size bounds the shader's
                    // writes, and our table lists (`SLOT_TABLES`), which the
                    // view of the scratch chunk bounds. Everything else is a
                    // root descriptor: the title's root SRVs and constant
                    // views, at their bytes in the host copy
                    // (`crate::draw`), and ours (the tables of strides and
                    // of raw view shifts, the directory of title memory by
                    // address and its fault notes, ray tracing's).
                    let tabled = if uav {
                        !(slot == larp_shader::emit::SLOT_FAULTS
                            || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                            || crate::rt::is_positions_slot(slot))
                    } else {
                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
                    };
                    if tabled {
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let (root, mut root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        // Only names the cached blobs from here on.
        root_blob.extend(places);
        let code = |i: usize| {
            stages.get(i).and_then(|&(s, _, quad)| translation(s, quad)).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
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
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name(
                "mesh triangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                card_name: std::sync::OnceLock::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|&(s, _, quad)| translation(s, quad));
            let vs = &stages[0].0.translated()?.host.dxil;
            match larp_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::blobs::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && super::blobs::passed_over() {
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            return None;
        }
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            card_name: std::sync::OnceLock::new(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
#[cfg(windows)]
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
#[cfg(windows)]
fn with_cached<D>(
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
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

#[cfg(windows)]
fn stream_pipeline<S>(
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
    super::blobs::pipeline(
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
fn graphics_depth_bounds_pipeline(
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
fn mesh_pipeline(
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
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

#[cfg(windows)]
fn root_signature(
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
fn spirv_bytecode(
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
        let raw = translated.spirv_bytes.as_deref().unwrap_or(translated.host.dxil.as_slice());
        let bytes = if heap_limit != 0 && heap_limit != 999_999 && raw.len() >= 20 && raw.len() % 4 == 0 {
            let words: Vec<u32> =
                raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let patched = crate::shader_replace::patch_replaced_spirv_heap_limits(
                &words,
                heap_view_slot,
                title_limit,
                heap_limit,
            );
            if patched != words {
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
            translated.spirv_bytes.clone().unwrap_or_else(|| Arc::from(translated.host.dxil.as_slice()))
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
    let bytes = translated
        .spirv_bytes
        .clone()
        .unwrap_or_else(|| Arc::from(spv.spirv_bytes()));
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

#[cfg(target_os = "linux")]
fn stage_schema_warm(t: &larp_shader::emit::HostShader, visibility: u32) -> larp_gpu_abi::StageBindingSchema {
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
fn stage_schema(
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
fn build_stage_meta(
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
                    .then(|| translated.spirv_bytes.as_deref().unwrap_or(translated.host.dxil.as_slice()))
                    .and_then(parse_spirv_local_size)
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
    pub(crate) ps_from_stage0: bool,
    pub(crate) quad: bool,
    pub(crate) dsv_format_raw: u32,
    pub(crate) sample_count: u32,
    pub(crate) sample_mask: u32,
    pub(crate) alpha_to_coverage: bool,
}

#[cfg(target_os = "linux")]
static WARMED_PRE_RAST: std::sync::OnceLock<std::sync::RwLock<std::collections::HashSet<WarmPreRastKey>>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
static WARMED_FRAG: std::sync::OnceLock<std::sync::RwLock<std::collections::HashSet<WarmFragKey>>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn warmed_pre_rast() -> &'static std::sync::RwLock<std::collections::HashSet<WarmPreRastKey>> {
    WARMED_PRE_RAST.get_or_init(|| std::sync::RwLock::new(std::collections::HashSet::new()))
}

#[cfg(target_os = "linux")]
fn warmed_frag() -> &'static std::sync::RwLock<std::collections::HashSet<WarmFragKey>> {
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
    let mask_bits = if sample_count >= 32 { u32::MAX } else { (1u32 << sample_count) - 1 };
    let (ps_hash, ps_from_stage0) = match ps {
        Some(p) => (Some(p.hash.clone()), false),
        None if quad => (Some(first_shader.hash.clone()), true),
        None => (None, false),
    };
    let frag = WarmFragKey {
        ps_hash,
        ps_from_stage0,
        quad,
        dsv_format_raw: g.depth_format.0,
        sample_count,
        sample_mask: raw_mask & mask_bits,
        alpha_to_coverage: g.blend.alpha_to_coverage_enable != 0,
    };
    Some((pre_rast, frag))
}

#[cfg(target_os = "linux")]
fn stages_already_warmed(pre_rast: &WarmPreRastKey, frag: &WarmFragKey) -> bool {
    let pre_ok = warmed_pre_rast().read().unwrap_or_else(|e| e.into_inner()).contains(pre_rast);
    pre_ok && warmed_frag().read().unwrap_or_else(|e| e.into_inner()).contains(frag)
}

#[cfg(target_os = "linux")]
fn record_warmed_stages(pre_rast: Option<WarmPreRastKey>, frag: WarmFragKey) {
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
impl HostPipeline {
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        super::blobs::label(format!("{shaders:?}"));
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
            let name = super::blobs::name("compute-spv", &[], &[&bc.bytes], "");
            let desc = larp_gpu_abi::ComputePipelineDesc {
                cs: bc,
                schema,
                cache_key: hash_key(&name),
            };
            let id = match super::blobs::pipeline(&name, "compute", || backend.create_compute_pipeline(&desc)) {
                Ok(id) => id,
                Err(_) if super::blobs::passed_over() => return None,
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
        let fallback_name = super::blobs::name(kind, &[], &[&first_bc.bytes, ps_bytes], &state);
        let name = match rect_gs.as_ref() {
            Some(gs) => super::blobs::name("graphics rectangles", &[], &[&first_bc.bytes, ps_bytes, &gs.bytes], &state),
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
        let mut made = super::blobs::pipeline(&name, kind, || backend.create_graphics_pipeline(&desc));
        if made.is_err() && !super::blobs::passed_over() && desc.gs.is_some() {
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            backend.flush_debug_messages();
            desc.gs = None;
            desc.cache_key = hash_key(&fallback_name);
            made = super::blobs::pipeline(&fallback_name, kind, || backend.create_graphics_pipeline(&desc));
        }
        let id = match made {
            Ok(id) => id,
            Err(_) if super::blobs::passed_over() => return None,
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
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let (first_shader, first_stage) = match (mesh, find("vertex")) {
            (Some(ms), _) => (ms, larp_gpu_abi::ShaderStage::Mesh),
            (None, Some(vs)) => (vs, larp_gpu_abi::ShaderStage::Vertex),
            (None, None) => return false,
        };
        let Some(first_tr) = first_shader.translated() else { return false };
        let Some((first_bc, first_spv)) = spirv_bytecode(first_shader, first_tr, first_stage, false) else {
            return false;
        };
        let stage0_schema = stage_schema_warm(&first_tr.host, 1);
        let (ps_bc, ps_spv, ps_schema) = if let Some(ps) = find("pixel") {
            let Some(ps_tr) = (if quad { ps.quad_translated() } else { ps.translated() }) else {
                return false;
            };
            let Some((bc, spv)) = spirv_bytecode(ps, ps_tr, larp_gpu_abi::ShaderStage::Pixel, quad) else {
                return false;
            };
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
        let mut desc = larp_gpu_abi::GraphicsPipelineDesc {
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
        };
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
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::sync::{Arc, OnceLock};

    use super::{
        GraphicsState, RECTANGLES, Shader, parse_spirv_local_size, record_warmed_stages,
        stages_already_warmed, warm_stage_keys,
    };

    fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: Vec::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
        })
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn parse_spirv_local_size_finds_execution_mode() {
        let words = [
            0x0723_0203,
            0x0001_0500,
            0,
            10,
            0,
            (2u32 << 16) | 17,
            1,
            (6u32 << 16) | 16,
            4,
            17,
            8,
            8,
            1,
        ];
        assert_eq!(parse_spirv_local_size(&words_to_bytes(&words)), Some([8, 8, 1]));
    }

    #[test]
    fn parse_spirv_local_size_rejects_invalid_or_missing() {
        assert_eq!(parse_spirv_local_size(&[]), None);
        let bad_magic = [0x1234_5678u32, 0, 0, 0, 0, (6u32 << 16) | 16, 4, 17, 8, 8, 1];
        assert_eq!(parse_spirv_local_size(&words_to_bytes(&bad_magic)), None);
        let no_local_size = [0x0723_0203u32, 0x0001_0500, 0, 10, 0, (2u32 << 16) | 17, 1];
        assert_eq!(parse_spirv_local_size(&words_to_bytes(&no_local_size)), None);
    }

    #[test]
    fn warm_stage_keys_distinguish_rect_and_quad_depth_only_variants() {
        let vs1 = test_shader("vertex", "warm_key_vs_1");
        let vs2 = test_shader("vertex", "warm_key_vs_2");
        let ps1 = test_shader("pixel", "warm_key_ps_1");
        let ps2 = test_shader("pixel", "warm_key_ps_2");

        let mut rect_g = GraphicsState::default();
        rect_g.topology = RECTANGLES as u32;
        let (pre1, _) = warm_stage_keys(&[vs1.clone(), ps1.clone()], &rect_g, false).unwrap();
        let (pre2, _) = warm_stage_keys(&[vs1.clone(), ps2.clone()], &rect_g, false).unwrap();
        assert_ne!(pre1, pre2);

        let g = GraphicsState::default();
        let (_, frag_q1) = warm_stage_keys(&[vs1.clone()], &g, true).unwrap();
        let (_, frag_q2) = warm_stage_keys(&[vs2.clone()], &g, true).unwrap();
        assert_ne!(frag_q1, frag_q2);

        let mut g_mask = GraphicsState::default();
        g_mask.sample_mask = 1;
        let (p_a, f_a) = warm_stage_keys(&[vs1.clone(), ps1.clone()], &g, false).unwrap();
        let (p_b, f_b) = warm_stage_keys(&[vs1.clone(), ps1.clone()], &g_mask, false).unwrap();
        assert_eq!(p_a, p_b);
        assert_eq!(f_a, f_b);

        assert!(!stages_already_warmed(&p_a, &f_a));
        record_warmed_stages(Some(p_a.clone()), f_a.clone());
        assert!(stages_already_warmed(&p_b, &f_b));

        assert!(!stages_already_warmed(&pre1, &f_a));
        record_warmed_stages(None, f_a.clone());
        assert!(!stages_already_warmed(&pre1, &f_a));
    }
}
