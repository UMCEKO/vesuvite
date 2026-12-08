#![cfg(target_os = "linux")]

use std::sync::Arc;

use larp_gpu_abi::{
    AccelStructBuildFlags, AccelStructInputs, AccelStructLevel, BarrierAccess, BarrierLayout,
    BarrierSync, BlendDesc, Box3d, BufferBarrier, BufferId, BufferSrvDesc, BufferUavDesc, CbvDesc,
    CmdListHandle, ComponentMapping, ComputePipelineDesc, CopyBufferRegion,
    DepthStencilDesc, DepthStencilDesc1, DepthStencilOpDesc, DescHeapKind, DsvDesc, DxgiFormat,
    GlobalBarrier, GraphicsPipelineDesc, HostBackend, ImageSrvDesc, ImageUavDesc, IndexBufferView,
    IndexStripCut, IndirectKind, LegacyBarrier, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
    PresentStatus, PrimitiveTopology, PrimitiveTopologyType, QueryKind, QueueKind, RasterizerDesc,
    Rect, ResourceDesc, ResourceState, RtFormatArray, RtInstanceDesc, RtTriangleGeometry, RtvDesc,
    SampleDesc, SamplerDesc, ShaderBytecode, ShaderStage, ShaderTarget, SparseBindOp,
    StageBindingSchema, StaticSamplerDesc, TextureBarrier, TextureCopyLocation, VertexBufferView,
    Viewport,
};
use larp_gpu_vk::VulkanBackend;
use larp_gpu_vk::cmd::CmdManager;
use larp_gpu_vk::descriptors::{DescriptorManager, resolve_cbv_range};
use larp_gpu_vk::device::VkDevice;
use larp_gpu_vk::instance::{VkInstance, WindowSurfaceDesc};
use larp_gpu_vk::memory::MemoryManager;
use larp_gpu_vk::pipeline::PipelineManager;
use larp_gpu_vk::prof::GpuProfiler;
use larp_gpu_vk::resource::ResourceStore;
use larp_gpu_vk::rt::RtManager;
use larp_gpu_vk::shaders::InternalShaders;
use larp_gpu_vk::timing::TimingManager;

const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
const DIM_TEXTURE2D: u32 = 3;
const DIM_TEXTURE3D: u32 = 4;
const FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
const FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const SPARSE_TILE_BYTES: u64 = 64 << 10;

fn create_backend() -> VulkanBackend {
    VulkanBackend::new(WindowSurfaceDesc::Headless)
        .expect("failed to initialize headless VulkanBackend")
}

fn shared_backend() -> &'static VulkanBackend {
    static BACKEND: std::sync::OnceLock<VulkanBackend> = std::sync::OnceLock::new();
    BACKEND.get_or_init(create_backend)
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn validate_spirv_bytes(bytes: &[u8], label: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    const SPIRV_VAL: &str = "/usr/bin/spirv-val";
    if !std::path::Path::new(SPIRV_VAL).exists() {
        return;
    }
    let mut child = Command::new(SPIRV_VAL)
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child
        .stdin
        .take()
        .expect("spirv-val stdin")
        .write_all(bytes)
        .expect("write spirv to spirv-val");
    let out = child.wait_with_output().expect("wait for spirv-val");
    assert!(
        out.status.success(),
        "spirv-val rejected {label}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn submit_and_wait(backend: &VulkanBackend, queue: QueueKind, cmd: CmdListHandle) {
    let fence = backend.create_fence(0).expect("create_fence failed");
    backend.close_cmd_list(cmd).expect("close_cmd_list failed");
    backend
        .queue_submit(queue, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    let signaled = backend
        .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu failed");
    assert!(signaled, "GPU fence timed out");
    assert!(backend.fence_completed_value(fence) >= 1);
    backend.destroy_fence(fence);
}

mod device_descriptors_rt;
mod copies_bindings;
mod pipelines;
mod breadcrumbs_zero_init;
mod draws_queues;
mod frames_pools;
mod uploads_transfer;
mod retile;
mod lane_pairs;
mod stall_guard_lds;
mod title_zero_copy;
mod subgroups;
mod ray_query;
mod mesh_bda;
mod multipass_barriers;
mod descbuf;

fn minimal_frag_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 14, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (6 << 16) | 15, 4, 4, 0x6E69_616D, 0, 9,
        (3 << 16) | 16, 4, 7,
        (4 << 16) | 71, 9, 30, 0,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (3 << 16) | 22, 6, 32,
        (4 << 16) | 23, 7, 6, 4,
        (4 << 16) | 32, 8, 3, 7,
        (4 << 16) | 59, 8, 9, 3,
        (4 << 16) | 43, 6, 10, 0x3F80_0000,
        (4 << 16) | 43, 6, 11, 0x3F00_0000,
        (7 << 16) | 44, 7, 12, 10, 11, 11, 10,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (3 << 16) | 62, 9, 12,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn minimal_comp_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 6, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (5 << 16) | 15, 5, 4, 0x6E69_616D, 0,
        (6 << 16) | 16, 4, 17, 1, 1, 1,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}
