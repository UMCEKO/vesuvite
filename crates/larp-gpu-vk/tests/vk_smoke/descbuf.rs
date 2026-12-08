use super::*;

use ash::vk;
use larp_gpu_abi::{BufferId, DescHeapHandle, ImageId, PipelineId};
use larp_gpu_vk::device::parse_desc_buffer_env;

const SENTINEL: u32 = 0xDEAD_BEEF;
const OUT_WORDS: usize = 16;
const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;
const DATA_WORDS: u64 = 64;
const DATA_BYTES: u64 = DATA_WORDS * 4;
const SENTINEL_OFFSET: u64 = 2 * DATA_BYTES;
const OUT_SLOT: u32 = 1;
const SRC_BASE: u32 = 8;
const DST_BASE: u32 = 16;
const SRC_SAMPLER: u32 = 2;
const DST_SAMPLER: u32 = 5;
const IMG_DIM: usize = 4;
const A_SEED: u32 = 0xA000_0000;
const B_SEED: u32 = 0xB000_0000;

// GLSL 450 compute shader (glslc --target-env=vulkan1.1 -O, spirv-val checked) reading set0 bindings 0/2/3/4/6 into ssbo[1].d[0..10].
const SET0_READBACK_SPV: [u32; 680] = [
        0x07230203, 0x00010300, 0x000d000b, 0x0000008c, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x0000002e, 0x00020011, 0x0000002f, 0x00020011, 0x000014b8, 0x00020011, 0x000014b9, 0x0008000a,
        0x5f565053, 0x5f545845, 0x63736564, 0x74706972, 0x695f726f, 0x7865646e, 0x00676e69, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
        0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x00000006, 0x00000004, 0x00030047,
        0x0000000c, 0x00000002, 0x00050048, 0x0000000c, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
        0x0000000c, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000000c, 0x00000002, 0x00000023,
        0x00000010, 0x00040047, 0x00000029, 0x00000021, 0x00000000, 0x00040047, 0x00000029, 0x00000022,
        0x00000000, 0x00040047, 0x00000032, 0x00000021, 0x00000004, 0x00040047, 0x00000032, 0x00000022,
        0x00000000, 0x00040047, 0x00000044, 0x00000006, 0x00000004, 0x00030047, 0x00000045, 0x00000002,
        0x00050048, 0x00000045, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000048, 0x00000021,
        0x00000002, 0x00040047, 0x00000048, 0x00000022, 0x00000000, 0x00040047, 0x00000052, 0x00000021,
        0x00000003, 0x00040047, 0x00000052, 0x00000022, 0x00000000, 0x00040047, 0x00000065, 0x00000021,
        0x00000006, 0x00040047, 0x00000065, 0x00000022, 0x00000000, 0x00040047, 0x0000008b, 0x0000000b,
        0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
        0x00000020, 0x00000000, 0x00040017, 0x00000009, 0x00000006, 0x00000002, 0x0004002b, 0x00000006,
        0x0000000a, 0x0000001c, 0x0004001c, 0x0000000b, 0x00000006, 0x0000000a, 0x0005001e, 0x0000000c,
        0x00000009, 0x00000009, 0x0000000b, 0x00040020, 0x0000000d, 0x00000009, 0x0000000c, 0x0004003b,
        0x0000000d, 0x0000000e, 0x00000009, 0x00040015, 0x0000000f, 0x00000020, 0x00000001, 0x0004002b,
        0x0000000f, 0x00000010, 0x00000002, 0x0004002b, 0x0000000f, 0x00000011, 0x00000000, 0x00040020,
        0x00000012, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000017, 0x00000001, 0x0004002b,
        0x00000006, 0x0000001b, 0x00000002, 0x0004002b, 0x0000000f, 0x0000001e, 0x00000001, 0x00040017,
        0x00000021, 0x00000006, 0x00000004, 0x00030016, 0x00000024, 0x00000020, 0x00090019, 0x00000025,
        0x00000024, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0004002b,
        0x00000006, 0x00000026, 0x00000040, 0x0004001c, 0x00000027, 0x00000025, 0x00000026, 0x00040020,
        0x00000028, 0x00000000, 0x00000027, 0x0004003b, 0x00000028, 0x00000029, 0x00000000, 0x00040020,
        0x0000002b, 0x00000000, 0x00000025, 0x0002001a, 0x0000002e, 0x0004002b, 0x00000006, 0x0000002f,
        0x00000008, 0x0004001c, 0x00000030, 0x0000002e, 0x0000002f, 0x00040020, 0x00000031, 0x00000000,
        0x00000030, 0x0004003b, 0x00000031, 0x00000032, 0x00000000, 0x00040020, 0x00000034, 0x00000000,
        0x0000002e, 0x0003001b, 0x00000037, 0x00000025, 0x00040017, 0x00000039, 0x00000024, 0x00000002,
        0x0004002b, 0x00000024, 0x0000003a, 0x3f200000, 0x0004002b, 0x00000024, 0x0000003b, 0x3ec00000,
        0x0005002c, 0x00000039, 0x0000003c, 0x0000003a, 0x0000003b, 0x0004002b, 0x00000024, 0x0000003d,
        0x00000000, 0x00040017, 0x0000003e, 0x00000024, 0x00000004, 0x0004002b, 0x00000024, 0x00000040,
        0x437f0000, 0x0003001d, 0x00000044, 0x00000006, 0x0003001e, 0x00000045, 0x00000044, 0x0004001c,
        0x00000046, 0x00000045, 0x00000026, 0x00040020, 0x00000047, 0x0000000c, 0x00000046, 0x0004003b,
        0x00000047, 0x00000048, 0x0000000c, 0x0004002b, 0x0000000f, 0x0000004a, 0x00000005, 0x00040020,
        0x0000004b, 0x0000000c, 0x00000006, 0x00090019, 0x0000004f, 0x00000006, 0x00000005, 0x00000000,
        0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0004001c, 0x00000050, 0x0000004f, 0x00000026,
        0x00040020, 0x00000051, 0x00000000, 0x00000050, 0x0004003b, 0x00000051, 0x00000052, 0x00000000,
        0x00040020, 0x00000054, 0x00000000, 0x0000004f, 0x0004002b, 0x0000000f, 0x00000057, 0x00000006,
        0x0004002b, 0x0000000f, 0x0000005d, 0x00000007, 0x0004002b, 0x0000000f, 0x00000061, 0x00000003,
        0x00090019, 0x00000062, 0x00000006, 0x00000005, 0x00000000, 0x00000000, 0x00000000, 0x00000002,
        0x00000021, 0x0004001c, 0x00000063, 0x00000062, 0x00000026, 0x00040020, 0x00000064, 0x00000000,
        0x00000063, 0x0004003b, 0x00000064, 0x00000065, 0x00000000, 0x00040020, 0x00000067, 0x00000000,
        0x00000062, 0x0004002b, 0x0000000f, 0x0000006a, 0x00000008, 0x0004002b, 0x0000000f, 0x0000006e,
        0x00000004, 0x0004002b, 0x0000000f, 0x00000072, 0x00000009, 0x00040020, 0x00000084, 0x0000000c,
        0x00000045, 0x00040017, 0x0000008a, 0x00000006, 0x00000003, 0x0006002c, 0x0000008a, 0x0000008b,
        0x00000017, 0x00000017, 0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
        0x000200f8, 0x00000005, 0x00060041, 0x00000012, 0x00000013, 0x0000000e, 0x00000010, 0x00000011,
        0x0004003d, 0x00000006, 0x00000014, 0x00000013, 0x00050080, 0x00000006, 0x00000018, 0x00000014,
        0x00000017, 0x00050080, 0x00000006, 0x0000001c, 0x00000014, 0x0000001b, 0x00060041, 0x00000012,
        0x0000001f, 0x0000000e, 0x00000010, 0x0000001e, 0x0004003d, 0x00000006, 0x00000020, 0x0000001f,
        0x00050041, 0x0000002b, 0x0000002c, 0x00000029, 0x0000001c, 0x0004003d, 0x00000025, 0x0000002d,
        0x0000002c, 0x00050041, 0x00000034, 0x00000035, 0x00000032, 0x00000020, 0x0004003d, 0x0000002e,
        0x00000036, 0x00000035, 0x00050056, 0x00000037, 0x00000038, 0x0000002d, 0x00000036, 0x00070058,
        0x0000003e, 0x0000003f, 0x00000038, 0x0000003c, 0x00000002, 0x0000003d, 0x0005008e, 0x0000003e,
        0x00000041, 0x0000003f, 0x00000040, 0x0006000c, 0x0000003e, 0x00000042, 0x00000001, 0x00000001,
        0x00000041, 0x0004006d, 0x00000021, 0x00000043, 0x00000042, 0x00070041, 0x0000004b, 0x0000004c,
        0x00000048, 0x00000014, 0x00000011, 0x0000004a, 0x0004003d, 0x00000006, 0x0000004d, 0x0000004c,
        0x00070041, 0x0000004b, 0x0000004e, 0x00000048, 0x0000001e, 0x00000011, 0x00000011, 0x0003003e,
        0x0000004e, 0x0000004d, 0x00050041, 0x00000054, 0x00000055, 0x00000052, 0x00000014, 0x0004003d,
        0x0000004f, 0x00000056, 0x00000055, 0x0005005f, 0x00000021, 0x00000058, 0x00000056, 0x00000057,
        0x00050051, 0x00000006, 0x0000005a, 0x00000058, 0x00000000, 0x00070041, 0x0000004b, 0x0000005b,
        0x00000048, 0x0000001e, 0x00000011, 0x0000001e, 0x0003003e, 0x0000005b, 0x0000005a, 0x00070041,
        0x0000004b, 0x0000005e, 0x00000048, 0x00000018, 0x00000011, 0x0000005d, 0x0004003d, 0x00000006,
        0x0000005f, 0x0000005e, 0x00070041, 0x0000004b, 0x00000060, 0x00000048, 0x0000001e, 0x00000011,
        0x00000010, 0x0003003e, 0x00000060, 0x0000005f, 0x00050041, 0x00000067, 0x00000068, 0x00000065,
        0x00000018, 0x0004003d, 0x00000062, 0x00000069, 0x00000068, 0x00050062, 0x00000021, 0x0000006b,
        0x00000069, 0x0000006a, 0x00050051, 0x00000006, 0x0000006c, 0x0000006b, 0x00000000, 0x00070041,
        0x0000004b, 0x0000006d, 0x00000048, 0x0000001e, 0x00000011, 0x00000061, 0x0003003e, 0x0000006d,
        0x0000006c, 0x00050041, 0x00000054, 0x00000070, 0x00000052, 0x00000018, 0x0004003d, 0x0000004f,
        0x00000071, 0x00000070, 0x0005005f, 0x00000021, 0x00000073, 0x00000071, 0x00000072, 0x00050051,
        0x00000006, 0x00000074, 0x00000073, 0x00000000, 0x00070041, 0x0000004b, 0x00000075, 0x00000048,
        0x0000001e, 0x00000011, 0x0000006e, 0x0003003e, 0x00000075, 0x00000074, 0x00050051, 0x00000006,
        0x00000077, 0x00000043, 0x00000000, 0x00070041, 0x0000004b, 0x00000078, 0x00000048, 0x0000001e,
        0x00000011, 0x0000004a, 0x0003003e, 0x00000078, 0x00000077, 0x00050051, 0x00000006, 0x0000007a,
        0x00000043, 0x00000001, 0x00070041, 0x0000004b, 0x0000007b, 0x00000048, 0x0000001e, 0x00000011,
        0x00000057, 0x0003003e, 0x0000007b, 0x0000007a, 0x00050051, 0x00000006, 0x0000007d, 0x00000043,
        0x00000002, 0x00070041, 0x0000004b, 0x0000007e, 0x00000048, 0x0000001e, 0x00000011, 0x0000005d,
        0x0003003e, 0x0000007e, 0x0000007d, 0x00050051, 0x00000006, 0x00000081, 0x00000043, 0x00000003,
        0x00070041, 0x0000004b, 0x00000082, 0x00000048, 0x0000001e, 0x00000011, 0x0000006a, 0x0003003e,
        0x00000082, 0x00000081, 0x00050041, 0x00000084, 0x00000085, 0x00000048, 0x00000014, 0x00050044,
        0x00000006, 0x00000086, 0x00000085, 0x00000000, 0x00070041, 0x0000004b, 0x00000089, 0x00000048,
        0x0000001e, 0x00000011, 0x00000072, 0x0003003e, 0x00000089, 0x00000086, 0x000100fd, 0x00010038,
];

fn spv_bytes() -> Vec<u8> {
    SET0_READBACK_SPV.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn a_word(i: u64) -> u32 {
    A_SEED + i as u32
}

fn b_word(i: u64) -> u32 {
    B_SEED + i as u32
}

fn texel_rgba(x: usize, y: usize) -> [u8; 4] {
    [(x * 40 + 10) as u8, (y * 50 + 20) as u8, (0x80 + x * y) as u8, (0xF0 + x) as u8]
}

fn device_has_descriptor_buffer() -> bool {
    let inst = VkInstance::new(&[]).expect("VkInstance::new failed");
    let exts = unsafe { inst.instance.enumerate_device_extension_properties(inst.physical_device) }
        .expect("enumerate_device_extension_properties failed");
    let listed = exts
        .iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == vk::EXT_DESCRIPTOR_BUFFER_NAME));
    if !listed {
        return false;
    }
    let mut db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    {
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut db);
        unsafe { inst.instance.get_physical_device_features2(inst.physical_device, &mut f2) };
    }
    db.descriptor_buffer == vk::TRUE
}

#[test]
fn vk_descbuf_mode_matches_env() {
    let want = parse_desc_buffer_env(std::env::var("LARP_VK_DESC_BUFFER").ok().as_deref());
    let available = device_has_descriptor_buffer();
    let backend = create_backend();
    let effective = backend.capabilities().supports_descriptor_buffer;
    assert_eq!(
        effective,
        want && available,
        "effective descriptor-buffer mode (want={want}, device available={available})"
    );
}

struct Fixture {
    view_heap: DescHeapHandle,
    sampler_heap: DescHeapHandle,
    pso: PipelineId,
    out: BufferId,
    sentinel_src: BufferId,
    readback: BufferId,
    in_a: BufferId,
    in_b: BufferId,
    img: ImageId,
}

fn mapped(backend: &VulkanBackend, b: BufferId) -> *mut u8 {
    backend.buffer_mapped_ptr(b).expect("buffer must be host-mapped")
}

fn card(backend: &VulkanBackend, size: u64) -> BufferId {
    backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, size, true, false)
        .expect("create card buffer failed")
}

fn setup(backend: &VulkanBackend) -> Fixture {
    let hash = 0x7732_B1D0_0001;
    let pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(spv_bytes()),
                hash,
                required_subgroup_size: None,
            },
            schema: StageBindingSchema::default(),
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed");

    let in_a = card(backend, DATA_BYTES);
    let in_b = card(backend, DATA_BYTES);
    let out = card(backend, OUT_BYTES);
    let data_up = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, SENTINEL_OFFSET + OUT_BYTES, false, false)
        .expect("create data upload failed");
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, OUT_BYTES, false, false)
        .expect("create readback failed");
    unsafe {
        let words = std::slice::from_raw_parts_mut(
            mapped(backend, data_up).cast::<u32>(),
            (SENTINEL_OFFSET + OUT_BYTES) as usize / 4,
        );
        for i in 0..DATA_WORDS {
            words[i as usize] = a_word(i);
            words[(DATA_WORDS + i) as usize] = b_word(i);
        }
        words[(SENTINEL_OFFSET / 4) as usize..].fill(SENTINEL);
    }

    let img_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: IMG_DIM as u64,
        height: IMG_DIM as u32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: 0,
    };
    let img = backend
        .create_image(MemoryPool::Textures, &img_desc, BarrierLayout::COMMON.0, &[], None)
        .expect("create_image failed");
    let mut fp = [PlacedSubresourceFootprint::default()];
    let total = backend.copyable_footprints(&img_desc, 0, 1, 0, &mut fp);
    let img_up = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, total, false, false)
        .expect("create image upload failed");
    let pitch = fp[0].footprint.row_pitch as usize;
    unsafe {
        std::ptr::write_bytes(mapped(backend, img_up), 0, total as usize);
        for y in 0..IMG_DIM {
            for x in 0..IMG_DIM {
                let dst = mapped(backend, img_up).add(y * pitch + x * 4);
                std::ptr::copy_nonoverlapping(texel_rgba(x, y).as_ptr(), dst, 4);
            }
        }
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, in_a, 0, data_up, 0, DATA_BYTES);
    backend.cmd_copy_buffer_region(cmd, in_b, 0, data_up, DATA_BYTES, DATA_BYTES);
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex { image: img, subresource: 0 },
        [0, 0, 0],
        &TextureCopyLocation::PlacedFootprint { buffer: img_up, footprint: fp[0] },
        None,
    );
    backend.cmd_legacy_barriers(
        cmd,
        &[LegacyBarrier::ImageTransition {
            image: img,
            subresource: u32::MAX,
            before: ResourceState::COPY_DEST.0,
            after: ResourceState::NON_PIXEL_SHADER_RESOURCE.0,
        }],
    );
    let to_shader = |buffer| BufferBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
        access: [
            BarrierAccess::COPY_DEST.0,
            BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0,
        ],
        buffer,
        offset: 0,
        size: DATA_BYTES,
    };
    backend.cmd_barrier(cmd, &[], &[], &[to_shader(in_a), to_shader(in_b)]);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(img_up);

    let (view_heap, _) = backend
        .create_descriptor_heap(DescHeapKind::View, 64)
        .expect("create view heap failed");
    let (sampler_heap, _) = backend
        .create_descriptor_heap(DescHeapKind::Sampler, 8)
        .expect("create sampler heap failed");
    backend.write_srv_buffer(
        view_heap,
        SRC_BASE,
        in_a,
        &BufferSrvDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 0,
            num_elements: DATA_WORDS as u32,
            structure_byte_stride: 0,
            flags: 0,
            byte_offset: 0,
        },
    );
    backend.write_uav_buffer(
        view_heap,
        SRC_BASE + 1,
        in_b,
        &BufferUavDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 0,
            num_elements: DATA_WORDS as u32,
            structure_byte_stride: 0,
            counter_offset_in_bytes: 0,
            flags: 0,
            counter_buffer: None,
        },
    );
    backend.write_srv_image(
        view_heap,
        SRC_BASE + 2,
        img,
        &ImageSrvDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 4,
            component_mapping: ComponentMapping::DEFAULT,
            most_detailed_mip: 0,
            mip_levels: 1,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        },
    );
    backend.write_uav_buffer(
        view_heap,
        OUT_SLOT,
        out,
        &BufferUavDesc {
            format: DxgiFormat::UNKNOWN,
            first_element: 0,
            num_elements: OUT_WORDS as u32,
            structure_byte_stride: 4,
            counter_offset_in_bytes: 0,
            flags: 0,
            counter_buffer: None,
        },
    );
    backend.write_sampler(
        sampler_heap,
        SRC_SAMPLER,
        &SamplerDesc {
            filter: 0,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        },
    );
    Fixture { view_heap, sampler_heap, pso, out, sentinel_src: data_up, readback, in_a, in_b, img }
}

fn dispatch_and_read(backend: &VulkanBackend, fx: &Fixture, base: u32, sampler: u32) -> Vec<u32> {
    unsafe { std::ptr::write_bytes(mapped(backend, fx.readback), 0xAA, OUT_BYTES as usize) };
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, fx.out, 0, fx.sentinel_src, SENTINEL_OFFSET, OUT_BYTES);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
            buffer: fx.out,
            offset: 0,
            size: OUT_BYTES,
        }],
    );
    backend.cmd_set_descriptor_heaps(cmd, Some(fx.view_heap), Some(fx.sampler_heap));
    backend.cmd_set_pipeline(cmd, fx.pso);
    let mut user = [0u32; 28];
    user[0] = base;
    user[1] = sampler;
    backend.cmd_set_root_constants(cmd, true, 0, &user, 0);
    backend.cmd_dispatch(cmd, 1, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            buffer: fx.out,
            offset: 0,
            size: OUT_BYTES,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, fx.readback, 0, fx.out, 0, OUT_BYTES);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    unsafe { std::slice::from_raw_parts(mapped(backend, fx.readback).cast::<u32>(), OUT_WORDS) }.to_vec()
}

fn assert_set0_contents(got: &[u32], phase: &str) {
    let t = texel_rgba(2, 1).map(u32::from);
    let want = [
        a_word(5),
        a_word(6),
        b_word(7),
        b_word(8),
        b_word(9),
        t[0],
        t[1],
        t[2],
        t[3],
        DATA_WORDS as u32,
    ];
    assert_eq!(
        got[..want.len()],
        want,
        "{phase}: [ssbo, utexel, ssbo(uav), stexel, utexel(uav), rgba x4, length]"
    );
    assert!(
        got[want.len()..].iter().all(|&w| w == SENTINEL),
        "{phase}: stray stores past the result words: {got:x?}"
    );
}

const SET0_CHILD_ENV: &str = "LARP_VK_SET0_CHILD";
const SET0_CHILD_MARKER: &str = "SET0_CHILD_RESULT=";

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ChildOutcome {
    Ran,
    Skipped,
}

// Env-dependent set0 cases run in a child process so no test mutates this process's environment.
pub(super) fn run_set0_child(child: &str, envs: &[(&str, &str)], removes: &[&str]) -> ChildOutcome {
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("current_exe"));
    cmd.args(["--exact", child, "--ignored", "--nocapture", "--test-threads=1"])
        .env(SET0_CHILD_ENV, child);
    for key in removes {
        cmd.env_remove(key);
    }
    let out = cmd.envs(envs.iter().copied()).output().expect("spawn set0 child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "set0 child {child} {envs:?} failed ({}):\nstdout:\n{stdout}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.lines().any(|l| l.trim() == "running 1 test"),
        "set0 child filter {child} did not select exactly one test:\n{stdout}"
    );
    match stdout.lines().find_map(|l| l.trim().strip_prefix(SET0_CHILD_MARKER)) {
        Some("ran") => ChildOutcome::Ran,
        Some("skip") => ChildOutcome::Skipped,
        other => panic!("set0 child {child} reported {other:?}:\n{stdout}"),
    }
}

pub(super) fn set0_child_active(child: &str) -> bool {
    std::env::var(SET0_CHILD_ENV).as_deref() == Ok(child)
}

pub(super) fn set0_child_done(outcome: ChildOutcome) {
    let tag = match outcome {
        ChildOutcome::Ran => "ran",
        ChildOutcome::Skipped => "skip",
    };
    println!("{SET0_CHILD_MARKER}{tag}");
}

fn run_set0_readback(backend: &VulkanBackend) {
    let fx = setup(backend);

    let got = dispatch_and_read(backend, &fx, SRC_BASE, SRC_SAMPLER);
    assert_set0_contents(&got, "written descriptors");

    backend.copy_descriptors_simple(fx.view_heap, DST_BASE, fx.view_heap, SRC_BASE, 3);
    backend.copy_descriptors_simple(fx.sampler_heap, DST_SAMPLER, fx.sampler_heap, SRC_SAMPLER, 1);
    // No-op with one persistent region; with a multi-region ring it verifies dirty replay and non-zero region offsets on GPU.
    let (_, replayed_before, _, skips_before) = backend.descriptor_frame_stats();
    backend.advance_descriptor_frame();
    if backend.set0_region_count() > 1 {
        let (_, replayed_after, _, skips_after) = backend.descriptor_frame_stats();
        assert_eq!(skips_after, skips_before, "ring advance must not skip after a waited dispatch");
        assert!(replayed_after > replayed_before, "ring advance must replay the dirty slots");
    }
    let got = dispatch_and_read(backend, &fx, DST_BASE, DST_SAMPLER);
    assert_set0_contents(&got, "copied descriptors");

    backend.advance_descriptor_frame();
    let got = dispatch_and_read(backend, &fx, SRC_BASE, SRC_SAMPLER);
    assert_set0_contents(&got, "sources after copy");

    backend.destroy_pipeline(fx.pso);
    backend.destroy_descriptor_heap(fx.view_heap);
    backend.destroy_descriptor_heap(fx.sampler_heap);
    for b in [fx.out, fx.sentinel_src, fx.readback, fx.in_a, fx.in_b] {
        backend.destroy_buffer(b);
    }
    backend.destroy_image(fx.img);
}

#[test]
fn vk_set0_contents_readback() {
    let backend = create_backend();
    run_set0_readback(&backend);
}

const PERSISTENT_CHILD: &str = "descbuf::vk_descbuf_persistent_set0_child";
const RING_CHILD: &str = "descbuf::vk_descbuf_ring_set0_child";

#[test]
fn vk_descbuf_persistent_set0_reports_logical_host_frames() {
    for latency in ["1", "2"] {
        let envs = [("LARP_VK_DESC_BUFFER", "1"), ("LARP_FRAME_LATENCY", latency)];
        if run_set0_child(PERSISTENT_CHILD, &envs, &["LARP_VK_DESC_BUFFER_RING"]) == ChildOutcome::Skipped {
            return;
        }
    }
}

#[test]
#[ignore]
fn vk_descbuf_persistent_set0_child() {
    if !set0_child_active(PERSISTENT_CHILD) {
        return;
    }
    let backend = create_backend();
    if !backend.capabilities().supports_descriptor_buffer {
        set0_child_done(ChildOutcome::Skipped);
        return;
    }
    let latency: u32 = std::env::var("LARP_FRAME_LATENCY")
        .expect("LARP_FRAME_LATENCY")
        .parse()
        .expect("numeric LARP_FRAME_LATENCY");
    assert_eq!(backend.descriptor_frame_count(), latency + 1, "FL={latency} host frames");
    assert_eq!(backend.set0_region_count(), 1, "FL={latency} must use one persistent region");
    run_set0_readback(&backend);
    super::frames_pools::assert_persistent_set0_never_syncs(&backend);
    let (requested, replayed, flip_waits, skips) = backend.descriptor_frame_stats();
    assert!(requested > 0, "FL={latency}: expected descriptor writes");
    assert_eq!(replayed, 0, "FL={latency}: persistent set0 must never replay");
    assert_eq!(flip_waits, 0, "FL={latency}: persistent set0 must not flip-wait");
    assert_eq!(skips, 0, "FL={latency}: persistent set0 must not skip flips");
    let (sync_waits, sync_replays, hazards) = backend.set0_pinned_sync_stats();
    assert_eq!(sync_waits, 0, "FL={latency}: persistent set0 must not sync-wait");
    assert_eq!(sync_replays, 0, "FL={latency}: persistent set0 must not replay on submit");
    assert_eq!(hazards, 0, "FL={latency}: persistent set0 must not report ring hazards");
    set0_child_done(ChildOutcome::Ran);
}

#[test]
fn vk_descbuf_ring_opt_in_keeps_multi_region_replay() {
    let envs = [
        ("LARP_VK_DESC_BUFFER", "1"),
        ("LARP_FRAME_LATENCY", "1"),
        ("LARP_VK_DESC_BUFFER_RING", "1"),
    ];
    run_set0_child(RING_CHILD, &envs, &[]);
}

#[test]
#[ignore]
fn vk_descbuf_ring_set0_child() {
    if !set0_child_active(RING_CHILD) {
        return;
    }
    let backend = create_backend();
    if !backend.capabilities().supports_descriptor_buffer {
        set0_child_done(ChildOutcome::Skipped);
        return;
    }
    let regions = backend.set0_region_count();
    assert_eq!(backend.descriptor_frame_count(), regions, "ring host frames must equal its regions");
    if regions >= 2 {
        assert_eq!(regions, 2, "FL=1 with LARP_VK_DESC_BUFFER_RING=1 must keep a 2-region ring");
    }
    let (_, replayed_before, _, _) = backend.descriptor_frame_stats();
    run_set0_readback(&backend);
    if regions >= 2 {
        let (_, replayed_after, _, _) = backend.descriptor_frame_stats();
        assert!(replayed_after > replayed_before, "ring regions must replay dirty slots");
    }
    set0_child_done(ChildOutcome::Ran);
}
