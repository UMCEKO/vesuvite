use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::time::Instant;

use ash::vk;
use larp_gpu_abi::{
    BackendError, BackendResult, BarrierAccess, BarrierSync, BufferBarrier, BufferId, HostBackend,
    ImportedRange, MemoryKind, MemoryPool, QueueKind,
};
use larp_gpu_vk::VulkanBackend;
use larp_gpu_vk::instance::VkInstance;

use super::{create_backend, submit_and_wait};

// glslc --target-env=vulkan1.3 -O: dst.w[i] = src.w[i] ^ key, with src/dst as buffer references.
const XOR_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x000014e4, 0x00000001, 0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b,
    0x00000016, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047,
    0x0000000b, 0x0000000b, 0x0000001c, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000012, 0x00000001, 0x00000023, 0x00000008,
    0x00050048, 0x00000012, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x00000012, 0x00000003,
    0x00000023, 0x00000014, 0x00040047, 0x00000013, 0x00000006, 0x00000004, 0x00030047, 0x00000014,
    0x00000002, 0x00050048, 0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017,
    0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b,
    0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020,
    0x0000000d, 0x00000001, 0x00000006, 0x00030027, 0x00000011, 0x000014e5, 0x0006001e, 0x00000012,
    0x00000011, 0x00000011, 0x00000006, 0x00000006, 0x0003001d, 0x00000013, 0x00000006, 0x0003001e,
    0x00000014, 0x00000013, 0x00040020, 0x00000011, 0x000014e5, 0x00000014, 0x00040020, 0x00000015,
    0x00000009, 0x00000012, 0x0004003b, 0x00000015, 0x00000016, 0x00000009, 0x00040015, 0x00000017,
    0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000018, 0x00000002, 0x00040020, 0x00000019,
    0x00000009, 0x00000006, 0x00020014, 0x0000001c, 0x0004002b, 0x00000017, 0x00000020, 0x00000001,
    0x00040020, 0x00000021, 0x00000009, 0x00000011, 0x0004002b, 0x00000017, 0x00000024, 0x00000000,
    0x00040020, 0x00000029, 0x000014e5, 0x00000006, 0x0004002b, 0x00000017, 0x0000002c, 0x00000003,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
    0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e,
    0x00050041, 0x00000019, 0x0000001a, 0x00000016, 0x00000018, 0x0004003d, 0x00000006, 0x0000001b,
    0x0000001a, 0x000500b0, 0x0000001c, 0x0000001d, 0x0000000f, 0x0000001b, 0x000300f7, 0x0000001f,
    0x00000000, 0x000400fa, 0x0000001d, 0x0000001e, 0x0000001f, 0x000200f8, 0x0000001e, 0x00050041,
    0x00000021, 0x00000022, 0x00000016, 0x00000020, 0x0004003d, 0x00000011, 0x00000023, 0x00000022,
    0x00050041, 0x00000021, 0x00000026, 0x00000016, 0x00000024, 0x0004003d, 0x00000011, 0x00000027,
    0x00000026, 0x00060041, 0x00000029, 0x0000002a, 0x00000027, 0x00000024, 0x0000000f, 0x0006003d,
    0x00000006, 0x0000002b, 0x0000002a, 0x00000002, 0x00000004, 0x00050041, 0x00000019, 0x0000002d,
    0x00000016, 0x0000002c, 0x0004003d, 0x00000006, 0x0000002e, 0x0000002d, 0x000500c6, 0x00000006,
    0x0000002f, 0x0000002b, 0x0000002e, 0x00060041, 0x00000029, 0x00000030, 0x00000023, 0x00000024,
    0x0000000f, 0x0005003e, 0x00000030, 0x0000002f, 0x00000002, 0x00000004, 0x000200f9, 0x0000001f,
    0x000200f8, 0x0000001f, 0x000100fd, 0x00010038,
];

const KEY: u32 = 0x5A5A_A5A5;
const CHUNK_WORDS: usize = 16 << 10;
const CHUNK_BYTES: usize = CHUNK_WORDS * 4;
const BENCH_BYTES: usize = 256 << 20;
const FENCE_TIMEOUT_NS: u64 = 10_000_000_000;

type Probe<T> = Result<T, String>;

fn zc(key: &str, value: impl std::fmt::Display) {
    println!("ZC-PROBE {key}={value}");
}

fn vkr<T>(what: &str, r: Result<T, vk::Result>) -> Probe<T> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

struct Mapping {
    reserve: *mut c_void,
    reserve_len: usize,
    ptr: *mut u8,
    len: usize,
}

impl Mapping {
    fn new(fd: Option<i32>, len: usize, align: usize) -> Probe<Self> {
        let reserve_len = len + align;
        let reserve = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reserve_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if reserve == libc::MAP_FAILED {
            return Err(format!("reserve mmap: {}", std::io::Error::last_os_error()));
        }
        let at = (reserve as usize).next_multiple_of(align) as *mut c_void;
        let (flags, fd) = match fd {
            Some(fd) => (libc::MAP_SHARED | libc::MAP_FIXED, fd),
            None => (
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
            ),
        };
        let prot = libc::PROT_READ | libc::PROT_WRITE;
        let ptr = unsafe { libc::mmap(at, len, prot, flags, fd, 0) };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            unsafe { libc::munmap(reserve, reserve_len) };
            return Err(format!("fixed mmap: {err}"));
        }
        Ok(Self {
            reserve,
            reserve_len,
            ptr: ptr.cast(),
            len,
        })
    }

    fn words(&self, chunk: usize) -> &mut [u32] {
        assert!((chunk + 1) * CHUNK_BYTES <= self.len);
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(chunk * CHUNK_BYTES).cast(), CHUNK_WORDS)
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.reserve, self.reserve_len) };
    }
}

struct Memfd(i32);

impl Memfd {
    fn new(len: usize) -> Probe<Self> {
        let fd = unsafe { libc::memfd_create(c"zc-probe".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(format!("memfd_create: {}", std::io::Error::last_os_error()));
        }
        let fd = Self(fd);
        if unsafe { libc::ftruncate(fd.0, len as libc::off_t) } != 0 {
            return Err(format!("ftruncate: {}", std::io::Error::last_os_error()));
        }
        Ok(fd)
    }
}

impl Drop for Memfd {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

struct Imported {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    va: u64,
    flags: vk::MemoryPropertyFlags,
}

struct Gpu {
    _inst: Arc<VkInstance>,
    dev: ash::Device,
    host: Option<ash::ext::external_memory_host::Device>,
    align: u64,
    mem: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

fn has(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

impl Gpu {
    fn new(inst: Arc<VkInstance>) -> Probe<Self> {
        let (i, pd) = (&inst.instance, inst.physical_device);
        zc("device", &inst.device_name);
        let exts = vkr("enumerate exts", unsafe {
            i.enumerate_device_extension_properties(pd)
        })?;
        let has_host = has(&exts, ash::ext::external_memory_host::NAME);
        let has_placed = has(&exts, ash::ext::map_memory_placed::NAME);
        zc("ext_external_memory_host", has_host);
        zc("ext_map_memory_placed", has_placed);
        zc("khr_map_memory2", has(&exts, ash::khr::map_memory2::NAME));
        zc(
            "ext_external_memory_dma_buf",
            has(&exts, ash::ext::external_memory_dma_buf::NAME),
        );
        zc(
            "khr_external_memory_fd",
            has(&exts, ash::khr::external_memory_fd::NAME),
        );

        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut placed_props = vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        if has_host {
            props2 = props2.push_next(&mut host_props);
        }
        if has_placed {
            props2 = props2.push_next(&mut placed_props);
        }
        unsafe { i.get_physical_device_properties2(pd, &mut props2) };
        let driver = props2.properties.driver_version;
        zc("driver_version_raw", format_args!("{driver:#x}"));
        let align = host_props.min_imported_host_pointer_alignment;
        if has_host {
            zc("min_imported_host_pointer_alignment", align);
        }
        if has_placed {
            zc(
                "min_placed_memory_map_alignment",
                placed_props.min_placed_memory_map_alignment,
            );
        }

        let mut placed_feat = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default();
        if has_placed {
            feats2 = feats2.push_next(&mut placed_feat);
        }
        unsafe { i.get_physical_device_features2(pd, &mut feats2) };
        let f = feats2.features;
        zc("sparse_binding", f.sparse_binding != 0);
        zc("sparse_residency_buffer", f.sparse_residency_buffer != 0);
        zc("sparse_residency_aliased", f.sparse_residency_aliased != 0);
        if has_placed {
            zc("memory_map_placed", placed_feat.memory_map_placed != 0);
            zc(
                "memory_map_range_placed",
                placed_feat.memory_map_range_placed != 0,
            );
            zc(
                "memory_unmap_reserve",
                placed_feat.memory_unmap_reserve != 0,
            );
        }

        let families = unsafe { i.get_physical_device_queue_family_properties(pd) };
        let family = families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or("no compute queue family")? as u32;
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let ext_ptrs: Vec<*const i8> = if has_host {
            vec![ash::ext::external_memory_host::NAME.as_ptr()]
        } else {
            Vec::new()
        };
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut v12);
        let dev = vkr("create_device", unsafe { i.create_device(pd, &info, None) })?;
        let host = has_host.then(|| ash::ext::external_memory_host::Device::new(i, &dev));
        let mem = unsafe { i.get_physical_device_memory_properties(pd) };
        let queue = unsafe { dev.get_device_queue(family, 0) };
        let mut gpu = Self {
            _inst: Arc::clone(&inst),
            dev,
            host,
            align,
            mem,
            queue,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            module: vk::ShaderModule::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        gpu.init_objects(family)?;
        Ok(gpu)
    }

    fn init_objects(&mut self, family: u32) -> Probe<()> {
        let d = &self.dev;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        self.pool = vkr("command pool", unsafe {
            d.create_command_pool(&pool_info, None)
        })?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        self.cmd = vkr("command buffer", unsafe {
            d.allocate_command_buffers(&alloc)
        })?[0];
        let fence_info = vk::FenceCreateInfo::default();
        self.fence = vkr("fence", unsafe { d.create_fence(&fence_info, None) })?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(XOR_SPV);
        self.module = vkr("shader module", unsafe {
            d.create_shader_module(&module_info, None)
        })?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(24)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        self.layout = vkr("layout", unsafe {
            d.create_pipeline_layout(&layout_info, None)
        })?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(c"main");
        let infos = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout)];
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &infos, None) };
        self.pipeline = made.map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0];
        Ok(())
    }

    fn find_type(
        &self,
        bits: u32,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..self.mem.memory_type_count).find(|&t| {
            let flags = self.mem.memory_types[t as usize].property_flags;
            bits & (1 << t) != 0 && flags.contains(want) && !flags.intersects(avoid)
        })
    }

    fn buffer(&self, len: u64, external: bool) -> Probe<vk::Buffer> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut info = vk::BufferCreateInfo::default().size(len).usage(usage);
        if external {
            info = info.push_next(&mut ext);
        }
        vkr("create_buffer", unsafe {
            self.dev.create_buffer(&info, None)
        })
    }

    fn import(&self, ptr: *mut u8, len: usize, tag: &str) -> Probe<Imported> {
        let host = self
            .host
            .as_ref()
            .ok_or("VK_EXT_external_memory_host absent")?;
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        let r = unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                host.device(),
                handle,
                ptr.cast_const().cast(),
                &mut hp,
            )
        };
        zc(
            &format!("{tag}.host_pointer_properties"),
            format_args!("{r:?}"),
        );
        vkr("vkGetMemoryHostPointerPropertiesEXT", r.result())?;
        zc(
            &format!("{tag}.host_memory_type_bits"),
            format_args!("{:#x}", hp.memory_type_bits),
        );
        let buffer = self.buffer(len as u64, true)?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buffer) };
        let bits = hp.memory_type_bits & req.memory_type_bits;
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let none = vk::MemoryPropertyFlags::empty();
        let Some(ty) = self
            .find_type(bits, coherent, none)
            .or_else(|| self.find_type(bits, none, none))
        else {
            unsafe { self.dev.destroy_buffer(buffer, None) };
            return Err(format!(
                "no common memory type (host {:#x}, buffer {:#x})",
                hp.memory_type_bits, req.memory_type_bits
            ));
        };
        let flags = self.mem.memory_types[ty as usize].property_flags;
        zc(
            &format!("{tag}.memory_type"),
            format_args!("{ty} {flags:?}"),
        );
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle)
            .host_pointer(ptr.cast());
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(len as u64)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags_info);
        let started = Instant::now();
        let memory = match unsafe { self.dev.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.dev.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory(import): {e:?}"));
            }
        };
        zc(&format!("{tag}.import_us"), started.elapsed().as_micros());
        if let Err(e) = unsafe { self.dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.dev.destroy_buffer(buffer, None);
                self.dev.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory: {e:?}"));
        }
        let va = unsafe {
            self.dev
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        zc(&format!("{tag}.gpu_va"), format_args!("{va:#x}"));
        Ok(Imported {
            buffer,
            memory,
            va,
            flags,
        })
    }

    fn release(&self, imp: Imported) {
        unsafe {
            self.dev.destroy_buffer(imp.buffer, None);
            self.dev.free_memory(imp.memory, None);
        }
    }

    fn submit(&self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Probe<f64> {
        let d = &self.dev;
        unsafe {
            vkr(
                "reset cmd",
                d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()),
            )?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            vkr("begin cmd", d.begin_command_buffer(self.cmd, &begin))?;
            record(d, self.cmd);
            vkr("end cmd", d.end_command_buffer(self.cmd))?;
            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let started = Instant::now();
            vkr("submit", d.queue_submit(self.queue, &submit, self.fence))?;
            vkr(
                "wait",
                d.wait_for_fences(&[self.fence], true, FENCE_TIMEOUT_NS),
            )?;
            let ms = started.elapsed().as_secs_f64() * 1e3;
            vkr("reset fence", d.reset_fences(&[self.fence]))?;
            Ok(ms)
        }
    }

    fn xor(&self, src_va: u64, dst_va: u64) -> Probe<()> {
        let mut push = [0u8; 24];
        push[0..8].copy_from_slice(&src_va.to_le_bytes());
        push[8..16].copy_from_slice(&dst_va.to_le_bytes());
        push[16..20].copy_from_slice(&(CHUNK_WORDS as u32).to_le_bytes());
        push[20..24].copy_from_slice(&KEY.to_le_bytes());
        self.submit(|d, cmd| unsafe {
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, (CHUNK_WORDS as u32).div_ceil(64), 1, 1);
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
        })
        .map(|_| ())
    }

    fn copy(&self, src: vk::Buffer, dst: vk::Buffer, len: u64) -> Probe<f64> {
        self.submit(|d, cmd| unsafe {
            d.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy::default().size(len)]);
        })
    }

    fn owned(
        &self,
        len: u64,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Probe<(vk::Buffer, vk::DeviceMemory)> {
        let buffer = self.buffer(len, false)?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buffer) };
        let made = (|| {
            let ty = self
                .find_type(req.memory_type_bits, want, avoid)
                .ok_or("no memory type")?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            vkr("allocate owned", unsafe {
                self.dev.allocate_memory(&alloc, None)
            })
        })();
        let memory = made.inspect_err(|_| unsafe { self.dev.destroy_buffer(buffer, None) })?;
        let pair = (buffer, memory);
        if let Err(e) = unsafe { self.dev.bind_buffer_memory(buffer, memory, 0) } {
            self.free_owned(pair);
            return Err(format!("bind owned: {e:?}"));
        }
        Ok(pair)
    }

    fn free_owned(&self, (buffer, memory): (vk::Buffer, vk::DeviceMemory)) {
        unsafe {
            self.dev.destroy_buffer(buffer, None);
            self.dev.free_memory(memory, None);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_pipeline(self.pipeline, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_shader_module(self.module, None);
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}

fn fill(words: &mut [u32], seed: u32) {
    for (i, w) in words.iter_mut().enumerate() {
        *w = (i as u32).wrapping_mul(0x9E37_79B1) ^ seed;
    }
}

fn mismatches(got: &[u32], seed: u32) -> usize {
    got.iter()
        .enumerate()
        .filter(|&(i, &w)| w != (i as u32).wrapping_mul(0x9E37_79B1) ^ seed ^ KEY)
        .count()
}

fn page_align(gpu: &Gpu) -> usize {
    (gpu.align as usize).max(4096)
}

fn probe_1(gpu: &Gpu) -> Probe<()> {
    let map = Mapping::new(None, 2 * CHUNK_BYTES, page_align(gpu))?;
    fill(map.words(0), 0x1111_0000);
    let imp = gpu.import(map.ptr, map.len, "p1")?;
    let run = gpu.xor(imp.va, imp.va + CHUNK_BYTES as u64);
    let bad = mismatches(map.words(1), 0x1111_0000);
    gpu.release(imp);
    run?;
    zc("p1.gpu_bda_roundtrip_mismatches", bad);
    if bad != 0 {
        return Err(format!("{bad} words wrong after GPU BDA read/write"));
    }
    Ok(())
}

fn probe_2(gpu: &Gpu) -> Probe<()> {
    let len = 4 * CHUNK_BYTES;
    let fd = Memfd::new(len)?;
    let a = Mapping::new(Some(fd.0), len, page_align(gpu))?;
    let b = Mapping::new(Some(fd.0), len, page_align(gpu))?;
    a.words(0)[0] = 0xC0FF_EE00;
    let cpu_alias = b.words(0)[0] == 0xC0FF_EE00;
    zc("p2.cpu_alias", cpu_alias);
    let ia = gpu.import(a.ptr, len, "p2.a")?;
    let ib = match gpu.import(b.ptr, len, "p2.b") {
        Ok(ib) => ib,
        Err(e) => {
            gpu.release(ia);
            return Err(e);
        }
    };
    let coherent = [&ia, &ib]
        .iter()
        .all(|i| i.flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT));
    zc("p2.host_coherent", coherent);
    let chunk = CHUNK_BYTES as u64;
    fill(a.words(0), 0x2222_0000);
    let ab = gpu.xor(ib.va, ib.va + chunk);
    let bad_ab = mismatches(a.words(1), 0x2222_0000);
    fill(b.words(2), 0x3333_0000);
    let ba = gpu.xor(ia.va + 2 * chunk, ia.va + 3 * chunk);
    let bad_ba = mismatches(b.words(3), 0x3333_0000);
    gpu.release(ib);
    gpu.release(ia);
    ab?;
    ba?;
    zc("p2.cpu_a_to_gpu_b_to_cpu_a_mismatches", bad_ab);
    zc("p2.cpu_b_to_gpu_a_to_cpu_b_mismatches", bad_ba);
    if !cpu_alias || bad_ab != 0 || bad_ba != 0 {
        return Err(format!("alias {cpu_alias}, mismatches {bad_ab}/{bad_ba}"));
    }
    if !coherent {
        return Err("imported memory type is not HOST_COHERENT".into());
    }
    Ok(())
}

fn bench(gpu: &Gpu) -> Probe<()> {
    let fd = Memfd::new(BENCH_BYTES)?;
    let map = Mapping::new(Some(fd.0), BENCH_BYTES, page_align(gpu))?;
    unsafe { std::ptr::write_bytes(map.ptr, 0xA5, BENCH_BYTES) };
    let imp = gpu.import(map.ptr, BENCH_BYTES, "bench")?;
    let len = BENCH_BYTES as u64;
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let dst = gpu.owned(len, local, vk::MemoryPropertyFlags::HOST_VISIBLE)?;
    let staging = gpu.owned(len, host, local)?;
    let staging_ptr = vkr("map staging", unsafe {
        gpu.dev
            .map_memory(staging.1, 0, len, vk::MemoryMapFlags::empty())
    })?
    .cast::<u8>();
    let gib = BENCH_BYTES as f64 / f64::from(1u32 << 30);
    let mut import_ms = f64::MAX;
    let mut memcpy_ms = f64::MAX;
    let mut staged_ms = f64::MAX;
    let result = (|| -> Probe<()> {
        for _ in 0..4 {
            import_ms = import_ms.min(gpu.copy(imp.buffer, dst.0, len)?);
            let started = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(map.ptr, staging_ptr, BENCH_BYTES) };
            memcpy_ms = memcpy_ms.min(started.elapsed().as_secs_f64() * 1e3);
            staged_ms = staged_ms.min(gpu.copy(staging.0, dst.0, len)?);
        }
        Ok(())
    })();
    unsafe { gpu.dev.unmap_memory(staging.1) };
    gpu.free_owned(staging);
    gpu.free_owned(dst);
    gpu.release(imp);
    result?;
    zc("bench.bytes", BENCH_BYTES);
    zc("bench.import_to_local_ms", format_args!("{import_ms:.3}"));
    zc(
        "bench.import_to_local_gib_s",
        format_args!("{:.2}", gib / (import_ms / 1e3)),
    );
    zc("bench.memcpy_to_staging_ms", format_args!("{memcpy_ms:.3}"));
    zc("bench.staging_to_local_ms", format_args!("{staged_ms:.3}"));
    let total = memcpy_ms + staged_ms;
    zc("bench.memcpy_plus_staging_ms", format_args!("{total:.3}"));
    zc(
        "bench.memcpy_plus_staging_gib_s",
        format_args!("{:.2}", gib / (total / 1e3)),
    );
    Ok(())
}

fn verdict(name: &str, r: Probe<()>) {
    match r {
        Ok(()) => println!("{name}: PASS"),
        Err(e) => println!("{name}: FAIL ({e})"),
    }
}

#[test]
fn title_zero_copy_probe() {
    let inst = match VkInstance::new(&[]) {
        Ok(inst) => inst,
        Err(e) => {
            zc("skipped", format_args!("no Vulkan instance: {e}"));
            return;
        }
    };
    let gpu = match Gpu::new(inst) {
        Ok(gpu) => gpu,
        Err(e) => {
            zc("skipped", format_args!("probe device: {e}"));
            return;
        }
    };
    if gpu.host.is_none() {
        println!("PROBE_1: FAIL (VK_EXT_external_memory_host absent)");
        println!("PROBE_2: FAIL (VK_EXT_external_memory_host absent)");
        return;
    }
    verdict("PROBE_1", probe_1(&gpu));
    verdict("PROBE_2", probe_2(&gpu));
    if let Err(e) = bench(&gpu) {
        zc("bench.error", e);
    }
}

const IMPORT_LEN: usize = 256 << 10;
const IMPORT_ALIGN: usize = 64 << 10;

fn pattern_byte(i: usize) -> u8 {
    (i.wrapping_mul(131).wrapping_add(7) & 0xFF) as u8
}

fn copy_through_card(backend: &VulkanBackend, src: BufferId, len: u64) -> Vec<u8> {
    let card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, len, false, false)
        .expect("create Card buffer");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            len,
            false,
            false,
        )
        .expect("create ReadBack buffer");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback mapped");
    unsafe { std::ptr::write_bytes(readback_ptr, 0xEE, len as usize) };
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list");
    backend.cmd_copy_buffer_region(cmd, card, 0, src, 0, len);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: card,
            offset: 0,
            size: len,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, card, 0, len);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    let mut out = vec![0u8; len as usize];
    unsafe { std::ptr::copy_nonoverlapping(readback_ptr, out.as_mut_ptr(), len as usize) };
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    out
}

#[test]
fn title_zero_copy_backend_import() {
    let backend = create_backend();
    let len = IMPORT_LEN as u64;
    let fd = Memfd::new(IMPORT_LEN).expect("memfd");
    let map_a = Mapping::new(Some(fd.0), IMPORT_LEN, IMPORT_ALIGN).expect("map A");
    let map_b = Mapping::new(Some(fd.0), IMPORT_LEN, IMPORT_ALIGN).expect("map B");
    let map_ro = Mapping::new(Some(fd.0), IMPORT_LEN, IMPORT_ALIGN).expect("map RO");
    let expected: Vec<u8> = (0..IMPORT_LEN).map(pattern_byte).collect();
    unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), map_a.ptr, IMPORT_LEN) };

    let unsupported =
        |r: BackendResult<ImportedRange>| matches!(r, Err(BackendError::Unsupported(_)));
    assert!(unsupported(
        backend.import_host_memory(unsafe { map_b.ptr.add(1) }, len)
    ));
    assert!(unsupported(backend.import_host_memory(map_b.ptr, 0)));
    assert!(unsupported(backend.import_host_memory(map_b.ptr, len - 1)));
    assert!(unsupported(
        backend.import_host_memory(std::ptr::null_mut(), len)
    ));

    let range = backend
        .import_host_memory(map_b.ptr, len)
        .expect("import memfd alias B");
    assert_ne!(range.gpu_va, 0);
    assert_eq!(range.len, len);
    assert_eq!(backend.buffer_gpu_address(range.buffer), range.gpu_va);
    assert_eq!(backend.buffer_mapped_ptr(range.buffer), Some(map_b.ptr));
    let got = copy_through_card(&backend, range.buffer, len);
    let bad = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
    zc("backend_import.rw_mismatches", bad);
    assert_eq!(
        bad, 0,
        "GPU read of imported alias differs from CPU pattern"
    );
    backend.release_import(range.buffer);

    unsafe { libc::mprotect(map_ro.ptr.cast(), IMPORT_LEN, libc::PROT_READ) };
    match backend.import_host_memory(map_ro.ptr, len) {
        Ok(ro) => {
            let got = copy_through_card(&backend, ro.buffer, len);
            let bad = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
            zc(
                "backend_import.prot_read",
                format_args!("imported mismatches={bad}"),
            );
            assert_eq!(bad, 0, "GPU read of PROT_READ import differs");
            backend.release_import(ro.buffer);
        }
        Err(e) => zc("backend_import.prot_read", format_args!("clean Err: {e}")),
    }
    drop(map_ro);
    drop(map_b);
    drop(map_a);
}
