use std::sync::OnceLock;

use larp_gpu_abi::{BufferId, ImportedRange};

use super::*;
use crate::resource::ResourceStore;

const MIN_IMPORT_ALIGN: u64 = 4096;

fn zero_copy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("LARP_ZERO_COPY").is_ok_and(|v| {
            let v = v.trim();
            v == "0" || v.eq_ignore_ascii_case("off")
        })
    })
}

fn unsupported(msg: impl Into<String>) -> BackendError {
    BackendError::Unsupported(msg.into())
}

fn validate_import_range(ptr: *mut u8, len: u64, device_align: u64) -> BackendResult<()> {
    let align = device_align.max(MIN_IMPORT_ALIGN);
    if ptr.is_null() {
        return Err(unsupported("host import: null pointer"));
    }
    if len == 0 {
        return Err(unsupported("host import: zero length"));
    }
    if !align.is_power_of_two() {
        return Err(unsupported(format!(
            "host import: alignment {align} is not a power of two"
        )));
    }
    if (ptr as u64) % align != 0 {
        return Err(unsupported(format!(
            "host import: pointer {ptr:p} not aligned to {align}"
        )));
    }
    if len % align != 0 {
        return Err(unsupported(format!(
            "host import: length {len} not a multiple of {align}"
        )));
    }
    Ok(())
}

fn find_import_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
    (0..count as u32).find(|&i| {
        type_bits & (1u32 << i) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}

impl MemoryManager {
    pub fn import_host(
        &self,
        resources: &ResourceStore,
        ptr: *mut u8,
        len: u64,
    ) -> BackendResult<ImportedRange> {
        static LOGGED_UNSUPPORTED: OnceLock<()> = OnceLock::new();
        let dev = &self.device;
        let ext = match dev.ext_external_memory_host.as_ref() {
            Some(ext) if dev.has_external_memory_host && zero_copy_enabled() => ext,
            _ => {
                LOGGED_UNSUPPORTED.get_or_init(|| {
                    tracing::info!(
                        device_ext = dev.has_external_memory_host,
                        env_enabled = zero_copy_enabled(),
                        "host-pointer import unavailable"
                    );
                });
                return Err(unsupported("VK_EXT_external_memory_host import"));
            }
        };
        validate_import_range(ptr, len, dev.min_imported_host_pointer_alignment)?;

        let raw = &dev.raw;
        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let sharing_families = dev.buffer_sharing_families();
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        if dev.caps.raytracing_tier > 0 {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let mut buffer_info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(usage)
            .push_next(&mut external);
        buffer_info = match sharing_families {
            Some(ref families) => buffer_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families),
            None => buffer_info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        };
        let buffer = unsafe { raw.create_buffer(&buffer_info, None) }
            .map_err(|e| vk_err(e, "vkCreateBuffer(host import)"))?;
        let destroy_buffer = || unsafe { raw.destroy_buffer(buffer, None) };

        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        let props_result = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                ext.device(),
                handle_type,
                ptr.cast_const().cast(),
                &mut host_props,
            )
        };
        if let Err(e) = props_result.result() {
            destroy_buffer();
            return Err(unsupported(format!(
                "vkGetMemoryHostPointerPropertiesEXT: {e:?}"
            )));
        }
        let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
        if req.size > len {
            destroy_buffer();
            return Err(unsupported(format!(
                "host import: buffer requires {} bytes, range is {len}",
                req.size
            )));
        }
        let Some(memory_type) = find_import_memory_type(
            &self.mem_props,
            host_props.memory_type_bits & req.memory_type_bits,
        ) else {
            destroy_buffer();
            return Err(unsupported(format!(
                "host import: no HOST_VISIBLE|HOST_COHERENT type (host 0x{:x}, buffer 0x{:x})",
                host_props.memory_type_bits, req.memory_type_bits
            )));
        };

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(ptr.cast());
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(memory_type)
            .push_next(&mut import_info)
            .push_next(&mut flags_info);
        let memory = match unsafe { raw.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                destroy_buffer();
                return Err(vk_err(e, "vkAllocateMemory(host import)"));
            }
        };
        if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            destroy_buffer();
            unsafe { raw.free_memory(memory, None) };
            return Err(vk_err(e, "vkBindBufferMemory(host import)"));
        }

        let gpu_va = unsafe {
            raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        self.record_alloc(MemoryKind::Shared, MemoryPool::Copies, len);
        let token = AllocToken {
            memory,
            offset: 0,
            size: len,
            mapped: None,
            slab_id: None,
            pool: MemoryPool::Copies,
            kind: MemoryKind::Shared,
        };
        let id = resources.register_imported_buffer(buffer, token, gpu_va, ptr, len);
        Ok(ImportedRange {
            buffer: id,
            gpu_va,
            len,
        })
    }

    pub fn release_import(&self, resources: &ResourceStore, buffer: BufferId) {
        resources.destroy_imported_buffer(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptr_at(addr: usize) -> *mut u8 {
        addr as *mut u8
    }

    #[test]
    fn rejects_null_and_zero_len() {
        assert!(validate_import_range(std::ptr::null_mut(), 4096, 4096).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 0, 4096).is_err());
    }

    #[test]
    fn rejects_unaligned_ptr_and_len() {
        assert!(validate_import_range(ptr_at(0x10010), 4096, 4096).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 4097, 4096).is_err());
    }

    #[test]
    fn device_alignment_raises_floor_and_must_be_power_of_two() {
        assert!(validate_import_range(ptr_at(0x10000), 4096, 65536).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 65536, 65536).is_ok());
        assert!(validate_import_range(ptr_at(0x10000), 4096, 5000).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 8192, 0).is_ok());
    }

    #[test]
    fn memory_type_requires_visible_and_coherent() {
        use vk::MemoryPropertyFlags as F;
        let mut props = vk::PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 3;
        props.memory_types[0].property_flags = F::DEVICE_LOCAL;
        props.memory_types[1].property_flags = F::HOST_VISIBLE;
        props.memory_types[2].property_flags = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
        assert_eq!(find_import_memory_type(&props, 0b111), Some(2));
        assert_eq!(find_import_memory_type(&props, 0b011), None);
        assert_eq!(find_import_memory_type(&props, 0), None);
    }
}
