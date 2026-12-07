use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use larp_gpu_abi::{
    AccelStructBuildFlags, AccelStructCopyMode, AccelStructHandle, AccelStructInputs,
    AccelStructLevel, AccelStructPrebuildInfo, BackendError, BackendResult, BufferId, DxgiFormat,
    RtPostbuildInfoKind, RtTriangleGeometry,
};

use super::descriptors::DescriptorManager;
use super::device::VkDevice;
use super::handles::HandleTable;
use super::resource::{ResourceStore, dxgi_to_vk_format};

const POSTBUILD_RING_SLOTS: u32 = 32768;
const INLINE_RT_GEOMS: usize = 8;

enum BuiltInputs {
    Inline {
        ty: vk::AccelerationStructureTypeKHR,
        len: usize,
        geoms: [vk::AccelerationStructureGeometryKHR<'static>; INLINE_RT_GEOMS],
        ranges: [vk::AccelerationStructureBuildRangeInfoKHR; INLINE_RT_GEOMS],
        counts: [u32; INLINE_RT_GEOMS],
    },
    Heap {
        ty: vk::AccelerationStructureTypeKHR,
        geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
        ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
        counts: Vec<u32>,
    },
}

impl BuiltInputs {
    fn ty(&self) -> vk::AccelerationStructureTypeKHR {
        match self {
            Self::Inline { ty, .. } | Self::Heap { ty, .. } => *ty,
        }
    }

    fn geoms(&self) -> &[vk::AccelerationStructureGeometryKHR<'static>] {
        match self {
            Self::Inline { geoms, len, .. } => &geoms[..*len],
            Self::Heap { geoms, .. } => geoms.as_slice(),
        }
    }

    fn ranges(&self) -> &[vk::AccelerationStructureBuildRangeInfoKHR] {
        match self {
            Self::Inline { ranges, len, .. } => &ranges[..*len],
            Self::Heap { ranges, .. } => ranges.as_slice(),
        }
    }

    fn counts(&self) -> &[u32] {
        match self {
            Self::Inline { counts, len, .. } => &counts[..*len],
            Self::Heap { counts, .. } => counts.as_slice(),
        }
    }
}

#[derive(Clone)]
struct AccelStructEntry {
    handle: vk::AccelerationStructureKHR,
    level: AccelStructLevel,
    gpu_va: u64,
    size: u64,
    built: bool,
    build_flags: vk::BuildAccelerationStructureFlagsKHR,
    geom_count: u32,
    prim_counts: Vec<u32>,
}

struct PostbuildPools {
    compacted: vk::QueryPool,
    serialized: vk::QueryPool,
    cursor: AtomicU32,
}

pub struct RtManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    descriptors: Arc<DescriptorManager>,
    table: HandleTable<AccelStructEntry>,
    postbuild: Mutex<Option<PostbuildPools>>,
}

unsafe impl Send for RtManager {}
unsafe impl Sync for RtManager {}

fn vk_err(context: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: i64::from(err.as_raw()),
        message: format!("{context}: {err:?}"),
    }
}

fn as_parts(h: AccelStructHandle) -> (u32, u32) {
    (h.index(), h.generation())
}

fn translate_level(level: AccelStructLevel) -> vk::AccelerationStructureTypeKHR {
    match level {
        AccelStructLevel::TopLevel => vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        AccelStructLevel::BottomLevel => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
    }
}

fn translate_build_flags(flags: u32) -> vk::BuildAccelerationStructureFlagsKHR {
    let mut out = vk::BuildAccelerationStructureFlagsKHR::empty();
    if (flags & AccelStructBuildFlags::ALLOW_UPDATE.0) != 0 {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    }
    if (flags & AccelStructBuildFlags::ALLOW_COMPACTION.0) != 0 {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
    }
    if (flags & AccelStructBuildFlags::PREFER_FAST_TRACE.0) != 0 {
        out |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    }
    if (flags & AccelStructBuildFlags::PREFER_FAST_BUILD.0) != 0 {
        out |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
    }
    if (flags & AccelStructBuildFlags::MINIMIZE_MEMORY.0) != 0 {
        out |= vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY;
    }
    out
}

fn translate_geometry_flags(flags: u32) -> vk::GeometryFlagsKHR {
    let mut out = vk::GeometryFlagsKHR::empty();
    if (flags & 1) != 0 {
        out |= vk::GeometryFlagsKHR::OPAQUE;
    }
    if (flags & 2) != 0 {
        out |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
    }
    out
}

fn translate_index_type(fmt: DxgiFormat, index_count: u32) -> vk::IndexType {
    if index_count == 0 {
        return vk::IndexType::NONE_KHR;
    }
    match fmt {
        DxgiFormat::R16_UINT => vk::IndexType::UINT16,
        DxgiFormat::R32_UINT => vk::IndexType::UINT32,
        _ => vk::IndexType::NONE_KHR,
    }
}

fn build_triangle_geometry(
    g: &RtTriangleGeometry,
) -> (
    vk::AccelerationStructureGeometryKHR<'static>,
    vk::AccelerationStructureBuildRangeInfoKHR,
) {
    let index_type = translate_index_type(g.index_format, g.index_count);
    let prim_count = if g.index_format != DxgiFormat::UNKNOWN {
        g.index_count / 3
    } else {
        g.vertex_count / 3
    };
    let vertex_fmt = match g.vertex_format {
        DxgiFormat::R32G32B32A32_FLOAT => vk::Format::R32G32B32_SFLOAT,
        other => dxgi_to_vk_format(other, false),
    };
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vertex_fmt)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: g.vertex_buffer_va,
        })
        .vertex_stride(g.vertex_stride)
        .max_vertex(g.vertex_count.saturating_sub(1))
        .index_type(index_type)
        .index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: if index_type != vk::IndexType::NONE_KHR {
                g.index_buffer_va
            } else {
                0
            },
        })
        .transform_data(vk::DeviceOrHostAddressConstKHR {
            device_address: g.transform_va,
        });
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(translate_geometry_flags(g.flags))
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(prim_count);
    (geom, range)
}

fn build_inputs(inputs: &AccelStructInputs) -> BuiltInputs {
    match inputs {
        AccelStructInputs::TopLevel {
            num_instances,
            instance_descs_va,
        } => {
            let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: *instance_descs_va,
                });
            let geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
            let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
                .primitive_count(*num_instances);
            let mut geoms = [vk::AccelerationStructureGeometryKHR::default(); INLINE_RT_GEOMS];
            let mut ranges = [vk::AccelerationStructureBuildRangeInfoKHR::default(); INLINE_RT_GEOMS];
            let mut counts = [0u32; INLINE_RT_GEOMS];
            geoms[0] = geom;
            ranges[0] = range;
            counts[0] = *num_instances;
            BuiltInputs::Inline {
                ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                len: 1,
                geoms,
                ranges,
                counts,
            }
        }
        AccelStructInputs::BottomLevel { geometries } => {
            if geometries.len() <= INLINE_RT_GEOMS {
                let mut geoms = [vk::AccelerationStructureGeometryKHR::default(); INLINE_RT_GEOMS];
                let mut ranges =
                    [vk::AccelerationStructureBuildRangeInfoKHR::default(); INLINE_RT_GEOMS];
                let mut counts = [0u32; INLINE_RT_GEOMS];
                for (i, g) in geometries.iter().enumerate() {
                    let (geom, range) = build_triangle_geometry(g);
                    counts[i] = range.primitive_count;
                    geoms[i] = geom;
                    ranges[i] = range;
                }
                BuiltInputs::Inline {
                    ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    len: geometries.len(),
                    geoms,
                    ranges,
                    counts,
                }
            } else {
                let mut geoms = Vec::with_capacity(geometries.len());
                let mut ranges = Vec::with_capacity(geometries.len());
                let mut counts = Vec::with_capacity(geometries.len());
                for g in geometries {
                    let (geom, range) = build_triangle_geometry(g);
                    counts.push(range.primitive_count);
                    geoms.push(geom);
                    ranges.push(range);
                }
                BuiltInputs::Heap {
                    ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    geoms,
                    ranges,
                    counts,
                }
            }
        }
    }
}

impl RtManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        descriptors: Arc<DescriptorManager>,
    ) -> Self {
        Self {
            device,
            resources,
            descriptors,
            table: HandleTable::new(),
            postbuild: Mutex::new(None),
        }
    }

    pub fn prebuild_info(
        &self,
        inputs: &AccelStructInputs,
        flags: u32,
    ) -> BackendResult<AccelStructPrebuildInfo> {
        let ext = self.device.ext_accel_struct.as_ref().ok_or_else(|| {
            BackendError::Unsupported("VK_KHR_acceleration_structure absent".into())
        })?;
        let built = build_inputs(inputs);
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(built.ty())
            .flags(translate_build_flags(flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(built.geoms());
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                built.counts(),
                &mut sizes,
            );
        }
        let update_scratch = if (flags & AccelStructBuildFlags::ALLOW_UPDATE.0) != 0
            && sizes.update_scratch_size == 0
        {
            sizes.build_scratch_size
        } else {
            sizes.update_scratch_size
        };
        Ok(AccelStructPrebuildInfo {
            result_data_max_size: sizes.acceleration_structure_size,
            scratch_data_size: sizes.build_scratch_size,
            update_scratch_data_size: update_scratch,
        })
    }

    pub fn create_accel_struct(
        &self,
        level: AccelStructLevel,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> BackendResult<AccelStructHandle> {
        let ext = self.device.ext_accel_struct.as_ref().ok_or_else(|| {
            BackendError::Unsupported("VK_KHR_acceleration_structure absent".into())
        })?;
        let buf_entry = self
            .resources
            .get_buffer(buffer)
            .ok_or(BackendError::InvalidHandle("accel struct backing buffer"))?;
        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buf_entry.buffer)
            .offset(offset)
            .size(size)
            .ty(translate_level(level));
        let handle = unsafe { ext.create_acceleration_structure(&create_info, None) }
            .map_err(|e| vk_err("create_acceleration_structure", e))?;
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        let gpu_va = unsafe { ext.get_acceleration_structure_device_address(&addr_info) };
        if level == AccelStructLevel::TopLevel {
            self.descriptors.register_tlas_handle(gpu_va, handle);
        }
        let id = self.table.insert(
            AccelStructHandle::from_parts,
            AccelStructEntry {
                handle,
                level,
                gpu_va,
                size,
                built: false,
                build_flags: vk::BuildAccelerationStructureFlagsKHR::empty(),
                geom_count: 0,
                prim_counts: Vec::new(),
            },
        );
        Ok(id)
    }

    pub fn destroy_accel_struct(&self, accel: AccelStructHandle) {
        let Some(entry) = self.table.remove(accel, as_parts) else {
            return;
        };
        if entry.level == AccelStructLevel::TopLevel {
            self.descriptors
                .unregister_tlas_handle(entry.gpu_va, entry.handle);
        }
        if let Some(ext) = self.device.ext_accel_struct.as_ref() {
            unsafe {
                ext.destroy_acceleration_structure(entry.handle, None);
            }
        }
    }

    pub fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 {
        self.table
            .get(accel, as_parts)
            .map_or(0, |entry| entry.gpu_va)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_build_accel_struct(
        &self,
        cmd: vk::CommandBuffer,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            return;
        };
        let Some(dst_entry) = self.table.get(dst, as_parts) else {
            return;
        };
        let built = build_inputs(inputs);
        let ty = built.ty();
        let geoms = built.geoms();
        let ranges = built.ranges();
        let prim_counts = built.counts();
        let requested_flags = translate_build_flags(flags);
        let want_update = (flags & AccelStructBuildFlags::PERFORM_UPDATE.0) != 0;
        let src_entry = src.and_then(|s| self.table.get(s, as_parts));
        let is_update = want_update
            && src_entry.as_ref().is_some_and(|se| {
                se.built
                    && translate_level(se.level) == ty
                    && se
                        .build_flags
                        .contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE)
                    && se.geom_count == geoms.len() as u32
                    && se.prim_counts.as_slice() == prim_counts
            });
        let mode = if is_update {
            vk::BuildAccelerationStructureModeKHR::UPDATE
        } else {
            vk::BuildAccelerationStructureModeKHR::BUILD
        };
        let vk_flags = if is_update {
            src_entry
                .as_ref()
                .map_or(requested_flags, |se| se.build_flags)
        } else {
            requested_flags
        };
        let src_handle = if is_update {
            src_entry
                .as_ref()
                .map_or(vk::AccelerationStructureKHR::null(), |e| e.handle)
        } else {
            vk::AccelerationStructureKHR::null()
        };
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty)
            .flags(vk_flags)
            .mode(mode)
            .src_acceleration_structure(src_handle)
            .dst_acceleration_structure(dst_entry.handle)
            .geometries(geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_va,
            });
        let range_slice: &[vk::AccelerationStructureBuildRangeInfoKHR] = ranges;
        unsafe {
            ext.cmd_build_acceleration_structures(
                cmd,
                std::slice::from_ref(&build_info),
                &[range_slice],
            );
        }
        let geom_count = geoms.len() as u32;
        self.table.with_mut(dst, as_parts, |e| {
            e.built = true;
            e.build_flags = vk_flags;
            e.geom_count = geom_count;
            if e.prim_counts.as_slice() != prim_counts {
                e.prim_counts.clear();
                e.prim_counts.extend_from_slice(prim_counts);
            }
        });
        if let Some((post_buf, post_offset)) = postbuild {
            self.emit_postbuild_entry(
                cmd,
                &dst_entry,
                RtPostbuildInfoKind::CompactedSize,
                post_buf,
                post_offset,
            );
        }
    }

    pub fn cmd_copy_accel_struct(
        &self,
        cmd: vk::CommandBuffer,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            return;
        };
        let (Some(dst_entry), Some(src_entry)) =
            (self.table.get(dst, as_parts), self.table.get(src, as_parts))
        else {
            return;
        };
        let vk_mode = match mode {
            AccelStructCopyMode::Clone => vk::CopyAccelerationStructureModeKHR::CLONE,
            AccelStructCopyMode::Compact => vk::CopyAccelerationStructureModeKHR::COMPACT,
        };
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src_entry.handle)
            .dst(dst_entry.handle)
            .mode(vk_mode);
        unsafe {
            ext.cmd_copy_acceleration_structure(cmd, &info);
        }
        self.table.with_mut(dst, as_parts, |e| {
            e.built = src_entry.built;
            e.build_flags = src_entry.build_flags;
            e.geom_count = src_entry.geom_count;
            e.prim_counts = src_entry.prim_counts.clone();
        });
    }

    pub fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: vk::CommandBuffer,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        let Some(entry) = self.table.get(accel, as_parts) else {
            return;
        };
        self.emit_postbuild_entry(cmd, &entry, kind, dst, dst_offset);
    }

    fn emit_postbuild_entry(
        &self,
        cmd: vk::CommandBuffer,
        entry: &AccelStructEntry,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        let Some(dst_buf) = self.resources.get_buffer(dst) else {
            return;
        };
        if matches!(
            kind,
            RtPostbuildInfoKind::CurrentSize | RtPostbuildInfoKind::ToolsVisualization
        ) {
            let bytes = entry.size.to_le_bytes();
            unsafe {
                self.device
                    .raw
                    .cmd_update_buffer(cmd, dst_buf.buffer, dst_offset, &bytes);
            }
            return;
        }
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            return;
        };
        let (pool, slot, query_type) = match self.acquire_postbuild_slot(kind) {
            Some(v) => v,
            None => return,
        };
        let raw = &self.device.raw;
        let pre_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
        let pre_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre_barrier));
        let post_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ);
        let post_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&post_barrier));
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
            raw.cmd_reset_query_pool(cmd, pool, slot, 1);
            ext.cmd_write_acceleration_structures_properties(
                cmd,
                std::slice::from_ref(&entry.handle),
                query_type,
                pool,
                slot,
            );
            raw.cmd_copy_query_pool_results(
                cmd,
                pool,
                slot,
                1,
                dst_buf.buffer,
                dst_offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
            raw.cmd_pipeline_barrier2(cmd, &post_dep);
        }
    }

    fn acquire_postbuild_slot(
        &self,
        kind: RtPostbuildInfoKind,
    ) -> Option<(vk::QueryPool, u32, vk::QueryType)> {
        let mut guard = self.postbuild.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let raw = &self.device.raw;
            let comp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                .query_count(POSTBUILD_RING_SLOTS);
            let ser_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR)
                .query_count(POSTBUILD_RING_SLOTS);
            let compacted = unsafe { raw.create_query_pool(&comp_info, None) }.ok()?;
            let serialized = match unsafe { raw.create_query_pool(&ser_info, None) } {
                Ok(p) => p,
                Err(_) => {
                    unsafe { raw.destroy_query_pool(compacted, None) };
                    return None;
                }
            };
            *guard = Some(PostbuildPools {
                compacted,
                serialized,
                cursor: AtomicU32::new(0),
            });
        }
        let pools = guard.as_ref()?;
        let slot = pools.cursor.fetch_add(1, Ordering::Relaxed) % POSTBUILD_RING_SLOTS;
        match kind {
            RtPostbuildInfoKind::CompactedSize => Some((
                pools.compacted,
                slot,
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            )),
            RtPostbuildInfoKind::Serialization => Some((
                pools.serialized,
                slot,
                vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
            )),
            _ => None,
        }
    }
}

impl Drop for RtManager {
    fn drop(&mut self) {
        let entries = self.table.drain_all();
        if let Some(ext) = self.device.ext_accel_struct.as_ref() {
            for entry in entries {
                if entry.level == AccelStructLevel::TopLevel {
                    self.descriptors
                        .unregister_tlas_handle(entry.gpu_va, entry.handle);
                }
                unsafe {
                    ext.destroy_acceleration_structure(entry.handle, None);
                }
            }
        }
        if let Ok(mut guard) = self.postbuild.lock()
            && let Some(pools) = guard.take()
        {
            unsafe {
                self.device.raw.destroy_query_pool(pools.compacted, None);
                self.device.raw.destroy_query_pool(pools.serialized, None);
            }
        }
    }
}
