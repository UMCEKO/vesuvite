use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};
use larp_gpu_abi::{
    AccelStructBuild, AccelStructBuildFlags, AccelStructCopyMode, AccelStructHandle,
    AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo, BackendError, BackendResult,
    BufferId, DxgiFormat, RtPostbuildInfoKind, RtTriangleGeometry,
};

use super::descriptors::DescriptorManager;
use super::device::VkDevice;
use super::handles::HandleTable;
use super::resource::{ResourceStore, dxgi_to_vk_format};

const POSTBUILD_RING_SLOTS: u32 = 32768;
const INLINE_RT_GEOMS: usize = 8;
const AS_BUILD: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
const AS_READ: vk::AccessFlags2 = vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
const AS_WRITE: vk::AccessFlags2 = vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
const COPY_WRITE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::COPY,
    vk::AccessFlags2::TRANSFER_WRITE,
);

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

struct PendingBuild {
    dst: AccelStructHandle,
    dst_vk: vk::AccelerationStructureKHR,
    src_vk: vk::AccelerationStructureKHR,
    mode: vk::BuildAccelerationStructureModeKHR,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    scratch_va: u64,
    inputs: BuiltInputs,
}

#[derive(Clone, Copy, Debug)]
struct QueryChunk {
    first: usize,
    len: u32,
    slot: u32,
    new_cycle: bool,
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

// A build writing `dst` and reading `src` (0 = none) aliases a (dst, src) pair already in `run`.
fn aliases_run(run: &[(u64, u64)], dst: u64, src: u64) -> bool {
    run.iter().any(|&(run_dst, run_src)| {
        dst == run_dst
            || (run_src != 0 && dst == run_src)
            || (src != 0 && src != dst && src == run_dst)
    })
}

fn valid_segments(valid: &[bool]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for i in (0..valid.len()).filter(|&i| valid[i]) {
        match out.last_mut() {
            Some(seg) if seg.end == i => seg.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

// Chunks never cross the ring end or a ring cycle; `new_cycle` marks reuse of this call's slots.
fn plan_query_chunks(valid: &[bool], start: u32, cap: u32) -> Vec<QueryChunk> {
    let cap64 = u64::from(cap);
    let mut out = Vec::new();
    let mut k = 0u64;
    for seg in valid_segments(valid) {
        let mut first = seg.start;
        while first < seg.end {
            let slot = ((u64::from(start) + k) % cap64) as u32;
            let into_cycle = k % cap64;
            let room = (cap64 - u64::from(slot)).min(cap64 - into_cycle);
            let len = room.min((seg.end - first) as u64) as u32;
            out.push(QueryChunk {
                first,
                len,
                slot,
                new_cycle: k > 0 && into_cycle == 0,
            });
            first += len as usize;
            k += u64::from(len);
        }
    }
    out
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
        self.record_accel_tombstone(&entry);
        if let Some(ext) = self.device.ext_accel_struct.as_ref() {
            unsafe {
                ext.destroy_acceleration_structure(entry.handle, None);
            }
        }
    }

    fn record_accel_tombstone(&self, entry: &AccelStructEntry) {
        if entry.gpu_va == 0 {
            return;
        }
        let (kind, label) = match entry.level {
            AccelStructLevel::TopLevel => (crate::diag::VaKind::Tlas, "tlas"),
            AccelStructLevel::BottomLevel => (crate::diag::VaKind::Blas, "blas"),
        };
        self.device.va_tombs.record(crate::diag::Tombstone {
            kind,
            handle: entry.handle.as_raw(),
            va_start: entry.gpu_va,
            va_end: entry.gpu_va.saturating_add(entry.size),
            label,
            destroyed_at_submit_seq: self.device.diag.last_submit_seq(),
        });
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
        let build = AccelStructBuild {
            dst,
            src,
            inputs,
            flags,
            scratch_va,
        };
        self.cmd_build_accel_structs(cmd, std::slice::from_ref(&build));
        if let Some((post_buf, post_offset)) = postbuild {
            self.cmd_write_accel_struct_compacted_sizes(cmd, &[dst], post_buf, post_offset);
        }
    }

    // Batched builds credit: lobomfz/PengVIn #1322 (dawgs0n)
    pub fn cmd_build_accel_structs(&self, cmd: vk::CommandBuffer, builds: &[AccelStructBuild<'_>]) {
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            return;
        };
        let mut run: Vec<PendingBuild> = Vec::with_capacity(builds.len());
        let mut keys: Vec<(u64, u64)> = Vec::with_capacity(builds.len());
        for build in builds {
            let Some(dst_vk) = self.table.with(build.dst, as_parts, |e| e.handle) else {
                continue;
            };
            let src_candidate = self.update_src_candidate(build);
            if aliases_run(&keys, dst_vk.as_raw(), src_candidate.as_raw()) {
                self.flush_build_run(ext, cmd, &mut run);
                keys.clear();
                self.memory_barrier(cmd, (AS_BUILD, AS_WRITE), (AS_BUILD, AS_READ | AS_WRITE));
            }
            let pending = self.plan_build(build, dst_vk);
            keys.push((dst_vk.as_raw(), pending.src_vk.as_raw()));
            run.push(pending);
        }
        self.flush_build_run(ext, cmd, &mut run);
    }

    fn update_src_candidate(&self, build: &AccelStructBuild<'_>) -> vk::AccelerationStructureKHR {
        if (build.flags & AccelStructBuildFlags::PERFORM_UPDATE.0) == 0 {
            return vk::AccelerationStructureKHR::null();
        }
        build
            .src
            .and_then(|s| self.table.with(s, as_parts, |e| e.handle))
            .unwrap_or_default()
    }

    // PERFORM_UPDATE is honoured only when `src` was built compatibly; otherwise this is a full BUILD.
    fn plan_build(
        &self,
        build: &AccelStructBuild<'_>,
        dst_vk: vk::AccelerationStructureKHR,
    ) -> PendingBuild {
        let inputs = build_inputs(build.inputs);
        let want_update = (build.flags & AccelStructBuildFlags::PERFORM_UPDATE.0) != 0;
        let update_from = build
            .src
            .filter(|_| want_update)
            .and_then(|s| {
                self.table.with(s, as_parts, |se| {
                    let compatible = se.built
                        && translate_level(se.level) == inputs.ty()
                        && se
                            .build_flags
                            .contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE)
                        && se.geom_count == inputs.geoms().len() as u32
                        && se.prim_counts.as_slice() == inputs.counts();
                    compatible.then_some((se.handle, se.build_flags))
                })
            })
            .flatten();
        let (mode, flags, src_vk) = match update_from {
            Some((src_vk, flags)) => (vk::BuildAccelerationStructureModeKHR::UPDATE, flags, src_vk),
            None => (
                vk::BuildAccelerationStructureModeKHR::BUILD,
                translate_build_flags(build.flags),
                vk::AccelerationStructureKHR::null(),
            ),
        };
        PendingBuild {
            dst: build.dst,
            dst_vk,
            src_vk,
            mode,
            flags,
            scratch_va: build.scratch_va,
            inputs,
        }
    }

    fn flush_build_run(
        &self,
        ext: &ash::khr::acceleration_structure::Device,
        cmd: vk::CommandBuffer,
        run: &mut Vec<PendingBuild>,
    ) {
        if run.is_empty() {
            return;
        }
        {
            let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = run
                .iter()
                .map(|p| {
                    vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(p.inputs.ty())
                        .flags(p.flags)
                        .mode(p.mode)
                        .src_acceleration_structure(p.src_vk)
                        .dst_acceleration_structure(p.dst_vk)
                        .geometries(p.inputs.geoms())
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: p.scratch_va,
                        })
                })
                .collect();
            let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                run.iter().map(|p| p.inputs.ranges()).collect();
            unsafe {
                ext.cmd_build_acceleration_structures(cmd, &infos, &ranges);
            }
        }
        for p in run.drain(..) {
            let geom_count = p.inputs.geoms().len() as u32;
            let prim_counts = p.inputs.counts();
            self.table.with_mut(p.dst, as_parts, |e| {
                e.built = true;
                e.build_flags = p.flags;
                e.geom_count = geom_count;
                if e.prim_counts.as_slice() != prim_counts {
                    e.prim_counts.clear();
                    e.prim_counts.extend_from_slice(prim_counts);
                }
            });
        }
    }

    fn memory_barrier(
        &self,
        cmd: vk::CommandBuffer,
        src: (vk::PipelineStageFlags2, vk::AccessFlags2),
        dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1);
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(cmd, &dep);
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
        if matches!(kind, RtPostbuildInfoKind::CompactedSize) {
            self.cmd_write_accel_struct_compacted_sizes(cmd, &[accel], dst, dst_offset);
            return;
        }
        let Some((handle, size)) = self.table.with(accel, as_parts, |e| (e.handle, e.size)) else {
            return;
        };
        let Some(dst_buf) = self.resources.get_buffer(dst) else {
            return;
        };
        let raw = &self.device.raw;
        if matches!(
            kind,
            RtPostbuildInfoKind::CurrentSize | RtPostbuildInfoKind::ToolsVisualization
        ) {
            unsafe {
                raw.cmd_update_buffer(cmd, dst_buf.buffer, dst_offset, &size.to_le_bytes());
            }
            return;
        }
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            return;
        };
        let Some((pool, start, query_type)) = self.acquire_postbuild_slots(kind, 1) else {
            return;
        };
        let slot = start % POSTBUILD_RING_SLOTS;
        self.postbuild_pre_barrier(cmd);
        unsafe {
            raw.cmd_reset_query_pool(cmd, pool, slot, 1);
            ext.cmd_write_acceleration_structures_properties(
                cmd,
                std::slice::from_ref(&handle),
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
        }
        self.postbuild_post_barrier(cmd);
    }

    pub fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: vk::CommandBuffer,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    ) {
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            return;
        };
        // VUID-vkCmdWriteAccelerationStructuresPropertiesKHR-accelerationStructures-03431
        let handles: Vec<vk::AccelerationStructureKHR> = accels
            .iter()
            .map(|&a| {
                self.table
                    .with(a, as_parts, |e| {
                        let compactable = e.built
                            && e.build_flags
                                .contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION);
                        compactable.then_some(e.handle)
                    })
                    .flatten()
                    .unwrap_or_default()
            })
            .collect();
        let valid: Vec<bool> = handles
            .iter()
            .map(|h| *h != vk::AccelerationStructureKHR::null())
            .collect();
        let total = valid.iter().filter(|&&v| v).count();
        if total == 0 {
            return;
        }
        let Some(dst_buf) = self.resources.get_buffer(dst) else {
            return;
        };
        let n = u32::try_from(total).unwrap_or(u32::MAX);
        let Some((pool, start, query_type)) =
            self.acquire_postbuild_slots(RtPostbuildInfoKind::CompactedSize, n)
        else {
            return;
        };
        let raw = &self.device.raw;
        self.postbuild_pre_barrier(cmd);
        for chunk in plan_query_chunks(&valid, start, POSTBUILD_RING_SLOTS) {
            if chunk.new_cycle {
                let all = vk::PipelineStageFlags2::ALL_COMMANDS;
                let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
                self.memory_barrier(cmd, COPY_WRITE, (all, rw));
            }
            let range = chunk.first..chunk.first + chunk.len as usize;
            unsafe {
                raw.cmd_reset_query_pool(cmd, pool, chunk.slot, chunk.len);
                ext.cmd_write_acceleration_structures_properties(
                    cmd,
                    &handles[range],
                    query_type,
                    pool,
                    chunk.slot,
                );
                raw.cmd_copy_query_pool_results(
                    cmd,
                    pool,
                    chunk.slot,
                    chunk.len,
                    dst_buf.buffer,
                    dst_offset + 8 * chunk.first as u64,
                    8,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
            }
        }
        self.postbuild_post_barrier(cmd);
    }

    fn postbuild_pre_barrier(&self, cmd: vk::CommandBuffer) {
        self.memory_barrier(cmd, (AS_BUILD, AS_WRITE), (AS_BUILD, AS_READ));
    }

    fn postbuild_post_barrier(&self, cmd: vk::CommandBuffer) {
        let host_or_all = vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS;
        let reads = vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ;
        self.memory_barrier(cmd, COPY_WRITE, (host_or_all, reads));
    }

    // Returns the raw cursor value of `n` consecutive ring slots; slot = raw % POSTBUILD_RING_SLOTS.
    fn acquire_postbuild_slots(
        &self,
        kind: RtPostbuildInfoKind,
        n: u32,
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
        let (pool, query_type) = match kind {
            RtPostbuildInfoKind::CompactedSize => (
                pools.compacted,
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            ),
            RtPostbuildInfoKind::Serialization => (
                pools.serialized,
                vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
            ),
            _ => return None,
        };
        Some((
            pool,
            pools.cursor.fetch_add(n, Ordering::Relaxed),
            query_type,
        ))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(valid: &[bool], start: u32) -> Vec<(usize, u32, u32, bool)> {
        let chunks = plan_query_chunks(valid, start, 8);
        chunks
            .iter()
            .map(|c| (c.first, c.len, c.slot, c.new_cycle))
            .collect()
    }

    #[test]
    fn run_splits_on_duplicate_dst() {
        assert!(aliases_run(&[(1, 0)], 1, 0));
        assert!(aliases_run(&[(1, 1)], 1, 1));
    }

    #[test]
    fn run_splits_when_src_is_an_earlier_dst() {
        assert!(aliases_run(&[(1, 0), (2, 0)], 3, 2));
    }

    #[test]
    fn run_splits_when_dst_is_an_earlier_src() {
        assert!(aliases_run(&[(1, 7)], 7, 0));
        assert!(aliases_run(&[(1, 7)], 7, 7));
    }

    #[test]
    fn in_place_updates_and_shared_sources_stay_in_one_run() {
        assert!(!aliases_run(&[], 5, 5));
        assert!(!aliases_run(&[(1, 1), (2, 0)], 3, 3));
        assert!(!aliases_run(&[(1, 9)], 2, 9));
        assert!(!aliases_run(&[(1, 0), (2, 0)], 3, 0));
    }

    #[test]
    fn valid_segments_are_maximal_and_contiguous() {
        assert!(valid_segments(&[]).is_empty());
        assert!(valid_segments(&[false, false]).is_empty());
        assert_eq!(valid_segments(&[true, true, true]), vec![0..3]);
        assert_eq!(
            valid_segments(&[false, true, true, false, false, true, false, true]),
            vec![1..3, 5..6, 7..8]
        );
    }

    #[test]
    fn query_chunks_empty_when_nothing_valid() {
        assert!(plan(&[], 0).is_empty());
        assert!(plan(&[false; 4], 3).is_empty());
    }

    #[test]
    fn query_chunks_split_at_ring_end() {
        assert_eq!(plan(&[true; 5], 6), [(0, 2, 6, false), (2, 3, 0, false)]);
        assert_eq!(
            plan(&[true; 4], u32::MAX - 1),
            [(0, 2, 6, false), (2, 2, 0, false)]
        );
    }

    #[test]
    fn query_chunks_follow_segments_on_consecutive_slots() {
        let expected = [(0, 1, 7, false), (1, 1, 0, false), (3, 1, 1, false)];
        assert_eq!(plan(&[true, true, false, true], 7), expected);
    }

    #[test]
    fn query_chunks_beyond_capacity_mark_each_new_cycle() {
        let expected = [(0, 5, 3, false), (5, 3, 0, false), (8, 5, 3, true)];
        let tail = [(13, 3, 0, false), (16, 4, 3, true)];
        assert_eq!(plan(&[true; 20], 3), [&expected[..], &tail[..]].concat());
    }

    #[test]
    fn query_chunks_cover_every_valid_entry_within_the_production_ring() {
        assert_eq!((1u64 << 32) % u64::from(POSTBUILD_RING_SLOTS), 0);
        let n = POSTBUILD_RING_SLOTS as usize * 2 + 5;
        let mut valid = vec![true; n];
        valid[100] = false;
        let chunks = plan_query_chunks(&valid, POSTBUILD_RING_SLOTS - 10, POSTBUILD_RING_SLOTS);
        let covered: usize = chunks.iter().map(|c| c.len as usize).sum();
        assert_eq!(covered, n - 1);
        let in_ring = |c: &QueryChunk| c.len > 0 && c.slot + c.len <= POSTBUILD_RING_SLOTS;
        assert!(chunks.iter().all(in_ring));
        assert_eq!(chunks.iter().filter(|c| c.new_cycle).count(), 2);
    }
}
