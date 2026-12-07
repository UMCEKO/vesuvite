use super::*;

impl CmdManager {
    pub fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    ) {
        let Some(entry) = self.resources.get_buffer(buffer) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        if bottom_of_pipe {
            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            unsafe {
                self.device.raw.cmd_pipeline_barrier2(slot.buf, &dep);
            }
        }
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(slot.buf, entry.buffer, offset, 4, value);
        }
    }

    pub fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let Some((vk_pool, _, needs_reset)) = self.timing.mark_and_needs_reset(pool, index) else {
            return;
        };
        slot.written_queries.push((pool, index));
        if needs_reset {
            self.end_rendering_slot(&mut slot);
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(slot.buf, vk_pool, index, 1);
            }
        }
        let flags = match kind {
            QueryKind::Occlusion => vk::QueryControlFlags::PRECISE,
            _ => vk::QueryControlFlags::empty(),
        };
        if matches!(kind, QueryKind::Occlusion | QueryKind::BinaryOcclusion) {
            if slot.rendering_active {
                unsafe {
                    self.device
                        .raw
                        .cmd_begin_query(slot.buf, vk_pool, index, flags);
                }
                slot.active_occlusion = Some((vk_pool, index, flags, true));
            } else {
                slot.active_occlusion = Some((vk_pool, index, flags, false));
            }
            return;
        }
        unsafe {
            self.device
                .raw
                .cmd_begin_query(slot.buf, vk_pool, index, flags);
        }
    }

    pub fn cmd_end_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    ) {
        let Some((vk_pool, _)) = self.timing.get_pool(pool) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        if matches!(kind, QueryKind::Occlusion | QueryKind::BinaryOcclusion) {
            if let Some((q_pool, q_idx, _, begun)) = slot.active_occlusion
                && q_pool == vk_pool
                && q_idx == index
            {
                slot.active_occlusion = None;
                if begun {
                    unsafe {
                        self.device.raw.cmd_end_query(slot.buf, vk_pool, index);
                    }
                }
            }
            return;
        }
        unsafe {
            self.device.raw.cmd_end_query(slot.buf, vk_pool, index);
        }
    }

    pub fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let Some((vk_pool, _, needs_reset)) = self.timing.mark_and_needs_reset(pool, index) else {
            return;
        };
        slot.written_queries.push((pool, index));
        if needs_reset {
            self.end_rendering_slot(&mut slot);
            unsafe {
                self.device
                    .raw
                    .cmd_reset_query_pool(slot.buf, vk_pool, index, 1);
            }
        }
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                slot.buf,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk_pool,
                index,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        _kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    ) {
        if count == 0 {
            return;
        }
        let Some(dst_entry) = self.resources.get_buffer(dst) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.queue == QueueKind::Copy {
            return;
        }
        let Some((vk_pool, seq)) = self.timing.record_resolve(pool, start, count) else {
            return;
        };
        self.end_rendering_slot(&mut slot);
        let label = queue_end_label(slot.queue);
        self.emit_slot_breadcrumb(&mut slot, label);
        unsafe {
            self.device.raw.cmd_copy_query_pool_results(
                slot.buf,
                vk_pool,
                start,
                count,
                dst_entry.buffer,
                dst_offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        if self.device.host_query_reset() {
            slot.resolved_queries.push((pool, start, count, seq));
        }
    }

    pub fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str) {
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let Ok(cstr) = CString::new(name) else {
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let label = vk::DebugUtilsLabelEXT::default().label_name(&cstr);
        unsafe {
            ext.cmd_begin_debug_utils_label(slot.buf, &label);
        }
    }

    pub fn cmd_end_event(&self, cmd: CmdListHandle) {
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            ext.cmd_end_debug_utils_label(slot.buf);
        }
    }

    pub fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.is_open {
            return;
        }
        self.emit_slot_breadcrumb(&mut slot, name);
        let Some(ext) = self.device.ext_debug_utils.as_ref() else {
            return;
        };
        let Ok(cstr) = CString::new(name) else {
            return;
        };
        let label = vk::DebugUtilsLabelEXT::default().label_name(&cstr);
        unsafe {
            ext.cmd_insert_debug_utils_label(slot.buf, &label);
        }
    }
}
