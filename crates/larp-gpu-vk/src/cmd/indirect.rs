use super::*;

impl CmdManager {
    pub fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        if max_count == 0 {
            return;
        }
        let Some(sig_info) = self.pipelines.get_command_signature(sig) else {
            return;
        };
        let Some(arg_entry) = self.resources.get_buffer(arg_buf) else {
            return;
        };
        let count_vk = count_buf.and_then(|(b, off)| {
            self.resources
                .get_buffer(b)
                .map(|entry| (entry.buffer, off))
        });
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let raw = &self.device.raw;
        match sig_info.kind {
            IndirectKind::Draw => {
                let stride = u64::from(sig_info.byte_stride.max(16));
                let marker = self.emit_op_marker(&mut slot, crate::diag::OpKind::ExecIndirect);
                let (ind_buf, ind_off, ind_stride) =
                    if (clamp_indirect_mask() & CLAMP_BIT_DRAW) != 0 {
                        match self.clamp_indirect_args(
                            &mut slot,
                            0,
                            stride,
                            max_count,
                            &arg_entry,
                            arg_offset,
                            count_buf,
                        ) {
                            Some((buf, off)) => (buf, off, stride as u32),
                            None => {
                                self.emit_indirect_read_barrier_outside_pass(&mut slot);
                                (arg_entry.buffer, arg_offset, stride as u32)
                            }
                        }
                    } else {
                        self.emit_indirect_read_barrier_outside_pass(&mut slot);
                        (arg_entry.buffer, arg_offset, stride as u32)
                    };
                self.ensure_rendering_slot(&mut slot);
                self.flush_gfx_push(&mut slot);
                crate::prof::inc_draws_ind();
                slot.note_rp_draw();
                self.record_op_bound(
                    &slot,
                    marker,
                    crate::diag::OpKind::ExecIndirect,
                    arg_entry.gpu_va,
                    arg_offset,
                    max_count,
                );
                unsafe {
                    if let Some((cbuf, coff)) = count_vk {
                        raw.cmd_draw_indirect_count(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            cbuf,
                            coff,
                            max_count,
                            ind_stride,
                        );
                    } else {
                        raw.cmd_draw_indirect(slot.buf, ind_buf, ind_off, max_count, ind_stride);
                    }
                }
            }
            IndirectKind::DrawIndexed => {
                let stride = u64::from(sig_info.byte_stride.max(20));
                let marker = self.emit_op_marker(&mut slot, crate::diag::OpKind::ExecIndirect);
                let (ind_buf, ind_off, ind_stride) =
                    if (clamp_indirect_mask() & CLAMP_BIT_INDEXED) != 0 {
                        match self.clamp_indirect_args(
                            &mut slot,
                            1,
                            stride,
                            max_count,
                            &arg_entry,
                            arg_offset,
                            count_buf,
                        ) {
                            Some((buf, off)) => (buf, off, stride as u32),
                            None => {
                                self.emit_indirect_read_barrier_outside_pass(&mut slot);
                                (arg_entry.buffer, arg_offset, stride as u32)
                            }
                        }
                    } else {
                        self.emit_indirect_read_barrier_outside_pass(&mut slot);
                        (arg_entry.buffer, arg_offset, stride as u32)
                    };
                self.ensure_rendering_slot(&mut slot);
                self.ensure_index_buffer_bound(&mut slot);
                self.flush_gfx_push(&mut slot);
                crate::prof::inc_draws_ind();
                slot.note_rp_draw();
                self.record_op_bound(
                    &slot,
                    marker,
                    crate::diag::OpKind::ExecIndirect,
                    arg_entry.gpu_va,
                    arg_offset,
                    max_count,
                );
                unsafe {
                    if let Some((cbuf, coff)) = count_vk {
                        raw.cmd_draw_indexed_indirect_count(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            cbuf,
                            coff,
                            max_count,
                            ind_stride,
                        );
                    } else {
                        raw.cmd_draw_indexed_indirect(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            max_count,
                            ind_stride,
                        );
                    }
                }
            }
            IndirectKind::Dispatch => {
                let stride = u64::from(sig_info.byte_stride.max(12));
                self.end_rendering_slot(&mut slot);
                self.emit_op_breadcrumb(
                    &mut slot,
                    crate::diag::OpKind::ExecIndirect,
                    arg_entry.gpu_va,
                    arg_offset,
                    max_count,
                );
                self.emit_indirect_tap(
                    &mut slot,
                    "dispatch_indirect",
                    arg_entry.buffer,
                    arg_entry.gpu_va,
                    arg_entry.vk_size,
                    arg_offset,
                    max_count,
                    true,
                );
                let (ind_buf, ind_off) = if (clamp_indirect_mask() & CLAMP_BIT_DISPATCH) != 0
                    || count_buf.is_some()
                {
                    match self.clamp_indirect_args(
                        &mut slot,
                        2,
                        stride,
                        max_count,
                        &arg_entry,
                        arg_offset,
                        count_buf,
                    ) {
                        Some(pair) => pair,
                        None if count_buf.is_some() => return,
                        None => {
                            self.emit_indirect_read_barrier(&mut slot);
                            (arg_entry.buffer, arg_offset)
                        }
                    }
                } else {
                    self.emit_indirect_read_barrier(&mut slot);
                    (arg_entry.buffer, arg_offset)
                };
                self.flush_compute_push(&mut slot);
                crate::prof::inc_dispatches_ind();
                let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
                let q_start = self
                    .prof
                    .begin_scope(slot.buf, slot.queue, slot.rendering_active);
                unsafe {
                    for i in 0..u64::from(max_count) {
                        raw.cmd_dispatch_indirect(slot.buf, ind_buf, ind_off + i * stride);
                    }
                }
                self.prof.end_scope(
                    slot.buf,
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::ComputeInd,
                    pso_raw,
                    max_count,
                );
            }
            IndirectKind::DispatchMesh => {
                let Some(ext) = self.device.ext_mesh_shader.as_ref() else {
                    return;
                };
                let stride = u64::from(sig_info.byte_stride.max(12));
                let marker = self.emit_op_marker(&mut slot, crate::diag::OpKind::ExecIndirect);
                let (ind_buf, ind_off, ind_stride) =
                    if (clamp_indirect_mask() & CLAMP_BIT_MESH) != 0 {
                        match self.clamp_indirect_args(
                            &mut slot,
                            10,
                            stride,
                            max_count,
                            &arg_entry,
                            arg_offset,
                            count_buf,
                        ) {
                            Some((buf, off)) => (buf, off, stride as u32),
                            None => {
                                self.emit_indirect_read_barrier_outside_pass(&mut slot);
                                (arg_entry.buffer, arg_offset, stride as u32)
                            }
                        }
                    } else {
                        self.emit_indirect_read_barrier_outside_pass(&mut slot);
                        (arg_entry.buffer, arg_offset, stride as u32)
                    };
                self.ensure_rendering_slot(&mut slot);
                self.flush_gfx_push(&mut slot);
                crate::prof::inc_mesh_ind();
                slot.note_rp_draw();
                self.record_op_bound(
                    &slot,
                    marker,
                    crate::diag::OpKind::ExecIndirect,
                    arg_entry.gpu_va,
                    arg_offset,
                    max_count,
                );
                unsafe {
                    if let Some((cbuf, coff)) = count_vk {
                        ext.cmd_draw_mesh_tasks_indirect_count(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            cbuf,
                            coff,
                            max_count,
                            ind_stride,
                        );
                    } else {
                        ext.cmd_draw_mesh_tasks_indirect(
                            slot.buf,
                            ind_buf,
                            ind_off,
                            max_count,
                            ind_stride,
                        );
                    }
                }
            }
        }
    }

    pub fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        if max_count == 0 {
            return;
        }
        if !indirect_direct_enabled() || count_buf.is_some() {
            self.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
            return;
        }
        let Some(sig_info) = self.pipelines.get_command_signature(sig) else {
            return;
        };
        if !matches!(sig_info.kind, IndirectKind::Dispatch) {
            self.cmd_execute_indirect(cmd, sig, max_count, arg_buf, arg_offset, count_buf);
            return;
        }
        let Some(arg_entry) = self.resources.get_buffer(arg_buf) else {
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        self.emit_op_breadcrumb(
            &mut slot,
            crate::diag::OpKind::IndirectDirect,
            arg_entry.gpu_va,
            arg_offset,
            max_count,
        );
        self.emit_indirect_tap(
            &mut slot,
            "dispatch_direct",
            arg_entry.buffer,
            arg_entry.gpu_va,
            arg_entry.vk_size,
            arg_offset,
            max_count,
            true,
        );
        let raw = &self.device.raw;
        let stride = u64::from(sig_info.byte_stride.max(12));
        self.flush_compute_push(&mut slot);
        crate::prof::inc_dispatches_ind_direct();
        let pso_raw = slot.bound_compute_handle.map_or(0, |p| p.index());
        let q_start = self
            .prof
            .begin_scope(slot.buf, slot.queue, slot.rendering_active);
        unsafe {
            for i in 0..u64::from(max_count) {
                raw.cmd_dispatch_indirect(slot.buf, arg_entry.buffer, arg_offset + i * stride);
            }
        }
        self.prof.end_scope(
            slot.buf,
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ComputeIndDirect,
            pso_raw,
            max_count,
        );
    }
}
