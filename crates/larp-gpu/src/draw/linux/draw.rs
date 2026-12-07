#[allow(unused_imports)]
use super::*;

impl State {
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        if self.pipeline == 0
            || crate::pipeline::is_skipped(self.pipeline as This)
            || crate::pipeline::is_builder(self.pipeline as This)
        {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if !p.compute {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let [x, y, z] = if threads {
            let wg = p.stages.first().and_then(|s| s.spv.workgroup_size).unwrap_or([1, 1, 1]);
            [x.div_ceil(wg[0].max(1)), y.div_ceil(wg[1].max(1)), z.div_ceil(wg[2].max(1))]
        } else {
            [x, y, z]
        };
        let group_base_ud = p.stages.first().and_then(|s| {
            s.spv
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(larp_shader::emit::USER_GROUP_BASE))
                .map(|u| (u.index, s.spv.uses_bda_user_data))
        });
        if let Some((dword, uses_bda)) = group_base_ud
            && x > DISPATCH_PART
        {
            let mut base = 0u32;
            let mut first = true;
            while base < x {
                let part = (x - base).min(DISPATCH_PART);
                if first || uses_bda || dword >= INLINE_USER_DATA_CS {
                    self.group_base = base;
                    if !self.bind(list, p, true) {
                        self.group_base = 0;
                        DROPPED.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    first = false;
                } else {
                    backend.cmd_set_root_constants(list.list, true, 0, &[base], dword);
                    self.last_bind[1].invalidate();
                }
                if crate::host::breadcrumbs_on() {
                    backend.cmd_set_marker(list.list, &format!("cs:{} {}x{}x{} +{}", p.name, part, y, z, base));
                }
                backend.cmd_dispatch(list.list, part, y, z);
                base += DISPATCH_PART;
            }
            self.group_base = 0;
            self.last_bind[1].invalidate();
            if crate::capture::is_dumping_now() {
                self.trace_pass(backend, "dispatch", p, true, format!("x={x},y={y},z={z}"));
            }
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if self.bind(list, p, true) {
            if crate::capture::is_dumping_now() {
                self.trace_pass(backend, "dispatch", p, true, format!("x={x},y={y},z={z}"));
            }
            if crate::host::breadcrumbs_on() {
                backend.cmd_set_marker(list.list, &format!("cs:{} {}x{}x{}", p.name, x, y, z));
            }
            backend.cmd_dispatch(list.list, x, y, z);
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        if x == 0 || self.masked_out() {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        if self.prepare_graphics(list, false) {
            if crate::capture::is_dumping_now()
                && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            {
                self.trace_pass(backend, "mesh", p, false, format!("x={x}"));
            }
            if crate::host::breadcrumbs_on() {
                let name = crate::pipeline::host_pipeline(self.pipeline as This).map_or("?", |p| p.name.as_str());
                backend.cmd_set_marker(list.list, &format!("mesh:{name} {x}"));
            }
            backend.cmd_dispatch_mesh(list.list, x, 1, 1);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            self.queried(list, true);
        } else {
            self.queried(list, false);
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        let ran = self.prepare_graphics(list, false);
        if ran {
            if crate::capture::is_dumping_now()
                && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            {
                self.trace_pass(
                    backend,
                    "draw",
                    p,
                    false,
                    format!("v={vertices},i={instances},fv={first},fi={first_instance}"),
                );
            }
            if crate::host::breadcrumbs_on() {
                let name = crate::pipeline::host_pipeline(self.pipeline as This).map_or("?", |p| p.name.as_str());
                backend.cmd_set_marker(list.list, &format!("draw:{name} v={vertices} i={instances}"));
            }
            backend.cmd_draw_instanced(list.list, vertices, instances, first, first_instance);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
        self.queried(list, ran);
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        let ran = self.prepare_graphics(list, true);
        if ran {
            if crate::capture::is_dumping_now()
                && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            {
                self.trace_pass(
                    backend,
                    "draw_idx",
                    p,
                    false,
                    format!("idx={indices},i={instances},fi={first},bv={base},inst={first_instance}"),
                );
            }
            if crate::host::breadcrumbs_on() {
                let name = crate::pipeline::host_pipeline(self.pipeline as This).map_or("?", |p| p.name.as_str());
                backend.cmd_set_marker(list.list, &format!("draw_idx:{name} idx={indices} i={instances}"));
            }
            backend.cmd_draw_indexed_instanced(list.list, indices, instances, first, base, first_instance);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
        self.queried(list, ran);
    }

    pub(super) fn cmd_sig(
        &mut self,
        backend: &dyn larp_gpu_abi::HostBackend,
        kind: u32,
        stride: u32,
        ik: IndirectKind,
    ) -> Option<larp_gpu_abi::CmdSigHandle> {
        let key = (kind, stride);
        if let Some(&(_, cached)) = self.cmd_sigs.iter().find(|&&(k, _)| k == key) {
            return Some(cached);
        }
        let lock = CMD_SIGS.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()));
        if let Some(&cached) = lock.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            self.cmd_sigs.push((key, cached));
            return Some(cached);
        }
        let mut map = lock.write().unwrap_or_else(|e| e.into_inner());
        let sig = if let Some(&cached) = map.get(&key) {
            cached
        } else {
            let made = backend.create_command_signature(ik, stride).ok()?;
            map.insert(key, made);
            made
        };
        self.cmd_sigs.push((key, sig));
        Some(sig)
    }

    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        let Some(backend) = crate::backend::backend() else { return false };
        if self.pipeline == 0
            || crate::pipeline::is_skipped(self.pipeline as This)
            || crate::pipeline::is_builder(self.pipeline as This)
        {
            return false;
        }
        if kind != 2 && self.masked_out() {
            return true;
        }
        let indirect_kind = match kind {
            0 => IndirectKind::Draw,
            1 => IndirectKind::DrawIndexed,
            2 => IndirectKind::Dispatch,
            10 => IndirectKind::DispatchMesh,
            _ => return false,
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let matches_kind = match kind {
            0 | 1 => !p.compute && !p.mesh,
            10 => !p.compute && p.mesh,
            2 => p.compute,
            _ => false,
        };
        if !matches_kind {
            return false;
        }
        static TRACE_OPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let bound = (indirect_kind == IndirectKind::Dispatch)
            .then(|| p.stages.first())
            .flatten()
            .and_then(|stage| crate::indirect::bounded(stage.shader.hash.as_str()));
        let group_base_ud = if indirect_kind == IndirectKind::Dispatch && max == 1 && count.is_none() {
            p.stages.first().and_then(|s| {
                s.spv
                    .user_data
                    .iter()
                    .find(|u| u.root == RootType::Other(larp_shader::emit::USER_GROUP_BASE))
                    .map(|u| (u.index, s.spv.uses_bda_user_data))
            })
        } else {
            None
        };
        if let Some((dword, uses_bda)) = group_base_ud.filter(|_| bound.is_none()) {
            let bytes = u64::from(stride) * u64::from(max.max(1));
            let Some((arg_buf, arg_off)) =
                crate::memory::host_buffer(list, arguments, bytes, Ask::sized(Who::Indirect, bytes))
            else {
                return false;
            };
            let split_bytes = u64::from(crate::indirect::SPLIT) * crate::indirect::PART_BYTES;
            let Some((dst_buf, dst_off)) = list.indirect_slot(split_bytes) else {
                return false;
            };
            let Some(budget_va) = list.indirect_budget_va() else {
                return false;
            };
            if !crate::indirect::bound_split(list.list, (dst_buf, dst_off), budget_va, (arg_buf, arg_off)) {
                return false;
            }
            let split_ready = larp_gpu_abi::BufferBarrier {
                sync: [
                    larp_gpu_abi::BarrierSync::COMPUTE_SHADING.0,
                    larp_gpu_abi::BarrierSync::EXECUTE_INDIRECT.0,
                ],
                access: [
                    larp_gpu_abi::BarrierAccess::UNORDERED_ACCESS.0,
                    larp_gpu_abi::BarrierAccess::INDIRECT_ARGUMENT.0,
                ],
                buffer: dst_buf,
                offset: dst_off,
                size: split_bytes,
            };
            backend.cmd_barrier(list.list, &[], &[], &[split_ready]);
            self.host_compute_lost();
            let Some(split_sig) = self.cmd_sig(backend, 2, crate::indirect::PART_BYTES as u32, IndirectKind::Dispatch) else {
                return false;
            };
            if *TRACE_OPS.get_or_init(|| std::env::var("LARP_TRACE_OPS").is_ok_and(|v| v == "1")) {
                list.note_pipeline(&format!("[indirect kind=2 max=1 stride={stride} in_parts]"));
            }
            for part in 0..crate::indirect::SPLIT {
                let base = part * crate::indirect::PART;
                if part == 0 || uses_bda || dword >= INLINE_USER_DATA_CS {
                    self.group_base = base;
                    if !self.bind(list, p, true) {
                        self.group_base = 0;
                        self.last_bind[1].invalidate();
                        return false;
                    }
                } else {
                    backend.cmd_set_root_constants(list.list, true, 0, &[base], dword);
                    self.last_bind[1].invalidate();
                }
                if crate::host::breadcrumbs_on() {
                    backend.cmd_set_marker(list.list, &format!("indirect:{} k=2 +{base}", p.name));
                }
                let at = dst_off + u64::from(part) * crate::indirect::PART_BYTES;
                backend.cmd_execute_indirect_direct(list.list, split_sig, 1, dst_buf, at, None);
            }
            self.group_base = 0;
            if !uses_bda && dword < INLINE_USER_DATA_CS {
                backend.cmd_set_root_constants(list.list, true, 0, &[0], dword);
            }
            self.last_bind[1].invalidate();
            if crate::capture::is_dumping_now() {
                self.trace_pass(
                    backend,
                    "indirect",
                    p,
                    true,
                    format!("k=2,max={max},stride={stride},cnt=0,split=1"),
                );
            }
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let bytes = u64::from(stride) * u64::from(max.max(1));
        let Some((arg_buf, arg_off)) =
            crate::memory::host_buffer(list, arguments, bytes, Ask::sized(Who::Indirect, bytes))
        else {
            return false;
        };
        let count_buf = match count {
            Some(c) => match crate::memory::host_buffer(list, c, 4, Ask::sized(Who::Indirect, 4)) {
                Some(b) => Some(b),
                None => return false,
            },
            None => None,
        };
        let Some(sig) = self.cmd_sig(backend, kind, stride, indirect_kind) else {
            return false;
        };
        let direct_compute = crate::indirect::can_dispatch_indirect_direct(
            indirect_kind,
            bound,
            count_buf.is_some(),
            max,
            backend.capabilities().max_compute_work_group_count,
        );
        #[cfg(feature = "diagnostics")]
        if direct_compute
            && let Some(budget_va) = list.indirect_budget_va()
        {
            let tag = p
                .stages
                .first()
                .and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok())
                .unwrap_or(u32::MAX);
            let mut checked = false;
            let step = u64::from(stride.max(12));
            for i in 0..u64::from(max) {
                if let Some(rec_off) = arg_off.checked_add(i * step) {
                    checked |= crate::indirect::record_check(list.list, budget_va, (arg_buf, rec_off), tag);
                }
            }
            if checked {
                self.host_compute_lost();
            }
        }
        let ready = if kind == 2 {
            self.bind(list, p, true)
        } else {
            self.prepare_graphics(list, kind == 1)
        };
        if !ready {
            return false;
        }
        if *TRACE_OPS.get_or_init(|| std::env::var("LARP_TRACE_OPS").is_ok_and(|v| v == "1")) {
            list.note_pipeline(&format!("[indirect kind={} max={} stride={} count={}]", kind, max, stride, count.is_some()));
        }
        if crate::capture::is_dumping_now() {
            self.trace_pass(
                backend,
                "indirect",
                p,
                kind == 2,
                format!("k={kind},max={max},stride={stride},cnt={}", u8::from(count.is_some())),
            );
        }
        if crate::host::breadcrumbs_on() {
            backend.cmd_set_marker(list.list, &format!("indirect:{} k={kind} max={max}", p.name));
        }
        if direct_compute {
            backend.cmd_execute_indirect_direct(list.list, sig, max, arg_buf, arg_off, None);
        } else {
            backend.cmd_execute_indirect(list.list, sig, max, arg_buf, arg_off, count_buf);
        }
        if kind == 2 {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}
