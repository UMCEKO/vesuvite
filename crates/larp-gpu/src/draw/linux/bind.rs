#[allow(unused_imports)]
use super::*;

impl State {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_skip_bind(
        &mut self,
        list_id: u64,
        p: &HostPipeline,
        compute: bool,
        seq: u64,
        ended: u64,
        opened: u64,
        frame: u64,
    ) -> bool {
        let idx = usize::from(compute);
        let quad_bits = if compute { 0 } else { self.quad_bits(p.samples) };
        let group_base = if compute { self.group_base } else { 0 };
        let view_heap = self.view_heap();
        let view_host = view_heap.and_then(|h| h.host());
        let last = &self.last_bind[idx];
        if !last.valid
            || last.list_id != list_id
            || last.pipeline_id != Some(p.id)
            || last.heaps != self.heaps
            || !self.bound_heaps
            || self.bound_pipeline[idx] != Some(p.id)
            || last.quad_bits != quad_bits
            || last.group_base != group_base
            || last.frame != frame
        {
            return false;
        }
        if last.has_root_descs && (seq != last.seq || opened != last.opened) {
            return false;
        }
        if last.has_direct_buffers && opened != last.opened {
            return false;
        }
        if view_host.is_some_and(|h| h.has_buffer_changes()) {
            return false;
        }
        if !last.table_keys.is_empty() || !last.direct_view_slots.is_empty() {
            let (Some(vh), Some(host)) = (view_heap, view_host) else {
                return false;
            };
            let host_count = host.count();
            for &(key, expected_version) in &last.table_keys {
                if (key.described_key & (1u64 << 63)) == 0
                    && crate::tablefill::writes(key.described_key as u32) != key.write_seq
                {
                    return false;
                }
                let valid = match self.built_tables.get_mut(&key) {
                    Some(entry) if entry.version == expected_version => validate_built_table_with(
                        &self.built_table_slots,
                        entry,
                        seq,
                        ended,
                        opened,
                        |slot| vh.handle(slot),
                        |slot| (slot < host_count).then(|| (host.made_key(slot), host.keeps(slot))),
                    ),
                    Some(_) => return false,
                    None => return false,
                };
                if !valid {
                    self.built_tables.remove(&key);
                    return false;
                }
            }
            let check_ended = ended != last.ended && last.has_direct_resource_views;
            let check_seq = seq != last.seq && last.has_direct_addr_deps;
            if !validate_slots(
                &last.direct_view_slots,
                last.seq,
                check_ended,
                check_seq,
                |slot| vh.handle(slot),
                |slot| (slot < host_count).then(|| (host.made_key(slot), host.keeps(slot))),
            ) {
                return false;
            }
        }
        for ss in &last.sampler_slots {
            if !self.heaps.contains(&ss.heap_ptr) {
                return false;
            }
            let sh = crate::descriptor::heap(ss.heap_ptr as This);
            let Some(shost) = sh.host() else {
                return false;
            };
            let Some(h) = sh.handle(ss.dst_slot) else {
                return false;
            };
            if record_key(h) != ss.record_key || shost.made_key(ss.dst_slot) != ss.made_key {
                return false;
            }
        }
        let last = &mut self.last_bind[idx];
        last.seq = seq;
        last.ended = ended;
        last.opened = opened;
        true
    }

    /// Drops what a bind keeps per host list when `list_id` is another list, and the per-`seq` refresh marks when `seq` moved.
    pub(super) fn enter_list(&mut self, list_id: u64, seq: u64) {
        if list_id != self.seen_refresh_list_id {
            self.seen_refresh_ro.clear();
            self.seen_refresh_rw.clear();
            self.failed_mirrors.clear();
            self.clear_built_tables();
            self.view_facts.clear();
            self.tlas_slots.clear();
            self.bda_local.clear();
            self.invalidate_binds();
            self.vb_bound = None;
            self.ib_bound = None;
            self.vb_shadows.clear();
            self.ib_shadow = None;
            self.seen_refresh_list_id = list_id;
            self.seen_refresh_seq = seq;
        } else if seq != self.seen_refresh_seq {
            self.seen_refresh_ro.clear();
            self.seen_refresh_rw.clear();
            self.failed_mirrors.clear();
            self.seen_refresh_seq = seq;
        }
    }

    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _t_bind = DumpTimer::start(&DUMP_BIND_TOTAL_NS);
        if list.pass_state_left() {
            self.after_foreign(list);
        }
        let list_id = list.id();
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let opened = crate::bufobj::opened();
        let frame = crate::frame::current();
        self.enter_list(list_id, seq);
        if !probe_pbr_enabled() && self.try_skip_bind(list_id, p, compute, seq, ended, opened, frame) {
            return true;
        }
        let idx = usize::from(compute);
        self.last_bind[idx].invalidate();
        let Some(backend) = crate::backend::backend() else { return false };
        let Some(arena) = BdaArena::get() else { return false };

        let mut can_skip = true;
        {
            let _t_hs = DumpTimer::start(&DUMP_HEAP_STRUCTURES_NS);
            for stage in &p.stages {
                if stage.heap_structures {
                    can_skip = false;
                    if !crate::rt::heap_structures(list, &stage.shader.hash) {
                        return false;
                    }
                }
            }
        }

        let mut bind_table_keys = std::mem::take(&mut self.last_bind[idx].table_keys);
        let mut bind_direct_views = std::mem::take(&mut self.last_bind[idx].direct_view_slots);
        let mut bind_samplers = std::mem::take(&mut self.last_bind[idx].sampler_slots);
        bind_table_keys.clear();
        bind_direct_views.clear();
        bind_samplers.clear();
        let mut has_root_descs = false;

        let mut table_words = std::mem::take(&mut self.scratch_table_words);
        table_words.clear();
        let mut stage_made = std::mem::take(&mut self.scratch_stage_made);
        if stage_made.len() < p.stages.len() {
            stage_made.resize_with(p.stages.len(), Vec::new);
        }
        for m in &mut stage_made[..p.stages.len()] {
            m.clear();
        }

        let mut needs_memory = false;
        let mut memory_writes = false;
        let mut needs_heap_buffers = false;
        let mut heap_buffer_stores = false;
        let mut any_stores = false;
        for (si, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            any_stores |= t.stores;
            if stage.plan.memory {
                needs_memory = true;
                can_skip = false;
                memory_writes |= t.stores && t.stores_by_address;
            }
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES)
                || t.host.root_srvs.contains(&larp_shader::emit::SLOT_SHIFTS)
            {
                needs_heap_buffers = true;
                heap_buffer_stores |= t.stores;
            }
            let ok = self.build_stage_tables(
                list,
                arena,
                stage,
                compute,
                t.stores,
                seq,
                ended,
                opened,
                &mut table_words,
                &mut stage_made[si],
                &mut bind_table_keys,
                &mut bind_direct_views,
                &mut bind_samplers,
            );
            can_skip &= ok;
        }
        {
            let _t_rh = DumpTimer::start(&DUMP_REFRESH_HEAP_NS);
            if needs_heap_buffers {
                self.refresh_heap_buffers(list, heap_buffer_stores);
            } else {
                self.mirror_pending_heap_buffers(list, any_stores);
            }
        }

        let memory = {
            let _t_mr = DumpTimer::start(&DUMP_MEMORY_READY_NS);
            if needs_memory {
                self.memory_ready(list, compute, memory_writes)
            } else {
                None
            }
        };

        let inline_cap = if compute {
            INLINE_USER_DATA_CS as usize
        } else {
            INLINE_USER_DATA_GFX as usize
        };
        let mut ud0_buf = [0u32; INLINE_USER_DATA_CS as usize];
        let mut ud1_buf = [0u32; INLINE_USER_DATA_CS as usize];
        let mut has_ud0 = false;
        let mut has_ud1 = false;
        let mut root1_bda = arena.empty_root_va;
        let mut root2_bda = if compute { None } else { Some(arena.empty_root_va) };

        let globals_bda = {
            let _t_rd = DumpTimer::start(&DUMP_ROOT_DESCS_NS);
            let to_bda = |opt: Option<(u64, u32)>| -> BdaBuffer {
                match opt {
                    Some((addr, size_bytes)) if addr != 0 => BdaBuffer { addr, size_bytes, _pad: 0 },
                    _ => arena.zero_buf,
                }
            };
            let view_host = self.view_heap().and_then(|h| h.host());
            let tables_bda = self.bda_local.write_u32_slice(arena, list, &table_words).unwrap_or(arena.zero_buf);
            self.scratch_table_words = table_words;
            let globals = GlobalBuffers {
                tables: tables_bda,
                shifts: to_bda(view_host.and_then(|h| h.shifts_bda())),
                memory: to_bda(memory.as_ref().map(|m| (m.directory, larp_shader::emit::MEMORY_PAGES * 8))),
                strides: to_bda(view_host.and_then(|h| h.strides_bda())),
                rt_counts: to_bda(crate::rt::counts_bda()),
                faults: to_bda(memory.as_ref().map(|m| (m.faults, larp_shader::emit::MEMORY_FAULTS * 4))),
                pool: to_bda(crate::rt::pool_bda()),
                zero_va: arena.zero_buf.addr,
                sink_va: arena.sink_va,
            };
            let Some(globals_bda) = self.bda_local.write_val(arena, list, &globals) else {
                self.scratch_stage_made = stage_made;
                self.last_bind[idx].table_keys = bind_table_keys;
                self.last_bind[idx].direct_view_slots = bind_direct_views;
                self.last_bind[idx].sampler_slots = bind_samplers;
                return false;
            };

            let mut bound_ps = false;
            let mut ud = std::mem::take(&mut self.scratch_ud);
            let mut descs = std::mem::take(&mut self.scratch_descs);

            for (si, stage) in p.stages.iter().enumerate() {
                let t = stage.translated();
                let is_ps = !compute && stage.spv.is_pixel;
                let made = &stage_made[si];

                let ud_len = stage.spv.user_data_dwords as usize;
                ud.clear();
                ud.resize(ud_len, 0);
                for u in &stage.spv.user_data {
                    let u_idx = u.index as usize;
                    if u_idx >= ud.len() {
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        if kind == larp_shader::emit::USER_VIEW_BIAS {
                            has_root_descs = true;
                        } else if kind == larp_shader::emit::USER_VIEW_ADDRESS
                            || kind == larp_shader::emit::USER_VIEW_ADDRESS + 1
                        {
                            can_skip = false;
                        }
                        ud[u_idx] = self.host_word(compute, kind, u.slot, u.dword, p.samples, memory.as_ref());
                        continue;
                    }
                    let listed = made.iter().find(|m| m.0 == u.slot && u.root == RootType::Table);
                    ud[u_idx] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }

                let copy_len = ud.len().min(inline_cap);
                if is_ps {
                    ud1_buf[..inline_cap].fill(0);
                    ud1_buf[..copy_len].copy_from_slice(&ud[..copy_len]);
                    has_ud1 = true;
                } else {
                    ud0_buf[..inline_cap].fill(0);
                    ud0_buf[..copy_len].copy_from_slice(&ud[..copy_len]);
                    has_ud0 = true;
                }

                let needs_root = stage.spv.uses_bda_user_data
                    || ud.len() > inline_cap
                    || stage.spv.rtas_mask != 0
                    || stage.spv.rt_instances_mask != 0
                    || !stage.spv.root_bindings.is_empty();

                let root_bda = if needs_root {
                    let mut header = StageRootTableHeader {
                        rtas_slots: [0; 4],
                        instances: [arena.zero_buf; 4],
                        user_data: arena.zero_buf,
                    };
                    if stage.spv.uses_bda_user_data || ud.len() > inline_cap {
                        header.user_data = self.bda_local.write_u32_slice(arena, list, &ud).unwrap_or(arena.zero_buf);
                    }
                    let rt_mask = stage.spv.rtas_mask | stage.spv.rt_instances_mask;
                    if rt_mask != 0 {
                        can_skip = false;
                        for k in 0..4usize {
                            if (rt_mask & (1u8 << k)) == 0 {
                                continue;
                            }
                            let title = stage.plan.structure_user[k]
                                .and_then(|(s, d)| self.structure_view_address(compute, s, d));
                            let Some((tlas_gpu, inst_gpu, inst_size)) =
                                crate::rt::structure_bda(list, title, &stage.shader.hash, k as u32)
                            else {
                                self.scratch_ud = ud;
                                self.scratch_descs = descs;
                                self.scratch_stage_made = stage_made;
                                self.last_bind[idx].table_keys = bind_table_keys;
                                self.last_bind[idx].direct_view_slots = bind_direct_views;
                                self.last_bind[idx].sampler_slots = bind_samplers;
                                return false;
                            };
                            if (stage.spv.rtas_mask & (1u8 << k)) != 0 {
                                let dyn_slot = if let Some(vh) = self.view_heap()
                                    && let Some(host) = vh.host()
                                {
                                    let heap_key = std::ptr::from_ref(vh) as usize;
                                    if let Some(&cached) = self.tlas_slots.get(&(heap_key, tlas_gpu)) {
                                        Some(cached)
                                    } else if let Some(ds) = host.dynamic(1) {
                                        backend.write_srv_accel_struct(host.handle, ds, tlas_gpu);
                                        list.hold_dyn_slot(heap_key, ds);
                                        self.tlas_slots.insert((heap_key, tlas_gpu), ds);
                                        Some(ds)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                let Some(dyn_slot) = dyn_slot else {
                                    static ONCE: std::sync::Once = std::sync::Once::new();
                                    ONCE.call_once(|| {
                                        tracing::warn!(
                                            shader = %stage.shader.hash,
                                            slot = k,
                                            "draw/dispatch: dropped, no view heap or dynamic slot for TLAS"
                                        );
                                    });
                                    self.scratch_ud = ud;
                                    self.scratch_descs = descs;
                                    self.scratch_stage_made = stage_made;
                                    self.last_bind[idx].table_keys = bind_table_keys;
                                    self.last_bind[idx].direct_view_slots = bind_direct_views;
                                    self.last_bind[idx].sampler_slots = bind_samplers;
                                    return false;
                                };
                                header.rtas_slots[k] = dyn_slot;
                            }
                            if inst_gpu != 0 {
                                header.instances[k] =
                                    BdaBuffer { addr: inst_gpu, size_bytes: inst_size, _pad: 0 };
                            }
                        }
                    }
                    if !stage.spv.root_bindings.is_empty() {
                        has_root_descs = true;
                    }
                    descs.clear();
                    for rb in &stage.spv.root_bindings {
                        let biased = stage.plan.biased(rb.slot);
                        descs.push(self.resolve_root_desc(
                            list,
                            compute,
                            rb.kind,
                            rb.slot,
                            biased,
                            t.stores,
                            arena.zero_buf,
                        ));
                    }
                    self.bda_local.write_root_table(arena, list, &header, &descs).unwrap_or(arena.empty_root_va)
                } else {
                    arena.empty_root_va
                };

                if is_ps {
                    bound_ps = true;
                    root2_bda = Some(root_bda);
                } else {
                    root1_bda = root_bda;
                }
            }

            self.scratch_ud = ud;
            self.scratch_descs = descs;
            self.scratch_stage_made = stage_made;

            if !compute && !bound_ps && p.quad_stage {
                ud1_buf[..inline_cap].fill(0);
                ud1_buf[0] = self.quad_bits(p.samples);
                has_ud1 = true;
            }
            globals_bda
        };

        {
            let _t_bs = DumpTimer::start(&DUMP_BACKEND_SETTERS_NS);
            if !self.bound_heaps {
                let (view_h, samp_h) = crate::descriptor::host::bound_heaps(&self.heaps);
                backend.cmd_set_descriptor_heaps(list.list, view_h, samp_h);
                self.bound_heaps = true;
            }
            let pipeline_to_bind = if self.bound_pipeline[idx] != Some(p.id) {
                list.note_pipeline(&p.name);
                self.bound_pipeline[idx] = Some(p.id);
                Some(p.id)
            } else {
                None
            };
            let ud0 = has_ud0.then_some(&ud0_buf[..inline_cap]);
            let ud1 = has_ud1.then_some(&ud1_buf[..inline_cap]);
            backend.cmd_bind_draw_state(
                list.list,
                compute,
                pipeline_to_bind,
                globals_bda,
                root1_bda,
                root2_bda,
                ud0,
                ud1,
            );
        }
        let quad_bits = if compute { 0 } else { self.quad_bits(p.samples) };
        let group_base = if compute { self.group_base } else { 0 };
        let heaps = self.heaps;
        let has_direct_buffers = bind_direct_views.iter().any(|s| (s.flags & SLOT_BUFFER) != 0);
        let has_direct_resource_views = bind_direct_views.iter().any(|s| (s.flags & SLOT_RESOURCE_VIEW) != 0);
        let has_direct_addr_deps = bind_direct_views.iter().any(|s| s.addr_end > s.addr_start);
        let last = &mut self.last_bind[idx];
        last.table_keys = bind_table_keys;
        last.direct_view_slots = bind_direct_views;
        last.sampler_slots = bind_samplers;
        last.valid = can_skip;
        if can_skip {
            last.list_id = list_id;
            last.pipeline_id = Some(p.id);
            last.heaps = heaps;
            last.quad_bits = quad_bits;
            last.group_base = group_base;
            last.frame = frame;
            last.seq = seq;
            last.ended = ended;
            last.opened = opened;
            last.has_root_descs = has_root_descs;
            last.has_direct_buffers = has_direct_buffers;
            last.has_direct_resource_views = has_direct_resource_views;
            last.has_direct_addr_deps = has_direct_addr_deps;
        }
        if !compute
            && probe_pbr_enabled()
            && crate::capture::dump_frame_active()
            && p.stages.iter().any(|s| s.spv.is_pixel && s.shader.hash == "1cd9bc634417a981")
        {
            static PROBED_PBR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if PROBED_PBR.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                self.probe_pbr_1cd9bc634417a981(list, p);
            }
        }
        true
    }

    pub(super) fn probe_pbr_1cd9bc634417a981(&mut self, list: &HostList, p: &HostPipeline) {
        use crate::descriptor::View;
        let Some(backend) = crate::backend::backend() else { return };
        let Some(ps_stage) = p.stages.iter().find(|s| s.spv.is_pixel && s.shader.hash == "1cd9bc634417a981") else {
            return;
        };
        let target_dwords = [168u32, 456, 760, 1008, 1424];
        let plan_slots: Vec<u8> = ps_stage.plan.tables.iter().map(|t| t.slot).collect();
        let root_slot = ps_stage
            .plan
            .tables
            .iter()
            .find(|t| t.used.iter().any(|u| target_dwords.contains(&u.table_offset_dwords)))
            .or_else(|| ps_stage.plan.tables.first())
            .map_or(0u8, |t| t.slot);
        let table = match self.roots_ref(false).get(usize::from(root_slot)) {
            Some(&Root::Table(t)) => t,
            _ => 0,
        };
        let Some(vh) = self.view_heap() else {
            tracing::info!(pipeline = %p.name, root_slot, ?plan_slots, "pbr_probe: no view heap");
            return;
        };
        let Some(host) = vh.host() else {
            tracing::info!(pipeline = %p.name, root_slot, ?plan_slots, "pbr_probe: no host heap");
            return;
        };
        let Some(first) = vh.index(table) else {
            tracing::info!(
                pipeline = %p.name,
                root_slot,
                ?plan_slots,
                table = format_args!("{table:#x}"),
                "pbr_probe: table not in view heap"
            );
            return;
        };
        let heap_key = std::ptr::from_ref(vh) as usize;
        tracing::info!(
            pipeline = %p.name,
            root_slot,
            ?plan_slots,
            table = format_args!("{table:#x}"),
            first,
            lists = ps_stage.plan.lists,
            "pbr_probe: inspecting 1cd9bc634417a981 PS descriptor table"
        );
        let slots = [
            (21u32, "slot21", false),
            (57u32, "pbr-slot57-specgi", true),
            (95u32, "pbr-slot95-shadowmask", true),
            (126u32, "pbr-slot126-diffgi", true),
            (178u32, "slot178", false),
        ];
        for (k, label, is_image) in slots {
            let dst_slot = first + k;
            let Some(h) = vh.handle(dst_slot) else {
                tracing::info!(slot = k, label, dst_slot, "pbr_probe: missing handle");
                continue;
            };
            let (key, view) = crate::descriptor::view_with_key(h);
            let Some(view) = view else {
                tracing::info!(slot = k, label, dst_slot, handle = format_args!("{h:#x}"), "pbr_probe: null view");
                continue;
            };
            let mut host_slot = if dst_slot < host.count() {
                dst_slot
            } else {
                self.overflow_slots.get(&(heap_key, dst_slot, key)).copied().unwrap_or(host.title_null())
            };
            if let View::Constant(addr, size) = view {
                if let Some(&cached) = self.cbv_slots.get(&(heap_key, addr, size)) {
                    host_slot = cached;
                }
                let copy_len = usize::min(size as usize, 256);
                let mut cpu_bytes = vec![0u8; copy_len];
                let cpu_ok = copy_len > 0 && crate::host::read_into(addr as *const u8, &mut cpu_bytes);
                if !cpu_ok {
                    cpu_bytes.clear();
                }
                let gpu_src = if let Some(fed) = crate::heapfeed::copy_holding(addr, u64::from(size)) {
                    let off = fed.offset(addr);
                    let buf = fed.buffer;
                    list.hold_copy(&fed);
                    Some((buf, off))
                } else if let Some(shadow) = self.memo.find(addr, u64::from(size)) {
                    let off = shadow.offset(addr);
                    let buf = shadow.buffer;
                    list.hold_copy(shadow);
                    Some((buf, off))
                } else {
                    None
                };
                tracing::info!(
                    slot = k,
                    label,
                    kind = "Constant",
                    addr = format_args!("{addr:#x}"),
                    size,
                    host_slot,
                    gpu_buf = ?gpu_src.map(|(b, off)| (b.index(), off)),
                    in_upload_block = self.in_upload_block(addr),
                    "pbr_probe: resolved slot"
                );
                list.note_probe_buffer(label.to_owned(), addr, size, gpu_src, cpu_bytes);
                continue;
            }
            if is_image {
                let placed = crate::descriptor::host::placed_texture(&view);
                let shown = placed.as_ref().unwrap_or(&view);
                let resolved = match shown {
                    View::Shader(r, desc_words) if *r != 0 => {
                        crate::resource::host_copy(*r as This).map(|c| (c.image, *desc_words, "Shader"))
                    }
                    View::Unordered(r, _, desc_words) if *r != 0 => {
                        crate::resource::host_copy(*r as This).map(|c| (c.image, *desc_words, "Unordered"))
                    }
                    _ => None,
                };
                if let Some((img, desc_words, kind)) = resolved {
                    let desc = backend.image_desc(img);
                    let fmt = desc_words
                        .map(|w| DxgiFormat(crate::resource::pc_format(w[0])))
                        .filter(|f| f.0 != 0)
                        .unwrap_or(desc.format);
                    tracing::info!(
                        slot = k,
                        label,
                        kind,
                        placed = placed.is_some(),
                        image_id = img.index(),
                        width = desc.width,
                        height = desc.height,
                        format = fmt.0,
                        base_format = desc.format.0,
                        host_slot,
                        "pbr_probe: resolved slot"
                    );
                    if desc.width > 0 && desc.height > 0 {
                        list.note_probe_target(img, desc.width as u32, desc.height, fmt, label.to_owned());
                    }
                } else {
                    tracing::info!(slot = k, label, host_slot, ?view, "pbr_probe: unresolved image slot");
                }
                continue;
            }
            if let Some((found, addr, len)) = crate::descriptor::host::buffer_copy(&view) {
                let shadow = found.shared();
                let off = shadow.offset(addr);
                let buf = shadow.buffer;
                list.hold_copy(&shadow);
                let copy_len = usize::min(len as usize, 256);
                let mut cpu_bytes = vec![0u8; copy_len];
                let cpu_ok = copy_len > 0 && crate::host::read_into(addr as *const u8, &mut cpu_bytes);
                if !cpu_ok {
                    cpu_bytes.clear();
                }
                let size_u32 = len.min(u64::from(u32::MAX)) as u32;
                tracing::info!(
                    slot = k,
                    label,
                    kind = "BufferView",
                    addr = format_args!("{addr:#x}"),
                    size = size_u32,
                    host_slot,
                    gpu_buf = ?(buf.index(), off),
                    "pbr_probe: resolved slot"
                );
                list.note_probe_buffer(label.to_owned(), addr, size_u32, Some((buf, off)), cpu_bytes);
            } else {
                tracing::info!(slot = k, label, host_slot, ?view, "pbr_probe: unresolved buffer slot");
            }
        }
    }

    pub(super) fn targets_used(&mut self, list: &HostList) {
        if self.targets_noted {
            return;
        }
        for &t in &self.target_resources {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth_resource != 0 {
            crate::list::uses(list, self.depth_resource as This, self.depth_state);
        }
        self.targets_noted = true;
    }
}
