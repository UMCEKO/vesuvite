#[allow(unused_imports)]
use super::*;

impl State {
    pub(super) fn refresh_view(&mut self, list: &HostList, key: u64, view: &crate::descriptor::View, stores: bool) -> bool {
        use crate::descriptor::View;
        match view {
            View::Sampler(_)
            | View::ConsoleSampler(_)
            | View::Constant(0, _)
            | View::Constant(_, 0)
            | View::Shader(0, _)
            | View::Unordered(0, _, _) => return true,
            _ => {}
        }
        if key != 0 {
            if self.seen_refresh_rw.contains(&key) {
                return true;
            }
            if !stores && self.seen_refresh_ro.contains(&key) {
                return true;
            }
        }
        let _t = DumpTimer::start(&DUMP_REFRESH_VIEW_NS);
        if _t.0.is_some() {
            DUMP_REFRESH_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        if let View::Constant(addr, size) = view {
            if let Some(s) = self.memo.find(*addr, u64::from(*size)) {
                let len = u64::from(*size).min(s.left(*addr));
                if len > 0 {
                    s.refresh(list, *addr, len, Ask::sized(Who::TableCbv, len));
                }
            }
            if key != 0 {
                self.seen_refresh_rw.insert(key);
            }
            return key != 0;
        }
        if let Some((shadow, addr, len)) = crate::descriptor::host::buffer_copy(view) {
            let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
            let who = if uav { Who::TableUav } else { Who::TableSrv };
            if shadow.only_held() {
                shadow.owned_use(list, addr, len, Ask::sized(who, len));
            } else {
                shadow.refresh(list, addr, len, Ask::sized(who, len));
            }
            if uav && stores {
                shadow.gpu_writes(list, addr, len);
            }
            if key != 0 {
                if !uav || stores {
                    self.seen_refresh_rw.insert(key);
                } else {
                    self.seen_refresh_ro.insert(key);
                }
            }
            return key != 0;
        }
        let placed = crate::descriptor::host::placed_texture(view);
        let shown = placed.as_ref().unwrap_or(view);
        let mut cacheable = false;
        match shown {
            View::Shader(r, _) if *r != 0 => {
                let this = *r as This;
                let side = crate::descriptor::host::TextureSide::of(shown, placed.is_some());
                if let Some(source) = side.alias {
                    let _ = crate::texture::alias(list, this, source as This);
                }
                if let Some(copy) = &side.copy {
                    list.uses(this, copy, 0x40 | 0x80);
                    cacheable = side.alias.is_none();
                }
            }
            View::Unordered(r, _, desc_words) if *r != 0 => {
                let this = *r as This;
                let side = crate::descriptor::host::TextureSide::of(shown, placed.is_some());
                if let Some(copy) = &side.copy {
                    list.uses(this, copy, 0x8);
                    if let Some(twin) = &side.twin {
                        list.holds_twin(twin);
                        crate::descriptor::host::mark_twin_uav_written(twin, desc_words.as_ref());
                    } else {
                        cacheable = true;
                    }
                }
            }
            View::Placed(unordered, resource, _) => {
                if resource[0] == 1 {
                    if key != 0 {
                        if !*unordered || stores {
                            self.seen_refresh_rw.insert(key);
                        } else {
                            self.seen_refresh_ro.insert(key);
                        }
                    }
                    return key != 0;
                }
                cacheable = crate::texevents::takes(view);
            }
            _ => {}
        }
        if key != 0 && cacheable {
            self.seen_refresh_rw.insert(key);
            return true;
        }
        false
    }

    pub(super) fn mirror_pending_heap_buffers(&mut self, list: &HostList, stores: bool) {
        let Some(vh) = self.view_heap() else { return };
        let Some(host) = vh.host() else { return };
        if !host.has_buffer_changes() {
            return;
        }
        for slot in host.buffer_changes() {
            if let Some(h) = vh.handle(slot)
                && let Some(view) = mirror_timed(host, slot, h)
            {
                let key = host.made_key(slot);
                let _ = self.refresh_view(list, key, &view, stores);
            }
        }
    }

    pub(super) fn refresh_heap_buffers(&mut self, list: &HostList, stores: bool) {
        let Some(vh) = self.view_heap() else { return };
        let Some(host) = vh.host() else { return };
        self.mirror_pending_heap_buffers(list, stores);
        let frame = crate::frame::current().saturating_add(1);
        if !host.claim_frame_refresh(frame, stores) {
            return;
        }
        let mut scratch = std::mem::take(&mut self.scratch_heap_shadows);
        host.active_buffer_shadows_access(&mut scratch);
        static WHOLE: std::sync::Mutex<Option<crate::host::FastMap<u64, u64>>> = std::sync::Mutex::new(None);
        for (shadow, has_uav) in &scratch {
            let (start, len) = shadow.span();
            if len == 0 {
                continue;
            }
            let skip_refresh = if shadow.unwatched() {
                let mut whole_guard = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
                let whole = whole_guard.get_or_insert_with(Default::default);
                let id = shadow.id();
                if whole.get(&id).is_some_and(|&last| frame <= last) {
                    true
                } else {
                    whole.insert(id, frame);
                    false
                }
            } else {
                false
            };
            if !skip_refresh {
                shadow.refresh(list, start, len, Ask::sizeless(Who::HeapViews));
            }
            if stores && *has_uav {
                shadow.gpu_writes(list, start, len);
            }
        }
        scratch.clear();
        self.scratch_heap_shadows = scratch;
    }
}
