#[allow(unused_imports)]
use super::*;

impl HostHeap {
    pub(super) fn make_from(&self, index: u32, handle: u64, by: By, again: bool) -> Option<View> {
        let for_draw = by == By::Draw;
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            return None;
        }
        let idx = index as usize;
        let _shared = self.write_lock.read().unwrap_or_else(|e| e.into_inner());
        let _slot_lock = self.slot_locks[idx & (SLOT_LOCK_STRIPES - 1)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let slot = &self.made[idx];
        let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
        let key = (u64::from(generation) << 32) | u64::from(i);
        if !again
            && for_draw
            && tag == VIEW_TAG
            && key != 0
            && slot.load(Relaxed) == 0
            && self.is_failed_this_frame(idx, key)
        {
            return None;
        }
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let current = if view.is_some() { key } else { 0 };
        if !self.sampler
            && (again || slot.load(Relaxed) != current)
            && crate::texevents::freed_held(handle, view.as_ref(), for_draw)
        {
            return view;
        }
        let Some(view) = view else {
            if slot.load(Relaxed) != 0 {
                slot.store(0, Release);
                self.make_null(index);
                self.note_buffer(index, None, !for_draw);
                if !self.sampler {
                    crate::texevents::not_shown(handle);
                }
                self.inval_seq.fetch_add(1, Release);
            } else if for_draw {
                self.note_buffer(index, None, false);
                self.set_buffer_shadow(index, None);
            } else if !self.sampler {
                crate::texevents::not_held(handle);
            }
            if for_draw && tag == VIEW_TAG && key != 0 {
                self.note_failed(idx, key);
            } else {
                self.clear_failed(idx);
            }
            return None;
        };
        if !again && slot.load(Relaxed) == key {
            self.clear_failed(idx);
            if !for_draw && !self.sampler {
                crate::texevents::record_as_made(handle);
            }
        } else {
            let event = !self.sampler && crate::texevents::takes(&view);
            let mut making = None;
            let mut judged = None;
            if event {
                match crate::texevents::hold(handle, key, &view, for_draw) {
                    crate::texevents::Hold::Keep => {
                        self.clear_failed(idx);
                        if again && slot.load(Relaxed) == key {
                            slot.store(REMADE_AWAY, Release);
                        }
                        return Some(view);
                    }
                    crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                }
            } else if !self.sampler {
                if view.is_buffer() && slot.load(Relaxed) == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            self.note_buffer(index, Some(&view), !for_draw);
            let waiting = if for_draw || self.sampler { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    crate::descriptor::stated_late(texture);
                }
                by == By::Drain
            });
            if let Some(texture) = waiting {
                crate::descriptor::wait_for(texture, handle);
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    crate::descriptor::stated_late(texture);
                }
            }
            let prev = slot.load(Relaxed);
            let had_kept = self.keeps(index);
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            let mut tracked_shadow: Option<(Arc<crate::shadow::Shadow>, bool)> = None;
            let kept = if later {
                None
            } else if let Some(title) = crate::descriptor::structure_address(&view) {
                crate::rt::show(handle, title, self.handle, index)
                    .map(|b| (Some(KeptResource::Buffer(KeptBuffer::new(b))), 0))
            } else if let Some(found) = judged {
                let event = make_event_found(self.handle, index, found.take());
                match (&event, making) {
                    (None, _) => {
                        crate::texevents::unshown(handle);
                    }
                    (Some(_), Some(m)) => crate::texevents::slot_made(m),
                    (Some(_), None) => {}
                }
                event.map(|(kept, _)| (kept, 0))
            } else {
                make_inner(&view, self.handle, index, Some(&mut tracked_shadow))
            };
            if kept.is_some() {
                self.mark_written(index);
            } else if !self.sampler && (!self.is_written(index) || prev != 0 || had_kept || !later) {
                null_for(&view, self.handle, index);
                self.mark_written(index);
                #[cfg(test)]
                self.null_writes.fetch_add(1, Relaxed);
            }
            self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
            self.keep(index, kept.as_ref().and_then(|k| k.0.clone()));
            self.set_buffer_shadow(index, tracked_shadow);
            let uncached_cbv = matches!(view, View::Constant(..))
                && matches!(kept.as_ref().and_then(|k| k.0.as_ref()), Some(KeptResource::Owned(_)));
            let failed = kept.is_none() && !later;
            if for_draw && failed && key != 0 {
                self.note_failed(idx, key);
            } else {
                self.clear_failed(idx);
            }
            let new_key = if kept.is_none() || later || uncached_cbv { 0 } else { key };
            slot.store(new_key, Release);
            if (prev != 0 && prev != new_key) || (had_kept && prev != new_key) || by == By::Drain || again {
                self.inval_seq.fetch_add(1, Release);
            }
            if for_draw && failed {
                return None;
            }
        }
        Some(view)
    }

    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        let _ = self.make_from(index, handle, by, true);
    }

    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, image: ImageId) -> bool {
        if index >= self.count {
            return false;
        }
        let idx = index as usize;
        let _shared = self.write_lock.read().unwrap_or_else(|e| e.into_inner());
        let _slot_lock = self.slot_locks[idx & (SLOT_LOCK_STRIPES - 1)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let shows = self.keeps(index)
            && self.kept.get(idx).is_some_and(|k| {
                *k.lock().unwrap_or_else(|e| e.into_inner()) == Some(KeptResource::Image(image))
            });
        if !shows || !crate::texevents::linger_over(handle) {
            return false;
        }
        self.clear_failed(idx);
        if let Some(slot) = self.made.get(idx) {
            let key = slot.swap(0, AcqRel);
            if key != 0 {
                match view_at(key as u32, (key >> 32) as u32) {
                    Some(view) => null_for(&view, self.handle, index),
                    None => null_view(self.handle, index),
                }
                self.mark_written(index);
            }
        }
        self.keep(index, None);
        self.set_buffer_shadow(index, None);
        self.set_shift(index, 0);
        self.inval_seq.fetch_add(1, Release);
        true
    }

    pub(crate) fn copy_simple(&self, dst_slot: u32, src_heap: &HostHeap, src_slot: u32, count: u32) {
        if let Some(b) = crate::backend::backend() {
            b.copy_descriptors_simple(self.handle, dst_slot, src_heap.handle, src_slot, count);
        }
        for i in 0..count {
            self.mark_written(dst_slot + i);
        }
    }
}
