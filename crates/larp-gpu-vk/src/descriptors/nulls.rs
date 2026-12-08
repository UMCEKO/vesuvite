use super::*;

const NULL_WRITES_MAX: usize = 6;

impl DescriptorManager {
    // Null descriptors of every kind for one slot; the TLAS entry depends on ray-query support.
    fn null_view_writes(&self, slot: u32) -> ([Set0Write; NULL_WRITES_MAX], usize) {
        let image = Set0Src::Image {
            view: self.null_res.image_view,
            image_id: None,
        };
        let buffer = self.null_buffer_src();
        let texel = self.null_texel_src();
        let at = |binding, src| Set0Write {
            binding,
            elem: slot,
            src,
        };
        let mut writes = [at(BIND_SAMPLED_IMAGE, image); NULL_WRITES_MAX];
        writes[1] = at(BIND_STORAGE_IMAGE, image);
        writes[2] = at(BIND_STORAGE_BUFFER, buffer);
        writes[3] = at(BIND_UNIFORM_TEXEL, texel);
        writes[4] = at(BIND_STORAGE_TEXEL, texel);
        let mut len = 5usize;
        if self.device.has_ray_query && self.device.has_robustness2 && slot < self.tlas_slots {
            writes[len] = at(BIND_TLAS, self.null_accel_src());
            len += 1;
        } else if !self.device.has_ray_query && slot == 0 {
            writes[len] = Set0Write {
                binding: BIND_TLAS,
                elem: 0,
                src: buffer,
            };
            len += 1;
        }
        (writes, len)
    }

    fn null_accel_src(&self) -> Set0Src {
        Set0Src::Accel {
            handle: vk::AccelerationStructureKHR::null(),
            addr: 0,
        }
    }

    pub(super) fn write_all_null_views(&self, heap: DescHeapHandle, slot: u32, mask: SlotMask) {
        self.write_all_null_views_target(NullWriteTarget::HeapSlot(heap, mask), slot);
    }

    pub(super) fn write_all_null_views_target(&self, target: NullWriteTarget, slot: u32) {
        let (writes, len) = self.null_view_writes(slot);
        match target {
            NullWriteTarget::Init(bind) => self.init_write(bind, &writes[..len]),
            NullWriteTarget::HeapSlot(heap, mask) => {
                self.update_set0_slot(heap, slot, mask, &writes[..len]);
            }
        }
    }

    pub(super) fn write_null_buffer(&self, heap: DescHeapHandle, slot: u32) {
        self.write_all_null_views(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_TEXEL,
        );
    }

    // Init-only: bypasses the ring and the stripe counters, so every frame slot starts clean.
    fn init_write(&self, bind: Set0Bind, writes: &[Set0Write]) {
        match (self.descbuf.as_ref(), bind) {
            (Some(db), Set0Bind::Region(0)) => {
                for w in writes {
                    db.commit(&db.prepare(&self.device, w));
                }
            }
            (None, Set0Bind::Set(set)) => apply_classic(&self.device, set, writes, &[]),
            (db, bind) => unreachable!(
                "set0 init into {bind:?} does not match descriptor-buffer mode {}",
                db.is_some()
            ),
        }
    }

    // Runs before the manager is shared, so no set0 lock is needed and no write counter moves.
    pub(super) fn init_set0(&self, fallback: vk::Sampler) {
        match self.descbuf.as_ref() {
            Some(db) => {
                self.init_set0_defaults(Set0Bind::Region(0), fallback);
                // The GPU buffer starts uninitialized, so the first upload must carry the whole layout.
                db.mark_all_dirty();
            }
            None => {
                for &bind in self.set0_binds.iter() {
                    self.init_set0_defaults(bind, fallback);
                }
            }
        }
    }

    // Init-time fill of a fresh set: fallback samplers, null views at both slot ends, last TLAS slot.
    fn init_set0_defaults(&self, bind: Set0Bind, fallback: vk::Sampler) {
        let samplers: Vec<Set0Write> = (0..self.sampler_slots)
            .map(|elem| Set0Write {
                binding: BIND_SAMPLER_HEAP,
                elem,
                src: Set0Src::Sampler(fallback),
            })
            .collect();
        self.init_write(bind, &samplers);
        self.write_all_null_views_target(NullWriteTarget::Init(bind), 0);
        if self.view_slots > 1 {
            self.write_all_null_views_target(NullWriteTarget::Init(bind), self.view_slots - 1);
        }
        let tlas_count = self.tlas_slots;
        if self.device.has_ray_query
            && self.device.has_robustness2
            && tlas_count > 1
            && tlas_count != self.view_slots
        {
            let write = Set0Write {
                binding: BIND_TLAS,
                elem: tlas_count - 1,
                src: self.null_accel_src(),
            };
            self.init_write(bind, &[write]);
        }
    }
}
