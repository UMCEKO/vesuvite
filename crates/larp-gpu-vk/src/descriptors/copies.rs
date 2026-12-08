use super::*;

const BINDING_BITS: [(SlotMask, u32); 7] = [
    (SlotMask::SAMPLED_IMAGE, BIND_SAMPLED_IMAGE),
    (SlotMask::STORAGE_IMAGE, BIND_STORAGE_IMAGE),
    (SlotMask::STORAGE_BUFFER, BIND_STORAGE_BUFFER),
    (SlotMask::UNIFORM_TEXEL, BIND_UNIFORM_TEXEL),
    (SlotMask::STORAGE_TEXEL, BIND_STORAGE_TEXEL),
    (SlotMask::TLAS, BIND_TLAS),
    (SlotMask::SAMPLER, BIND_SAMPLER_HEAP),
];

impl DescriptorManager {
    pub fn copy_descriptors_simple(
        &self,
        dst_heap: DescHeapHandle,
        dst_slot: u32,
        src_heap: DescHeapHandle,
        src_slot: u32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let (src_entry, dst_entry) = {
            let heaps = self.heaps.read().unwrap();
            let Some(s) = heaps.get(&src_heap).cloned() else {
                return;
            };
            let Some(d) = heaps.get(&dst_heap).cloned() else {
                return;
            };
            (s, d)
        };
        if src_entry.kind != dst_entry.kind {
            return;
        }
        let max_count = count
            .min(src_entry.count.saturating_sub(src_slot))
            .min(dst_entry.count.saturating_sub(dst_slot));
        if max_count == 0 {
            return;
        }

        let mut stripes = StripeMask::default();
        stripes.insert_range(src_slot, max_count);
        stripes.insert_range(dst_slot, max_count);
        let has_tlas =
            copy_range_has_tlas(self.tlas_needs_serial, self.tlas_slots, src_slot, dst_slot);

        if max_count == 1 {
            self.with_set0_lock(stripes, has_tlas, |ctx| {
                let mask = src_entry.slots.load(src_slot as usize);
                if !mask.is_empty() && src_slot != dst_slot {
                    let mut copies = [Set0Copy {
                        binding: 0,
                        src_elem: 0,
                        dst_elem: 0,
                        count: 0,
                    }; 7];
                    let mut len = 0usize;
                    for (bit, binding) in BINDING_BITS {
                        if !mask.contains(bit) {
                            continue;
                        }
                        if bit == SlotMask::TLAS
                            && (src_slot >= self.tlas_slots || dst_slot >= self.tlas_slots)
                        {
                            continue;
                        }
                        copies[len] = Set0Copy {
                            binding,
                            src_elem: src_slot,
                            dst_elem: dst_slot,
                            count: 1,
                        };
                        len += 1;
                    }
                    if len > 0 {
                        ctx.apply(&[], &copies[..len]);
                    }
                }
                dst_entry.slots.store(dst_slot as usize, mask);
            });
            return;
        }

        let mut src_masks = Vec::with_capacity(max_count as usize);
        let mut copies = Vec::with_capacity(max_count as usize);
        self.with_set0_lock(stripes, has_tlas, |ctx| {
            for s in src_slot..src_slot + max_count {
                src_masks.push(src_entry.slots.load(s as usize));
            }
            let reverse = dst_slot > src_slot;
            for step in 0..max_count as usize {
                let i = if reverse {
                    max_count as usize - 1 - step
                } else {
                    step
                };
                let mask = src_masks[i];
                if mask.is_empty() {
                    continue;
                }
                let s_idx = src_slot + i as u32;
                let d_idx = dst_slot + i as u32;
                if s_idx == d_idx {
                    continue;
                }
                for (bit, binding) in BINDING_BITS {
                    if !mask.contains(bit) {
                        continue;
                    }
                    if bit == SlotMask::TLAS
                        && (s_idx >= self.tlas_slots || d_idx >= self.tlas_slots)
                    {
                        continue;
                    }
                    copies.push(Set0Copy {
                        binding,
                        src_elem: s_idx,
                        dst_elem: d_idx,
                        count: 1,
                    });
                }
            }
            if !copies.is_empty() {
                ctx.apply(&[], &copies);
            }
            for (i, &mask) in src_masks.iter().enumerate() {
                dst_entry.slots.store(dst_slot as usize + i, mask);
            }
        });
    }

    pub(super) fn alloc_static_sampler_set(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> BackendResult<vk::DescriptorSet> {
        let mut pools = self.static_sampler_pools.lock().unwrap();
        let layouts = [layout];
        if let Some(&pool) = pools.last() {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            if let Ok(sets) = unsafe { self.device.raw.allocate_descriptor_sets(&info) } {
                return Ok(sets[0]);
            }
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(256 * 64)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(256)
            .pool_sizes(&pool_sizes);
        let new_pool = unsafe {
            self.device
                .raw
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| vk_err("create static sampler pool", e))?
        };
        pools.push(new_pool);

        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(new_pool)
            .set_layouts(&layouts);
        let sets = unsafe {
            self.device
                .raw
                .allocate_descriptor_sets(&info)
                .map_err(|e| vk_err("allocate static sampler set", e))?
        };
        Ok(sets[0])
    }
}
