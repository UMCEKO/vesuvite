use super::*;

impl DescriptorManager {
    pub fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_cbv slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        if desc.buffer_location == 0 || desc.size_in_bytes == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let resolved = self
            .resources
            .resolve_buffer_va(desc.buffer_location)
            .map(|(buffer, offset, max_range)| {
                let (aligned_offset, range) = resolve_cbv_range(
                    offset,
                    max_range,
                    desc.size_in_bytes,
                    self.device.min_storage_buffer_offset_alignment,
                );
                (buffer, aligned_offset, range)
            });
        if let Some((buffer, offset, range)) = resolved {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(if range == 0 { vk::WHOLE_SIZE } else { range })];
            let mut write = vk::WriteDescriptorSet::default()
                .dst_binding(BIND_STORAGE_BUFFER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info);
            self.update_set0_slot(
                heap,
                slot,
                SlotMask::STORAGE_BUFFER,
                std::slice::from_mut(&mut write),
            );
        } else {
            self.write_null_buffer(heap, slot);
        }
    }

    pub fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_srv_buffer slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.write_null_buffer(heap, slot);
            return;
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = if desc.byte_offset != 0 {
                desc.byte_offset
            } else {
                desc.first_element.saturating_mul(bpe)
            };
            if offset >= entry.desc.width {
                self.write_null_srv(heap, slot, 1, desc.format);
                return;
            }
            let avail = entry.desc.width.saturating_sub(offset);
            let range = if desc.num_elements == 0 {
                vk::WHOLE_SIZE
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                self.write_null_srv(heap, slot, 1, desc.format);
                return;
            }
            match self
                .resources
                .get_or_create_buffer_view(buffer, vk_fmt, offset, range)
            {
                Ok(view) => {
                    let views = [view];
                    let align = self.device.min_storage_buffer_offset_alignment.max(1);
                    let aligned_offset = (offset / align) * align;
                    let delta = offset - aligned_offset;
                    let buf_avail = entry.desc.width.saturating_sub(aligned_offset);
                    let raw_buf_range = if desc.num_elements == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        (desc.num_elements as u64)
                            .saturating_mul(bpe)
                            .saturating_add(delta)
                            .min(buf_avail)
                    };
                    let buf_range = clamp_storage_buffer_range(
                        raw_buf_range,
                        buf_avail,
                        self.device.max_storage_buffer_range,
                    );
                    let buf_info = [vk::DescriptorBufferInfo::default()
                        .buffer(entry.buffer)
                        .offset(aligned_offset)
                        .range(buf_range)];
                    let mut writes = [vk::WriteDescriptorSet::default(); 2];
                    writes[0] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_UNIFORM_TEXEL)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&views);
                    let mut len = 1usize;
                    let mut mask = SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes[len] = vk::WriteDescriptorSet::default()
                            .dst_binding(BIND_STORAGE_BUFFER)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&buf_info);
                        len += 1;
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
                }
                Err(e) => {
                    self.warn_limited(format_args!(
                        "write_srv_buffer view failed slot={slot} fmt={vk_fmt:?}: {e}"
                    ));
                }
            }
            return;
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let offset = if desc.byte_offset != 0 {
            desc.byte_offset
        } else {
            desc.first_element.saturating_mul(elem_size)
        };
        let clamped_offset = offset.min(entry.desc.width);
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (clamped_offset / align) * align;
        let delta = clamped_offset - aligned_offset;
        let avail = entry.desc.width.saturating_sub(aligned_offset);
        let range = if desc.num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            (desc.num_elements as u64)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let buf_range =
            clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(entry.buffer)
            .offset(aligned_offset)
            .range(buf_range)];
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_BUFFER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        self.update_set0_slot(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER,
            std::slice::from_mut(&mut write),
        );
    }

    pub fn write_srv_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_srv_image slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.write_null_srv(heap, slot, desc.dimension, desc.format);
            return;
        };

        let is_depth_img = entry
            .aspect
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let eff_dxgi = if desc.format == DxgiFormat::UNKNOWN {
            entry.desc.format
        } else {
            desc.format
        };
        let mut vk_fmt = if desc.format == DxgiFormat::UNKNOWN || is_depth_img {
            entry.vk_format
        } else {
            dxgi_to_vk_format(desc.format, false)
        };
        let view_type = srv_dimension_to_vk(desc.dimension);
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);
        let mip_count = if desc.mip_levels == 0 || desc.mip_levels == u32::MAX {
            vk::REMAINING_MIP_LEVELS
        } else {
            desc.mip_levels
        };
        let base_layer = if view_type == vk::ImageViewType::TYPE_3D {
            0
        } else {
            desc.first_array_slice
        };
        let layer_count = resolve_srv_layer_count(
            view_type,
            base_layer,
            desc.array_size,
            entry.desc.depth_or_array_size as u32,
        );
        let mut swizzle = decode_component_mapping(desc.component_mapping, aspect);
        if (vk_fmt == vk::Format::A8_UNORM_KHR || eff_dxgi == DxgiFormat::A8_UNORM)
            && !self.device.has_maintenance5
        {
            vk_fmt = vk::Format::R8_UNORM;
            swizzle = vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            };
        }
        if matches!(eff_dxgi.0, 88 | 92 | 93) {
            swizzle.a = vk::ComponentSwizzle::ONE;
        }
        let srv_layout = vk::ImageLayout::GENERAL;

        match self.resources.get_or_create_image_view_with_usage(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.most_detailed_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::SAMPLED,
        ) {
            Ok(view) => {
                let info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(srv_layout)];
                let mut write = vk::WriteDescriptorSet::default()
                    .dst_binding(BIND_SAMPLED_IMAGE)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&info);
                self.update_set0_slot(
                    heap,
                    slot,
                    SlotMask::SAMPLED_IMAGE,
                    std::slice::from_mut(&mut write),
                );
            }
            Err(e) => {
                self.warn_limited(format_args!(
                    "write_srv_image view failed slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"
                ));
            }
        }
    }

    pub fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) {
        if !self.device.has_ray_query {
            return;
        }
        if slot >= self.tlas_slots {
            self.warn_limited(format_args!(
                "write_srv_accel_struct slot {slot} >= tlas_slots {}",
                self.tlas_slots
            ));
            return;
        }
        let accel = self
            .tlas_by_va
            .read()
            .unwrap()
            .get(&tlas_gpu_va)
            .copied()
            .unwrap_or(vk::AccelerationStructureKHR::null());
        if accel == vk::AccelerationStructureKHR::null() && !self.device.has_robustness2 {
            self.update_set0_slot(heap, slot, SlotMask::EMPTY, &mut []);
            return;
        }
        let accels = [accel];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&accels);
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_TLAS)
            .dst_array_element(slot)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut as_write);
        self.update_set0_slot(heap, slot, SlotMask::TLAS, std::slice::from_mut(&mut write));
    }

    pub fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_uav_buffer slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }

        let Some(entry) = self.resources.get_buffer(buffer) else {
            self.write_null_buffer(heap, slot);
            return;
        };

        let is_raw = (desc.flags & 1) != 0;
        let is_typed =
            !is_raw && desc.structure_byte_stride == 0 && desc.format != DxgiFormat::UNKNOWN;
        if is_typed {
            let vk_fmt = dxgi_to_vk_format(desc.format, false);
            let bpe = dxgi_format_bytes(desc.format).max(1) as u64;
            let offset = desc.first_element.saturating_mul(bpe);
            if offset >= entry.desc.width {
                self.write_null_uav(heap, slot, 1, desc.format);
                return;
            }
            let avail = entry.desc.width.saturating_sub(offset);
            let range = if desc.num_elements == 0 {
                vk::WHOLE_SIZE
            } else {
                (desc.num_elements as u64).saturating_mul(bpe).min(avail)
            };
            if range == 0 {
                self.write_null_uav(heap, slot, 1, desc.format);
                return;
            }
            match self
                .resources
                .get_or_create_buffer_view(buffer, vk_fmt, offset, range)
            {
                Ok(view) => {
                    let views = [view];
                    let align = self.device.min_storage_buffer_offset_alignment.max(1);
                    let aligned_offset = (offset / align) * align;
                    let delta = offset - aligned_offset;
                    let buf_avail = entry.desc.width.saturating_sub(aligned_offset);
                    let raw_buf_range = if desc.num_elements == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        (desc.num_elements as u64)
                            .saturating_mul(bpe)
                            .saturating_add(delta)
                            .min(buf_avail)
                    };
                    let buf_range = clamp_storage_buffer_range(
                        raw_buf_range,
                        buf_avail,
                        self.device.max_storage_buffer_range,
                    );
                    let buf_info = [vk::DescriptorBufferInfo::default()
                        .buffer(entry.buffer)
                        .offset(aligned_offset)
                        .range(buf_range)];
                    let mut writes = [vk::WriteDescriptorSet::default(); 3];
                    writes[0] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_STORAGE_TEXEL)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                        .texel_buffer_view(&views);
                    writes[1] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_UNIFORM_TEXEL)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&views);
                    let mut len = 2usize;
                    let mut mask = SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes[len] = vk::WriteDescriptorSet::default()
                            .dst_binding(BIND_STORAGE_BUFFER)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&buf_info);
                        len += 1;
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
                }
                Err(e) => {
                    self.warn_limited(format_args!(
                        "write_uav_buffer view failed slot={slot} fmt={vk_fmt:?}: {e}"
                    ));
                }
            }
            return;
        }

        let elem_size = if desc.structure_byte_stride > 0 {
            desc.structure_byte_stride as u64
        } else if is_raw {
            4
        } else {
            dxgi_format_bytes(desc.format).max(4) as u64
        };
        let clamped_offset = desc
            .first_element
            .saturating_mul(elem_size)
            .min(entry.desc.width);
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (clamped_offset / align) * align;
        let delta = clamped_offset - aligned_offset;
        let avail = entry.desc.width.saturating_sub(aligned_offset);
        let range = if desc.num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            (desc.num_elements as u64)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let buf_range =
            clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(entry.buffer)
            .offset(aligned_offset)
            .range(buf_range)];
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_BUFFER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        self.update_set0_slot(
            heap,
            slot,
            SlotMask::STORAGE_BUFFER,
            std::slice::from_mut(&mut write),
        );
    }

    pub fn write_uav_image(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_uav_image slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let Some(entry) = self.resources.get_image(image) else {
            self.write_null_uav(heap, slot, desc.dimension, desc.format);
            return;
        };

        let vk_fmt = if desc.format == DxgiFormat::UNKNOWN {
            entry.vk_format
        } else {
            dxgi_to_vk_format(
                desc.format,
                entry.aspect.contains(vk::ImageAspectFlags::DEPTH),
            )
        };
        let (view_type, base_layer, layer_count) = resolve_uav_view_layers(
            uav_dimension_to_vk(desc.dimension),
            desc.first_array_slice,
            desc.array_size,
        );
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);

        match self.resources.get_or_create_image_view_with_usage(
            image,
            view_type,
            vk_fmt,
            aspect,
            desc.mip_slice,
            1,
            base_layer,
            layer_count,
            vk::ComponentMapping::default(),
            vk::ImageUsageFlags::STORAGE,
        ) {
            Ok(view) => {
                let storage_info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let sampled_info = if entry.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                    self.resources
                        .get_or_create_image_view_with_usage(
                            image,
                            view_type,
                            vk_fmt,
                            aspect,
                            desc.mip_slice,
                            1,
                            base_layer,
                            layer_count,
                            vk::ComponentMapping::default(),
                            vk::ImageUsageFlags::SAMPLED,
                        )
                        .ok()
                        .map(|sv| {
                            [vk::DescriptorImageInfo::default()
                                .image_view(sv)
                                .image_layout(vk::ImageLayout::GENERAL)]
                        })
                } else {
                    None
                };
                let mut writes = [vk::WriteDescriptorSet::default(); 2];
                writes[0] = vk::WriteDescriptorSet::default()
                    .dst_binding(BIND_STORAGE_IMAGE)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&storage_info);
                let mut len = 1usize;
                let mut mask = SlotMask::STORAGE_IMAGE;
                if let Some(ref s_info) = sampled_info {
                    writes[len] = vk::WriteDescriptorSet::default()
                        .dst_binding(BIND_SAMPLED_IMAGE)
                        .dst_array_element(slot)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(s_info);
                    len += 1;
                    mask |= SlotMask::SAMPLED_IMAGE;
                }
                self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
            }
            Err(e) => {
                self.warn_limited(format_args!(
                    "write_uav_image view failed slot={slot} fmt={vk_fmt:?} view_type={view_type:?}: {e}"
                ));
            }
        }
    }

    pub fn write_null_srv(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_null_srv slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let mask = match dimension {
            1 if format != DxgiFormat::UNKNOWN => {
                SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_BUFFER
            }
            1 => SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL,
            11 if self.device.has_ray_query
                && self.device.has_robustness2
                && slot < self.tlas_slots =>
            {
                SlotMask::TLAS
            }
            11 => SlotMask::EMPTY,
            _ => SlotMask::SAMPLED_IMAGE,
        };
        self.write_all_null_views(heap, slot, mask);
    }

    pub fn write_null_uav(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) {
        if slot >= self.view_slots {
            self.warn_limited(format_args!(
                "write_null_uav slot {slot} >= view_slots {}",
                self.view_slots
            ));
            return;
        }
        let mask = match dimension {
            1 if format != DxgiFormat::UNKNOWN => {
                SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL | SlotMask::STORAGE_BUFFER
            }
            1 => SlotMask::STORAGE_BUFFER | SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL,
            _ => SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE,
        };
        self.write_all_null_views(heap, slot, mask);
    }

    pub fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) {
        if slot >= self.sampler_slots {
            self.warn_limited(format_args!(
                "write_sampler slot {slot} >= sampler_slots {}",
                self.sampler_slots
            ));
            return;
        }
        let Ok(sampler) = self.get_or_create_sampler(desc) else {
            return;
        };
        let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let mut write = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_SAMPLER_HEAP)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&info);
        self.update_set0_slot(
            heap,
            slot,
            SlotMask::SAMPLER,
            std::slice::from_mut(&mut write),
        );
    }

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

        const BINDING_BITS: [(SlotMask, u32); 7] = [
            (SlotMask::SAMPLED_IMAGE, BIND_SAMPLED_IMAGE),
            (SlotMask::STORAGE_IMAGE, BIND_STORAGE_IMAGE),
            (SlotMask::STORAGE_BUFFER, BIND_STORAGE_BUFFER),
            (SlotMask::UNIFORM_TEXEL, BIND_UNIFORM_TEXEL),
            (SlotMask::STORAGE_TEXEL, BIND_STORAGE_TEXEL),
            (SlotMask::TLAS, BIND_TLAS),
            (SlotMask::SAMPLER, BIND_SAMPLER_HEAP),
        ];

        let mut stripes = StripeMask::default();
        stripes.insert_range(src_slot, max_count);
        stripes.insert_range(dst_slot, max_count);
        let has_tlas =
            copy_range_has_tlas(self.tlas_needs_serial, self.tlas_slots, src_slot, dst_slot);

        if max_count == 1 {
            self.with_set0_lock(stripes, has_tlas, |ctx| {
                let mask = src_entry.slots.load(src_slot as usize);
                if !mask.is_empty() && src_slot != dst_slot {
                    let mut copies = [vk::CopyDescriptorSet::default(); 7];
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
                        copies[len] = vk::CopyDescriptorSet::default()
                            .src_binding(binding)
                            .src_array_element(src_slot)
                            .dst_binding(binding)
                            .dst_array_element(dst_slot)
                            .descriptor_count(1);
                        len += 1;
                    }
                    if len > 0 {
                        ctx.apply(&mut [], &mut copies[..len]);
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
                    copies.push(
                        vk::CopyDescriptorSet::default()
                            .src_binding(binding)
                            .src_array_element(s_idx)
                            .dst_binding(binding)
                            .dst_array_element(d_idx)
                            .descriptor_count(1),
                    );
                }
            }
            if !copies.is_empty() {
                ctx.apply(&mut [], &mut copies);
            }
            for (i, &mask) in src_masks.iter().enumerate() {
                dst_entry.slots.store(dst_slot as usize + i, mask);
            }
        });
    }

    pub(super) fn write_all_null_views(&self, heap: DescHeapHandle, slot: u32, mask: SlotMask) {
        self.write_all_null_views_target(NullWriteTarget::HeapSlot(heap, mask), slot);
    }

    pub(super) fn write_all_null_views_target(&self, target: NullWriteTarget, slot: u32) {
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(self.null_res.image_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.null_res.buffer)
            .offset(0)
            .range(NULL_BUFFER_SIZE)];
        let texel_views = [self.null_res.buffer_view];
        let accels = [vk::AccelerationStructureKHR::null()];
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&accels);
        let mut writes = [vk::WriteDescriptorSet::default(); 6];
        writes[0] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_SAMPLED_IMAGE)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&img_info);
        writes[1] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_IMAGE)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&img_info);
        writes[2] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_BUFFER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buf_info);
        writes[3] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_UNIFORM_TEXEL)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .texel_buffer_view(&texel_views);
        writes[4] = vk::WriteDescriptorSet::default()
            .dst_binding(BIND_STORAGE_TEXEL)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .texel_buffer_view(&texel_views);
        let mut len = 5usize;
        if self.device.has_ray_query && self.device.has_robustness2 && slot < self.tlas_slots {
            writes[len] = vk::WriteDescriptorSet::default()
                .dst_binding(BIND_TLAS)
                .dst_array_element(slot)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write);
            len += 1;
        } else if !self.device.has_ray_query && slot == 0 {
            writes[len] = vk::WriteDescriptorSet::default()
                .dst_binding(BIND_TLAS)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info);
            len += 1;
        }
        match target {
            NullWriteTarget::InitSet(set) => {
                for w in &mut writes[..len] {
                    w.dst_set = set;
                }
                unsafe {
                    self.device.raw.update_descriptor_sets(&writes[..len], &[]);
                }
            }
            NullWriteTarget::HeapSlot(heap, mask) => {
                self.update_set0_slot(heap, slot, mask, &mut writes[..len]);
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
