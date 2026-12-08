use super::*;

impl DescriptorManager {
    // Aligned offset, availability and clamped range of a storage-buffer view; `offset` must be <= width.
    fn storage_range(
        &self,
        width: u64,
        offset: u64,
        num_elements: u32,
        elem_size: u64,
    ) -> (u64, u64, u64) {
        let align = self.device.min_storage_buffer_offset_alignment.max(1);
        let aligned_offset = (offset / align) * align;
        let delta = offset - aligned_offset;
        let avail = width.saturating_sub(aligned_offset);
        let range = if num_elements == 0 {
            vk::WHOLE_SIZE
        } else {
            u64::from(num_elements)
                .saturating_mul(elem_size)
                .saturating_add(delta)
                .min(avail)
        };
        let range = clamp_storage_buffer_range(range, avail, self.device.max_storage_buffer_range);
        (aligned_offset, avail, range)
    }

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
                (
                    buffer,
                    desc.buffer_location - offset,
                    offset + max_range,
                    aligned_offset,
                    range,
                )
            },
        );
        let Some((buffer, base_va, extent, offset, range)) = resolved else {
            self.write_null_buffer(heap, slot);
            return;
        };
        let range = if range == 0 { vk::WHOLE_SIZE } else { range };
        let write = Set0Write {
            binding: BIND_STORAGE_BUFFER,
            elem: slot,
            src: self.buffer_src(buffer, base_va, extent, offset, range),
        };
        self.update_set0_slot(heap, slot, SlotMask::STORAGE_BUFFER, &[write]);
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
            match self.texel_src(buffer, entry.gpu_va, entry.vk_size, vk_fmt, offset, range) {
                Ok(texel) => {
                    let (aligned_offset, buf_avail, buf_range) =
                        self.storage_range(entry.desc.width, offset, desc.num_elements, bpe);
                    let mut writes = [Set0Write {
                        binding: BIND_UNIFORM_TEXEL,
                        elem: slot,
                        src: texel,
                    }; 2];
                    let mut len = 1usize;
                    let mut mask = SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes[len] = Set0Write {
                            binding: BIND_STORAGE_BUFFER,
                            elem: slot,
                            src: self.buffer_src(
                                entry.buffer,
                                entry.gpu_va,
                                entry.vk_size,
                                aligned_offset,
                                buf_range,
                            ),
                        };
                        len += 1;
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0_slot(heap, slot, mask, &writes[..len]);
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
        let (aligned_offset, avail, range) = self.storage_range(
            entry.desc.width,
            clamped_offset,
            desc.num_elements,
            elem_size,
        );
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let write = Set0Write {
            binding: BIND_STORAGE_BUFFER,
            elem: slot,
            src: self.buffer_src(
                entry.buffer,
                entry.gpu_va,
                entry.vk_size,
                aligned_offset,
                range,
            ),
        };
        self.update_set0_slot(heap, slot, SlotMask::STORAGE_BUFFER, &[write]);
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
                let write = Set0Write {
                    binding: BIND_SAMPLED_IMAGE,
                    elem: slot,
                    src: Set0Src::Image {
                        view,
                        image_id: Some(image),
                    },
                };
                self.update_set0_slot(heap, slot, SlotMask::SAMPLED_IMAGE, &[write]);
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
        let src = self.accel_src(tlas_gpu_va);
        let is_null = matches!(src, Set0Src::Accel { handle, .. } if handle == vk::AccelerationStructureKHR::null());
        if is_null && !self.device.has_robustness2 {
            self.update_set0_slot(heap, slot, SlotMask::EMPTY, &[]);
            return;
        }
        let write = Set0Write {
            binding: BIND_TLAS,
            elem: slot,
            src,
        };
        self.update_set0_slot(heap, slot, SlotMask::TLAS, &[write]);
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
            match self.texel_src(buffer, entry.gpu_va, entry.vk_size, vk_fmt, offset, range) {
                Ok(texel) => {
                    let (aligned_offset, buf_avail, buf_range) =
                        self.storage_range(entry.desc.width, offset, desc.num_elements, bpe);
                    let mut writes = [Set0Write {
                        binding: BIND_STORAGE_TEXEL,
                        elem: slot,
                        src: texel,
                    }; 3];
                    writes[1].binding = BIND_UNIFORM_TEXEL;
                    let mut len = 2usize;
                    let mut mask = SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL;
                    if buf_avail > 0 && buf_range != 0 {
                        writes[len] = Set0Write {
                            binding: BIND_STORAGE_BUFFER,
                            elem: slot,
                            src: self.buffer_src(
                                entry.buffer,
                                entry.gpu_va,
                                entry.vk_size,
                                aligned_offset,
                                buf_range,
                            ),
                        };
                        len += 1;
                        mask |= SlotMask::STORAGE_BUFFER;
                    }
                    self.update_set0_slot(heap, slot, mask, &writes[..len]);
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
        let (aligned_offset, avail, range) = self.storage_range(
            entry.desc.width,
            clamped_offset,
            desc.num_elements,
            elem_size,
        );
        if range == 0 || avail == 0 {
            self.write_null_buffer(heap, slot);
            return;
        }
        let write = Set0Write {
            binding: BIND_STORAGE_BUFFER,
            elem: slot,
            src: self.buffer_src(
                entry.buffer,
                entry.gpu_va,
                entry.vk_size,
                aligned_offset,
                range,
            ),
        };
        self.update_set0_slot(heap, slot, SlotMask::STORAGE_BUFFER, &[write]);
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
        let mip_depth = (u32::from(entry.desc.depth_or_array_size) >> desc.mip_slice.min(31)).max(1);
        let slice_3d = resolve_uav_3d_slices(
            view_type,
            desc.first_array_slice,
            desc.array_size,
            mip_depth,
            self.device.has_image_sliced_view_3d,
        );
        let aspect = resolve_image_aspect(entry.aspect, vk_fmt, desc.format, desc.plane_slice);

        match self.resources.get_or_create_image_view_with_slice(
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
            slice_3d,
        ) {
            Ok(view) => {
                let sampled_view = if entry.usage.contains(vk::ImageUsageFlags::SAMPLED) {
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
                } else {
                    None
                };
                let mut writes = [Set0Write {
                    binding: BIND_STORAGE_IMAGE,
                    elem: slot,
                    src: Set0Src::Image {
                        view,
                        image_id: Some(image),
                    },
                }; 2];
                let mut len = 1usize;
                let mut mask = SlotMask::STORAGE_IMAGE;
                if let Some(sampled) = sampled_view {
                    writes[len] = Set0Write {
                        binding: BIND_SAMPLED_IMAGE,
                        elem: slot,
                        src: Set0Src::Image {
                            view: sampled,
                            image_id: Some(image),
                        },
                    };
                    len += 1;
                    mask |= SlotMask::SAMPLED_IMAGE;
                }
                self.update_set0_slot(heap, slot, mask, &writes[..len]);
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
        let write = Set0Write {
            binding: BIND_SAMPLER_HEAP,
            elem: slot,
            src: Set0Src::Sampler(sampler),
        };
        self.update_set0_slot(heap, slot, SlotMask::SAMPLER, &[write]);
    }
}
