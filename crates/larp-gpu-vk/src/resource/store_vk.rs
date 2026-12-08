use super::*;

impl ResourceStore {
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_with_usage(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            vk::ImageUsageFlags::empty(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view_with_usage(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
    ) -> BackendResult<vk::ImageView> {
        self.get_or_create_image_view_with_slice(
            id,
            view_type,
            format,
            aspect,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            swizzle,
            usage,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_image_view_with_slice(
        &self,
        id: ImageId,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: vk::ComponentMapping,
        usage: vk::ImageUsageFlags,
        slice_3d: Option<(u32, u32)>,
    ) -> BackendResult<vk::ImageView> {
        let format = if format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk::Format::R8_UNORM
        } else {
            format
        };
        let (slice_offset, slice_count) = slice_3d.unwrap_or((0, 0));
        let key = ImageViewKey {
            view_type: view_type.as_raw(),
            format: format.as_raw(),
            aspect: aspect.as_raw(),
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            slice_offset,
            slice_count,
            swizzle: [
                swizzle.r.as_raw(),
                swizzle.g.as_raw(),
                swizzle.b.as_raw(),
                swizzle.a.as_raw(),
            ],
            usage,
        };
        enum ViewLookup {
            Hit(vk::ImageView),
            Miss(Arc<ImageRecord>),
        }
        let record = match self
            .images
            .with(id, image_parts, |record| {
                if let Some(view) = record.views.get_cached(&key) {
                    ViewLookup::Hit(view)
                } else {
                    ViewLookup::Miss(Arc::clone(record))
                }
            })
            .ok_or(BackendError::InvalidHandle("image"))?
        {
            ViewLookup::Hit(view) => return Ok(view),
            ViewLookup::Miss(record) => record,
        };
        record.views.get_or_create(
            key,
            "image",
            || {
                let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
                let mut sliced_info = vk::ImageViewSlicedCreateInfoEXT::default()
                    .slice_offset(slice_offset)
                    .slice_count(slice_count);
                let mut info = vk::ImageViewCreateInfo::default()
                    .image(record.entry.image)
                    .view_type(view_type)
                    .format(format)
                    .components(swizzle)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: base_mip,
                        level_count: mip_count,
                        base_array_layer: base_layer,
                        layer_count,
                    });
                if !usage.is_empty() {
                    info = info.push_next(&mut usage_info);
                }
                if slice_3d.is_some() {
                    info = info.push_next(&mut sliced_info);
                }
                unsafe {
                    self.device
                        .raw
                        .create_image_view(&info, None)
                        .map_err(|e| vk_err(e, "vkCreateImageView"))
                }
            },
            |view| unsafe {
                self.device.raw.destroy_image_view(view, None);
            },
        )
    }

    pub fn get_or_create_buffer_view(
        &self,
        id: BufferId,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> BackendResult<vk::BufferView> {
        let format = if format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk::Format::R8_UNORM
        } else {
            format
        };
        let min_align = self.device.min_texel_buffer_offset_alignment;
        let block_size = vk_format_texel_block_size(format);
        enum BufferViewLookup {
            Hit(vk::BufferView),
            Miss(Arc<BufferRecord>, BufferViewKey),
        }
        let (record, key) = match self
            .buffers
            .with(id, buffer_parts, |record| {
                let (aligned_offset, aligned_range) = resolve_texel_buffer_view_range(
                    offset,
                    range,
                    record.entry.vk_size,
                    min_align,
                    block_size,
                );
                let key = BufferViewKey {
                    format: format.as_raw(),
                    offset: aligned_offset,
                    range: aligned_range,
                };
                if let Some(view) = record.views.get_cached(&key) {
                    BufferViewLookup::Hit(view)
                } else {
                    BufferViewLookup::Miss(Arc::clone(record), key)
                }
            })
            .ok_or(BackendError::InvalidHandle("buffer"))?
        {
            BufferViewLookup::Hit(view) => return Ok(view),
            BufferViewLookup::Miss(record, key) => (record, key),
        };
        record.views.get_or_create(
            key,
            "buffer",
            || {
                let info = vk::BufferViewCreateInfo::default()
                    .buffer(record.entry.buffer)
                    .format(format)
                    .offset(key.offset)
                    .range(key.range);
                unsafe {
                    self.device
                        .raw
                        .create_buffer_view(&info, None)
                        .map_err(|e| vk_err(e, "vkCreateBufferView"))
                }
            },
            |view| unsafe {
                self.device.raw.destroy_buffer_view(view, None);
            },
        )
    }

    pub fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64) {
        if desc.dimension == DIM_BUFFER {
            let align = desc.alignment.max(64 << 10);
            let size = align_up(desc.width.max(1), 64 << 10);
            return (size, align);
        }
        if let Ok((image, _, _, _, _)) = self.create_vk_image(desc, &[], false) {
            let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return (req.size, req.alignment.max(4096));
        }
        let align = if desc.sample_desc.count > 1 {
            4 << 20
        } else {
            64 << 10
        };
        let total = self.copyable_footprints(desc, 0, total_subresources(desc), 0, &mut []);
        (align_up(total.max(1), align), desc.alignment.max(align))
    }

    pub fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64 {
        if num_subs == 0 {
            return 0;
        }
        if desc.dimension == DIM_BUFFER {
            if first_sub == 0 {
                if let Some(dst) = out.first_mut() {
                    *dst = PlacedSubresourceFootprint {
                        offset: base_offset,
                        footprint: SubresourceFootprint {
                            format: DxgiFormat::UNKNOWN,
                            width: desc.width as u32,
                            height: 1,
                            depth: 1,
                            row_pitch: desc.width as u32,
                        },
                    };
                }
                return desc.width;
            }
            return 0;
        }

        let mips = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let depth0 = if desc.dimension == DIM_TEXTURE3D {
            u32::from(desc.depth_or_array_size).max(1)
        } else {
            1
        };
        let subs_per_plane = mips.saturating_mul(array_layers).max(1);
        let (base_bpe, base_block) = dxgi_element_layout(desc.format);

        let mut cursor = base_offset;
        for i in 0..num_subs {
            let sub = first_sub + i;
            let plane = sub / subs_per_plane;
            let mip = (sub % subs_per_plane) % mips;
            let (bpe, block, sub_fmt) = if plane == 1 && is_depth_dxgi(desc.format) {
                (1u64, 1u32, DxgiFormat::R8_UINT)
            } else {
                (base_bpe, base_block, desc.format)
            };
            let w = ((desc.width as u32) >> mip).max(1);
            let h = (desc.height >> mip).max(1);
            let d = (depth0 >> mip).max(1);
            let blocks_x = w.div_ceil(block);
            let blocks_y = h.div_ceil(block);
            let row_bytes = u64::from(blocks_x) * bpe;
            let row_pitch = align_up(row_bytes, ROW_PITCH_ALIGNMENT);
            let sub_offset = if i == 0 {
                cursor
            } else {
                align_up(cursor, SUBRESOURCE_PLACEMENT_ALIGNMENT)
            };
            if let Some(dst) = out.get_mut(i as usize) {
                *dst = PlacedSubresourceFootprint {
                    offset: sub_offset,
                    footprint: SubresourceFootprint {
                        format: sub_fmt,
                        width: w,
                        height: h,
                        depth: d,
                        row_pitch: row_pitch as u32,
                    },
                };
            }
            cursor = sub_offset + row_pitch * u64::from(blocks_y) * u64::from(d);
        }
        cursor.saturating_sub(base_offset)
    }

    pub fn bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        let mut vk_ops = Vec::with_capacity(ops.len());
        for op in ops {
            let buf = self
                .get_buffer(op.buffer)
                .ok_or(BackendError::InvalidHandle("buffer"))?;
            let heap_bind = match op.heap {
                Some((heap_id, heap_tile)) => {
                    let heap = self
                        .memory
                        .get_heap(heap_id)
                        .ok_or(BackendError::InvalidHandle("heap"))?;
                    Some((heap.memory, heap_tile))
                }
                None => None,
            };
            vk_ops.push((buf.buffer, op.tile_offset, op.tile_count, heap_bind));
        }
        self.memory
            .queue_bind_sparse(queue, &vk_ops, wait_fence, signal_fence)
    }

    pub(super) fn create_vk_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::BufferCreateFlags,
        context: &'static str,
    ) -> BackendResult<vk::Buffer> {
        let sharing_families = self.device.buffer_sharing_families();
        let mut create_info = vk::BufferCreateInfo::default()
            .flags(flags)
            .size(size)
            .usage(usage);
        if let Some(ref families) = sharing_families {
            create_info = create_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        } else {
            create_info = create_info.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        unsafe {
            self.device
                .raw
                .create_buffer(&create_info, None)
                .map_err(|e| vk_err(e, context))
        }
    }

    pub(super) fn buffer_usage(&self, accel_struct: bool) -> vk::BufferUsageFlags {
        let mut usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        if accel_struct || self.device.caps.raytracing_tier > 0 {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        usage
    }

    pub(super) fn query_buffer_bda(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        unsafe { self.device.raw.get_buffer_device_address(&info) }
    }

    pub(super) fn create_vk_image(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
        alias: bool,
    ) -> BackendResult<(
        vk::Image,
        vk::Format,
        vk::ImageAspectFlags,
        vk::ImageUsageFlags,
        bool,
    )> {
        let is_depth = is_depth_dxgi(desc.format) || (desc.flags & FLAG_ALLOW_DEPTH_STENCIL) != 0;
        let mut vk_format = dxgi_to_vk_format(desc.format, is_depth);
        if vk_format == vk::Format::A8_UNORM_KHR && !self.device.has_maintenance5 {
            vk_format = vk::Format::R8_UNORM;
        }
        if vk_format == vk::Format::UNDEFINED {
            return Err(BackendError::InvalidArgument(format!(
                "unsupported DXGI format {}",
                desc.format.0
            )));
        }
        let aspect = vk_format_aspect(vk_format);
        let image_type = match desc.dimension {
            DIM_TEXTURE1D => vk::ImageType::TYPE_1D,
            DIM_TEXTURE2D => vk::ImageType::TYPE_2D,
            DIM_TEXTURE3D => vk::ImageType::TYPE_3D,
            other => {
                return Err(BackendError::InvalidArgument(format!(
                    "invalid image dimension {other}"
                )));
            }
        };
        let mip_levels = effective_mip_levels(desc);
        let (depth, array_layers) = if image_type == vk::ImageType::TYPE_3D {
            (u32::from(desc.depth_or_array_size).max(1), 1)
        } else {
            (1, u32::from(desc.depth_or_array_size).max(1))
        };
        let samples = sample_count_flags(desc.sample_desc.count);

        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        if alias {
            flags |= vk::ImageCreateFlags::ALIAS;
        }
        if image_type == vk::ImageType::TYPE_2D
            && array_layers >= 6
            && desc.width == u64::from(desc.height)
            && samples == vk::SampleCountFlags::TYPE_1
        {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if image_type == vk::ImageType::TYPE_3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }

        let fmt_props = unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_format_properties(
                    self.device.instance.physical_device,
                    vk_format,
                )
        };
        let supports_transfer_dst = fmt_props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::TRANSFER_DST);
        let can_clear = supports_transfer_dst && is_clearable_vk_format(vk_format);

        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC;
        if supports_transfer_dst {
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        if (desc.flags & FLAG_DENY_SHADER_RESOURCE) == 0 {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if is_depth {
            // Vulkan forbids STORAGE on depth/stencil; Depth-UAV twins handle UAV access.
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            if (desc.flags & FLAG_ALLOW_RENDER_TARGET) != 0 {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
            if (desc.flags & FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
                usage |= vk::ImageUsageFlags::STORAGE;
            }
        }

        let format_list = build_format_list(
            desc,
            vk_format,
            is_depth,
            castable_formats,
            self.device.has_maintenance5,
        );
        let mut format_list_info =
            vk::ImageFormatListCreateInfo::default().view_formats(&format_list);

        let mut create_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: (desc.width as u32).max(1),
                height: desc.height.max(1),
                depth,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !format_list.is_empty() {
            create_info = create_info.push_next(&mut format_list_info);
        }

        let image = unsafe {
            self.device
                .raw
                .create_image(&create_info, None)
                .map_err(|e| vk_err(e, "vkCreateImage"))?
        };
        Ok((image, vk_format, aspect, usage, can_clear))
    }
}
