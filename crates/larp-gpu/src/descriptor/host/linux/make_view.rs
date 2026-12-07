#[allow(unused_imports)]
use super::*;

pub(super) fn make_event(
    view: &View,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<(Kept, Arc<crate::texevents::Hosted>)> {
    make_event_found(heap, slot, crate::texevents::lookup(view))
}

pub(super) fn make_event_found(
    heap: DescHeapHandle,
    slot: u32,
    found: Result<(Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
) -> Option<(Kept, Arc<crate::texevents::Hosted>)> {
    let backend = crate::backend::backend()?;
    let (hosted, words) = found.ok()?;
    let image = *hosted.texture(crate::texevents::Maker::Slot)?;
    let mut desc = image_srv_desc(image, Some(&words));
    if !fits(image, &mut desc.format, false, &[]) || !in_texture_srv(image, &desc) {
        return None;
    }
    backend.write_srv_image(heap, slot, image, &desc);
    crate::shows::wrote_image(slot as usize, Some(image), "placed");
    Some((Some(KeptResource::Image(image)), hosted))
}

pub(in crate::descriptor) fn make(view: &View, heap: DescHeapHandle, slot: u32) -> Option<(Kept, u32)> {
    make_inner(view, heap, slot, None)
}

pub(super) fn make_inner(
    view: &View,
    heap: DescHeapHandle,
    slot: u32,
    out_shadow: Option<&mut Option<(Arc<crate::shadow::Shadow>, bool)>>,
) -> Option<(Kept, u32)> {
    let backend = crate::backend::backend()?;
    match view {
        View::Constant(addr, size) => {
            let bytes = constant_bytes(*size);
            if let Some(shadow) = crate::shadow::find(*addr, u64::from(*size)) {
                let gpu = shadow.gpu(*addr);
                if gpu.is_multiple_of(16) {
                    backend.write_cbv(heap, slot, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                    return Some((Some(KeptResource::Buffer(KeptBuffer::new(shadow.buffer))), 0));
                }
            }
            let raw = backend
                .create_buffer(larp_gpu_abi::MemoryKind::Upload, MemoryPool::Upload, u64::from(bytes), false, false)
                .ok()?;
            let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
                backend.destroy_buffer(raw);
                return None;
            };
            let copy_len = usize::min(*size as usize, bytes as usize);
            let ok = unsafe {
                std::ptr::write_bytes(ptr, 0, bytes as usize);
                let dst = std::slice::from_raw_parts_mut(ptr, copy_len);
                crate::host::read_into(*addr as *const u8, dst)
            };
            if !ok {
                backend.destroy_buffer(raw);
                return None;
            }
            let gpu = backend.buffer_gpu_address(raw);
            backend.write_cbv(heap, slot, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
            Some((Some(KeptResource::Owned(crate::host::OwnedBuffer::new(raw))), 0))
        }
        View::Sampler(words) => {
            let desc = SamplerDesc {
                filter: words[0],
                address_u: words[1],
                address_v: words[2],
                address_w: words[3],
                mip_lod_bias: f32::from_bits(words[4]),
                max_anisotropy: words[5],
                comparison_func: words[6],
                border_color: [
                    f32::from_bits(words[7]),
                    f32::from_bits(words[8]),
                    f32::from_bits(words[9]),
                    f32::from_bits(words[10]),
                ],
                min_lod: f32::from_bits(words[11]),
                max_lod: f32::from_bits(words[12]),
            };
            backend.write_sampler(heap, slot, &desc);
            Some((None, 0))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            backend.write_sampler(heap, slot, &desc);
            Some((None, 0))
        }
        View::Shader(r, desc_words) => {
            if let Some(va) = crate::descriptor::structure_address(view) {
                return crate::rt::show(0, va, heap, slot)
                    .map(|b| (Some(KeptResource::Buffer(KeptBuffer::new(b))), 0));
            }
            let resource = *r as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let image = copy.image;
                let mut img_desc = image_srv_desc(image, desc_words.as_ref());
                if !fits(image, &mut img_desc.format, false, copy.casts()) || !in_texture_srv(image, &img_desc) {
                    return None;
                }
                backend.write_srv_image(heap, slot, image, &img_desc);
                crate::shows::wrote_image(slot as usize, Some(image), "srv");
                Some((Some(KeptResource::Image(image)), 0))
            } else if let (Some((data, len)), Some(words)) = (crate::resource::buffer_bytes(resource), desc_words) {
                buffer_srv(data as u64, len, words, heap, slot, out_shadow)
            } else {
                None
            }
        }
        View::Unordered(r, _, desc_words) => {
            let resource = *r as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc_words) {
                    (Some((data, len)), Some(words)) => buffer_uav(data as u64, len, words, heap, slot, out_shadow),
                    _ => None,
                };
            };
            let mut twin_plane: Option<bool> = None;
            let twin = crate::resource::twin_resource(resource)
                .and_then(|t| {
                    let d = twin_uav(t, desc_words.as_ref())?;
                    twin_plane = Some(false);
                    Some((t, d))
                })
                .or_else(|| {
                    let t = crate::resource::twin_plane_resource(resource)?;
                    let d = twin_uav(t, desc_words.as_ref())?;
                    twin_plane = Some(true);
                    Some((t, d))
                });
            let (image, mut img_desc) = match twin {
                Some((t, d)) => (t, d),
                None => (texture, image_uav_desc(texture, desc_words.as_ref())),
            };
            if !fits(image, &mut img_desc.format, true, &[]) || !in_texture_uav(image, &img_desc) {
                return None;
            }
            if let Some(is_plane) = twin_plane {
                crate::resource::mark_twin_written(resource, is_plane);
            }
            backend.write_uav_image(heap, slot, image, &img_desc);
            crate::shows::wrote_image(slot as usize, Some(image), "uav");
            Some((Some(KeptResource::Image(image)), 0))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return make_event(view, heap, slot).map(|(kept, _)| (kept, 0));
            }
            if let Some(resolved) = placed_texture_with(view, true) {
                return make_inner(&resolved, heap, slot, out_shadow);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                if *unordered {
                    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                    let tex = crate::resource::target_at(address)
                        .or_else(|| crate::resource::texture_at(address, resource))?;
                    return make_inner(&View::Unordered(tex as usize, 0, words), heap, slot, out_shadow);
                }
                return None;
            }
            let (address, len) = buffer_extent(view)?;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, words, heap, slot, out_shadow)
            } else {
                buffer_srv(address, len, words, heap, slot, out_shadow)
            }
        }
    }
}

pub(super) fn image_srv_desc(image: ImageId, words: Option<&[u32; 10]>) -> ImageSrvDesc {
    let base = crate::backend::backend().map(|b| b.image_desc(image)).unwrap_or_default();
    if let Some(w) = words {
        let format = DxgiFormat(crate::resource::pc_format(w[0]));
        let dimension = w[1];
        let component_mapping = if w[2] == 0 { ComponentMapping::DEFAULT } else { ComponentMapping(w[2]) };
        // D3D12_SHADER_RESOURCE_VIEW_DESC union starts at w[4] after 4-byte padding at w[3].
        let (most_detailed_mip, mip_levels, first_array_slice, array_size, plane_slice, min_lod) = match dimension {
            2 | 8 => (w[4], w[5], 0, 1, 0, f32::from_bits(w[6])),
            9 => (w[4], w[5], 0, 6, 0, f32::from_bits(w[6])),
            3 | 10 => (w[4], w[5], w[6], w[7], 0, f32::from_bits(w[8])),
            4 => (w[4], w[5], 0, 1, w[6], f32::from_bits(w[7])),
            5 => (w[4], w[5], w[6], w[7], w[8], f32::from_bits(w[9])),
            6 => (0, 1, 0, 1, 0, 0.0),
            7 => (0, 1, w[4], w[5], 0, 0.0),
            _ => (w[4], w[5], w[6], w[7], w[8], f32::from_bits(w[9])),
        };
        ImageSrvDesc {
            format,
            dimension,
            component_mapping,
            most_detailed_mip,
            mip_levels,
            first_array_slice,
            array_size: if array_size == u32::MAX { u32::MAX } else { array_size.max(1) },
            plane_slice,
            resource_min_lod_clamp: min_lod,
        }
    } else {
        let dimension = match base.dimension {
            2 => if base.depth_or_array_size > 1 { 3 } else { 2 },
            4 => 8,
            _ => if base.sample_desc.count > 1 {
                if base.depth_or_array_size > 1 { 7 } else { 6 }
            } else if base.depth_or_array_size > 1 {
                5
            } else {
                4
            },
        };
        ImageSrvDesc {
            format: base.format,
            dimension,
            component_mapping: ComponentMapping::DEFAULT,
            most_detailed_mip: 0,
            mip_levels: u32::from(base.mip_levels).max(1),
            first_array_slice: 0,
            array_size: u32::from(base.depth_or_array_size).max(1),
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        }
    }
}

pub(super) fn image_uav_desc(image: ImageId, words: Option<&[u32; 10]>) -> ImageUavDesc {
    let base = crate::backend::backend().map(|b| b.image_desc(image)).unwrap_or_default();
    if let Some(w) = words {
        let format = DxgiFormat(crate::resource::pc_format(w[0]));
        let dimension = w[1];
        // D3D12_UNORDERED_ACCESS_VIEW_DESC union starts at w[2].
        let (mip_slice, first_array_slice, array_size, plane_slice) = match dimension {
            2 => (w[2], 0, 1, 0),
            3 | 8 => (w[2], w[3], w[4], 0),
            4 => (w[2], 0, 1, w[3]),
            5 => (w[2], w[3], w[4], w[5]),
            6 => (0, 0, 1, 0),
            7 => (0, w[2], w[3], 0),
            _ => (w[2], w[3], w[4], w[5]),
        };
        ImageUavDesc {
            format,
            dimension,
            mip_slice,
            first_array_slice,
            array_size: if array_size == u32::MAX { u32::MAX } else { array_size.max(1) },
            plane_slice,
        }
    } else {
        let dimension = match base.dimension {
            2 => if base.depth_or_array_size > 1 { 3 } else { 2 },
            4 => 8,
            _ => if base.depth_or_array_size > 1 { 5 } else { 4 },
        };
        ImageUavDesc {
            format: base.format,
            dimension,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: u32::from(base.depth_or_array_size).max(1),
            plane_slice: 0,
        }
    }
}

pub(crate) fn write_buffer_srv(heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferSrvDesc) {
    if let Some(b) = crate::backend::backend() {
        b.write_srv_buffer(heap, slot, buffer, desc);
    }
}

pub(crate) fn write_buffer_uav(heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferUavDesc) {
    if let Some(b) = crate::backend::backend() {
        b.write_uav_buffer(heap, slot, buffer, desc);
    }
}

pub(in crate::descriptor) fn null_for(view: &View, heap: DescHeapHandle, slot: u32) {
    let Some(b) = crate::backend::backend() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Constant(..) => b.write_null_srv(heap, slot, 1, DxgiFormat::UNKNOWN),
        View::Unordered(r, _, d) if is_buffer(r) || d.is_some_and(|w| w[1] == 1) => {
            let fmt = d.map_or(DxgiFormat::UNKNOWN, |w| {
                let (f, _, _, stride, _, flags) = uav_buffer_fields(&w);
                if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) }
            });
            b.write_null_uav(heap, slot, 1, fmt);
        }
        View::Placed(true, resource, d) if resource[0] == 1 => {
            let words: &[u32; 10] = d[..10].try_into().unwrap_or(&[0; 10]);
            let (f, _, _, stride, _, flags) = uav_buffer_fields(words);
            let fmt = if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) };
            b.write_null_uav(heap, slot, 1, fmt);
        }
        View::Unordered(_, _, d) => {
            let (fmt, dim) = d.map_or((DxgiFormat(28), 4), |w| (DxgiFormat(crate::resource::pc_format(w[0])), w[1]));
            b.write_null_uav(heap, slot, dim, fmt);
        }
        View::Placed(true, _, d) => {
            b.write_null_uav(heap, slot, d[1], DxgiFormat(crate::resource::pc_format(d[0])));
        }
        View::Shader(r, d) if is_buffer(r) || d.is_some_and(|w| w[1] == 1) => {
            let fmt = d.map_or(DxgiFormat::UNKNOWN, |w| {
                let (f, _, _, stride, flags) = srv_buffer_fields(&w);
                if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) }
            });
            b.write_null_srv(heap, slot, 1, fmt);
        }
        View::Placed(false, resource, d) if resource[0] == 1 => {
            let words: &[u32; 10] = d[..10].try_into().unwrap_or(&[0; 10]);
            let (f, _, _, stride, flags) = srv_buffer_fields(words);
            let fmt = if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) };
            b.write_null_srv(heap, slot, 1, fmt);
        }
        View::Shader(_, d) => {
            let (fmt, dim) = d.map_or((DxgiFormat(28), 4), |w| (DxgiFormat(crate::resource::pc_format(w[0])), w[1]));
            b.write_null_srv(heap, slot, dim, fmt);
        }
        View::Placed(false, _, d) => {
            b.write_null_srv(heap, slot, d[1], DxgiFormat(crate::resource::pc_format(d[0])));
        }
        _ => null_view(heap, slot),
    }
}

pub(super) fn init_null_slot(backend: &dyn larp_gpu_abi::HostBackend, heap: DescHeapHandle, slot: u32) {
    backend.write_null_srv(heap, slot, 4, DxgiFormat(28));
    backend.write_null_srv(heap, slot, 1, DxgiFormat(28));
    backend.write_null_uav(heap, slot, 4, DxgiFormat(28));
    backend.write_null_uav(heap, slot, 1, DxgiFormat(28));
    backend.write_cbv(heap, slot, &CbvDesc { buffer_location: 0, size_in_bytes: 0 });
}

pub(in crate::descriptor) fn null_view(heap: DescHeapHandle, slot: u32) {
    if let Some(b) = crate::backend::backend() {
        init_null_slot(b, heap, slot);
    }
}
