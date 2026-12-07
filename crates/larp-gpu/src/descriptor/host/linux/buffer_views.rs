#[allow(unused_imports)]
use super::*;

pub(super) fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

pub(super) fn typeless_as_float(format: u32) -> Option<u32> {
    Some(match format {
        1 => 2,
        5 => 6,
        15 => 16,
        39 => 41,
        _ => return None,
    })
}

pub(super) fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

pub(super) fn buffer_view_ok(format: u32, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let element = if raw {
        if format != 39 || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        if format != 0 || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        let typeless = family(format) == format && family(format + 1) == format;
        match crate::resource::element(format) {
            Some((bytes, 1)) if format != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

pub(super) fn buffer_srv(
    address: u64,
    len: u64,
    words: &[u32; 10],
    heap: DescHeapHandle,
    slot: u32,
    out_shadow: Option<&mut Option<(Arc<crate::shadow::Shadow>, bool)>>,
) -> Option<(Kept, u32)> {
    let shadow = crate::shadow::found(address, len)?;
    let offset = shadow.offset(address);
    let (mut format, mut first, mut count, mut stride, mut flags) = srv_buffer_fields(words);
    let title_raw = format == 39 && (flags & 1) != 0;
    let untyped = if title_raw {
        4
    } else if format == 0 {
        stride
    } else {
        0
    };
    let window = raw_window(offset, first, count, untyped);
    if let Some((f, c, _)) = window {
        format = 39;
        first = f;
        count = c;
        stride = 0;
        flags = 1;
    }
    let typed = window.is_none() && stride == 0 && (flags & 1) == 0;
    if typed && let Some(float) = typeless_as_float(format) {
        format = float;
    }
    let raw = (flags & 1) != 0;
    let element = buffer_element_size(format, stride, raw);
    let mut on_grid: Option<(BufferId, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            let (grid, at, bytes) = (element > 0).then(|| shadow.on_element(address, element)).flatten()?;
            start = at;
            on_grid = Some((grid, bytes));
        }
        first += start / element;
    }
    let shift = window.map_or_else(|| (first.saturating_mul(element) % 16) as u32, |w| w.2);
    let width = on_grid.map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    count = elements_inside(first, count, unit, width);
    if !buffer_view_ok(format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, Relaxed);
        return None;
    }
    let buf = on_grid.map_or(shadow.buffer, |g| g.0);
    let desc = BufferSrvDesc {
        format: DxgiFormat(format),
        first_element: first,
        num_elements: count,
        structure_byte_stride: stride,
        flags,
        byte_offset: 0,
    };
    crate::backend::backend()?.write_srv_buffer(heap, slot, buf, &desc);
    if let Some(out) = out_shadow {
        *out = Some((shadow.shared(), false));
    }
    Some((Some(KeptResource::Buffer(KeptBuffer::new(buf))), shift))
}

pub(super) fn buffer_uav(
    address: u64,
    len: u64,
    words: &[u32; 10],
    heap: DescHeapHandle,
    slot: u32,
    out_shadow: Option<&mut Option<(Arc<crate::shadow::Shadow>, bool)>>,
) -> Option<(Kept, u32)> {
    let shadow = crate::shadow::found(address, len)?;
    if shadow.host_shape().1 & 0x4 == 0 {
        once!("unordered buffer view: shaders cannot write its host copy, left null");
        return None;
    }
    let (mut format, mut first, mut count, mut stride, _, mut flags) = uav_buffer_fields(words);
    let title_raw = format == 39 && (flags & 1) != 0;
    let element = buffer_element_size(format, stride, (flags & 1) != 0);
    let offset = shadow.offset(address);
    let untyped = if title_raw {
        4
    } else if format == 0 {
        stride
    } else {
        0
    };
    let window = raw_window(offset, first, count, untyped);
    if let Some((f, c, _)) = window {
        format = 39;
        first = f;
        count = c;
        stride = 0;
        flags = 1;
    } else {
        if element == 0 || offset % element != 0 {
            return None;
        }
        first += offset / element;
    }
    let shift = window.map_or_else(|| (first.saturating_mul(element) % 16) as u32, |w| w.2);
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    count = elements_inside(first, count, unit, width);
    let raw = (flags & 1) != 0;
    if !buffer_view_ok(format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, Relaxed);
        return None;
    }
    let desc = BufferUavDesc {
        format: DxgiFormat(format),
        first_element: first,
        num_elements: count,
        structure_byte_stride: stride,
        counter_offset_in_bytes: 0,
        flags,
        counter_buffer: None,
    };
    let buf = shadow.buffer;
    crate::backend::backend()?.write_uav_buffer(heap, slot, buf, &desc);
    if let Some(out) = out_shadow {
        *out = Some((shadow.shared(), true));
    }
    Some((Some(KeptResource::Buffer(KeptBuffer::new(buf))), shift))
}

pub(super) fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

pub(super) fn fits(image: ImageId, format: &mut DxgiFormat, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let Some(b) = crate::backend::backend() else {
        return false;
    };
    let d = b.image_desc(image);
    let allowed = if unordered { d.flags & 0x4 != 0 } else { d.flags & 0x8 == 0 };
    let own = d.format.0;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        return false;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if unordered
        && let Some(&(_, linear)) = crate::resource::SRGB.iter().find(|&&(s, _)| s == format.0)
    {
        format.0 = linear;
    }
    let view = format.0;
    if view == 0 {
        return !typeless;
    }
    if view != own && casts.contains(&view) {
        return true;
    }
    if view != own && crate::resource::target_format(view) == own {
        *format = d.format;
        return true;
    }
    if family(view) != family(own) {
        return false;
    }
    true
}

pub(super) fn in_texture_srv(image: ImageId, desc: &ImageSrvDesc) -> bool {
    let Some(b) = crate::backend::backend() else {
        return false;
    };
    let d = b.image_desc(image);
    let mips = u32::from(d.mip_levels).max(1);
    let depth = u32::from(d.depth_or_array_size).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    match desc.dimension {
        2 | 4 | 8 | 9 => within(desc.most_detailed_mip, desc.mip_levels, mips),
        3 | 5 => {
            within(desc.most_detailed_mip, desc.mip_levels, mips)
                && within(desc.first_array_slice, desc.array_size, depth)
        }
        _ => true,
    }
}

pub(super) fn in_texture_uav(image: ImageId, desc: &ImageUavDesc) -> bool {
    let Some(b) = crate::backend::backend() else {
        return false;
    };
    let d = b.image_desc(image);
    let mips = u32::from(d.mip_levels).max(1);
    let depth = u32::from(d.depth_or_array_size).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    match desc.dimension {
        2 | 4 => desc.mip_slice < mips,
        3 | 5 => desc.mip_slice < mips && within(desc.first_array_slice, desc.array_size, depth),
        8 => desc.mip_slice < mips && within(desc.first_array_slice, desc.array_size, (depth >> desc.mip_slice.min(31)).max(1)),
        _ => true,
    }
}

pub(crate) fn mark_twin_uav_written(twin: &crate::resource::Twin, words: Option<&[u32; 10]>) {
    if twin_uav(twin.colour.image, words).is_some() {
        twin.colour_written.store(true, Release);
    } else if twin.plane.is_some() {
        twin.plane_written.store(true, Release);
    }
}

pub(super) fn twin_uav(twin: ImageId, words: Option<&[u32; 10]>) -> Option<ImageUavDesc> {
    let d = crate::backend::backend()?.image_desc(twin);
    let mut desc = image_uav_desc(twin, words);
    if d.format.0 == 60 {
        let plane = std::mem::take(&mut desc.plane_slice);
        if plane != 1 && !matches!(desc.format.0, 22 | 47) {
            return None;
        }
        desc.format = DxgiFormat(62);
        return Some(desc);
    }
    desc.format.0 = match (desc.format.0, d.format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}
