#[allow(unused_imports)]
use super::*;

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
pub(super) const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
pub(super) struct Detiled {
    pub(super) upload: Option<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    pub(super) base: *const u8,
    /// The pieces detiled, (level, slice).
    pub(super) done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    pub(super) misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    pub(super) cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    pub(super) hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
pub(super) unsafe fn piece_hash(data: *const u8, f: &HostFootprint, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    #[cfg(windows)]
    let (offset, pitch, depth) = (f.Offset as usize, f.Footprint.RowPitch as usize, f.Footprint.Depth as usize);
    #[cfg(target_os = "linux")]
    let (offset, pitch, depth) = (f.offset as usize, f.footprint.row_pitch as usize, f.footprint.depth as usize);
    let rows = rows as usize;
    for row in 0..depth * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(offset + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
pub(super) fn shifted_layout(key: &[u32; 14], first: u32) -> Option<larp_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
pub(super) fn place(layout: &larp_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
pub(super) fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    #[cfg(windows)]
    let (mips, slices) = (
        u32::from(d.MipLevels).max(1),
        if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) },
    );
    #[cfg(target_os = "linux")]
    let (mips, slices) = (
        u32::from(d.mip_levels).max(1),
        if d.dimension == 4 { 1 } else { u32::from(d.depth_or_array_size).max(1) },
    );
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
#[cfg(windows)]
pub(super) fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((footprint, rows, row_bytes, bytes))
}

#[cfg(target_os = "linux")]
pub(super) fn footprint(d: &ResourceDesc, sub: u32) -> Option<(PlacedSubresourceFootprint, u32, u64, u64)> {
    let backend = crate::backend::backend()?;
    let mut fps = [PlacedSubresourceFootprint::default()];
    let bytes = backend.copyable_footprints(d, sub, 1, 0, &mut fps);
    if bytes == u64::MAX || bytes == 0 {
        return None;
    }
    let f = fps[0];
    let (rows, row_bytes) = linux_rows_and_row_bytes(f.footprint.format, f.footprint.width, f.footprint.height, f.footprint.row_pitch);
    Some((f, rows, row_bytes, bytes))
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
pub(super) fn relocated(
    layout: &larp_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> larp_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) { place(layout, level as u32, slice).0 - offset } else { 0 };
    }
    r
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(larp_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
) -> Detiled {
    let _zone = larp_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            d.misplaced = true;
            continue;
        };
        total = total.next_multiple_of(PLACEMENT);
        #[cfg(windows)]
        {
            f.Offset = total;
        }
        #[cfg(target_os = "linux")]
        {
            f.offset = total;
        }
        total += n;
        parts.push((level, slice, sub, f, rows, row_bytes));
    }
    if parts.is_empty() {
        return d;
    }
    // (The title's slice in the layout as it is; the one slice of a relocated one. Whole reads use the full layout, borrowed.)
    let slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
    let sliced: Vec<Sliced> = slices
        .into_iter()
        .map(|slice| {
            let relocated_layout = (!whole).then(|| relocated(layout, slice, offset, len, &pieces, shift));
            let in_layout = if whole { slice } else { 0 };
            let detile_parts = parts
                .iter()
                .filter(|p| p.1 == slice)
                .map(|&(mip, _, _, footprint, rows, _)| crate::texture::Part { mip: mip - shift, slice: in_layout, footprint, rows })
                .collect();
            Sliced { slice, relocated: relocated_layout, in_layout, parts: detile_parts }
        })
        .collect();
    // The CPU reads `Detiled::base` for the hashes and for the loaded bytes: those detile on the CPU.
    #[cfg(target_os = "linux")]
    let on_card = if !hashes && count != LOADED_BYTES && crate::retile::wanted(total) {
        let groups: Vec<crate::retile::RetileGroup> = sliced
            .iter()
            .map(|s| crate::retile::RetileGroup { layout: s.relocated.as_ref().unwrap_or(layout), parts: &s.parts })
            .collect();
        crate::retile::prepare_groups(bytes, total, &groups)
    } else {
        None
    };
    #[cfg(not(target_os = "linux"))]
    let on_card: Option<(HostBuffer, u64)> = None;
    #[cfg(target_os = "linux")]
    let mut retile = None;
    let (buffer, at, data) = match on_card {
        #[cfg(target_os = "linux")]
        Some(r) => {
            retile = Some(r.job);
            (r.buffer, r.at, None)
        }
        #[cfg(not(target_os = "linux"))]
        Some((buffer, at)) => (buffer, at, None),
        None => {
            let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
                add(NO_UPLOAD, 1);
                return d;
            };
            (buffer, at, Some(data))
        }
    };
    let mut copies = Vec::with_capacity(parts.len());
    for s in &sliced {
        let (slice, in_layout) = (s.slice, s.in_layout);
        let r = s.relocated.as_ref().unwrap_or(layout);
        let these: Vec<&(u32, u32, u32, HostFootprint, u32, u64)> =
            parts.iter().filter(|p| p.1 == slice).collect();
        if let Some(data) = data
            && !crate::texture::detile_into(r, bytes, data, &s.parts)
        {
            add(NOT_DETILED, 1);
            continue;
        }
        for &&(level, slice, sub, f, rows, row_bytes) in &these {
            d.done.push((level, slice));
            if hashes && let Some(data) = data {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe { piece_hash(data, &f, rows, row_bytes) }));
            }
            #[cfg(windows)]
            add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth));
            #[cfg(target_os = "linux")]
            add(count, u64::from(f.footprint.row_pitch) * u64::from(rows) * u64::from(f.footprint.depth));
            let mut f = f;
            #[cfg(windows)]
            {
                f.Offset += at;
            }
            #[cfg(target_os = "linux")]
            {
                f.offset += at;
            }
            copies.push((sub, f));
        }
        // The title's CPU reads level 0: a plain image of it, tight rows.
        if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        d.upload = Some(Op::Upload {
            into: hosted.clone(),
            buffer,
            copies,
            #[cfg(target_os = "linux")]
            retile,
        });
        if let Some(data) = data {
            d.base = data.wrapping_sub(at as usize).cast_const();
        }
    }
    d
}

/// One array slice's pieces: its layout where that is not the full one, its slice in the layout used, and the parts to detile.
struct Sliced {
    slice: u32,
    relocated: Option<larp_formats::texture::Layout>,
    in_layout: u32,
    parts: Vec<crate::texture::Part>,
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
pub(super) fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}
