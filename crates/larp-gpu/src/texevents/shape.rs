#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(super) struct DropImage(pub(super) ImageId);

#[cfg(target_os = "linux")]
impl Drop for DropImage {
    fn drop(&mut self) {
        if let Some(b) = crate::backend::backend() {
            b.destroy_image(self.0);
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn rows_for(format: DxgiFormat, height: u32) -> u32 {
    let bc = matches!(format.0, 70..=84 | 94..=99);
    if bc { height.max(1).div_ceil(4) } else { height.max(1) }
}

pub(super) const BUFFER: u32 = 1;
/// The most upload bytes that wait for a submission; past it an event's
/// bytes are read and detiled at the drain instead.
pub(super) const BOUND: u64 = 256 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
pub(super) const ARENA: u64 = 32 << 20;
pub(super) const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
pub(super) const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
#[cfg(windows)]
pub(super) const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);
#[cfg(target_os = "linux")]
pub(super) const SHADER_READ: u32 = ResourceState::ALL_SHADER_RESOURCE.0;

/// The address a placed view's description names (words 10 and 11).
pub(super) fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    pub(super) layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    pub(super) base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    pub(super) held: u32,
    /// The host texture's levels.
    pub(super) levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    pub(super) size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    pub(super) runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    pub(super) len: u64,
    /// The host texture's description (the title's from `base` on).
    pub(super) desc: [u32; 14],
    pub(super) footprints: OnceLock<Option<Footprints>>,
}

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
pub(super) struct Footprints {
    pub(super) parts: Vec<crate::texture::Part>,
    pub(super) subresources: Vec<u32>,
    pub(super) total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    pub(super) fn footprints(&self, host: &HostDesc) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    pub(super) fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
#[cfg(windows)]
pub(super) fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    let mips = u32::from(d.MipLevels).max(1);
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let subresources = mips * slices;
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.next_multiple_of(PLACEMENT);
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        for (i, (mut footprint, rows)) in footprints.into_iter().zip(rows).enumerate() {
            footprint.Offset += total;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total += bytes;
    }
    Some(Footprints { parts, subresources: subs, total })
}

#[cfg(target_os = "linux")]
pub(super) fn footprints(d: &ResourceDesc, first: u32, base: u32) -> Option<Footprints> {
    let backend = crate::backend::backend()?;
    let mips = u32::from(d.mip_levels).max(1);
    let three_d = d.dimension == 4;
    let slices = if three_d { 1 } else { u32::from(d.depth_or_array_size).max(1) };
    let subresources = mips * slices;
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        total = total.next_multiple_of(PLACEMENT);
        let mut fps = vec![PlacedSubresourceFootprint::default(); count as usize];
        let bytes = backend.copyable_footprints(d, start, count, 0, &mut fps);
        for (i, mut footprint) in fps.into_iter().enumerate() {
            footprint.offset += total;
            let rows = rows_for(footprint.footprint.format, footprint.footprint.height);
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total += bytes;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` 0x1443C4850 reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
pub(super) fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    if layout.slices == 1 {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if layout.thick || d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The textures the title placed in `[base, base + len)`, for the line of
/// the allocator whose arena that is (the textures of resources' chunks:
/// a mip texture is at a handle, not an address): how many, the bytes their
/// levels take there, and the bytes of the 4 KiB pages that lie wholly
/// inside them, textures that touch taken as one run.
pub(crate) fn placed_in(base: u64, len: u64) -> (u64, u64, u64) {
    fn pages((start, end): (u64, u64)) -> u64 {
        (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF)
    }
    let end = base.saturating_add(len);
    let mut in_range: Vec<(u64, u64)> = Vec::new();
    let reg = registry();
    for bucket in reg.addrs.iter() {
        let shard = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
        for &at in shard.ordered_entries.range(base..end) {
            if let Some(e) = shard.entries.get(&at) {
                in_range.push((at, e.shape.size as u64));
            }
        }
    }
    in_range.sort_unstable_by_key(|&(at, _)| at);
    let (mut textures, mut bytes, mut whole) = (0u64, 0u64, 0u64);
    let mut run: Option<(u64, u64)> = None;
    for (at, size) in in_range {
        let end = at + size;
        textures += 1;
        bytes += size;
        run = match run {
            Some((start, reached)) if at <= reached => Some((start, reached.max(end))),
            Some(closed) => {
                whole += pages(closed);
                Some((at, end))
            }
            None => Some((at, end)),
        };
    }
    whole += run.map_or(0, pages);
    (textures, bytes, whole)
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
pub(super) fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (at, len) in all {
        match out.last_mut() {
            Some((a, l)) if *a + *l >= at => *l = (*l).max(at + len - *a),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The hash of the runs of `bytes`: of all of them as one when they are a
/// single run from 0.
pub(super) fn hash_runs(bytes: &[u8], runs: &[(u64, u64)]) -> blake3::Hash {
    if let [(0, len)] = runs {
        return blake3::hash(&bytes[..*len as usize]);
    }
    let mut h = blake3::Hasher::new();
    for &(at, len) in runs {
        h.update(&bytes[at as usize..(at + len) as usize]);
    }
    h.finalize()
}

/// Whether the host takes block-compressed textures whose top level is no
/// multiple of the block.
#[cfg(windows)]
pub(super) fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS8, (&raw mut o).cast(), size_of_val(&o) as u32)
        };
        let on = asked.is_ok() && o.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = on,
            "texture events: block-compressed host textures that start at a level smaller than the block{}",
            if on { " are made with that level on top" } else { " keep the title's top level" }
        );
        on
    })
}

#[cfg(target_os = "linux")]
pub(super) fn unaligned_blocks() -> bool {
    true
}

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description.
pub(super) static SHAPES: Mutex<BTreeMap<([u32; 14], u32, bool), Option<Arc<Shape>>>> = Mutex::new(BTreeMap::new());

pub(super) fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    if let Some(s) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).get(&(*key, first, handle)) {
        return s.clone();
    }
    let made = make_shape(key, first, handle).map(Arc::new);
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).insert((*key, first, handle), made.clone());
    made
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
pub(super) fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let size = layout.bytes_from(held);
    let (size, runs) = (size as usize, vec![(0, size)]);
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        runs,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        layout,
    })
}

/// How an event found the registry: no entry at its address, the same
/// description with another first level, another description, the same
/// description and first level.
pub(super) const NEW: usize = 0;
pub(super) const LEVELS: usize = 1;
pub(super) const OTHER: usize = 2;
pub(super) const AGAIN: usize = 3;
/// The kind of a host texture made for a mip handle (`crate::mips`), in
/// [`Hosted`]'s counts (no event's kind is [`AGAIN`]).
pub(super) const MIP_HANDLE: usize = 3;
