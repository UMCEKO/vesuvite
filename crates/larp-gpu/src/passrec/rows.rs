#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// The flash detector

pub(super) struct Slot {
    pub(super) buffer: HostBuf,
    pub(super) bytes: u64,
    pub(super) frame: u64,
    /// The submission that copies the rows (0: not sent yet).
    pub(super) ordinal: u64,
    pub(super) pending: bool,
    pub(super) width: u32,
    pub(super) format: u32,
    pub(super) stride: u64,
}

#[derive(Default)]
pub(super) struct Rows {
    pub(super) slots: Vec<Slot>,
    /// The slot the present in hand recorded into.
    pub(super) last: Option<usize>,
    /// Block means of the latest frames read, in frame order.
    pub(super) history: VecDeque<(u64, Vec<f32>)>,
    pub(super) said: bool,
}

pub(super) static ROWS: Mutex<Option<Rows>> = Mutex::new(None);
/// Read-back slots for the presented rows: a present's rows are read when
/// its copy has run, up to this many presents later.
pub(super) const SLOTS: usize = 4;

pub(super) fn bytes_per_texel(format: u32) -> Option<u64> {
    match format {
        24 | 28 | 29 | 87 | 91 => Some(4),
        10 => Some(8),
        _ => None,
    }
}

/// In the host's present list, with `texture` (the presented picture)
/// where a copy reads it: every Nth row copied into a read-back slot.
/// Whether it was.
#[cfg(windows)]
pub(crate) fn rows(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, frame: u64) -> bool {
    if !config().is_some_and(|c| c.flash) {
        return false;
    }
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    let format = d.Format.0 as u32;
    let mut guard = lock(&ROWS);
    let r = guard.get_or_insert_with(Rows::default);
    r.last = None;
    let Some(bpp) = bytes_per_texel(format) else {
        if !r.said {
            r.said = true;
            tracing::warn!(format, "pass recorder: the flash detector does not read this presented format; it is off");
        }
        return false;
    };
    let (width, height) = (d.Width as u32, d.Height);
    if height < FLASH_ROWS {
        return false;
    }
    let stride = (u64::from(width) * bpp).next_multiple_of(ALIGN);
    let bytes = stride * u64::from(FLASH_ROWS);
    let fitting = r.slots.iter().position(|s| !s.pending && s.bytes >= bytes);
    let at = match fitting {
        Some(at) => at,
        None => {
            // A new slot, or one too small made again.
            let room = if r.slots.len() < SLOTS { Some(r.slots.len()) } else { r.slots.iter().position(|s| !s.pending) };
            let Some(room) = room else {
                add(at::ROWS_BUSY, 1);
                return false;
            };
            let Some(buffer) = buffer(D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { return false };
            let slot = Slot { buffer, bytes, frame, ordinal: 0, pending: false, width, format, stride };
            if room == r.slots.len() {
                r.slots.push(slot);
            } else {
                r.slots[room] = slot;
            }
            room
        }
    };
    let s = &mut r.slots[at];
    (s.frame, s.ordinal, s.pending, s.width, s.format, s.stride) = (frame, 0, true, width, format, stride);
    for i in 0..FLASH_ROWS {
        let y = (2 * i + 1) * height / (2 * FLASH_ROWS);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location does not release.
            pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: stride * u64::from(i),
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: d.Format,
                        Width: width,
                        Height: 1,
                        Depth: 1,
                        RowPitch: stride as u32,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let row = D3D12_BOX { left: 0, top: y, front: 0, right: width, bottom: y + 1, back: 1 };
        // SAFETY: an open list; the texture in the copy source state; the
        // row inside it and the slot's range.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&row)) };
    }
    r.last = Some(at);
    add(at::ROWS, 1);
    true
}

#[cfg(target_os = "linux")]
pub(crate) fn rows(cmd: larp_gpu_abi::CmdListHandle, image: larp_gpu_abi::ImageId, frame: u64) -> bool {
    use larp_gpu_abi::{Box3d, PlacedSubresourceFootprint, SubresourceFootprint, TextureCopyLocation};
    if !config().is_some_and(|c| c.flash) {
        return false;
    }
    let Some(backend) = crate::backend::backend() else { return false };
    let d = backend.image_desc(image);
    let format = d.format.0;
    let mut guard = lock(&ROWS);
    let r = guard.get_or_insert_with(Rows::default);
    r.last = None;
    let Some(bpp) = bytes_per_texel(format) else {
        if !r.said {
            r.said = true;
            tracing::warn!(format, "pass recorder: the flash detector does not read this presented format; it is off");
        }
        return false;
    };
    let (width, height) = (d.width as u32, d.height);
    if height < FLASH_ROWS {
        return false;
    }
    let stride = (u64::from(width) * bpp).next_multiple_of(ALIGN);
    let bytes = stride * u64::from(FLASH_ROWS);
    let fitting = r.slots.iter().position(|s| !s.pending && s.bytes >= bytes);
    let at = match fitting {
        Some(at) => at,
        None => {
            let room = if r.slots.len() < SLOTS { Some(r.slots.len()) } else { r.slots.iter().position(|s| !s.pending) };
            let Some(room) = room else {
                add(at::ROWS_BUSY, 1);
                return false;
            };
            let Some(buffer) = make_readback_buffer(bytes) else { return false };
            let slot = Slot { buffer, bytes, frame, ordinal: 0, pending: false, width, format, stride };
            if room == r.slots.len() {
                r.slots.push(slot);
            } else {
                r.slots[room] = slot;
            }
            room
        }
    };
    let s = &mut r.slots[at];
    (s.frame, s.ordinal, s.pending, s.width, s.format, s.stride) = (frame, 0, true, width, format, stride);
    for i in 0..FLASH_ROWS {
        let y = (2 * i + 1) * height / (2 * FLASH_ROWS);
        let to = TextureCopyLocation::PlacedFootprint {
            buffer: s.buffer,
            footprint: PlacedSubresourceFootprint {
                offset: stride * u64::from(i),
                footprint: SubresourceFootprint {
                    format: d.format,
                    width,
                    height: 1,
                    depth: 1,
                    row_pitch: stride as u32,
                },
            },
        };
        let from = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        let row = Box3d { left: 0, top: y, front: 0, right: width, bottom: y + 1, back: 1 };
        backend.cmd_copy_texture_region(cmd, &to, [0, 0, 0], &from, Some(row));
    }
    r.last = Some(at);
    add(at::ROWS, 1);
    true
}

/// The present list [`rows`] recorded into was sent: `flown`, the
/// submission it flies as, or 0 if it was run and waited for.
pub(crate) fn rows_sent(recorded: bool, flown: u64) {
    if !recorded {
        return;
    }
    let mut guard = lock(&ROWS);
    if let Some(r) = guard.as_mut()
        && let Some(at) = r.last.take()
    {
        r.slots[at].ordinal = if flown != 0 { flown } else { crate::host::started().max(1) };
    }
}
