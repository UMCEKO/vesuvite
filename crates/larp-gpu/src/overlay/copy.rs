use std::sync::Mutex;

use larp_gpu_abi::{
    CmdListHandle, DxgiFormat, ImageId, MemoryKind, MemoryPool, PlacedSubresourceFootprint, SubresourceFootprint,
    TextureCopyLocation,
};

use crate::host::OwnedBuffer;

use super::{Look, PLACES, Panel, Place, SLOTS, Texel, encode, picture, raster, scale, size, squeeze, squeeze_of};

const TEXTURE_DATA_PITCH_ALIGNMENT: u64 = 256;
const CORNER_INSET: u32 = 16;

struct Drawn<B = OwnedBuffer> {
    output: (u32, u32, u32, (u32, u32)),
    buffer: Option<(B, PlacedSubresourceFootprint)>,
    number: u64,
    inset: u32,
}

impl<B> Drawn<B> {
    fn new(output: (u32, u32, u32, (u32, u32))) -> Self {
        Self { output, buffer: None, number: 0, inset: 0 }
    }

    fn reset_for_output(&mut self, output: (u32, u32, u32, (u32, u32))) -> Option<B> {
        if self.output == output {
            return None;
        }
        self.output = output;
        self.number = 0;
        self.inset = 0;
        self.buffer.take().map(|(buf, _)| buf)
    }

    fn replace_buffer(&mut self, buf: B, footprint: PlacedSubresourceFootprint, number: u64, inset: u32) -> Option<B> {
        self.number = number;
        self.inset = inset;
        self.buffer.replace((buf, footprint)).map(|(old, _)| old)
    }
}

fn corner_scale(back_height: u32) -> f32 {
    const AT_96_DPI: f32 = 0.75;
    let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
    let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
    ((dpi as f32 / 96.0 * AT_96_DPI * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
}

static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

fn texel(format: DxgiFormat) -> Option<Texel> {
    Some(match format {
        DxgiFormat::R8G8B8A8_UNORM => Texel::Rgba8,
        DxgiFormat::B8G8R8A8_UNORM => Texel::Bgra8,
        DxgiFormat::R10G10B10A2_UNORM => Texel::Rgb10a2,
        DxgiFormat::R16G16B16A16_FLOAT => Texel::Rgba16f,
        _ => return None,
    })
}

pub(crate) fn record(
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    width: u32,
    height: u32,
) -> Option<Vec<OwnedBuffer>> {
    let backend = crate::backend::backend()?;
    let texel = texel(format)?;
    let buffers: Vec<OwnedBuffer> = PLACES
        .iter()
        .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
        .filter_map(|&place| record_one(backend, cmd, back, format, texel, width, height, place))
        .collect();
    (!buffers.is_empty()).then_some(buffers)
}

#[allow(clippy::too_many_arguments)]
fn record_one(
    backend: &'static dyn larp_gpu_abi::HostBackend,
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    texel: Texel,
    width: u32,
    height: u32,
    place: Place,
) -> Option<OwnedBuffer> {
    let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
    let sq = squeeze_of(width, height);
    let output = (width, height, format.0, sq);
    let d = drawn.get_or_insert_with(|| Drawn::new(output));
    let _retired_output = d.reset_for_output(output);
    let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
    let draw = |panel: &Panel| {
        let (picture, inset) = match place {
            Place::Middle => {
                let s = scale(panel, width, height);
                (s > 0).then_some(())?;
                (raster(panel, Look::menu(s)), 0)
            }
            Place::Corner | Place::Top => {
                let look = Look::corner(corner_scale(height));
                let (w, h) = size(panel, &look);
                (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(())?;
                (raster(panel, look), look.px(CORNER_INSET))
            }
        };
        Some((squeeze(picture, fx, fy), inset))
    };
    if let Some((number, picture, inset)) = picture(place, d.number, (width, height), (fx, fy), draw) {
        let pitch = (picture.width as u64 * texel.bytes() as u64).next_multiple_of(TEXTURE_DATA_PITCH_ALIGNMENT);
        let raw = backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, pitch * u64::from(picture.height), false, false)
            .ok()?;
        let resource = OwnedBuffer::new(raw);
        let data = backend.buffer_mapped_ptr(resource.id())?;
        let footprint = PlacedSubresourceFootprint {
            offset: 0,
            footprint: SubresourceFootprint {
                format,
                width: picture.width,
                height: picture.height,
                depth: 1,
                row_pitch: pitch as u32,
            },
        };
        // SAFETY: newly allocated upload buffer holds pitch * picture.height bytes.
        unsafe { encode(&picture, texel, data, pitch as usize) };
        let _retired_prev = d.replace_buffer(resource, footprint, number, inset);
    }
    let (buffer, footprint) = d.buffer.as_ref()?;
    let f = footprint.footprint;
    let inset = d.inset;
    if f.width > width || f.height > height {
        return None;
    }
    let (x, y) = match place {
        Place::Middle => ((width - f.width) / 2, (height - f.height) / 2),
        Place::Corner => {
            let margin = if inset == 0 { (14 * height).div_ceil(941) } else { inset };
            super::panels::place((f.width, f.height), (width, height), margin)
        }
        Place::Top => {
            if f.height + inset > height {
                return None;
            }
            ((width - f.width) / 2, inset)
        }
    };
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex { image: back, subresource: 0 },
        [x, y, 0],
        &TextureCopyLocation::PlacedFootprint { buffer: buffer.id(), footprint: *footprint },
        None,
    );
    Some(buffer.clone())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use larp_gpu_abi::{BufferId, PlacedSubresourceFootprint};

    use super::Drawn;

    #[derive(Clone)]
    struct GuardedBuf {
        _inner: Arc<GuardInner>,
    }

    struct GuardInner {
        id: BufferId,
        retired: Arc<Mutex<Vec<BufferId>>>,
    }

    impl Drop for GuardInner {
        fn drop(&mut self) {
            self.retired.lock().unwrap().push(self.id);
        }
    }

    fn make_buf(idx: u32, retired: &Arc<Mutex<Vec<BufferId>>>) -> (BufferId, GuardedBuf) {
        let id = BufferId::from_parts(idx, 1);
        (id, GuardedBuf { _inner: Arc::new(GuardInner { id, retired: Arc::clone(retired) }) })
    }

    #[test]
    fn overlay_upload_buffers_retire_via_fence_guard_not_immediate_destroy() {
        let retired = Arc::new(Mutex::new(Vec::new()));
        let fp = PlacedSubresourceFootprint::default();
        let out_a = (1920, 1080, 28, (4096, 4096));
        let out_b = (2560, 1440, 28, (4096, 4096));
        let out_c = (2560, 1440, 24, (4096, 4096));
        let out_d = (2560, 1440, 24, (3072, 4096));

        let (id1, b1) = make_buf(1, &retired);
        let (id2, b2) = make_buf(2, &retired);
        let (id3, b3) = make_buf(3, &retired);
        let (id4, b4) = make_buf(4, &retired);

        let mut slot = Drawn::new(out_a);
        assert!(slot.replace_buffer(b1, fp, 1, 16).is_none());
        let in_flight_frame1 = slot.buffer.as_ref().unwrap().0.clone();

        let old1 = slot.replace_buffer(b2, fp, 2, 16).expect("replaced buffer returned");
        drop(old1);
        assert!(retired.lock().unwrap().is_empty());

        drop(in_flight_frame1);
        assert_eq!(*retired.lock().unwrap(), vec![id1]);

        let in_flight_frame2 = slot.buffer.as_ref().unwrap().0.clone();
        let old2 = slot.reset_for_output(out_b).expect("resize returns previous buffer");
        drop(old2);
        assert_eq!(*retired.lock().unwrap(), vec![id1]);
        drop(in_flight_frame2);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2]);

        assert!(slot.replace_buffer(b3, fp, 3, 16).is_none());
        let old3 = slot.reset_for_output(out_c).expect("format change returns previous buffer");
        drop(old3);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2, id3]);

        assert!(slot.replace_buffer(b4, fp, 4, 16).is_none());
        assert!(slot.reset_for_output(out_c).is_none());
        let old4 = slot.reset_for_output(out_d).expect("squeeze change returns previous buffer");
        let (id5, b5) = make_buf(5, &retired);
        assert!(slot.replace_buffer(b5, fp, 5, 16).is_none());
        drop(old4);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2, id3, id4]);

        drop(slot);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2, id3, id4, id5]);
    }
}
