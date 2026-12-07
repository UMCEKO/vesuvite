#[allow(unused_imports)]
use super::*;

pub(super) fn file_word(place: &str) -> String {
    place.chars().map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' }).collect()
}

/// Block-compressed formats (4x4 texel blocks).
pub(super) fn compressed(format: u32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

/// The box of a texture `w` x `h` the crop takes: x, y, w, h.
pub(super) fn crop_box(c: &Config, w: u32, h: u32, block: bool, depth_stencil: bool) -> [u32; 4] {
    let Some(f) = c.crop else { return [0, 0, w, h] };
    if depth_stencil || w < CROP_MIN || h < CROP_MIN {
        return [0, 0, w, h];
    }
    let mut x = ((f[0] * w as f32) as u32).min(w - 1);
    let mut y = ((f[1] * h as f32) as u32).min(h - 1);
    let mut bw = ((f[2] * w as f32).ceil() as u32).clamp(1, w - x);
    let mut bh = ((f[3] * h as f32).ceil() as u32).clamp(1, h - y);
    if block {
        x &= !3;
        y &= !3;
        bw = bw.next_multiple_of(4).min(w - x);
        bh = bh.next_multiple_of(4).min(h - y);
    }
    [x, y, bw, bh]
}

/// Records a copy of subresource 0 of `tex` (in the layout the list's last
/// use of it needs, `crate::barriers::read_first`) on `list`, into the
/// ring or the pool.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub(super) fn texture(
    list: &HostList,
    c: &Config,
    tex: &Arc<crate::resource::HostTexture>,
    role: &'static str,
    place: String,
    resource: usize,
    exec: u64,
    record_frame: u64,
) -> TexCopy {
    let host = Arc::as_ptr(tex) as usize;
    // SAFETY: a live texture.
    let d = unsafe { tex.texture.GetDesc() };
    let three = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let depth = if three { u32::from(d.DepthOrArraySize) } else { 1 };
    let mut copy = TexCopy {
        role,
        place,
        resource,
        host,
        format: d.Format.0 as u32,
        footprint: 0,
        size: [d.Width as u32, d.Height, u32::from(d.DepthOrArraySize)],
        boxed: [0, 0, d.Width as u32, d.Height],
        pitch: 0,
        rows: 0,
        state: 0,
        outcome: Outcome::Refused("not copied"),
    };
    let refuse = |mut copy: TexCopy, why: &'static str, counter: usize| {
        add(counter, 1);
        copy.outcome = Outcome::Refused(why);
        copy
    };
    if d.SampleDesc.Count > 1 || d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return refuse(copy, "multisampled or a buffer", at::KIND);
    }
    let Some(state) = list.last_use(tex) else {
        return refuse(copy, "the list has no use of it", at::STATE);
    };
    copy.state = state;
    let toggle = TOGGLE.load(Relaxed);
    // Copied once a frame as an input, once a session as an asset texture
    // (one the host neither renders to nor writes) in the toggle.
    let asset = toggle && tex.title_written();
    {
        let earlier = with_alloc(|a| {
            frame_turn(a, record_frame);
            if asset && let Some(s) = a.assets.get(&(resource, host)) {
                return Some((s.clone(), true));
            }
            if role == "in" && let Some(s) = a.inputs.get(&host) {
                return Some((s.clone(), false));
            }
            None
        });
        if let Some(((e, p), was_asset)) = earlier {
            add(if was_asset { at::ASSET } else { at::SAME }, 1);
            copy.outcome = Outcome::Same(e, p);
            return copy;
        }
    }
    const DEPTH_STENCIL: u32 = 0x2;
    let depth_stencil = d.Flags.0 as u32 & DEPTH_STENCIL != 0;
    // A depth texture is copied whole (the crop cannot take a box of one):
    // tens of megabytes a copy, left out with `LARP_RECORD_DEPTH=0`.
    if depth_stencil && !c.depth {
        return refuse(copy, "depth textures are left out", at::KIND);
    }
    copy.boxed = crop_box(c, d.Width as u32, d.Height, compressed(copy.format), depth_stencil);
    let whole = copy.boxed == [0, 0, d.Width as u32, d.Height];
    let Some(host_device) = crate::host::host() else {
        return refuse(copy, "no host", at::KIND);
    };
    let shape = D3D12_RESOURCE_DESC {
        Width: u64::from(copy.boxed[2]),
        Height: copy.boxed[3],
        DepthOrArraySize: if three { d.DepthOrArraySize } else { 1 },
        MipLevels: 1,
        Alignment: 0,
        ..d
    };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    // SAFETY: outputs for one subresource of a description.
    unsafe {
        host_device.device.GetCopyableFootprints(&shape, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total))
    };
    if total == 0 || total == u64::MAX || rows == 0 {
        return refuse(copy, "no footprint", at::KIND);
    }
    copy.footprint = fp.Footprint.Format.0 as u32;
    copy.pitch = fp.Footprint.RowPitch;
    copy.rows = rows * depth;
    let len = u64::from(copy.pitch) * u64::from(copy.rows);
    let tail = copy.tail(exec);
    let header = copy.header();
    let got = with_alloc(|a| {
        frame_turn(a, record_frame);
        if a.copies >= c.copies {
            return Err(("the frame's copies were at the cap", at::CAP));
        }
        let got = alloc(a, len, record_frame, tail, Some(header)).map_err(|why| {
            let counter = match why {
                "the ring was being saved" => at::FROZEN,
                "the frame's copies were dropped" | "the writer was behind" | "the pool was empty" => at::DROPPED,
                _ => at::ROOM,
            };
            (why, counter)
        })?;
        a.copies += 1;
        // An input is copied again after a watched execution wrote it.
        if role == "in" {
            a.inputs.insert(host, (exec, copy.place.clone()));
        } else {
            a.inputs.remove(&host);
        }
        if asset {
            a.assets.insert((resource, host), (exec, copy.place.clone()));
        }
        Ok(got)
    });
    let (into, offset, dest) = match got {
        Ok(got) => got,
        Err((why, counter)) => return refuse(copy, why, counter),
    };
    fp.Offset = offset;
    let boxed = D3D12_BOX {
        left: copy.boxed[0],
        top: copy.boxed[1],
        front: 0,
        right: copy.boxed[0] + copy.boxed[2],
        bottom: copy.boxed[1] + copy.boxed[3],
        back: depth,
    };
    let l = &list.list;
    // Where the title's use that is recorded has it in a layout a copy
    // does not read, there and back around the copy.
    let moved = crate::barriers::read_first(&tex.texture, state, depth_stencil);
    // SAFETY: an open list; live resources; the destination range is the
    // copy's own (`alloc`), the box inside the subresource.
    unsafe {
        if let Some([read, _]) = &moved {
            crate::barriers::record_textures(l, std::slice::from_ref(read));
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&into),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&tex.texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let source_box = if whole { None } else { Some(&boxed as *const D3D12_BOX) };
        l.CopyTextureRegion(&to, 0, 0, 0, &from, source_box);
        if let Some([_, back]) = &moved {
            crate::barriers::record_textures(l, std::slice::from_ref(back));
        }
    }
    add(at::COPIES, 1);
    add(at::COPY_BYTES, len);
    copy.outcome = Outcome::Copied(dest);
    copy
}

/// A table's constant view of `size` bytes at `address`: the title's bytes
/// now, and the card's as the execution reads them if the view is in the
/// fed heap (a copy on the list, behind a wait for everything before it).
#[cfg(windows)]
pub(super) fn constants(list: &HostList, c: &Config, exec: &mut Exec, place: String, address: u64, size: u32, waited: &mut bool) {
    let fits = with_alloc(|a| {
        frame_turn(a, exec.record_frame);
        if a.consts >= c.consts {
            return false;
        }
        a.consts += 1;
        true
    });
    if !fits {
        add(at::CONSTS_CAP, 1);
        return;
    }
    add(at::CONSTS, 1);
    let kept = size.min(CONST_MAX);
    add(at::CONSTS_CUT, u64::from(kept < size));
    let mut bind = vec![0u8; kept as usize];
    if !crate::host::read_title(address as *const u8, &mut bind) {
        bind.clear();
    }
    let k = exec.consts.len();
    let card = card_constants(list, exec, k, address, kept, waited);
    match &card {
        Ok(_) => add(at::CARD, 1),
        Err(_) => add(at::CARD_NONE, 1),
    }
    exec.consts.push(ConstRange { place, address, size: kept, view: size, bind, submit: None, card });
}

#[cfg(windows)]
pub(super) fn card_constants(list: &HostList, exec: &Exec, k: usize, address: u64, len: u32, waited: &mut bool) -> Result<Dest, &'static str> {
    if len == 0 {
        return Err("no bytes");
    }
    let shadow = crate::heapfeed::holding(address, u64::from(len)).ok_or("not in the fed heap")?;
    let offset = shadow.offset_in(address).ok_or("not in the fed heap's card buffer")?;
    if shadow.left(address) < u64::from(len) {
        return Err("past the fed heap's card buffer");
    }
    let tail = format!("e{}-c{k}-card.bin", exec.id);
    let (into, at, dest) = with_alloc(|a| alloc(a, u64::from(len), exec.record_frame, tail, None))?;
    if !*waited {
        // Whatever wrote the bytes before, done before the copy reads them.
        crate::barriers::wait(list, crate::barriers::Wait::Dump);
        *waited = true;
    }
    // SAFETY: an open list; both buffers are live and the ranges inside
    // them (checked above; the destination is the copy's own).
    unsafe { list.list.CopyBufferRegion(&into, at, &shadow.buffer, offset, u64::from(len)) };
    Ok(dest)
}
