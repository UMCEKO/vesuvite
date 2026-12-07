use super::*;

/// Calls of the reader that found no plain image of its texture yet.
pub(super) static NO_IMAGE: AtomicU64 = AtomicU64::new(0);

/// The calling thread's static TLS block exists: as the title tests it
/// (byte +8 of the block) before it uses a readback item, and makes it.
pub(super) fn tls_ready(t: &At) {
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    // SAFETY: the thread's TLS array and the title's slot in it; the title's
    // `TlsIndex`.
    unsafe {
        let block = get::<usize>(array + 8 * get::<u32>(t.g(t.m.globals.tls_index)) as usize);
        if get::<u8>(block + 8) == 0 {
            t.call0(t.m.calls.tls_init);
        }
    }
}

/// In place of `tex_hashed_texture_readback_once_q()` 0x140123730: the one
/// mip texture the title's CPU reads, read once into the title's table of
/// 16-byte texels. The title copied the texture's memory to the readback
/// item's buffer on the card and read it three frames later; the layer
/// keeps a plain image of the texture's finest level when it detiles it,
/// and the item is pointed at that image in its plain-image mode (+0x4A),
/// which the title's own texel reader (`tex_readback_item_texel_address_q`)
/// reads in rows. While the layer has no image the reader returns and the
/// title calls it again (counted).
pub(super) extern "win64" fn readback_once() -> u64 {
    let t = at();
    let g = &t.m.globals;
    // SAFETY: the title's globals, dictionary, texture and readback item;
    // the table of texels is the title's (16 bytes each).
    unsafe {
        if get::<u8>(t.g(g.readback_done)) != 0 {
            return 0;
        }
        let dictionary = u64::from(get::<u32>(t.g(g.readback_dict)));
        // 0x14012389D
        if t.call1(t.m.calls.dict_ready, dictionary) as u8 == 0 {
            return 0;
        }
        let texture = t.call2(t.m.calls.texture_by_hash, dictionary, g.readback_hash);
        put::<u64>(t.g(g.readback_texture), texture);
        if texture == 0 {
            // (Not there before its first residency: the title asks again.)
            return 0;
        }
        let handle = memory(texture);
        if !layer::is_handle(handle) {
            warn(Warn::Reader, || format!("the CPU reader's texture's memory is no handle ({handle:#x})"));
            return 0;
        }
        if !CPU_READ.lock().unwrap_or_else(|e| e.into_inner()).contains(&handle) {
            warn(Warn::Reader, || format!("the CPU reader's texture's handle {handle:#x} was not handed out for it"));
        }
        let Some(image) = layer::cpu_image(handle) else {
            if NO_IMAGE.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::debug!("mips: the CPU reader's texture has no plain image yet; it is asked again at the next call");
            }
            return 0;
        };
        // 0x1401238D4
        let item = t.call1(t.m.calls.readback_item, texture) as usize;
        put::<u64>(t.g(g.readback_item), item as u64);
        if item == 0 {
            return 0;
        }
        tls_ready(t);
        let (width, height) = (u32::from(get::<u16>(item + 8)), u32::from(get::<u16>(item + 0xA)));
        let depth = if get::<u8>(item + 0xE) == 3 { u32::from(get::<u16>(item + 0xC)).max(1) } else { 1 };
        let format = get::<u8>(item + 0xF);
        let blocks =
            format.wrapping_sub(70) < 15 || format.wrapping_sub(94) < 6 || format.wrapping_sub(121) < 4;
        // The image as the item's plain-image mode reads it: rows (of 4x4
        // blocks for a block-compressed format) at a pitch, slices at a pitch.
        let layout: Option<(u32, u32, u64, u64)> = if blocks {
            let block = (2 * t.call1(t.m.calls.bits_per_element, u64::from(format)) as u32) & 0x1FFF_FFFE;
            let (wide, high) = (((width + 3) & !3) >> 2, ((height + 3) & !3) >> 2);
            let row = block.wrapping_mul(wide);
            Some((row, high, u64::from(row), u64::from(row) * u64::from(high)))
        } else {
            let object = get::<usize>(item + 0x38);
            if object != 0 && get::<usize>(get::<usize>(object) + 24) == t.f(t.m.calls.linear_offset) {
                let row = get::<u32>(object + 48).wrapping_mul(width);
                Some((row, height, u64::from(get::<u32>(object + 32)), u64::from(get::<u32>(object + 36))))
            } else {
                None
            }
        };
        let fits = image.width == width && image.height == height && image.depth == depth;
        let Some((row, rows, pitch, slice)) = layout.filter(|_| fits) else {
            warn(Warn::ReaderImage, || {
                format!(
                    "the CPU reader's image ({}x{}x{}) does not fit its item ({width}x{height}x{depth}, format {format}), \
                     or the item's layout is not the title's plain one: its table is left empty",
                    image.width, image.height, image.depth
                )
            });
            finish_readback(t, item);
            return 0;
        };
        if image.row_bytes != row || image.rows != rows || pitch < u64::from(row) {
            warn(Warn::ReaderImage, || {
                format!(
                    "the CPU reader's image has rows of {} bytes, {} a slice; its item reads {row}, {rows} at a pitch of {pitch}",
                    image.row_bytes, image.rows
                )
            });
        }
        let copy = u64::from(image.row_bytes.min(row));
        let length = slice * u64::from(depth - 1) + pitch * u64::from(rows.max(1) - 1) + u64::from(row);
        let mut plain = vec![0u8; length as usize];
        for z in 0..u64::from(depth) {
            for y in 0..u64::from(rows.min(image.rows)) {
                let from = ((z * u64::from(image.rows) + y) * u64::from(image.row_bytes)) as usize;
                let to = (slice * z + pitch * y) as usize;
                if let Some(bytes) = image.bytes.get(from..from + copy as usize) {
                    plain[to..to + copy as usize].copy_from_slice(bytes);
                }
            }
        }
        put::<u64>(item + 0x18, plain.as_ptr() as u64);
        put::<u8>(item + 0x4A, 1);
        // 0x1401237C5: byte +0x121A4 of the context at +0x12A8 of the
        // thread's block of the title's := 1, as the title writes it
        // before its reads.
        put::<u8>(get::<usize>(crate::hooks::title_tls_block() + 0x12A8) + 0x121A4, 1);
        // 0x1401237E6: every texel through the item's reader (vt+0).
        let texel: extern "win64" fn(usize, usize, u64, u64, u64, u64, u64, u64, u64) -> u64 =
            std::mem::transmute(get::<usize>(get::<usize>(item)));
        let table = t.g(g.readback_table);
        let mut out = Block::<16>::new();
        let mut row_start = 0i32;
        for x in 0..width {
            for y in 0..height {
                texel(item, out.at_mut(), u64::from(x), u64::from(y), 0, 0, 0, 2, 0);
                let index = row_start.wrapping_add(y as i32) as i64;
                put::<[u8; 16]>((table as i64 + 16 * index) as usize, out.0);
            }
            row_start = row_start.wrapping_add(height as i32);
        }
        drop(plain);
        finish_readback(t, item);
        tracing::debug!(
            "mips: the CPU reader's texture read ({width}x{height}) after {} calls with no image",
            NO_IMAGE.load(Ordering::Relaxed)
        );
    }
    0
}

/// The reader's item freed (its copy destination +0x50, then the item) and
/// the done flag set: 0x140123876.
pub(super) fn finish_readback(t: &At, item: usize) {
    let g = &t.m.globals;
    tls_ready(t);
    // SAFETY: the title's item and globals.
    unsafe {
        t.call1(t.m.calls.item_free_dest, item as u64);
        t.call1(t.m.calls.item_free, item as u64);
        put::<u64>(t.g(g.readback_item), 0);
        put::<u8>(t.g(g.readback_done), 1);
    }
}
