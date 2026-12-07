use super::*;

/// The plain images given to the views, kept for the process's life (as
/// the title keeps the address it put in a view; a fill after the title's
/// teardown cleared a view adds one).
pub(super) static VIEW_IMAGES: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());

/// The fill of view `index` (`larp_game::mips::Mips::fills`), the
/// title's lines: once (the view's address 0 until then), the texture
/// found as the fill finds it, then the layout (+24), the size (+16) and the
/// texels' address (+8, last). A texture whose address is a loaded handle
/// gets a plain image of the level the title's layout names and a layout
/// object of the layer's for it; another (the title's fallback textures)
/// the title's layout and its memory's address.
pub(super) fn fill(index: usize) {
    use larp_game::mips::{ViewLayout, ViewTexture};
    let t = at();
    let f = &t.m.fills[index];
    let view = t.g(f.view);
    let function = 0x1_4000_0000 + f.function.rva as u64;
    // SAFETY: the title's view, globals, getters and texture.
    unsafe {
        if get::<u64>(view + 8) != 0 {
            return;
        }
        let (texture, swizzle_of) = match f.texture {
            ViewTexture::Global(at) => {
                let texture = get::<usize>(t.g(at));
                if texture == 0 {
                    return;
                }
                (texture, texture)
            }
            ViewTexture::Getter { call, thrice: true } => {
                if t.call0(call) == 0 {
                    return;
                }
                let texture = t.call0(call) as usize;
                let other = t.call0(call) as usize;
                if texture == 0 {
                    return;
                }
                (texture, other)
            }
            ViewTexture::Getter { call, thrice: false } => {
                let texture = t.call0(call) as usize;
                if texture == 0 {
                    return;
                }
                (texture, texture)
            }
        };
        // The layout's entry: 10 more for swizzle mode 9 (+0x40).
        let swizzled = usize::from(get::<u8>(swizzle_of + 0x40) == 9);
        let (width, height) = (get::<u16>(texture + 0x38), get::<u16>(texture + 0x3A));
        let (entry, high) = match f.layout {
            ViewLayout::Fixed(entry) => (entry, height),
            ViewLayout::ByHeight { height: h, at, otherwise } => {
                if height == h { (at, h) } else { (otherwise, height) }
            }
        };
        let title_layout = get::<usize>(t.g(t.m.globals.view_layouts) + 8 * (entry + 10 * swizzled));
        let size = u64::from(high) << 32 | u64::from(width);
        let (layout, texels) = match loaded_handle(texture) {
            Some(handle) => loaded_view(texture, handle, title_layout, function),
            None => (title_layout, t.call2(t.m.calls.cpu_address_of, get(texture + 0x18), get(texture + 0x20))),
        };
        put::<usize>(view + 24, layout);
        put::<u64>(view + 16, size);
        put::<u64>(view + 8, texels);
    }
}

/// A view's layout object and texels for a loaded texture: the level the
/// title's layout names (+20; the title makes them all for level 0), the
/// layer's layout of the texture's own description at that level, and the
/// level's plain image laid out by it.
///
/// # Safety
/// The title's texture and its layout object (or 0).
pub(super) unsafe fn loaded_view(texture: usize, handle: u64, title_layout: usize, function: u64) -> (usize, u64) {
    // SAFETY: by the caller.
    unsafe {
        let level = if title_layout != 0 {
            get::<u32>(title_layout + 20)
        } else {
            warn(Warn::ViewLayout, || format!("the view filled at {function:#x} has no layout of the title's: level 0 is read"));
            0
        };
        // The description block as `xmem_readback_item_alloc_dest_q` makes
        // one: 14 bytes of the description, the CPU kind, level, slice 0,
        // the bind.
        let mut block = Block::<32>::new();
        block.0[..14].copy_from_slice(&get::<[u8; 14]>(texture + 0x38));
        block.0[14] = (get::<u16>(texture + 0x10) & 3) as u8;
        block.u32(16, level);
        block.u32(24, u32::from(get::<u16>(texture + 0xE)));
        let layout = plain_layout(block.at());
        let l = &*(layout as *const PlainLayout);
        let (title_row, title_rows) =
            if title_layout != 0 { (get::<u32>(title_layout + 32), get::<u32>(title_layout + 40)) } else { (l.row, l.rows) };
        if (title_row, title_rows) != (l.row, l.rows) {
            let (row, rows) = (l.row, l.rows);
            warn(Warn::ViewLayout, || {
                format!(
                    "the view filled at {function:#x}: the title's layout is for rows of {title_row} bytes, {title_rows} \
                     rows; its texture's level {level} has {row}, {rows}"
                )
            });
        }
        let Some(image) = layer::level_image(handle, level) else {
            unreached(function, "a CPU sampler view's texture has no plain image (the layer's premise line says why)");
        };
        let mut plain = vec![0u8; l.size as usize].into_boxed_slice();
        lay_out(&image, l.measures(), plain.as_mut_ptr(), plain.len(), "a CPU sampler view");
        let texels = plain.as_ptr() as u64;
        VIEW_IMAGES.lock().unwrap_or_else(|e| e.into_inner()).push(plain);
        (layout, texels)
    }
}

/// The colour ramp's plain images, by handle, from the first sample of a
/// texture to its release ([`release`]).
pub(super) static RAMP_IMAGES: LazyLock<std::sync::RwLock<HashMap<u64, Box<[u8]>>>> = LazyLock::new(Default::default);

/// The format the colour ramp reads (it leaves any other alone,
/// 0x14077A770): four bytes a texel.
pub(super) const RAMP_FORMAT: u64 = 0x1C;

/// At the call of `tex_cpu_address_of_q(memory, resource)` in
/// `tex_colour_ramp_sample_cpu_q` (0x14077A75D), every sample: the address
/// the ramp adds its layout's offsets to. For a loaded handle, level 0's
/// plain image at the title's row pitch for the format the ramp reads, kept
/// until the texture's release; 0 (the ramp skips the sample, 0x14077A76A)
/// when the layer has none. The ramp's layout objects are all
/// [`ramp_layout`]'s, kept by the texture's size, so a texture with no
/// handle, read at its memory through one of them, is said.
pub(super) extern "win64" fn ramp_address(memory: u64, resource: u64) -> u64 {
    let t = at();
    let handle = if resource != 0 {
        // SAFETY: the title's resource object; its address method (vt+0x58).
        unsafe {
            let address: extern "win64" fn(u64) -> u64 = std::mem::transmute(get::<usize>(get::<usize>(resource as usize) + 0x58));
            address(resource)
        }
    } else {
        memory
    };
    if !layer::is_loaded(handle) {
        warn(Warn::RampTexture, || {
            format!("the colour ramp's texture (memory {memory:#x}, resource {resource:#x}) has no loaded handle: read at its memory through a plain layout")
        });
        // SAFETY: `tex_cpu_address_of_q(memory, resource)`.
        return unsafe { t.call2(t.m.calls.cpu_address_of, memory, resource) };
    }
    if let Some(image) = RAMP_IMAGES.read().unwrap_or_else(|e| e.into_inner()).get(&handle) {
        return image.as_ptr() as u64;
    }
    let Some(image) = layer::level_image(handle, 0) else {
        warn(Warn::RampTexture, || format!("the colour ramp's texture at handle {handle:#x} has no plain image: not sampled"));
        return 0;
    };
    // SAFETY: `tex_level_row_pitch_q(width, format, level)`.
    let row = unsafe { t.call3(t.m.calls.row_pitch, u64::from(image.width), RAMP_FORMAT, 0) as u32 };
    let m = Measures { row, slice: row.wrapping_mul(image.rows), rows: image.rows, depth: 1 };
    let mut plain = vec![0u8; m.slice as usize].into_boxed_slice();
    // SAFETY: `plain`'s bytes.
    unsafe { lay_out(&image, m, plain.as_mut_ptr(), plain.len(), "the colour ramp") };
    let mut images = RAMP_IMAGES.write().unwrap_or_else(|e| e.into_inner());
    images.entry(handle).or_insert(plain).as_ptr() as u64
}

/// At the call of `tex_xg_layout_create_q(description block)` in
/// `tex_colour_ramp_sample_cpu_q` (0x14077A876), once per texture size: a
/// layout object for a plain image.
pub(super) extern "win64" fn ramp_layout(block: u64) -> u64 {
    // SAFETY: the ramp's description block (0x14077A7FE to 0x14077A873).
    unsafe { plain_layout(block as usize) as u64 }
}

/// The start of a loaded texture's memory as the title placed it
/// (`layer::memory_start`), by handle, for [`rows_from_memory`]: from the
/// first object that reads the texture to the texture's release
/// ([`release`]). Shared, so a release leaves a reader its bytes.
pub(super) static ROWS_MEMORY: LazyLock<std::sync::RwLock<HashMap<u64, std::sync::Arc<[u8]>>>> = LazyLock::new(Default::default);

/// The value that ends a row before its length (0x14404D959).
pub(super) const ROW_END: u32 = 0xFFFF_BBFF;

/// The number of rows and words per row encoded in the title's width.
pub(super) fn row_dimensions(width: u16) -> (u32, u32) {
    let shift = 8 - (width & 7);
    (u32::from(width) >> shift, 1 << shift)
}

/// In place of `tex_rows_u32_read_from_memory_q(object)` 0x14404D770: the
/// rows of dwords an archetype extension object keeps ({+0x20 capacity,
/// +0x24 count, +0x28 rows of {count, count, values}}), read once per
/// object from the first texture of its archetype's drawable that has
/// memory and a view of its own. The title reads them at the address in
/// the texture's memory field (+0x18), linearly, with no layout object:
/// `width >> (8 - (width & 7))` rows of `0x100 >> (width & 7)` dwords, each
/// up to the first [`ROW_END`]. A loaded texture's field holds a handle,
/// whose placed bytes are supplied by [`rows_memory`]; any other texture is
/// read where its memory is, as the title does. (A tracked texture's field
/// is 0 on the console too, and the title passes over it.)
pub(super) extern "win64" fn rows_from_memory(object: u64) {
    let t = at();
    let c = &t.m.calls;
    let o = object as usize;
    // SAFETY: the title's object, drawable, texture list and textures, as
    // its function reads them; its allocator's memory.
    unsafe {
        // 0x14404D78E
        let archetype = get::<u64>(o + 8);
        if archetype == 0 {
            return;
        }
        let drawable = t.call1(c.archetype_drawable, archetype) as usize;
        if drawable == 0 {
            return;
        }
        // 0x14404D7B1: the drawable's textures, a list ended by 0.
        let mut list = (get::<u64>(get::<usize>(drawable + 0x10) + 0x30) & !7) as usize;
        // 0x14404D7BD: the rows the object has go.
        let had = get::<u32>(o + 0x24) as usize;
        let rows_at = get::<usize>(o + 0x28);
        for e in (0..had).map(|i| rows_at + 16 * i) {
            put::<u32>(e + 4, 0);
            let values = get::<u64>(e + 8);
            if values != 0 {
                t.call1(c.free, values);
            }
            put::<u32>(e, 0);
            put::<u64>(e + 8, 0);
        }
        put::<u32>(o + 0x24, 0);
        if list == 0 {
            return;
        }
        // 0x14404D81C: the first texture with a view other than the default
        // texture's, memory, and a width that gives a row.
        let default = get::<u64>(t.g(t.m.globals.default_view));
        let (tex, rows, row_len) = loop {
            let tex = get::<usize>(list);
            if tex == 0 {
                return;
            }
            list += 8;
            if get::<u64>(tex + 0x28) != default && get::<u64>(tex + 0x18) != 0 {
                let (rows, words) = row_dimensions(get::<u16>(tex + 0x38));
                if rows != 0 {
                    break (tex, rows, words);
                }
            }
        };
        // 0x14404D87B
        if get::<u32>(o + 0x20) < rows {
            // 0x14404D89A: room for the rows.
            let room = t.call2(c.alloc_aligned, 8, u64::from(rows << 4));
            if get::<u32>(o + 0x24) != 0 {
                unreached(0x1_4404_DA28, "the object has rows after they were cleared");
            }
            let old = get::<u64>(o + 0x28);
            if old != 0 {
                t.call1(c.free, old);
            }
            put::<u64>(o + 0x28, room);
            put::<u32>(o + 0x20, rows);
        }
        // 0x14404D8ED
        let rows_at = get::<usize>(o + 0x28);
        if rows_at == 0 {
            unreached(0x1_4404_D8FF, "no memory for the object's rows");
        }
        std::ptr::write_bytes(rows_at as *mut u8, 0, 16 * rows as usize);
        put::<u32>(o + 0x24, rows);
        // The bytes the rows are read from: a loaded texture's from the
        // layer, by its handle.
        let memory = get::<u64>(tex + 0x18);
        let placed = if layer::is_loaded(memory) {
            Some(rows_memory(memory, 4 * rows as usize * row_len as usize))
        } else if layer::is_handle(memory) {
            unreached(0x1_4404_D956, "the rows' texture is a mip texture, whose memory is a handle")
        } else {
            None
        };
        let mut values = Vec::with_capacity(row_len as usize);
        for row in 0..rows {
            // 0x14404D934: the row's place, by the texture's fields again.
            let at = (u64::from((0x100u32 >> (get::<u8>(tex + 0x38) & 7)).wrapping_mul(row)) << 2) as usize;
            values.clear();
            for i in 0..row_len as usize {
                let value = match &placed {
                    Some(bytes) => match bytes.get(at + 4 * i..at + 4 * i + 4) {
                        Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        None => unreached(0x1_4404_D956, "a row read past the end of its loaded texture's memory"),
                    },
                    None => get::<u32>(get::<usize>(tex + 0x18) + at + 4 * i),
                };
                if value == ROW_END {
                    break;
                }
                values.push(value);
            }
            // 0x14404D975
            let count = values.len() as u32;
            let kept = if count == 0 {
                0
            } else {
                // 0x14404D97D
                let kept = t.call2(c.alloc_aligned, 4, u64::from(count) << 2);
                if kept == 0 {
                    unreached(0x1_4404_DA0A, "no memory for a row's values");
                }
                std::ptr::copy_nonoverlapping(values.as_ptr(), kept as *mut u32, count as usize);
                kept
            };
            // 0x14404D9B4
            let e = get::<usize>(o + 0x28) + 16 * row as usize;
            put::<u32>(e + 4, 0);
            let old = get::<u64>(e + 8);
            if old != 0 {
                t.call1(c.free, old);
            }
            put::<u32>(e, count);
            put::<u32>(e + 4, count);
            put::<u64>(e + 8, kept);
        }
    }
}

/// Use the original row bytes while the texture has never exposed a resource
/// object. Otherwise use the existing reconstruction and its readback cache.
pub(super) fn rows_memory(handle: u64, len: usize) -> std::sync::Arc<[u8]> {
    if let Some(bytes) = layer::placed_row_prefix(handle, len) {
        return bytes;
    }
    if let Some(bytes) = ROWS_MEMORY.read().unwrap_or_else(|e| e.into_inner()).get(&handle)
        && bytes.len() >= len
    {
        return bytes.clone();
    }
    let Some(bytes) = layer::memory_start(handle, len) else {
        unreached(0x1_4404_D956, "the rows' loaded texture has no memory the layer can rebuild")
    };
    let bytes: std::sync::Arc<[u8]> = bytes.into();
    ROWS_MEMORY.write().unwrap_or_else(|e| e.into_inner()).insert(handle, bytes.clone());
    bytes
}

pub(super) extern "win64" fn fill0() -> u64 {
    fill(0);
    0
}
pub(super) extern "win64" fn fill1() -> u64 {
    fill(1);
    0
}
pub(super) extern "win64" fn fill2() -> u64 {
    fill(2);
    0
}
pub(super) extern "win64" fn fill3() -> u64 {
    fill(3);
    0
}
pub(super) extern "win64" fn fill4() -> u64 {
    fill(4);
    0
}
pub(super) extern "win64" fn fill5() -> u64 {
    fill(5);
    0
}
pub(super) extern "win64" fn fill6() -> u64 {
    fill(6);
    0
}
pub(super) extern "win64" fn fill7() -> u64 {
    fill(7);
    0
}

/// The fills in the table's order, and the title's names for them.
pub(super) const FILLS: [(&str, extern "win64" fn() -> u64); 8] = [
    ("tex_cpu_view_fill_rgba8_256x128_q", fill0),
    ("tex_cpu_view_fill_heightmap_bc7_q", fill1),
    ("tex_cpu_view_fill_watersystemheightmap_q", fill2),
    ("tex_cpu_view_fill_efc05bbf_q", fill3),
    ("tex_cpu_view_fill_9eaefcc6_q", fill4),
    ("tex_cpu_view_fill_98d5b7cd_q", fill5),
    ("tex_cpu_view_fill_f8abfe2d_q", fill6),
    ("tex_cpu_view_fill_230beef4_q", fill7),
];

/// `gctx_texture_readback_sync_level_q(texture, level, copy out) -> item`:
/// the item made, the card's work submitted and waited for.
pub(super) fn readback_item(t: &At, texture: u64, level: u32, copy_out: bool) -> usize {
    // SAFETY: the title's function of these arguments.
    unsafe { t.call3(t.m.calls.readback_sync_level, texture, u64::from(level), u64::from(copy_out)) as usize }
}

/// What the title's copy out (`tex_readback_item_copy_out_q` 0x1456E1930,
/// `tex_readback_item_copy_to_q` 0x140979D80) leaves in `item`, with the
/// layer's plain image of the item's level (+0x40) of loaded `handle` in
/// place of the title's detile of the texture's memory: the image in the
/// title's allocation laid out by the item's layout object (its row and
/// slice pitches, as `tex_cpu_detile_copy_q` writes them), +0x18 the image,
/// +0x24 its size, +0x4A (plain image) and +0x49 (copied out: the item
/// frees the image with itself) set. `site` names the reader.
///
/// # Safety
/// `item` is a readback item the title made for the texture of `handle`.
pub(super) unsafe fn give_image(t: &At, item: usize, handle: u64, site: u64) {
    let c = &t.m.calls;
    // SAFETY: by the caller; the title's layout object and functions.
    unsafe {
        if get::<u64>(item + 0x50) != 0 {
            warn(Warn::LoadedCopy, || {
                format!("readback item {item:#x} of loaded handle {handle:#x} has a GPU copy destination")
            });
        }
        let layout = get::<usize>(item + 0x38);
        if layout == 0 || get::<usize>(layout) != t.g(t.m.globals.layout_vtable) {
            unreached(site, "a loaded texture's readback item has no layout object of the title's");
        }
        // 0x1456E1941: the plain image's size, layout vt+56.
        let plain_size: extern "win64" fn(usize) -> u32 = std::mem::transmute(get::<usize>(get::<usize>(layout) + 56));
        let size = plain_size(layout);
        put::<u32>(item + 0x24, size);
        // 0x1456E195A
        let to = t.call1(c.new16, u64::from(size)) as usize;
        if to == 0 {
            unreached(site, "xmem_new16 gave no memory for a readback item's image");
        }
        // 0x140979D80: in place of the layout's detile (vt+40), the layer's
        // image of the level.
        let level = get::<u32>(item + 0x40);
        let Some(image) = layer::level_image(handle, level) else {
            unreached(site, "a wind readback's texture has no plain image (the layer's premise line says why)");
        };
        let measures = Measures {
            row: get::<u32>(layout + 32),
            slice: get::<u32>(layout + 36),
            rows: get::<u32>(layout + 40),
            depth: get::<u32>(layout + 44),
        };
        lay_out(&image, measures, to as *mut u8, size as usize, "a wind readback item");
        // 0x140979DB7
        t.call1(c.item_free_source, item as u64);
        put::<u64>(item + 0x18, to as u64);
        let mut bytes = get::<u32>(item + 0x24);
        if bytes == 0 {
            // 0x140979DE0
            bytes = t.call1(c.plain_size, (item + 8) as u64) as u32;
        }
        put::<u32>(item + 0x24, bytes);
        put::<u8>(item + 0x4A, 1);
        // 0x1456E1966
        put::<u8>(item + 0x49, 1);
    }
}

/// In place of `tex_bc_readback_sync_level0_q(texture) -> cache`
/// 0x1456E1990: the wind's block cache over level 0 of a block-format
/// texture. A loaded texture's item is made with no copy out and given the
/// layer's image of level 0 ([`give_image`]); another's as the title makes
/// it, copied out.
pub(super) extern "win64" fn bc_level0(texture: u64) -> u64 {
    let t = at();
    let tex = texture as usize;
    // SAFETY: the title's texture and its allocation of the cache.
    unsafe {
        // 0x1456E199E
        let cache = t.call1(t.m.calls.new16, 0x4508) as usize;
        let handle = loaded_handle(tex);
        // 0x1456E19AE
        let item = readback_item(t, texture, 0, handle.is_none());
        if let Some(handle) = handle
            && item != 0
        {
            give_image(t, item, handle, 0x1_456E_19AE);
        }
        put::<u64>(cache, item as u64);
        // 0x1456E19B6
        if !block_format(get::<u8>(tex + 0x3F)) {
            unreached(0x1_456E_1A3C, "the wind's level 0 readback of a texture of no block format");
        }
        // 0x1456E19DE: the tags, then the locks.
        std::ptr::write_bytes((cache + 0x4008) as *mut u8, 0xFF, 0x400);
        std::ptr::write_bytes((cache + 0x4408) as *mut u8, 0, 0x100);
        cache as u64
    }
}

/// In place of `tex_wind_entry_level_readbacks_create_q(entry)`
/// 0x1409782F0: an entry's level caches (every level for entry +0xB9 == 1,
/// else level 0), each with its readback item. A loaded texture's items are
/// made with no copy out and given the layer's image of their level
/// ([`give_image`]), where the title's read the texture's memory in place;
/// another's as the title makes them.
pub(super) extern "win64" fn wind_levels(entry: u64) -> u64 {
    let t = at();
    let c = &t.m.calls;
    let e = entry as usize;
    // SAFETY: the title's entry, its array {+0xD8 capacity, +0xDC count,
    // +0xE0 items} and texture.
    unsafe {
        let texture = get::<u64>(e + 0xD0);
        if texture == 0 || get::<u32>(e + 0xDC) != 0 {
            return texture;
        }
        // 0x14097831C
        let mut levels = 1u32;
        if get::<u8>(e + 0xB9) == 1 {
            // 0x1409783FB
            levels = u32::from(get::<u8>(texture as usize + 0x42));
            if levels == 0 {
                put::<u32>(e + 0xDC, 0);
                return texture;
            }
        }
        // 0x140978331
        let count = if get::<u32>(e + 0xD8) >= levels {
            0
        } else {
            // 0x140978342
            t.call2(c.array_reserve, (e + 0xD8) as u64, u64::from(levels));
            get::<u32>(e + 0xDC)
        };
        if count != levels {
            // 0x140978371
            let items = get::<usize>(e + 0xE0);
            std::ptr::write_bytes((items + 8 * count as usize) as *mut u8, 0, 8 * levels.wrapping_sub(count) as usize);
        }
        put::<u32>(e + 0xDC, levels);
        let handle = loaded_handle(texture as usize);
        for level in 0..levels {
            // 0x140978391
            let cache = t.call1(c.new16, 0x1010) as usize;
            if cache != 0 {
                // 0x1409783AA
                let item = readback_item(t, get::<u64>(e + 0xD0), level, false);
                if let Some(handle) = handle
                    && item != 0
                {
                    give_image(t, item, handle, 0x1_4097_83AA);
                }
                // 0x1409783B1: 256 tags {-1, 0xDEADBEEFDEADBEEF, 0}.
                for i in (0..0x1000).step_by(16) {
                    put::<u32>(cache + i, u32::MAX);
                    put::<u16>(cache + i + 12, 0);
                    put::<u64>(cache + i + 4, 0xDEAD_BEEF_DEAD_BEEF);
                }
                put::<u64>(cache + 0x1008, item as u64);
                put::<u32>(cache + 0x1000, 0x100);
            }
            // 0x1409783E9
            put::<usize>(get::<usize>(e + 0xE0) + 8 * level as usize, cache);
        }
        get::<u64>(e + 0xE0)
    }
}
