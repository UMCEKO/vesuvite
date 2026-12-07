use super::*;

/// In place of `tex_init_loaded_q(texture, &map) -> texture` 0x140325090: a
/// loaded texture's place, the title's lines in the title's order; where
/// the title passed the texture's memory to `tex_create_d3d_resource`, a
/// loaded handle for the description as it then stands, with the bytes at
/// that memory (whole there: a resource's chunks are read before its place).
/// What `tex_create_d3d_resource` does with the handle is the title's own;
/// once it has returned the layer is told whether the memory field names
/// the handle (a handle nothing names is released there by the layer).
pub(super) extern "win64" fn init_loaded(texture: u64, map: u64) -> u64 {
    let t = at();
    let c = &t.m.calls;
    let tex = texture as usize;
    // SAFETY: the title's texture, being placed, and its map; the title's
    // functions of these arguments; the blocks live through each call.
    unsafe {
        // 0x14032509B: the resource base fixes +0x18, +0x28 and +0x30.
        t.call2(c.place_base, texture, map);
        // 0x1403250AB
        put::<usize>(tex, t.g(t.m.globals.loaded_vtable));
        let bind = get::<u16>(tex + 0xE);
        // 0x1403250B4
        if t.call1(c.needs_state_track, u64::from(bind)) as u8 != 0 {
            // 0x1403250D5: slices 1 for a volume, else the array size.
            let slices = if get::<u8>(tex + 0x3E) != 3 { u32::from(get::<u16>(tex + 0x3C)) } else { 1 };
            // 0x1403250D9
            t.call4(c.alloc_state_track, texture, u64::from(get::<u8>(tex + 0x42)), u64::from(slices), u64::from(bind));
        }
        // 0x1403250EB: count * stride, the texture's bytes.
        let size = (u32::from(get::<u16>(tex + 0xC)) & 0xFFF).wrapping_mul(get::<u32>(tex + 8));
        let plain = || t.call1(c.plain_size, (tex + 0x38) as u64) as u32;
        // 0x1403250F6: the level count cut, one at a time and not below 1,
        // while the bytes are under the description's.
        if size < plain() {
            let mut levels = get::<u8>(tex + 0x42).wrapping_sub(1);
            loop {
                put::<u8>(tex + 0x42, levels);
                if levels < 2 {
                    break;
                }
                let bytes = plain();
                levels = levels.wrapping_sub(1);
                if size >= bytes {
                    break;
                }
            }
        }
        // 0x140325118
        let memory = get::<u64>(tex + 0x18);
        let handle = if memory == 0 || layer::is_handle(memory) {
            warn(Warn::LoadedMemory, || {
                format!("loaded texture {tex:#x} placed with memory {memory:#x}: no handle is handed out for it")
            });
            None
        } else {
            let mut desc = Block::<56>::new();
            t.d3d_desc(&mut desc, tex + 0x38, bind);
            let (rows, words) = row_dimensions(get::<u16>(tex + 0x38));
            Some(layer::hand_out_loaded(&layer::Loaded {
                texture: tex,
                desc: std::array::from_fn(|i| desc.get32(4 * i)),
                memory: memory as usize,
                size: u64::from(size),
                row_prefix_len: (rows * words * 4) as usize,
            }))
        };
        // placement {0, 0, memory, count * stride}, dword +32 and byte +36 0.
        let mut placement = Block::<48>::new();
        placement.u64(0x10, handle.unwrap_or(memory));
        placement.u64(0x18, u64::from(size));
        // 0x140325141
        let created = t.call4(c.create_resource, texture, placement.at() as u64, 0, 0) as u8 != 0;
        if let Some(handle) = handle {
            layer::field_names(handle, get::<u64>(tex + 0x18) == handle);
        }
        if !created {
            unreached(0x1_4032_522D, "tex_create_d3d_resource failed for a loaded texture");
        }
        // 0x140325152
        t.call1(c.view_init, get::<u64>(tex + 0x28));
        let srv = get::<usize>(tex + 0x28);
        // 0x14032515B: the view's kind by dimension.
        let (array, flags13) = (get::<u16>(tex + 0x3C), get::<i8>(tex + 0x45));
        let (dimension, kind) = match get::<u8>(tex + 0x3E) {
            // 0x1403251EF
            0 => (0u8, if array <= 1 && flags13 >= 0 { 0x20u8 } else { 0x30 }),
            // 0x140325244
            1 if get::<u8>(tex + 0x41) != 0 => (1, if array <= 1 && flags13 >= 0 { 0x50 } else { 0x70 }),
            // 0x140325179
            1 => (1, if array <= 1 && flags13 >= 0 { 0x40 } else { 0x60 }),
            // 0x14032520D
            2 => (2, if array <= 6 && flags13 >= 0 { 0x80 } else { 0x90 }),
            // 0x14032523B
            3 => (3, 0xA0),
            // 0x140325262
            _ => (4, 0x10),
        };
        // 0x140325199
        put::<usize>(srv + 8, tex);
        put::<u8>(srv + 0x10, kind | dimension);
        put::<u32>(srv + 0x12, u32::MAX);
        put::<u16>(srv + 0x16, u16::MAX);
        // 0x1403251B8: the parameters: +0 the texture's word +0x4C, +4 every
        // level and slice (the title's 16 bytes), +0x14 0.
        let mut params = Block::<32>::new();
        params.copy16(4, t.g(t.m.globals.view_params_all));
        params.u64(0x14, 0);
        params.u32(0, u32::from(get::<u16>(tex + 0x4C)));
        let mut packed = Block::<16>::new();
        // 0x1403251CB
        t.call3(c.view_params_clamp, texture, packed.at_mut() as u64, params.at_mut() as u64);
        // 0x1403251DA: the view writer, replaced above.
        if write_view(srv as u64, texture, params.at() as u64) as u8 == 0 {
            unreached(0x1_4032_5233, "desc_write_texture_srv failed for a loaded texture");
        }
    }
    texture
}

/// In place of `tex_release(texture)` 0x144FB0460, for every texture: its
/// resource object and owned memory given up now, the title's lines; and
/// the layer told that the memory field no longer names a loaded handle
/// (+0x18 is left as the title leaves it).
pub(super) extern "win64" fn release(texture: u64) -> u64 {
    let t = at();
    let c = &t.m.calls;
    let tex = texture as usize;
    // SAFETY: the title's texture, its attribute list and functions; the
    // parts block lives through the call.
    unsafe {
        let memory = get::<u64>(tex + 0x18);
        // 0x144FB0465
        if get::<u8>(tex + 0x44) & 0x40 != 0 && memory != 0 {
            unreached(0x1_44FB_0508, "tex_release of a texture with description flag 0x40 and memory");
        }
        // 0x144FB0479: the parts {+0 the object, +8 the owned memory's
        // address, +0x10 dword +0x14, +0x14 mem & 3, +0x15 mem & 0x40}.
        let mut parts = Block::<32>::new();
        parts.u64(0, get::<u64>(tex + 0x20));
        let mut flags = get::<u16>(tex + 0x10);
        let address = if flags & 4 != 0 {
            // 0x144FB04D2
            let address = gpu_address(texture);
            flags = get::<u16>(tex + 0x10);
            address
        } else {
            0
        };
        parts.u64(8, address);
        parts.u32(0x10, get::<u32>(tex + 0x14));
        parts.0[0x14] = (flags & 3) as u8;
        parts.0[0x15] = ((flags >> 6) & 1) as u8;
        if get::<u8>(tex + 0xE) & 0x40 != 0 {
            // 0x144FB04DD: a depth texture. Not owned: its attribute of kind
            // 2 decides (0xFF at +0x11, or none: a private reservation).
            let private = flags & 4 != 0 || {
                // 0x144FB050E
                let mut node = get::<u64>(tex + 0x30);
                let mut private = true;
                while node != 0 {
                    let word = get::<u64>(node as usize);
                    if word & 7 == 2 {
                        private = get::<u8>(node as usize + 0x11) == 0xFF;
                        break;
                    }
                    node = word & !7;
                }
                private
            };
            // 0x144FB04E2
            if private && get::<u8>(tex + 0x45) & 4 != 0 {
                // 0x144FB04F0, 0x144FB0500: VirtualFree(address, 0,
                // MEM_RELEASE) through the title's import.
                let at = t.call2(c.cpu_address_of, memory, get::<u64>(tex + 0x20));
                let free: extern "win64" fn(u64, u64, u32) -> i32 =
                    std::mem::transmute(get::<usize>(t.g(t.m.globals.virtual_free)));
                free(at, 0, 0x8000);
            }
        }
        // 0x144FB04BC
        t.call1(c.release_parts, parts.at() as u64);
        put::<u64>(tex + 0x20, 0);
        if layer::is_loaded(memory) {
            layer::field_names(memory, false);
            RAMP_IMAGES.write().unwrap_or_else(|e| e.into_inner()).remove(&memory);
            ROWS_MEMORY.write().unwrap_or_else(|e| e.into_inner()).remove(&memory);
        }
    }
    0
}

/// The texture's loaded handle: its address ([`texture_address`]) when
/// that is one.
pub(super) fn loaded_handle(texture: usize) -> Option<u64> {
    if texture == 0 {
        return None;
    }
    let address = texture_address(texture);
    layer::is_loaded(address).then_some(address)
}

/// The block formats, as the title tests a format byte (70..84, 94..99,
/// 121..124).
pub(super) fn block_format(format: u8) -> bool {
    format.wrapping_sub(70) < 15 || format.wrapping_sub(94) < 6 || format.wrapping_sub(121) < 4
}

/// The plain image of a texture's level, as the title lays one out
/// (`tex_cpu_detile_copy_q`): rows of `row` bytes (of blocks for a block
/// format) at a pitch of `row`, `rows` of them, `depth` slices at a pitch of
/// `slice`.
#[derive(Clone, Copy)]
pub(super) struct Measures {
    pub(super) row: u32,
    pub(super) slice: u32,
    pub(super) rows: u32,
    pub(super) depth: u32,
}

/// Copies `image` into `len` bytes at `to` laid out by `m`; `what` names the
/// reader. Measures that differ from the image's are said; what lies in
/// both is copied.
///
/// # Safety
/// `to` is writable for `len` bytes.
pub(super) unsafe fn lay_out(image: &layer::CpuImage, m: Measures, to: *mut u8, len: usize, what: &str) {
    let slice = image.row_bytes as usize * image.rows as usize;
    let slices = if slice != 0 { image.bytes.len() / slice } else { 0 };
    if image.row_bytes != m.row || image.rows != m.rows || slices < m.depth as usize {
        warn(Warn::LoadedImage, || {
            format!(
                "{what}: the level's image has rows of {} bytes, {} a slice, {slices} slices; its layout {} bytes, {} \
                 rows, {} slices",
                image.row_bytes, image.rows, m.row, m.rows, m.depth
            )
        });
    }
    let copy = image.row_bytes.min(m.row) as usize;
    for z in 0..(m.depth as usize).min(slices) {
        for y in 0..m.rows.min(image.rows) as usize {
            let from = z * slice + y * image.row_bytes as usize;
            let at = z * m.slice as usize + y * m.row as usize;
            if at + copy <= len
                && let Some(bytes) = image.bytes.get(from..from + copy)
            {
                // SAFETY: inside the caller's `len` bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.add(at), copy) };
            }
        }
    }
}

/// A layout object of this module's: 72 bytes in the shape of the title's
/// XG layout object (`tex_xg_layout_create_q`, `tex_xg_layout_init_q`;
/// vtable `off_1461ECEF0`), its fields what the title's would hold for a
/// plain image of the level, and a vtable whose eight entries answer for
/// that plain image. No XG texture computer (+8 is 0): the title's readers
/// call the vtable's entries, or devirtualise the texel offset only when the
/// slot is the title's own function, which this vtable's is not.
// The fields the layer does not read are the title's to read.
#[allow(dead_code)]
#[repr(C)]
pub struct PlainLayout {
    vtable: &'static LayoutVtable,
    /// +8: the title's XG texture computer; none.
    computer: u64,
    /// +16: the row pitch of the level's tiled image; here the plain one.
    tiled_row: u32,
    /// +20 the level, +24 the subresource (level + slice * levels), +28 the
    /// slice the texel offset takes in place of the caller's z (0: none).
    level: u32,
    subresource: u32,
    slice_index: u32,
    /// +32 the row pitch, +36 the slice pitch, +40 the rows (of blocks),
    /// +44 the slices, as [`Measures`].
    pub(super) row: u32,
    slice: u32,
    pub(super) rows: u32,
    depth: u32,
    /// +48: the format's bits per element / 8, as the title's.
    bytes_per_element: u32,
    pad: u32,
    /// +56 the tiled image's bytes, +64 a tiled slice's: here the plain
    /// image's.
    pub(super) size: u64,
    slice_size: u64,
    /// The layer's, past the title's 72 bytes: the bytes of an element, of
    /// a block for a block format (the readers of a block format pass block
    /// coordinates).
    element: u32,
}

const _: () = assert!(std::mem::offset_of!(PlainLayout, row) == 32);
const _: () = assert!(std::mem::offset_of!(PlainLayout, bytes_per_element) == 48);
const _: () = assert!(std::mem::offset_of!(PlainLayout, slice_size) == 64);
const _: () = assert!(std::mem::offset_of!(PlainLayout, element) == 72);

impl PlainLayout {
    pub(super) fn measures(&self) -> Measures {
        Measures { row: self.row, slice: self.slice, rows: self.rows, depth: self.depth }
    }
}

/// The title's eight layout entries, in its order.
// Called by title code only.
#[allow(dead_code)]
#[repr(C)]
pub(super) struct LayoutVtable {
    /// +0 (object, delete) -> object.
    destroy: extern "win64" fn(*mut PlainLayout, u32) -> *mut PlainLayout,
    /// +8 -> +48.
    bytes_per_element: extern "win64" fn(*const PlainLayout) -> u32,
    /// +16 (object, x, y, z, sample) -> the element's offset.
    texel_offset: extern "win64" fn(*const PlainLayout, u32, u32, u32, u32) -> u64,
    /// +24 (object, x, y, z) -> +48 * x + +32 * y + +36 * z.
    linear_offset: extern "win64" fn(*const PlainLayout, u32, u32, u32) -> u32,
    /// +32 (object, to the image, from a plain image) -> bool: rows in.
    tile_copy: extern "win64" fn(*const PlainLayout, *mut u8, *const u8) -> u8,
    /// +40 (object, to a plain image, from the image) -> bool: rows out.
    detile_copy: extern "win64" fn(*const PlainLayout, *mut u8, *const u8) -> u8,
    /// +48 -> +64.
    slice_size: extern "win64" fn(*const PlainLayout) -> u64,
    /// +56 -> +36 * +44: the plain image's bytes.
    plain_size: extern "win64" fn(*const PlainLayout) -> u32,
}

pub(super) static LAYOUT_VTABLE: LayoutVtable = LayoutVtable {
    destroy: layout_destroy,
    bytes_per_element: layout_bytes_per_element,
    texel_offset: layout_texel_offset,
    linear_offset: layout_linear_offset,
    tile_copy: layout_copy,
    detile_copy: layout_copy,
    slice_size: layout_slice_size,
    plain_size: layout_plain_size,
};

/// The layer's layout objects live for the process: one asked to be
/// destroyed is left as it is.
pub(super) extern "win64" fn layout_destroy(layout: *mut PlainLayout, _delete: u32) -> *mut PlainLayout {
    layout
}

pub(super) extern "win64" fn layout_bytes_per_element(layout: *const PlainLayout) -> u32 {
    // SAFETY: an object of this module's.
    unsafe { (*layout).bytes_per_element }
}

/// The offset of element (x, y, z) in the plain image: blocks for a block
/// format, as the views' readers pass them (`tex_cpu_view_bc1_fetch_vfn_q`,
/// `tex_cpu_view_bc7_fetch_vfn_q`: x >> 2, y >> 2). z is +28 when that is
/// set, as the title's `tex_xg_layout_texel_offset_vfn_q` takes it.
pub(super) extern "win64" fn layout_texel_offset(layout: *const PlainLayout, x: u32, y: u32, z: u32, _sample: u32) -> u64 {
    // SAFETY: as above.
    let l = unsafe { &*layout };
    let z = if l.slice_index != 0 { l.slice_index } else { z };
    u64::from(x) * u64::from(l.element) + u64::from(y) * u64::from(l.row) + u64::from(z) * u64::from(l.slice)
}

pub(super) extern "win64" fn layout_linear_offset(layout: *const PlainLayout, x: u32, y: u32, z: u32) -> u32 {
    // SAFETY: as above.
    let l = unsafe { &*layout };
    l.bytes_per_element.wrapping_mul(x).wrapping_add(l.row.wrapping_mul(y)).wrapping_add(l.slice.wrapping_mul(z))
}

/// Rows in or out: the image and the plain image are laid out alike.
pub(super) extern "win64" fn layout_copy(layout: *const PlainLayout, to: *mut u8, from: *const u8) -> u8 {
    // SAFETY: as above; the title's caller passes images of the plain size.
    unsafe {
        let bytes = (*layout).slice as usize * (*layout).depth as usize;
        if to as *const u8 != from && bytes != 0 {
            std::ptr::copy_nonoverlapping(from, to, bytes);
        }
    }
    1
}

pub(super) extern "win64" fn layout_slice_size(layout: *const PlainLayout) -> u64 {
    // SAFETY: as above.
    unsafe { (*layout).slice_size }
}

pub(super) extern "win64" fn layout_plain_size(layout: *const PlainLayout) -> u32 {
    // SAFETY: as above.
    unsafe { (*layout).slice.wrapping_mul((*layout).depth) }
}

/// A layout object of the layer's for a plain image, from a description
/// block of the kind the title's `tex_xg_layout_create_q` takes: +0 the
/// texture's `rage_tex_desc` (+0 width, +2 height, +4 depth or array, +6
/// dimension, +7 format, +0xA levels), +16 the level, +20 the slice (+24 the
/// bind and +28 the kind, which a plain image does not need). Its measures
/// are the title's for the level's plain image (`tex_xg_layout_init_q`: the
/// title's own row, slice, extent and depth functions), so an image laid
/// out by them is what the title's detile would have written. The object
/// lives for the process; its address is never 0. For a reader that, like
/// `tex_colour_ramp_sample_cpu_q`, makes its own layout object and reads a
/// plain image of a loaded texture's level (`level_image`) through it.
///
/// # Safety
/// `block` is readable for 24 bytes, the description the title's.
pub unsafe fn plain_layout(block: usize) -> usize {
    let t = at();
    let c = &t.m.calls;
    // SAFETY: by the caller; the title's functions of these arguments.
    let layout = unsafe {
        let format = get::<u8>(block + 7);
        let level = get::<u32>(block + 16);
        let slice_index = get::<u32>(block + 20);
        let shift = if block_format(format) { 2 } else { 0 };
        let bits = t.call1(t.m.calls.bits_per_element, u64::from(format)) as u32;
        let (format, level64) = (u64::from(format), u64::from(level));
        // 0x140979D0C, 0x140979D22, 0x140979D34, 0x140979D4B
        let row = (t.call3(c.row_pitch, u64::from(get::<u16>(block)), format, level64) as u32) << shift;
        let slice = t.call2(c.slice_pitch, block as u64, level64) as u32;
        let rows = (t.call3(c.level_extent, u64::from(get::<u16>(block + 2)), format, level64) as u32) >> shift;
        let depth = t.call3(c.level_depth, u64::from(get::<u16>(block + 4)), u64::from(get::<u8>(block + 6)), level64) as u32;
        PlainLayout {
            vtable: &LAYOUT_VTABLE,
            computer: 0,
            tiled_row: row,
            level,
            subresource: level.wrapping_add(slice_index.wrapping_mul(u32::from(get::<u8>(block + 0xA)))),
            slice_index: 0,
            row,
            slice,
            rows,
            depth,
            bytes_per_element: bits >> 3,
            pad: 0,
            size: u64::from(slice) * u64::from(depth),
            slice_size: u64::from(slice),
            element: if shift != 0 { (2 * bits) & 0x1FFF_FFFE } else { bits >> 3 },
        }
    };
    Box::leak(Box::new(layout)) as *mut PlainLayout as usize
}
