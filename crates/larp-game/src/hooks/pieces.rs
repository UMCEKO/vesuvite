/// A title function to detour.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what the detour's
    /// jump displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative
    /// operands.
    pub rip_relative: &'static [usize],
}

/// Streamed buffers on the card as pieces of the layer's buffers
/// (`larp_gpu` `pieces`, `apps/larp` `pieces.rs`): the title functions
/// that give a buffer object its GPU address or read one, replaced whole
/// (each with its first instructions, compared before the replacement's
/// jump is written over them), the loads of +0x18 as a GPU address
/// rewritten to read +0x38, and the title functions, globals and offsets the
/// replacements use.
#[derive(Debug, Clone, Copy)]
pub struct Pieces {
    /// `gbuf_create_resource(buf, init) -> byte`: the buffer's memory (its
    /// own allocation when `init` is null or its +0x10 is 0, with `init`'s
    /// +0 source of +8 bytes copied in), a resource object at its GPU
    /// address for a buffer that wants one, +0x18 the memory, +0x38 the GPU
    /// address or, for bind & 4, a constant-view record made from it.
    pub create: Function,
    /// `tex_lock(lock) -> byte`: points the lock at a texture's or a
    /// buffer's memory (`rage_tex_lock`: +0 the pointer, +8 and +0xC the
    /// pitches, +0x10 the resource to unmap, +0x18 the size, +0x30 the
    /// resource, +0x38 the subresource).
    pub lock: Function,
    /// `gctx_set_root_srv(context, address, size) -> size` and
    /// `cctx_set_root_srv`: store a root shader resource view's address and
    /// size in the recording context.
    pub graphics_root_view: Function,
    pub compute_root_view: Function,
    /// `xmem_bvh_title_geometry_from_drawable_q(out, geometry, opaque,
    /// own_format)`: a 48-byte ray-tracing geometry from a drawable's.
    pub bvh_geometry: Function,
    /// `gbuf_uav_alias_slot_create_q(slot, key, source) -> byte`: an
    /// unordered-access buffer over the compute graph's constants.
    pub uav_alias: Function,
    /// The thirteen `mov rdx, [reg+18h]` that load a buffer's memory as the
    /// address given to a root view setter.
    pub loads: &'static [Load],
    pub calls: PiecesCalls,
    pub globals: PiecesGlobals,
    /// In the graphics context: the root view's address and size, the
    /// dirty byte (bit 0x10), the transient page whose reference the setter
    /// lets go. In the compute context: the address, the size, the dirty
    /// byte.
    pub graphics_address_at: usize,
    pub graphics_size_at: usize,
    pub graphics_dirty_at: usize,
    pub graphics_page_at: usize,
    pub compute_address_at: usize,
    pub compute_size_at: usize,
    pub compute_dirty_at: usize,
}

/// A load in title code rewritten in place: its bytes and what they become
/// (the same length).
#[derive(Debug, Clone, Copy)]
pub struct Load {
    pub rva: usize,
    pub old: &'static [u8],
    pub new: &'static [u8],
}

/// Title functions the pieces' replacements call, by offset in the image.
#[derive(Debug, Clone, Copy)]
pub struct PiecesCalls {
    /// `xmem_alloc_gpu_memory(gpu_kind, cpu_kind, size, align) -> memory`.
    pub alloc_gpu_memory: usize,
    /// `xmem_free_gpu_memory(cpu_kind, memory)`.
    pub free_gpu_memory: usize,
    /// `gbuf_wants_d3d_resource(buf) -> byte`.
    pub wants_d3d_resource: usize,
    /// `rdev_check_hresult_fatal_q(hr)`.
    pub check_hresult: usize,
    /// `desc_view_pool_alloc_thunk(out)`: a slot of the view pool, its
    /// record's address at `out+0` (56 bytes of room).
    pub view_pool_alloc: usize,
    /// `gctx_transient_page_release_ref(context, page) -> byte`.
    pub transient_page_release: usize,
    /// `tex_get_plane_layout_cached(out, desc, bind, swizzle, plane)`: a
    /// plane's layout (0x6C8 bytes): +0x10 an array slice's bytes; per mip
    /// from +0x38, 0x70 apart: +0 the size, +8 the offset, +0x10 the dword
    /// the lock takes at +0xC, +0x1C the one it takes at +8 (the pitches).
    pub plane_layout: usize,
    /// `d3dx_format_bits_per_element_q(format) -> bits`.
    pub bits_per_element: usize,
    /// `gbuf_new_rw(count, stride, cpu_kind, init, bind, gpu_kind, format,
    /// format2, owner) -> buffer`.
    pub new_rw: usize,
    /// `gbuf_uav_alias_slot_make_views_q(views, buffer)`; the views' release
    /// `sub_141190230(views)`; `gbuf_release_q(buffer)`.
    pub alias_make_views: usize,
    pub alias_views_release: usize,
    pub buffer_release: usize,
}

/// Title globals the pieces' replacements read, by offset in the image.
#[derive(Debug, Clone, Copy)]
pub struct PiecesGlobals {
    /// `g_rdev_device` (its method +0x428 makes a resource at an address)
    /// and `g_rdev_device_main` (byte +0x18: its method +0x88 writes a
    /// constant-view record; else the record is written inline).
    pub device: usize,
    pub device_main: usize,
    /// The resource interface's identifier the creation passes, and the
    /// qword of the buffer description's format, sample count, quality and
    /// layout (`qword_14615C080`).
    pub resource_iid: usize,
    pub buffer_desc: usize,
    /// The pager's windows: A's base, their size, B's base.
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
    /// The vtables a buffer object has at its creation when placed in a
    /// streamed resource (`gbuf_place_from_resource`) and when a vertex
    /// buffer (`gbuf_vertex_buffer_create`, a vertex copy's in the arena).
    pub placed_vtable: usize,
    pub vertex_vtable: usize,
}
