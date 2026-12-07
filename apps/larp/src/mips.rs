//! Mip streaming's functions that name memory, replaced whole.
//!
//! The title kept the address of a range of its memory where a texture's
//! levels lived: in the texture's memory field (+0x18) and in a job entry's
//! memory field (+8); it read the levels' bytes into the range, made its
//! views at the address, mapped and unmapped the range's pages and gave it
//! back to its allocator. The functions that did so are replaced whole here
//! (`larp_loader::replace`, no original kept, no byte edited): each is the
//! title's function transcribed branch for branch from its decompilation and
//! its disassembly, its slot, entry and texture writes and its calls as the
//! title's, and only the lines that named memory changed. Where the title
//! asked its allocator for a range, the layer hands out a handle
//! (`larp_gpu::mips`); a read's destination is the layer's buffer for the
//! handle's open change, and no read is made for a change the layer
//! answered from a texture it has on the card (the kept textures: the
//! handle's range names its content, [`At::content`]); a mapping command is
//! a change of the handle's level set or nothing; a free is the handle's
//! release; a view at a handle is the
//! layer's view. The functions run where the title's did: the mip functions
//! on the stream tick's thread under `g_tex_mip_lock`, the address getter and
//! the view writers on whatever thread makes or views a texture, the reader
//! where the title calls it.
//!
//! The count of the stream pool (`xmem_stream_pool_release`) is the title's,
//! except that a small range (one whose rounded size is not a multiple of
//! 64 KiB: the title's own test at its release) is counted at its size where
//! the console counted the bucket blocks the range lay in: added to the
//! residency update's counter when it is handed out, taken from it (or
//! released) when it is given back. The size each small handle was counted
//! at is kept until its release.
//!
//! A loaded texture (a resource's, placed by `tex_init_loaded_q`) is held
//! under the third kind of handle (`larp_gpu::mips::hand_out_loaded`),
//! handed out with the texture's bytes at its place. Replaced whole for
//! it: `tex_init_loaded_q`, which hands out the handle where the title
//! passed the texture's memory to `tex_create_d3d_resource` and tells the
//! layer whether the memory field names it once that call has returned;
//! `tex_release`, for every texture, which tells the layer the field no
//! longer names a loaded handle; the title's CPU readers of loaded texels:
//! the eight CPU sampler view fills (`tex_cpu_view_fill_*_q`), which give
//! their view a plain image of the texture's level, kept for the process's
//! life, and a layout object of this module's ([`plain_layout`]) whose
//! vtable answers for a plain image; and the wind's two
//! (`tex_bc_readback_sync_level0_q`,
//! `tex_wind_entry_level_readbacks_create_q`), which make their readback
//! items as the title does with no copy out and give each a plain image of
//! its level in the title's own allocation, as the title's copy out does,
//! so that the item owns it and frees it with itself. The images come from
//! the layer (`level_image`), on the reader's thread, which waits for the
//! card if it must. A reader's texture with no handle (the title's own
//! fallback textures) goes the title's way. The colour ramp's sampler
//! (`tex_colour_ramp_sample_cpu_q`) stands, and the two calls in it that
//! name texture memory call this module ([`ramp_address`], [`ramp_layout`]).
//! One reader takes no plain image: `tex_rows_u32_read_from_memory_q` reads
//! the texture's memory itself, linearly, and is given the memory's start
//! as it was placed ([`rows_from_memory`]). A view of
//! any texture whose address is a handle is the layer's view of the handle,
//! with a resource object or without one ([`placed_view`]).
//!
//! Notation: `cur` the levels an entry holds now (qword 0 bits 0-2), `w` the
//! levels it wants (bits 61-63), `n` the class's count of levels that reload
//! whole (class dword +4 bits 24-26), `E` the class's level entries (dword +4
//! bits 0-2, one more when the class key is 0x10000000 or above); a count of
//! `k` levels starts at entry `E - k`. Branch labels are the title's addresses.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use larp_game::hooks::Function;
use larp_hle::mips::{self as layer, Kind, Range};

mod loaded;
mod readback;
mod readers;
mod residency;
mod views;
#[cfg(test)]
mod row_tests;

pub use loaded::*;
use readback::*;
use readers::*;
use residency::*;
use views::*;

/// The table of the build and where the image is.
struct At {
    m: &'static larp_game::mips::Mips,
    base: usize,
}

static AT: OnceLock<At> = OnceLock::new();

fn at() -> &'static At {
    AT.get().expect("set before the replacements are placed")
}

/// The job entry's texinfo bits.
const TEXINFO: u64 = 0x1FFF_FFFF_FFFF_FFF8;

/// A value of `T` at `at` (title memory, any alignment).
///
/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

/// A block handed to title code by address, as the title's own stack
/// blocks: 16-byte aligned, zeroed.
#[repr(C, align(16))]
struct Block<const N: usize>([u8; N]);

impl<const N: usize> Block<N> {
    fn new() -> Self {
        Self([0; N])
    }
    fn at(&self) -> usize {
        self.0.as_ptr() as usize
    }
    /// The address for title code that writes the block.
    fn at_mut(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
    fn u32(&mut self, offset: usize, value: u32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn f32(&mut self, offset: usize, value: f32) {
        self.u32(offset, value.to_bits());
    }
    fn get32(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.0[offset..offset + 4].try_into().expect("four bytes"))
    }
    fn get_u16(&self, offset: usize) -> u16 {
        u16::from_le_bytes(self.0[offset..offset + 2].try_into().expect("two bytes"))
    }
    fn u16(&mut self, offset: usize, value: u16) {
        self.0[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn get64(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.0[offset..offset + 8].try_into().expect("eight bytes"))
    }
    /// 16 bytes from title memory at `from`.
    ///
    /// # Safety
    /// `from` is readable for 16 bytes.
    unsafe fn copy16(&mut self, offset: usize, from: usize) {
        // SAFETY: by the caller.
        let bytes: [u8; 16] = unsafe { get(from) };
        self.0[offset..offset + 16].copy_from_slice(&bytes);
    }
}

/// The title's calls. Every argument goes as a full register or stack slot.
impl At {
    fn f(&self, rva: usize) -> usize {
        self.base + rva
    }
    fn g(&self, rva: usize) -> usize {
        self.base + rva
    }
    /// # Safety
    /// `rva` is a title function of no argument.
    unsafe fn call0(&self, rva: usize) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f()
    }
    /// # Safety
    /// `rva` is a title function of these arguments.
    unsafe fn call1(&self, rva: usize, a: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a)
    }
    /// # Safety
    /// As [`At::call1`].
    unsafe fn call2(&self, rva: usize, a: u64, b: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b)
    }
    /// # Safety
    /// As [`At::call1`].
    unsafe fn call3(&self, rva: usize, a: u64, b: u64, c: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b, c)
    }
    /// # Safety
    /// As [`At::call1`].
    unsafe fn call4(&self, rva: usize, a: u64, b: u64, c: u64, d: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b, c, d)
    }

    fn pool_release(&self, bytes: u64) {
        // SAFETY: `xmem_stream_pool_release(bytes)`.
        unsafe { self.call1(self.m.calls.pool_release, bytes) };
    }
    fn round_size(&self, bytes: u32) -> u32 {
        // SAFETY: `xmem_mip_round_alloc_size(bytes) -> bytes`.
        unsafe { self.call1(self.m.calls.round_size, u64::from(bytes)) as u32 }
    }
    fn name_hash(&self, texinfo: usize) -> u64 {
        // SAFETY: `tex_mip_texinfo_name_hash(texinfo)`.
        unsafe { self.call1(self.m.calls.name_hash, texinfo as u64) }
    }
    /// `xmem_stream_read_to_address_q` of level entry `entry` (from `extra`
    /// bytes into it) of the texinfo's file into `destination`.
    fn read(&self, texinfo: usize, entry: u32, extra: u32, destination: *mut u8, size: u32) {
        let c = &self.m.calls;
        // SAFETY: the title's texinfo; `tex_mip_file_offset_q(texinfo, entry)`,
        // `tex_mip_file_object_q(file index)` (byte +4), then the read of
        // (file, offset, destination, destination offset, size).
        unsafe {
            let offset = self.call2(c.file_offset, texinfo as u64, u64::from(entry)).wrapping_add(u64::from(extra));
            let file = self.call1(c.file_object, u64::from(get::<u8>(texinfo + 4)));
            let f: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 = std::mem::transmute(self.f(c.read));
            f(file, offset, destination as u64, 0, u64::from(size));
        }
    }
    /// [`At::read`] of level entry `entry` (from `extra` bytes into it) into
    /// `handle`'s open change at `offset` of its range, `size` bytes; when
    /// `wants` is false (the layer answered the change from a texture on the
    /// card, `layer::wants_reads`) no read is made, and that is counted.
    #[allow(clippy::too_many_arguments)]
    fn read_for(&self, handle: u64, wants: bool, texinfo: usize, entry: u32, extra: u32, offset: u32, size: u32) {
        if wants {
            self.read(texinfo, entry, extra, layer::read_into(handle, u64::from(offset), u64::from(size)), size);
        } else {
            layer::not_read(u64::from(size));
        }
    }
    fn take_storage(&self, texture: u64, from: u64) {
        // SAFETY: `tex_take_storage_or_release_deferred_q(texture, from)`.
        unsafe { self.call2(self.m.calls.take_storage, texture, from) };
    }
    fn release_ref(&self, texture: u64) {
        // SAFETY: `tex_release_ref(texture)`.
        unsafe { self.call1(self.m.calls.release_ref, texture) };
    }
    fn set_min_mip(&self, texture: u64, first: u32) {
        // SAFETY: `desc_texture_srv_set_min_mip(texture, 2, first)`.
        unsafe { self.call3(self.m.calls.set_min_mip, texture, 2, u64::from(first)) };
    }
    fn slot_set_min_mip(&self, texinfo: usize, first: u32) {
        // SAFETY: `tex_mip_slot_srv_set_min_mip(slot index, first)`.
        unsafe { self.call2(self.m.calls.slot_set_min_mip, u64::from(get::<u16>(texinfo + 6)), u64::from(first)) };
    }
    /// `tex_create_thunk(owner, desc, cpu 1, mapping 2, placement, bind 8,
    /// gpu 0, clear, packed 0, existing 0)`, placed at `address` with a view
    /// of `view_size` bytes, as both mip sites build it.
    fn create_texture(&self, owner: u64, class: Class, address: u64, view_size: u64) -> u64 {
        let mut placement = Block::<48>::new();
        placement.u64(0x10, address);
        placement.u64(0x18, view_size);
        let clear = Block::<16>::new();
        // SAFETY: the title's function of ten arguments; the blocks live
        // through the call.
        unsafe {
            let f: extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 =
                std::mem::transmute(self.f(self.m.calls.create_texture));
            f(owner, class.desc() as u64, 1, 2, placement.at() as u64, 8, 0, clear.at() as u64, 0, 0)
        }
    }
    /// `tex_desc_to_d3d_desc_thunk(out, desc, bind, 1)`.
    fn d3d_desc(&self, out: &mut Block<56>, desc: usize, bind: u16) {
        // SAFETY: the title's description at `desc`; `out` 56 bytes.
        unsafe { self.call4(self.m.calls.d3d_desc, out.at_mut() as u64, desc as u64, u64::from(bind), 1) };
    }
    fn tracked(&self, texture: usize) -> bool {
        // SAFETY: the title's texture and its global.
        unsafe { get::<u16>(texture + 0x12).wrapping_sub(1) < get::<u16>(self.g(self.m.globals.tracked)) }
    }
    fn class(&self, texinfo: usize) -> Class {
        // SAFETY: the title's texinfo.
        let key = unsafe { get::<u32>(texinfo) };
        Class(self.g(self.m.globals.classes) + 56 * (key as usize & 0xFFF))
    }
    /// What names the texinfo's content but its first level
    /// (`larp_gpu::mips::Content`): the hash of its file's path (the
    /// file record's +36) and its index in the file's texinfos, as
    /// `tex_mip_texinfo_name_hash` 0x1450E2130 computes it. None with no
    /// record, or a texinfo before the record's texinfos.
    fn content(&self, texinfo: usize) -> Option<layer::Content> {
        // SAFETY: the title's texinfo and its array of file records.
        unsafe {
            let file = get::<usize>(self.g(self.m.globals.files) + 8 * usize::from(get::<u8>(texinfo + 4)));
            if file == 0 {
                return None;
            }
            let first = get::<usize>(file);
            let index = texinfo.checked_sub(first)? & 0x7_FFFF_FFF8;
            Some(layer::Content { path: get::<u32>(file + 36), index: (index / 8) as u32 })
        }
    }
    fn slot(&self, texinfo: usize) -> Slot {
        // SAFETY: the title's slot array (a pointer to it) and texinfo.
        unsafe { Slot(get::<usize>(self.g(self.m.globals.slots)) + 16 * usize::from(get::<u16>(texinfo + 6))) }
    }
}

/// A class table entry (56 bytes).
#[derive(Clone, Copy)]
struct Class(usize);

impl Class {
    fn word(self, offset: usize) -> u16 {
        // SAFETY: inside the title's class entry.
        unsafe { get(self.0 + offset) }
    }
    fn key(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0) }
    }
    fn d1(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 4) }
    }
    fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    /// Description flag 0x8000000: the view of a whole swap moves at the
    /// release, not at the swap-in.
    fn late_view(self) -> bool {
        self.d1() & 0x800_0000 != 0
    }
    /// `E`: the class's level entries.
    fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    /// The entry where a count of `k` levels starts.
    fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    /// The level entry's offset and pages in the full layout (4 KiB units).
    fn offset(self, entry: u32) -> u16 {
        self.word(24 + 2 * entry as usize)
    }
    fn pages(self, entry: u32) -> u16 {
        self.word(32 + 2 * entry as usize)
    }
    fn slices(self) -> u16 {
        self.word(40)
    }
    fn stride(self) -> u16 {
        self.word(42)
    }
    /// The full texture's bytes (+44) and the in-place base (+48).
    fn size(self) -> u32 {
        // SAFETY: inside the class entry.
        unsafe { get(self.0 + 44) }
    }
    fn base(self) -> u16 {
        self.word(48)
    }
    fn desc(self) -> usize {
        self.0 + 8
    }
}

/// A mip slot (16 bytes): +0 the texture, +8 a dword, +11 the loads
/// pending, +12 the levels requested, +14 the levels resident.
#[derive(Clone, Copy)]
struct Slot(usize);

impl Slot {
    fn texture(self) -> u64 {
        // SAFETY: the title's slot.
        unsafe { get(self.0) }
    }
    fn set_texture(self, texture: u64) {
        // SAFETY: as above.
        unsafe { put(self.0, texture) }
    }
    fn dword8(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    fn pending(self) -> &'static AtomicU8 {
        // SAFETY: the title's byte, which it changes with locked
        // instructions.
        unsafe { &*((self.0 + 11) as *const AtomicU8) }
    }
    fn requested(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 12) }
    }
    fn set_requested(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 12, levels as u8) }
    }
    fn resident(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 14) }
    }
    fn set_resident(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 14, levels as u8) }
    }
    /// The first level the view shows: of min(requested, resident) levels,
    /// 15 (the coarsest only) for none.
    fn shown(self, class: Class) -> u32 {
        let levels = self.requested().min(self.resident());
        if levels != 0 { class.first(u32::from(levels)) } else { 15 }
    }
}

/// What a premise of these replacements that turns out wrong looks like;
/// each said once (a release build prints them).
#[derive(Clone, Copy)]
enum Warn {
    /// A value the title gives back, or asks about, as a handle is not one.
    NotHandle,
    /// A small handle given back with no size counted for it, or at another
    /// size than it was counted at.
    SmallCount,
    /// `tex_get_gpu_address` asked of a texture whose memory is a mip
    /// handle.
    AddressOfHandle,
    /// A view at a handle through the alias-format path.
    ViewOfHandle,
    /// The CPU reader's texture: none, its memory no handle, or a handle
    /// not handed out for a CPU reader.
    Reader,
    /// The reader's plain image does not fit the item.
    ReaderImage,
    /// A loaded texture placed with no memory, or with a handle already in
    /// its memory field: no handle is handed out for it.
    LoadedMemory,
    /// A level's plain image from the layer does not have the measures of
    /// the layout it is laid out by.
    LoadedImage,
    /// A readback item of a loaded texture with a GPU copy destination
    /// (+0x50): the title recorded a copy from the handle.
    LoadedCopy,
    /// A CPU sampler view's layout from the title (`g_tex_cpu_view_layouts_q`)
    /// missing, or for other measures than its texture's level.
    ViewLayout,
    /// The colour ramp's texture is no loaded handle's, or has no plain
    /// image (a resource object).
    RampTexture,
}

static WARNED: [AtomicBool; 11] = [const { AtomicBool::new(false) }; 11];

fn warn(kind: Warn, what: impl FnOnce() -> String) {
    if !WARNED[kind as usize].swap(true, Ordering::Relaxed) {
        tracing::warn!("mips: {}", what());
    }
}

/// A branch of the title's function that is not transcribed (each named
/// where it stands): one its callers cannot reach, or one where the title
/// itself stops at a breakpoint. Said, then the process stops.
fn unreached(address: u64, what: &str) -> ! {
    tracing::error!("mips: the title's branch at {address:#x} was reached ({what}), which is not transcribed; stopping");
    std::process::abort()
}

/// The size each small whole handle was counted at.
static SMALL: LazyLock<Mutex<HashMap<u64, u32>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// The handles handed out for the title's CPU reader.
static CPU_READ: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Replaces streamed textures' functions that name memory (mip streaming's
/// and loaded textures') in the image at `base` (`larp_game::mips`). All
/// or none: every entry is compared before the first is written. The layer
/// serves mip levels and loaded textures only under handles, so a build
/// with no table, or an image whose entries are not the code the table
/// names, is an error that stops the run. Call before the title runs, after
/// [`crate::hooks::stream_pager`].
pub fn install(blake3_hex: &str, base: usize) -> Result<(), String> {
    let Some(m) = larp_game::mips::mips(blake3_hex) else {
        return Err("no table of mip streaming's functions for this build (mips): the layer serves mip levels only \
                    under handles, through their replacements"
            .into());
    };
    let mut replacements: Vec<(&str, &Function, usize)> = vec![
        ("tex_mip_residency_update_q", &m.residency_update, residency_update as *const () as usize),
        ("tex_mip_release_levels_q", &m.release_levels, release_levels as *const () as usize),
        ("tex_mip_release_ready_q", &m.release_ready, release_ready as *const () as usize),
        ("tex_mip_drop_ready_q", &m.drop_ready, drop_ready as *const () as usize),
        ("tex_mip_swap_in_levels", &m.swap_in, swap_in as *const () as usize),
        ("tex_mip_slot_free_memory_q", &m.slot_free_memory, slot_free_memory as *const () as usize),
        ("tex_get_gpu_address", &m.gpu_address, gpu_address as *const () as usize),
        ("desc_write_texture_srv", &m.write_view, write_view as *const () as usize),
        ("desc_rewrite_texture_srv_mip_range", &m.rewrite_view, rewrite_view as *const () as usize),
        ("tex_hashed_texture_readback_once_q", &m.readback_once, readback_once as *const () as usize),
        ("tex_init_loaded_q", &m.init_loaded, init_loaded as *const () as usize),
        ("tex_release", &m.release, release as *const () as usize),
        ("tex_bc_readback_sync_level0_q", &m.bc_level0, bc_level0 as *const () as usize),
        ("tex_wind_entry_level_readbacks_create_q", &m.wind_levels, wind_levels as *const () as usize),
        ("tex_rows_u32_read_from_memory_q", &m.rows_from_memory, rows_from_memory as *const () as usize),
    ];
    for ((name, hook), f) in FILLS.iter().zip(&m.fills) {
        replacements.push((*name, &f.function, *hook as *const () as usize));
    }
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(_, f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f, _)) = differs {
        return Err(format!(
            "{name} at title+{:#x} is not the code the table names (mips): the layer serves mip levels only under \
             handles, through their replacements",
            f.rva
        ));
    }
    let sites = [
        ("tex_cpu_address_of_q", &m.ramp_address, ramp_address as *const () as usize),
        ("tex_xg_layout_create_q", &m.ramp_layout, ramp_layout as *const () as usize),
    ];
    // SAFETY: as above.
    if let Some((name, site, _)) =
        sites.iter().find(|(_, s, _)| unsafe { std::slice::from_raw_parts((base + s.rva) as *const u8, 5) } != s.bytes)
    {
        return Err(format!(
            "the colour ramp's call of {name} at title+{:#x} is not the code the table names (mips): the layer serves \
             mip levels only under handles, through their replacements",
            site.rva
        ));
    }
    let _ = AT.set(At { m, base });
    for (name, site, hook) in sites {
        // SAFETY: a direct call of this exact image, compared above; the
        // hook has the called function's signature; no title code runs yet.
        match unsafe { larp_loader::call_site(base + site.rva, &site.bytes, hook) } {
            Ok(()) => tracing::debug!("hook: the colour ramp's call of {name} at title+{:#x} calls the layer (mips)", site.rva),
            Err(e) => panic!("the colour ramp's call of {name} at title+{:#x} not changed after it was compared: {e}", site.rva),
        }
    }
    for (name, f, hook) in replacements {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        match unsafe { larp_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} replaced (mips)", f.rva),
            // With some replaced and not all, a handle would reach title
            // code that takes it for an address.
            Err(e) => panic!("{name} at title+{:#x} not replaced after its entry was compared: {e}; mip streaming \
                              would be half replaced", f.rva),
        }
    }
    Ok(())
}
