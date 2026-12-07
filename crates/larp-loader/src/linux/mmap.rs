use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, RwLock};

use anyhow::{Result, bail};
use larp_pe::{ImageInfo, ImportSymbol, layout};

use crate::thunks::{ImportSite, UnimplementedPolicy};

const PAGE_SIZE: usize = 4096;
const GRANULE: usize = 0x1_0000;
const FALLBACK_LOW: usize = 0x1_0000_0000;
const FALLBACK_HIGH: usize = 0x00FF_0000_0000;
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;
const OPT_SIZE_OF_HEADERS: usize = 60;
const LOAD_CONFIG_SECURITY_COOKIE: usize = 0x58;
const LOAD_CONFIG_MIN_COOKIE_SIZE: u32 = 0x60;
const MSVC_DEFAULT_SECURITY_COOKIE: u64 = 0x0000_2B99_2DDFA232;
const THUNK_SIZE: usize = 32;

struct MappedImage {
    base: usize,
    size: usize,
    name: String,
    info: ImageInfo,
}

static LOADED_IMAGES: LazyLock<RwLock<Vec<MappedImage>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));
static MAIN_EXE_BASE: AtomicUsize = AtomicUsize::new(0);
static EXTERNAL_VMA_QUERY: AtomicUsize = AtomicUsize::new(0);

struct MmapGuard {
    base: usize,
    len: usize,
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.base as *mut c_void, self.len);
        }
    }
}

pub fn map_pe_image(bytes: &[u8], info: &ImageInfo, name: &str) -> Result<usize> {
    let aligned_size = (info.size_of_image as usize).next_multiple_of(PAGE_SIZE);
    if aligned_size == 0 {
        bail!("PE image {name} has zero SizeOfImage");
    }

    let base = reserve_image_space(
        info.image_base as usize,
        aligned_size,
        info.has_relocations,
        name,
    )?;
    let guard = MmapGuard {
        base,
        len: aligned_size,
    };

    if unsafe {
        libc::mprotect(
            base as *mut c_void,
            aligned_size,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    } != 0
    {
        bail!(
            "mprotect(RW) for {name} failed: {}",
            std::io::Error::last_os_error()
        );
    }

    let size_of_headers = layout::optional_header_offset(bytes)
        .and_then(|opt| layout::read_u32(bytes, opt + OPT_SIZE_OF_HEADERS))
        .unwrap_or(PAGE_SIZE as u32) as usize;
    let header_copy = size_of_headers.min(bytes.len()).min(aligned_size);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, header_copy);
    }

    for section in &info.sections {
        let rva = section.rva as usize;
        let file_off = section.file_offset as usize;
        if rva >= aligned_size || file_off >= bytes.len() {
            continue;
        }
        let raw_len = section.file_size as usize;
        let virt_len = if section.virtual_size == 0 {
            raw_len
        } else {
            section.virtual_size as usize
        };
        let copy_len = raw_len
            .min(virt_len)
            .min(aligned_size - rva)
            .min(bytes.len() - file_off);
        if copy_len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(file_off),
                    (base + rva) as *mut u8,
                    copy_len,
                );
            }
        }
    }

    let delta = (base as i64).wrapping_sub(info.image_base as i64);
    if delta != 0 {
        apply_relocations(bytes, base, aligned_size, delta)?;
    }

    init_security_cookie(bytes, base, aligned_size);

    if let Err(e) = apply_section_protections(base, aligned_size, size_of_headers, info) {
        return Err(e);
    }

    {
        let mut images = LOADED_IMAGES.write().unwrap_or_else(|e| e.into_inner());
        let pos = images.partition_point(|img| img.base < base);
        images.insert(
            pos,
            MappedImage {
                base,
                size: aligned_size,
                name: name.to_owned(),
                info: info.clone(),
            },
        );
    }

    if let Some((pdata_rva, pdata_size)) = read_data_dir(bytes, layout::dir::EXCEPTION) {
        super::seh::register_image(base, aligned_size, pdata_rva, pdata_size, name.to_owned());
    }

    if info.tls.is_some() {
        super::teb::register_static_tls(base, info);
    }

    if !info.is_dll() {
        MAIN_EXE_BASE.store(base, Ordering::Release);
        super::teb::set_peb_image_base(base);
    }

    std::mem::forget(guard);
    Ok(base)
}

pub fn unmap_pe_image(base: usize, size: usize) {
    {
        let mut images = LOADED_IMAGES.write().unwrap_or_else(|e| e.into_inner());
        images.retain(|img| img.base != base);
    }
    super::seh::unregister_image(base);
    super::teb::unregister_static_tls(base);
    let aligned = size.next_multiple_of(PAGE_SIZE);
    if aligned > 0 {
        unsafe {
            libc::munmap(base as *mut c_void, aligned);
        }
    }
}

pub fn section_prot_for_rva(info: &ImageInfo, rva: u32) -> libc::c_int {
    for s in &info.sections {
        let len = if s.virtual_size != 0 {
            s.virtual_size
        } else {
            s.file_size
        };
        if rva >= s.rva && rva < s.rva.saturating_add(len) {
            return section_prot_from_chars(s.characteristics);
        }
    }
    libc::PROT_READ
}

pub fn write_image_slots(base: usize, info: &ImageInfo, slots: &[(u32, usize)]) -> Result<()> {
    let image_len = (info.size_of_image as usize).next_multiple_of(PAGE_SIZE);
    for &(rva, address) in slots {
        let end = (rva as usize).checked_add(8);
        if !end.is_some_and(|e| e <= image_len) {
            bail!("IAT slot {rva:#x} is outside the image");
        }
        let addr = base + rva as usize;
        let page = addr & !(PAGE_SIZE - 1);
        let span = (addr + 8).next_multiple_of(PAGE_SIZE) - page;
        let restore = section_prot_for_rva(info, rva);
        if unsafe {
            libc::mprotect(
                page as *mut c_void,
                span,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        } != 0
        {
            bail!(
                "mprotect(IAT slot {rva:#x}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        unsafe {
            (addr as *mut u64).write_volatile(address as u64);
            libc::mprotect(page as *mut c_void, span, restore);
        }
    }
    Ok(())
}

pub fn write_image_pointer(
    base: usize,
    info: &ImageInfo,
    rva: u32,
    value: usize,
) -> std::result::Result<(), super::SlotError> {
    if !rva
        .checked_add(8)
        .is_some_and(|end| end <= info.size_of_image)
    {
        return Err(super::SlotError::OutsideImage { rva });
    }
    if !rva.is_multiple_of(8) {
        return Err(super::SlotError::Misaligned { rva });
    }
    if in_code(info, rva, 8) != Some(false) {
        return Err(super::SlotError::NotData { rva });
    }
    let addr = base + rva as usize;
    let page = addr & !(PAGE_SIZE - 1);
    let restore = section_prot_for_rva(info, rva);
    if unsafe {
        libc::mprotect(
            page as *mut c_void,
            PAGE_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    } != 0
    {
        return Err(super::SlotError::Unwritable {
            rva,
            error: std::io::Error::last_os_error(),
        });
    }
    unsafe {
        (addr as *mut usize).write_volatile(value);
        libc::mprotect(page as *mut c_void, PAGE_SIZE, restore);
    }
    Ok(())
}

pub fn lookup_export(base: usize, info: &ImageInfo, symbol: &ImportSymbol) -> Option<usize> {
    lookup_export_depth(base, info, symbol, 8)
}

pub fn find_loaded_image_by_name(name: &str) -> Option<(usize, ImageInfo)> {
    let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
    if let Some(img) = images
        .iter()
        .find(|img| img.name.eq_ignore_ascii_case(name))
    {
        return Some((img.base, img.info.clone()));
    }
    let with_dll = format!("{name}.dll");
    images
        .iter()
        .find(|img| img.name.eq_ignore_ascii_case(&with_dll))
        .map(|img| (img.base, img.info.clone()))
}

pub fn find_loaded_image_containing(addr: usize) -> Option<(usize, usize, String)> {
    let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
    let idx = images.partition_point(|img| img.base <= addr);
    if idx == 0 {
        return None;
    }
    let img = &images[idx - 1];
    (addr < img.base + img.size).then(|| (img.base, img.size, img.name.clone()))
}

pub fn main_exe_base() -> usize {
    MAIN_EXE_BASE.load(Ordering::Acquire)
}

pub fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within rel32 reach");
    }
    let alloc_len = len.max(PAGE_SIZE).next_multiple_of(PAGE_SIZE);
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(alloc_len.next_multiple_of(GRANULE) + k * GRANULE),
            above.checked_add(k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            if hint < GRANULE {
                continue;
            }
            let p = unsafe {
                libc::mmap(
                    hint as *mut c_void,
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p != libc::MAP_FAILED && p as usize == hint {
                return Ok(p.cast());
            }
            if p != libc::MAP_FAILED {
                unsafe {
                    libc::munmap(p, alloc_len);
                }
            }
        }
    }
    bail!("no free page near the image")
}

pub fn set_external_vma_query(f: fn(usize) -> Option<(usize, usize, u32, u32)>) {
    EXTERNAL_VMA_QUERY.store(f as usize, Ordering::Release);
}

pub fn query_vma(addr: usize) -> Option<(usize, usize, u32, u32)> {
    let ext = EXTERNAL_VMA_QUERY.load(Ordering::Acquire);
    if ext != 0 {
        let query: fn(usize) -> Option<(usize, usize, u32, u32)> =
            unsafe { std::mem::transmute(ext) };
        if let Some(found) = query(addr) {
            return Some(found);
        }
    }
    let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
    let idx = images.partition_point(|img| img.base <= addr);
    if idx == 0 {
        return None;
    }
    let img = &images[idx - 1];
    if addr >= img.base + img.size {
        return None;
    }
    let rva = (addr - img.base) as u32;
    let win32_prot = posix_to_win32_prot(section_prot_for_rva(&img.info, rva));
    Some((img.base, img.size, 0x1000, win32_prot))
}

pub struct LinuxThunkBlock {
    base: *mut u8,
    len: usize,
    used: usize,
}

impl LinuxThunkBlock {
    pub fn new(count: usize) -> Result<Self> {
        let len = (count.max(1) * THUNK_SIZE).next_multiple_of(PAGE_SIZE);
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            bail!(
                "mmap for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(Self {
            base: base.cast(),
            len,
            used: 0,
        })
    }

    pub fn emit(&mut self, site: &'static ImportSite) -> Result<usize> {
        if self.used + THUNK_SIZE > self.len {
            bail!("import stub block is full");
        }
        let mut code = [0xCC_u8; THUNK_SIZE];
        code[0..2].copy_from_slice(&[0x48, 0xB9]);
        code[2..10].copy_from_slice(&(site as *const ImportSite as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]);
        let handler = unimplemented_import_linux as extern "win64" fn(&'static ImportSite) -> u64;
        code[12..20].copy_from_slice(&(handler as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]);
        let at = unsafe {
            let at = self.base.add(self.used);
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, THUNK_SIZE);
            at
        };
        self.used += THUNK_SIZE;
        Ok(at as usize)
    }

    pub fn seal(self) -> Result<()> {
        let rc = unsafe {
            libc::mprotect(
                self.base.cast(),
                self.len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if rc != 0 {
            bail!(
                "mprotect for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        std::mem::forget(self);
        Ok(())
    }
}

impl Drop for LinuxThunkBlock {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.base.cast(), self.len);
        }
    }
}

extern "win64" fn unimplemented_import_linux(site: &'static ImportSite) -> u64 {
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(
                    dll = %site.dll,
                    symbol = %site.symbol,
                    "unimplemented import: called, returning 0"
                );
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(
                dll = %site.dll,
                symbol = %site.symbol,
                "unimplemented import: called"
            );
            let text = format!(
                "larp: unimplemented import {}!{} called",
                site.dll, site.symbol
            );
            crate::log_crash(&text);
            std::process::abort();
        }
    }
}

fn try_reserve_fixed(addr: usize, len: usize) -> Option<usize> {
    let p = unsafe {
        libc::mmap(
            addr as *mut c_void,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    if p as usize == addr {
        Some(addr)
    } else {
        unsafe {
            libc::munmap(p, len);
        }
        None
    }
}

fn reserve_image_space(
    preferred: usize,
    aligned_size: usize,
    has_relocations: bool,
    name: &str,
) -> Result<usize> {
    if preferred != 0
        && let Some(base) = try_reserve_fixed(preferred, aligned_size)
    {
        return Ok(base);
    }
    if !has_relocations {
        bail!("preferred base {preferred:#x} unavailable for {name} and image has no relocations");
    }

    let max_start = FALLBACK_HIGH.saturating_sub(aligned_size) & !(GRANULE - 1);
    if max_start >= FALLBACK_LOW {
        let anchor = preferred.clamp(FALLBACK_LOW, max_start) & !(GRANULE - 1);
        let mut step = 1usize;
        loop {
            let delta = step.saturating_mul(GRANULE);
            let up = anchor.checked_add(delta).filter(|&a| a <= max_start);
            let down = anchor.checked_sub(delta).filter(|&a| a >= FALLBACK_LOW);
            if up.is_none() && down.is_none() {
                break;
            }
            if let Some(cand) = up
                && let Some(base) = try_reserve_fixed(cand, aligned_size)
            {
                return Ok(base);
            }
            if let Some(cand) = down
                && let Some(base) = try_reserve_fixed(cand, aligned_size)
            {
                return Ok(base);
            }
            step += 1;
        }
    }

    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            aligned_size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        bail!(
            "mmap({name}, {aligned_size:#x}) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(p as usize)
}

fn read_data_dir(bytes: &[u8], index: usize) -> Option<(u32, u32)> {
    let off = layout::data_directory_offset(bytes, index)?;
    let rva = layout::read_u32(bytes, off)?;
    let size = layout::read_u32(bytes, off + 4)?;
    (rva != 0 && size != 0).then_some((rva, size))
}

fn apply_relocations(bytes: &[u8], base: usize, aligned_size: usize, delta: i64) -> Result<()> {
    let Some((reloc_rva, reloc_size)) = read_data_dir(bytes, layout::dir::BASERELOC) else {
        return Ok(());
    };
    let reloc_start = reloc_rva as usize;
    let reloc_end = reloc_start
        .checked_add(reloc_size as usize)
        .filter(|&e| e <= aligned_size)
        .ok_or_else(|| anyhow::anyhow!("BASERELOC directory outside image"))?;

    let mut cursor = reloc_start;
    while cursor + 8 <= reloc_end {
        let page_rva = unsafe { ((base + cursor) as *const u32).read_unaligned() };
        let block_size = unsafe { ((base + cursor + 4) as *const u32).read_unaligned() } as usize;
        if block_size < 8 || cursor + block_size > reloc_end {
            break;
        }
        let count = (block_size - 8) / 2;
        for i in 0..count {
            let entry = unsafe { ((base + cursor + 8 + i * 2) as *const u16).read_unaligned() };
            let kind = entry >> 12;
            let off = (entry & 0x0FFF) as u32;
            let target_rva = page_rva.wrapping_add(off) as usize;
            match kind {
                0 => {}
                1 => {
                    if target_rva + 2 <= aligned_size {
                        let ptr = (base + target_rva) as *mut u16;
                        unsafe {
                            let old = ptr.read_unaligned();
                            ptr.write_unaligned(old.wrapping_add(((delta as u64) >> 16) as u16));
                        }
                    }
                }
                2 => {
                    if target_rva + 2 <= aligned_size {
                        let ptr = (base + target_rva) as *mut u16;
                        unsafe {
                            let old = ptr.read_unaligned();
                            ptr.write_unaligned(old.wrapping_add((delta as u64) as u16));
                        }
                    }
                }
                3 => {
                    if target_rva + 4 <= aligned_size {
                        let ptr = (base + target_rva) as *mut u32;
                        unsafe {
                            let old = ptr.read_unaligned();
                            ptr.write_unaligned(old.wrapping_add(delta as u32));
                        }
                    }
                }
                10 => {
                    if target_rva + 8 <= aligned_size {
                        let ptr = (base + target_rva) as *mut u64;
                        unsafe {
                            let old = ptr.read_unaligned();
                            ptr.write_unaligned(old.wrapping_add(delta as u64));
                        }
                    }
                }
                _ => bail!("unsupported base relocation type {kind} at RVA {target_rva:#x}"),
            }
        }
        cursor += block_size;
    }
    Ok(())
}

fn init_security_cookie(bytes: &[u8], base: usize, aligned_size: usize) {
    let Some((lc_rva, lc_size)) = read_data_dir(bytes, layout::dir::LOAD_CONFIG) else {
        return;
    };
    let lc_off = lc_rva as usize;
    if lc_size < LOAD_CONFIG_MIN_COOKIE_SIZE
        || lc_off + (LOAD_CONFIG_MIN_COOKIE_SIZE as usize) > aligned_size
    {
        return;
    }
    let struct_size = unsafe { ((base + lc_off) as *const u32).read_unaligned() };
    if struct_size < LOAD_CONFIG_MIN_COOKIE_SIZE {
        return;
    }
    let cookie_va =
        unsafe { ((base + lc_off + LOAD_CONFIG_SECURITY_COOKIE) as *const u64).read_unaligned() }
            as usize;
    if cookie_va < base
        || cookie_va
            .checked_add(8)
            .is_none_or(|e| e > base + aligned_size)
    {
        return;
    }
    let slot = cookie_va as *mut u64;
    let current = unsafe { slot.read_unaligned() };
    if current != MSVC_DEFAULT_SECURITY_COOKIE {
        return;
    }
    let mut buf = [0u8; 8];
    let got = unsafe { libc::getrandom(buf.as_mut_ptr().cast(), buf.len(), 0) };
    let mut cookie = if got == 8 {
        u64::from_le_bytes(buf)
    } else {
        (base as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    };
    // MSVC /GS requires the top 16 bits of the 64-bit security cookie to be zero.
    cookie &= 0x0000_FFFF_FFFF_FFFF;
    if cookie == 0 || cookie == MSVC_DEFAULT_SECURITY_COOKIE {
        cookie = MSVC_DEFAULT_SECURITY_COOKIE + 1;
    }
    unsafe {
        slot.write_unaligned(cookie);
    }
}

fn apply_section_protections(
    base: usize,
    aligned_size: usize,
    size_of_headers: usize,
    info: &ImageInfo,
) -> Result<()> {
    let num_pages = aligned_size / PAGE_SIZE;
    let mut page_prots = vec![0 as libc::c_int; num_pages];

    let header_pages = size_of_headers
        .next_multiple_of(PAGE_SIZE)
        .min(aligned_size)
        / PAGE_SIZE;
    for prot in &mut page_prots[..header_pages] {
        *prot |= libc::PROT_READ;
    }

    for section in &info.sections {
        let len = if section.virtual_size != 0 {
            section.virtual_size
        } else {
            section.file_size
        } as usize;
        if len == 0 {
            continue;
        }
        let start_page = (section.rva as usize) / PAGE_SIZE;
        let end_page = (section.rva as usize)
            .saturating_add(len)
            .next_multiple_of(PAGE_SIZE)
            / PAGE_SIZE;
        let end_page = end_page.min(num_pages);
        if start_page >= end_page {
            continue;
        }
        let prot = section_prot_from_chars(section.characteristics);
        for p in &mut page_prots[start_page..end_page] {
            *p |= prot;
        }
    }

    let mut start = 0;
    while start < num_pages {
        let prot = page_prots[start];
        let mut end = start + 1;
        while end < num_pages && page_prots[end] == prot {
            end += 1;
        }
        let addr = base + start * PAGE_SIZE;
        let len = (end - start) * PAGE_SIZE;
        if unsafe { libc::mprotect(addr as *mut c_void, len, prot) } != 0 {
            bail!(
                "mprotect({addr:#x}, {len:#x}, {prot:#x}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        start = end;
    }
    Ok(())
}

fn section_prot_from_chars(characteristics: u32) -> libc::c_int {
    let mut prot = 0;
    if characteristics & SCN_MEM_READ != 0 {
        prot |= libc::PROT_READ;
    }
    if characteristics & SCN_MEM_WRITE != 0 {
        prot |= libc::PROT_WRITE;
    }
    if characteristics & SCN_MEM_EXECUTE != 0 {
        prot |= libc::PROT_EXEC;
    }
    if prot == 0 { libc::PROT_READ } else { prot }
}

fn posix_to_win32_prot(prot: libc::c_int) -> u32 {
    let r = prot & libc::PROT_READ != 0;
    let w = prot & libc::PROT_WRITE != 0;
    let x = prot & libc::PROT_EXEC != 0;
    match (x, w, r) {
        (true, true, _) => 0x40,
        (true, false, true) => 0x20,
        (true, false, false) => 0x10,
        (false, true, _) => 0x04,
        (false, false, true) => 0x02,
        (false, false, false) => 0x01,
    }
}

fn in_code(info: &ImageInfo, rva: u32, len: u32) -> Option<bool> {
    let end = rva.checked_add(len)?;
    info.sections
        .iter()
        .find(|section| {
            let section_end = section.rva.checked_add(section.virtual_size);
            rva >= section.rva && section_end.is_some_and(|section_end| end <= section_end)
        })
        .map(|section| section.characteristics & SCN_MEM_EXECUTE != 0)
}

fn lookup_export_depth(
    base: usize,
    info: &ImageInfo,
    symbol: &ImportSymbol,
    depth: usize,
) -> Option<usize> {
    if depth == 0 {
        return None;
    }
    let export = match symbol {
        ImportSymbol::Name { name, .. } => info
            .exports
            .iter()
            .find(|e| e.name.as_deref() == Some(name.as_str())),
        ImportSymbol::Ordinal(ord) => info.exports.iter().find(|e| e.ordinal == *ord),
    }?;
    if let Some(rva) = export.rva {
        return Some(base + rva as usize);
    }
    let forward = export.forward.as_deref()?;
    let (dll, target) = forward.split_once('.')?;
    let (fwd_base, fwd_info) = find_loaded_image_by_name(dll)?;
    let fwd_sym = if let Some(ord) = target.strip_prefix('#') {
        ImportSymbol::Ordinal(ord.parse::<u16>().ok()?)
    } else {
        ImportSymbol::Name {
            hint: 0,
            name: target.to_owned(),
        }
    };
    lookup_export_depth(fwd_base, &fwd_info, &fwd_sym, depth - 1)
}
