pub mod mmap;
pub mod seh;
pub mod signal;
pub mod teb;
pub mod threads;

use std::collections::{HashSet, VecDeque};
use std::ffi::{CStr, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, bail};
use larp_pe::{ImageInfo, ImportSymbol};

use crate::thunks::{ImportSite, UnimplementedPolicy};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
    prepare,
};

#[derive(Debug, Clone)]
pub struct LoadedImage {
    base: usize,
    name: String,
    info: ImageInfo,
}

unsafe impl Send for LoadedImage {}
unsafe impl Sync for LoadedImage {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

#[derive(Debug, thiserror::Error)]
pub enum SlotError {
    #[error("{rva:#x} is outside the image")]
    OutsideImage { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not 8-byte aligned")]
    Misaligned { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not in a data section")]
    NotData { rva: u32 },
    #[error("{rva:#x} is not in a code section")]
    NotCode { rva: u32 },
    #[error("the page of the slot at {rva:#x} could not be made writable: {error}")]
    Unwritable { rva: u32, error: std::io::Error },
}

pub fn load(prepared: &PreparedImage, _dir: &Path) -> Result<LoadedImage> {
    let name = prepared
        .info
        .codeview
        .as_ref()
        .and_then(|c| c.pdb_path.rsplit(['\\', '/']).next())
        .map(|s| s.strip_suffix(".pdb").unwrap_or(s).to_owned())
        .unwrap_or_else(|| prepared.file_name());
    load_named(prepared, &name)
}

fn load_named(prepared: &PreparedImage, name: &str) -> Result<LoadedImage> {
    let base = mmap::map_pe_image(&prepared.bytes, &prepared.info, name)?;
    let loaded = LoadedImage {
        base,
        name: name.to_owned(),
        info: prepared.info.clone(),
    };
    tracing::debug!(
        base = format_args!("{:#x}", loaded.base),
        preferred = format_args!("{:#x}", loaded.info.image_base),
        name = %loaded.name,
        "image mapped"
    );
    threads::mapped(&loaded);
    Ok(loaded)
}

pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_imports(main, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_dll(name, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn find_case_insensitive(dir: &Path, name: &str) -> Option<PathBuf> {
    let exact = dir.join(name);
    if exact.is_file() {
        return Some(exact);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(name))
        {
            return Some(path);
        }
    }
    None
}

fn map_imports(
    info: &ImageInfo,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dirs, wanted, seen, loaded)?;
    }
    Ok(())
}

fn map_dll(
    name: &str,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let lower = name.to_ascii_lowercase();
    if !seen.insert(lower.clone()) || !wanted(&lower) {
        return Ok(());
    }
    let Some(path) = find_case_insensitive(dirs.0, name) else {
        return Ok(());
    };
    let original = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let prepared = prepare(&original).with_context(|| format!("preparing {}", path.display()))?;
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or(&lower);
    let image =
        load_named(&prepared, file_name).with_context(|| format!("loading {}", path.display()))?;
    map_imports(&image.info, dirs, wanted, seen, loaded)?;
    loaded.push((lower, image));
    Ok(())
}

pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        self.dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
            .map_or(Resolution::Missing, |address| Resolution::Found {
                address,
                provenance: Provenance::Title,
            })
    }
}

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.base
    }

    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    pub fn export(&self, name: &str) -> Option<usize> {
        let sym = ImportSymbol::Name {
            hint: 0,
            name: name.to_owned(),
        };
        mmap::lookup_export(self.base, &self.info, &sym)
    }

    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        mmap::lookup_export(self.base, &self.info, symbol)
    }

    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = mmap::LinuxThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        mmap::write_image_slots(self.base, &self.info, &slots)?;
        Ok(report)
    }

    pub fn bound_import(&self, dll: &str, symbol: &str) -> Option<(u32, usize)> {
        let dll = dll.to_ascii_lowercase();
        let entry = self
            .info
            .imports
            .iter()
            .filter(|m| m.dll.to_ascii_lowercase().contains(&dll))
            .flat_map(|m| &m.entries)
            .find(
                |e| matches!(&e.symbol, ImportSymbol::Name { name, .. } if name.contains(symbol)),
            )?;
        let slot = (self.base + entry.iat_slot_rva as usize) as *const u64;
        Some((entry.iat_slot_rva, unsafe { slot.read_volatile() } as usize))
    }

    pub fn hook_import(&self, dll: &str, symbol: &str, hook: usize) -> Result<Option<usize>> {
        let Some((rva, original)) = self.bound_import(dll, symbol) else {
            return Ok(None);
        };
        mmap::write_image_slots(self.base, &self.info, &[(rva, hook)])?;
        Ok(Some(original))
    }

    fn in_code(&self, rva: u32, len: u32) -> Option<bool> {
        const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
        let end = rva.checked_add(len)?;
        self.info
            .sections
            .iter()
            .find(|section| {
                let section_end = section.rva.checked_add(section.virtual_size);
                rva >= section.rva && section_end.is_some_and(|section_end| end <= section_end)
            })
            .map(|section| section.characteristics & SCN_MEM_EXECUTE != 0)
    }

    fn pointer_slot(&self, rva: u32) -> Result<*mut usize, SlotError> {
        if !rva
            .checked_add(8)
            .is_some_and(|end| end <= self.info.size_of_image)
        {
            return Err(SlotError::OutsideImage { rva });
        }
        if !rva.is_multiple_of(8) {
            return Err(SlotError::Misaligned { rva });
        }
        if self.in_code(rva, 8) != Some(false) {
            return Err(SlotError::NotData { rva });
        }
        Ok((self.base + rva as usize) as *mut usize)
    }

    pub fn code_address(&self, rva: u32) -> Result<usize, SlotError> {
        if rva >= self.info.size_of_image {
            return Err(SlotError::OutsideImage { rva });
        }
        if self.in_code(rva, 1) != Some(true) {
            return Err(SlotError::NotCode { rva });
        }
        Ok(self.base + rva as usize)
    }

    pub unsafe fn read_pointer(&self, rva: u32) -> Result<usize, SlotError> {
        let slot = self.pointer_slot(rva)?;
        Ok(unsafe { slot.read_volatile() })
    }

    pub unsafe fn write_pointer(&self, rva: u32, pointer: usize) -> Result<(), SlotError> {
        let _ = self.pointer_slot(rva)?;
        mmap::write_image_pointer(self.base, &self.info, rva, pointer)
    }

    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        unsafe { self.tls_callbacks(reason, null_mut()) };
    }

    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        for &rva in &tls.callback_rvas {
            type TlsCallback = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void);
            let callback: TlsCallback = unsafe { std::mem::transmute(self.base + rva as usize) };
            unsafe { callback(self.base as *mut c_void, reason, reserved) };
        }
    }

    pub unsafe fn attach(&self) -> Result<()> {
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        threads::attached(self.base);
        Ok(())
    }

    pub unsafe fn detach(&self) {
        threads::detached(self.base);
        unsafe { self.notify(DLL_PROCESS_DETACH, true, null_mut()) };
    }

    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        type DllMain = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32;
        let main: DllMain =
            unsafe { std::mem::transmute(self.base + self.info.entry_rva as usize) };
        Some(unsafe { main(self.base as *mut c_void, reason, reserved) })
    }

    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
        on_start: fn(),
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        signal::install_signal_handlers();
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(1 << 20);
        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack)
            .spawn(move || {
                signal::install_thread_altstack();
                let _ = teb::init_thread_teb();
                on_start();
                for (name, dll) in &dlls {
                    unsafe { dll.attach() }.with_context(|| format!("attaching {name}"))?;
                }
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                threads::attached(self.base);
                type Entry = unsafe extern "win64" fn(*mut c_void) -> u32;
                let entry: Entry =
                    unsafe { std::mem::transmute(self.base + self.info.entry_rva as usize) };
                Ok(unsafe { entry(null_mut()) })
            })
            .context("spawning title main thread")
    }

    pub unsafe fn unload(self) {
        threads::unmapped(self.base);
        seh::unregister_image(self.base);
        mmap::unmap_pe_image(self.base, self.info.size_of_image as usize);
    }
}

static LOG: OnceLock<PathBuf> = OnceLock::new();
static SAID: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
const SAID_LINES: usize = 8;
const MAX_REPORT_FRAMES: usize = 40;
const CPP_EXCEPTION: u32 = 0xE06D_7363;
const CPP_MAGIC: usize = 0x1993_0520;
const CMP_FLAGS: u32 = 0x8D5;

pub fn log_crashes_to(file: PathBuf) {
    if LOG.set(file).is_ok() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            print(info);
            append_to_log(&format!(
                "larp: panic on thread {:?}: {info}\n{}",
                std::thread::current().name().unwrap_or("?"),
                title_output()
            ));
        }));
    }
}

pub fn log_crash(text: &str) {
    let text = format!("{text}\n{}", title_output());
    eprint!("{text}");
    append_to_log(&text);
}

fn append_to_log(text: &str) {
    let Some(file) = LOG.get() else { return };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
    {
        let _ = write!(
            f,
            "unix time {now}, process {}\n{text}\n",
            std::process::id()
        );
    }
}

pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter()
        .map(|l| format!("  title said: {l}\n"))
        .collect()
}

pub fn locate(address: usize) -> String {
    if let Some((base, _size, name)) = mmap::find_loaded_image_containing(address) {
        return format!("{name}+{:#x}", address.saturating_sub(base));
    }
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(address as *const c_void, &mut info) } != 0
        && !info.dli_fname.is_null()
    {
        let path = unsafe { CStr::from_ptr(info.dli_fname) }.to_string_lossy();
        let name = path.rsplit('/').next().unwrap_or(&path);
        let base = info.dli_fbase as usize;
        return format!("{name}+{:#x}", address.saturating_sub(base));
    }
    format!("{address:#x}")
}

pub fn report_crashes() {
    signal::install_signal_handlers();
    signal::add_vectored_exception_handler(0, crash_veh);
    signal::set_unhandled_exception_filter(Some(unhandled_filter));
}

unsafe extern "win64" fn unhandled_filter(info: *mut seh::ExceptionPointers) -> i32 {
    unsafe { report_unhandled(info) };
    0
}

const FATAL: [u32; 6] = [
    signal::EXCEPTION_ACCESS_VIOLATION,
    signal::EXCEPTION_ILLEGAL_INSTRUCTION,
    signal::EXCEPTION_PRIV_INSTRUCTION,
    signal::EXCEPTION_INT_DIVIDE_BY_ZERO,
    signal::EXCEPTION_STACK_OVERFLOW,
    signal::EXCEPTION_BREAKPOINT,
];

unsafe extern "win64" fn crash_veh(info: *mut seh::ExceptionPointers) -> i32 {
    if info.is_null() {
        return 0;
    }
    let record_ptr = unsafe { (*info).exception_record };
    let ctx_ptr = unsafe { (*info).context_record };
    if record_ptr.is_null() || ctx_ptr.is_null() {
        return 0;
    }
    let code = unsafe { (*record_ptr).exception_code };
    if code == signal::EXCEPTION_ILLEGAL_INSTRUCTION {
        let r = unsafe { crate::console_insn::emulate(&mut *ctx_ptr) };
        if r != 0 {
            return r;
        }
        if unsafe { emulate_amd_only(&mut *ctx_ptr) } {
            return -1;
        }
    }
    if FATAL.contains(&code) {
        unsafe { report("first-chance exception", info, false) };
    }
    0
}

unsafe fn emulate_amd_only(ctx: &mut seh::Win64Context) -> bool {
    let code = ctx.rip as *const u8;
    match unsafe { code.cast::<[u8; 3]>().read_unaligned() } {
        [0x0F, 0x01, 0xFC] => {
            unsafe { ((ctx.rax & !63) as *mut u8).write_bytes(0, 64) };
            ctx.rip += 3;
            return true;
        }
        [0x0F, 0x01, 0xFA] => {
            ctx.rip += 3;
            return true;
        }
        [0x0F, 0x01, 0xFB] => {
            std::thread::yield_now();
            ctx.rip += 3;
            return true;
        }
        [0x0F, 0x01, 0xFD] => {
            let value = if ctx.rcx as u32 <= 1 {
                let mut ts = libc::timespec {
                    tv_sec: 0,
                    tv_nsec: 0,
                };
                unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
                (ts.tv_sec as u64)
                    .wrapping_mul(10_000_000)
                    .wrapping_add((ts.tv_nsec as u64) / 100)
            } else {
                0
            };
            ctx.rax = value & 0xFFFF_FFFF;
            ctx.rdx = value >> 32;
            ctx.rip += 3;
            return true;
        }
        _ => {}
    }

    let room = 0x1000 - (ctx.rip as usize & 0xFFF);
    let mut bytes = [0u8; 32];
    let n = room.min(bytes.len());
    unsafe { std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n) };

    if n >= 4 && bytes[0] == 0xF3 {
        let (rex, at) = if bytes[1] & 0xF0 == 0x40 {
            (bytes[1], 2)
        } else {
            (0, 1)
        };
        if at + 2 < n && bytes[at] == 0x0F && bytes[at + 1] == 0xC7 {
            let modrm = bytes[at + 2];
            if modrm >> 6 == 3 && ((modrm >> 3) & 7) == 7 {
                let reg = (modrm & 7) | ((rex & 1) << 3);
                let cpu = unsafe { libc::sched_getcpu() }.max(0) as u64;
                *ctx.gpr_mut(reg) = cpu;
                ctx.rip += (at + 3) as u64;
                return true;
            }
        }
    }

    if let Some((base_reg, limit_reg, len)) = clwb_loop(&bytes[..n]) {
        let limit = ctx.gpr(limit_reg);
        let base = ctx.gpr_mut(base_reg);
        *base = if *base <= limit {
            base.wrapping_add(((limit - *base) / 64 + 1) * 64)
        } else {
            base.wrapping_add(64)
        };
        let flags = cmp_flags(*base, limit);
        ctx.eflags = (ctx.eflags & !CMP_FLAGS) | flags;
        ctx.rip += len as u64;
        return true;
    }

    if n >= 15
        && let Some(len) = clwb_len(bytes[..15].try_into().unwrap_or([0; 15]))
    {
        ctx.rip += len as u64;
        return true;
    }

    if let Some(len) = unsafe { sse4a(code, &mut ctx.xmm) } {
        ctx.rip += len as u64;
        return true;
    }
    false
}

fn clwb_len(code: [u8; 15]) -> Option<usize> {
    let at = if code[1] & 0xF0 == 0x40 { 2 } else { 1 };
    if code[0] != 0x66 || code[at] != 0x0F || code[at + 1] != 0xAE {
        return None;
    }
    let modrm = code[at + 2];
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = code[len] & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

fn clwb_loop(code: &[u8]) -> Option<(u8, u8, usize)> {
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0F, 0xAE] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | ((rex & 1) << 3);
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | (base >> 3), 0x83, 0xC0 | (base & 7), 0x40] {
        return None;
    }
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4F, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || ((cmp_modrm & 7) | ((cmp_rex & 1) << 3)) != base {
        return None;
    }
    let limit = ((cmp_modrm >> 3) & 7) | ((cmp_rex & 4) << 1);
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some((base, limit, len))
}

fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | (u32::from((r as u8).count_ones().is_multiple_of(2)) << 2)
        | ((((a ^ b ^ r) >> 4) as u32 & 1) << 4)
        | (u32::from(r == 0) << 6)
        | (((r >> 63) as u32) << 7)
        | (((((a ^ b) & (a ^ r)) >> 63) as u32) << 11)
}

unsafe fn sse4a(code: *const u8, xmm: &mut [seh::M128A; 16]) -> Option<usize> {
    let b = |i: usize| unsafe { code.add(i).read() };
    let prefix = b(0);
    let (rex, at) = if b(1) & 0xF0 == 0x40 {
        (b(1), 2)
    } else {
        (0, 1)
    };
    if !matches!(prefix, 0x66 | 0xF2) || b(at) != 0x0F || !matches!(b(at + 1), 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2);
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from(((modrm >> 3) & 7) | ((rex & 4) << 1));
    let src = usize::from((modrm & 7) | ((rex & 1) << 3));
    let immediate = b(at + 1) == 0x78;
    let (fields, len) = if immediate {
        ((b(at + 3), b(at + 4)), at + 5)
    } else {
        let f = if prefix == 0x66 {
            xmm[src].low
        } else {
            xmm[src].high as u64
        };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if prefix == 0x66 {
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].low = (xmm[target].low >> at_bit) & mask;
    } else {
        let value = (xmm[src].low & mask) << at_bit;
        xmm[dst].low = (xmm[dst].low & !(mask << at_bit)) | value;
    }
    Some(len)
}

pub unsafe fn report_unhandled(info: *const seh::ExceptionPointers) {
    unsafe { report("unhandled exception", info, true) };
}

unsafe fn instruction_bytes(at: usize) -> String {
    let n = (0x1000 - (at & 0xFFF)).min(15);
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, n) };
    let hex: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    hex.join(" ")
}

unsafe fn thrown(p: &[usize]) -> String {
    unsafe {
        let rva = |at: usize| (at as *const u32).read_unaligned() as usize;
        let types = p[3] + rva(p[2] + 12);
        let name = |i: usize| {
            let descriptor = p[3] + rva(p[3] + rva(types + 4 + 4 * i) + 4);
            CStr::from_ptr((descriptor + 16) as *const libc::c_char).to_string_lossy()
        };
        let first = name(0);
        let value = match &*first {
            ".H" | ".I" | ".J" | ".K" if p[1] != 0 => {
                format!(" = {:#010x}", (p[1] as *const u32).read_unaligned())
            }
            _ if (0..rva(types)).any(|i| name(i) == ".?AVexception@std@@") => {
                let message = (p[1] as *const *const libc::c_char).add(1).read();
                if message.is_null() {
                    String::new()
                } else {
                    format!(": {}", CStr::from_ptr(message).to_string_lossy())
                }
            }
            _ => String::new(),
        };
        format!("{first}{value}")
    }
}

unsafe fn report(what: &str, info: *const seh::ExceptionPointers, to_file: bool) {
    if info.is_null() {
        return;
    }
    let (record_ptr, context_ptr) = unsafe { ((*info).exception_record, (*info).context_record) };
    if record_ptr.is_null() || context_ptr.is_null() {
        return;
    }
    let (record, context) = unsafe { (&*record_ptr, &*context_ptr) };
    let code = record.exception_code;
    let at = record.exception_address as usize;
    let p = record.exception_information;
    let detail = if code == signal::EXCEPTION_ACCESS_VIOLATION {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({kind} {:#x})", p[1])
    } else if code == CPP_EXCEPTION && record.number_parameters >= 4 && p[0] == CPP_MAGIC {
        format!(" (C++ {} thrown)", unsafe { thrown(&p) })
    } else if code == signal::EXCEPTION_ILLEGAL_INSTRUCTION
        || code == signal::EXCEPTION_PRIV_INSTRUCTION
    {
        format!(" (code {})", unsafe { instruction_bytes(at) })
    } else {
        String::new()
    };

    let mut text = String::new();
    let mut line = |l: String| {
        eprintln!("{l}");
        text.push_str(&l);
        text.push('\n');
    };
    line(format!(
        "larp: {what} {code:#010x} at {}{detail}",
        locate(at)
    ));
    line(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        context.rax,
        context.rbx,
        context.rcx,
        context.rdx,
        context.rsi,
        context.rdi,
        context.rsp,
        context.rbp
    ));
    line(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        context.r8,
        context.r9,
        context.r10,
        context.r11,
        context.r12,
        context.r13,
        context.r14,
        context.r15
    ));
    let (low, high) = seh::current_stack_bounds();
    let mut frames = [0u64; MAX_REPORT_FRAMES];
    let n = seh::unwind_into(*context, low, high, &mut frames);
    for (i, &pc) in frames[..n].iter().enumerate() {
        line(format!("  #{i:<2} {}", locate(pc as usize)));
    }
    if to_file {
        let said = title_output();
        eprint!("{said}");
        text.push_str(&said);
        append_to_log(&text);
    }
}
