#[allow(unused_imports)]
use super::*;

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    #[cfg(target_os = "linux")]
    pub(crate) spirv: Option<Arc<larp_shader::emit_spirv::SpirvShader>>,
    #[cfg(target_os = "linux")]
    pub(crate) spirv_bytes: Option<SpirvBytes>,
}

/// A translation's SPIR-V: kept for good when it cannot be read again, else let go once a pipeline is made from it.
#[cfg(target_os = "linux")]
pub(crate) struct SpirvBytes {
    held: Mutex<Held>,
    /// Read again from the quad mask variant's cache entry.
    quad: bool,
}

#[cfg(target_os = "linux")]
enum Held {
    /// A replacement's, or with no shader cache: never let go.
    Resident(Arc<[u8]>),
    /// In the shader cache, no pipeline made from it yet.
    Fresh(Arc<[u8]>),
    /// In the shader cache, held by whoever reads it ([`super::make::hold_code`]).
    Released(std::sync::Weak<[u8]>),
}

#[cfg(target_os = "linux")]
impl SpirvBytes {
    pub(crate) fn resident(bytes: Arc<[u8]>) -> SpirvBytes {
        SpirvBytes::new(Held::Resident(bytes), false)
    }

    pub(crate) fn cached(bytes: Arc<[u8]>, quad: bool) -> SpirvBytes {
        SpirvBytes::new(Held::Fresh(bytes), quad)
    }

    fn new(held: Held, quad: bool) -> SpirvBytes {
        if let Held::Resident(b) | Held::Fresh(b) = &held {
            KEPT[3].fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        SpirvBytes { held: Mutex::new(held), quad }
    }

    /// The code, read again by `reload` (given [`Self::quad`]) once let go; in a pipeline's making it is held there.
    pub(crate) fn get(&self, reload: impl FnOnce(bool) -> Option<Arc<[u8]>>) -> Option<Arc<[u8]>> {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = match &*held {
            Held::Resident(b) => return Some(b.clone()),
            Held::Fresh(b) => b.clone(),
            Held::Released(weak) => match weak.upgrade() {
                Some(b) => b,
                None => {
                    let b = reload(self.quad)?;
                    *held = Held::Released(Arc::downgrade(&b));
                    b
                }
            },
        };
        if super::make::hold_code(&bytes)
            && let Held::Fresh(b) = &*held
        {
            KEPT[3].fetch_sub(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
            *held = Held::Released(Arc::downgrade(b));
        }
        Some(bytes)
    }
}

#[cfg(target_os = "linux")]
impl Drop for SpirvBytes {
    fn drop(&mut self) {
        if let Held::Resident(b) | Held::Fresh(b) = &*self.held.get_mut().unwrap_or_else(|e| e.into_inner()) {
            KEPT[3].fetch_sub(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(target_os = "linux")]
impl Translated {
    /// Its SPIR-V (`container` is its shader's, read again from the shader cache once let go).
    pub(crate) fn code(&self, container: &[u8]) -> Option<Arc<[u8]>> {
        self.spirv_bytes.as_ref()?.get(|quad| reload_spirv(container, quad))
    }
}

/// The SPIR-V of `container` from the shader cache, as [`translate`] made it.
#[cfg(target_os = "linux")]
fn reload_spirv(container: &[u8], quad: bool) -> Option<Arc<[u8]>> {
    let spv = if quad {
        crate::shader_cache::spirv_shader_quad_masked(container)
    } else {
        crate::shader_cache::spirv_shader(container)
    };
    match spv {
        Ok(spv) => Some(Arc::from(spv.spirv_bytes())),
        Err(e) => {
            tracing::warn!(error = %e, "shader: its SPIR-V, let go, does not read again from the shader cache");
            None
        }
    }
}

impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        timed(
            &self.translated,
            || {
                let save_dir = std::env::var_os("LARP_SHADER_SAVE");
                if save_dir.is_none()
                    && let Some(mut t) = untranslated(&self.container, &self.hash, self.stage)
                    && crate::shader_replace::apply(&self.hash, self.stage, &mut t.host).is_some()
                {
                    t.replaced = true;
                    #[cfg(target_os = "linux")]
                    {
                        t.spirv = None;
                        t.spirv_bytes = Some(SpirvBytes::resident(Arc::from(std::mem::take(&mut t.host.dxil))));
                    }
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    return Some(t);
                }
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                let mut done = translate(&self.container, false);
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&self.container, &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = save_dir {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        let applied = crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        #[cfg(target_os = "linux")]
                        if t.replaced {
                            t.spirv = None;
                            t.spirv_bytes = Some(SpirvBytes::resident(Arc::from(std::mem::take(&mut t.host.dxil))));
                        }
                        if without && applied.is_none() {
                            done = Err("it does not translate, and its replacement was refused".to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    #[cfg(windows)]
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&self.container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&self.container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        )
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.container, true);
                drop(zone);
                match done {
                    Ok(t) => {
                        let first = depth_first(&self.container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
pub(super) fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
pub(super) fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let host = match larp_shader::emit::quad_mask_ps(&first.translated()?.host.dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        #[cfg(target_os = "linux")]
        spirv: None,
        #[cfg(target_os = "linux")]
        spirv_bytes: None,
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        container: Vec::new(),
        translated,
        quad: OnceLock::new(),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
pub(super) fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
pub(super) fn translate(container: &[u8], quad_masked: bool) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    #[cfg(windows)]
    {
        let host = if quad_masked {
            crate::shader_cache::host_shader_quad_masked(container)?
        } else {
            crate::shader_cache::host_shader(container)?
        };
        Ok(native_half(host, programs))
    }
    #[cfg(target_os = "linux")]
    {
        let mut spv = if quad_masked {
            crate::shader_cache::spirv_shader_quad_masked(container)?
        } else {
            crate::shader_cache::spirv_shader(container)?
        };
        let host = spv.to_host_shader();
        let bytes: Arc<[u8]> = Arc::from(spv.spirv_bytes());
        spv.spirv = Vec::new();
        // A cached translation always counts a hit or a miss, so none means there is no shader cache.
        let cached = crate::shader_cache::counts() != (0, 0);
        let mut t = native_half(host, programs);
        t.spirv = Some(Arc::new(spv));
        t.spirv_bytes =
            Some(if cached { SpirvBytes::cached(bytes, quad_masked) } else { SpirvBytes::resident(bytes) });
        Ok(t)
    }
}

/// [`Translated`] of `host` and the console programs of its container.
pub(super) fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    use larp_shader::HwStage;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let stores_images = programs.is_empty() || programs.iter().any(stores_images);
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated {
        host,
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
        #[cfg(target_os = "linux")]
        spirv: None,
        #[cfg(target_os = "linux")]
        spirv_bytes: None,
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
pub(super) fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use larp_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| larp_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
pub(super) fn stores(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to a texture through unordered
/// access: an image store or atomic, or code that does not decode. With
/// [`stores`] these are all of a program's unordered-access writes.
pub(super) fn stores_images(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Mimg) && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

/// Whether a console program can store through a raw address (title
/// memory by address, `memory.rs`): a flat, global or scalar-memory store
/// or atomic, or code that is not all known. A program that reads by
/// address and stores only through its views writes no copy of title
/// memory by address.
pub(super) fn stores_by_address(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
            }
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[cfg(all(test, target_os = "linux"))]
mod spirv_bytes_tests {
    use super::super::make::CodeHold;
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    /// The tests read the shared `KEPT[3]`, so they run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn code(n: u8) -> Arc<[u8]> {
        (0..64).map(|i| i ^ n).collect::<Vec<u8>>().into()
    }

    fn weak_of(bytes: &SpirvBytes) -> std::sync::Weak<[u8]> {
        match &*bytes.held.lock().unwrap() {
            Held::Released(weak) => weak.clone(),
            Held::Resident(b) | Held::Fresh(b) => Arc::downgrade(b),
        }
    }

    #[test]
    fn cached_code_is_counted_once_and_let_go_after_the_making() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let original = code(1);
        let bytes = SpirvBytes::cached(original.clone(), false);
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        assert_eq!(bytes.get(|_| unreachable!()).as_deref(), Some(&original[..]));
        assert_eq!(KEPT[3].load(Relaxed), before + 64, "read outside a making: still kept");
        drop(original);
        let hold = CodeHold::begin();
        let held = bytes.get(|_| unreachable!()).unwrap();
        assert_eq!(KEPT[3].load(Relaxed), before, "the making holds it, the table no longer counts it");
        let weak = weak_of(&bytes);
        drop(held);
        assert!(weak.upgrade().is_some(), "held by the making until it ends");
        drop(hold);
        assert!(weak.upgrade().is_none(), "let go once the making ends");
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn let_go_code_reads_again_identically() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = SpirvBytes::cached(code(2), true);
        {
            let _hold = CodeHold::begin();
            bytes.get(|_| unreachable!()).unwrap();
        }
        assert!(weak_of(&bytes).upgrade().is_none());
        let mut reloads = Vec::new();
        let hold = CodeHold::begin();
        let again = bytes.get(|quad| {
            reloads.push(quad);
            Some(code(2))
        });
        assert_eq!(again.as_deref(), Some(&code(2)[..]));
        assert_eq!(reloads, [true], "read again once, from the quad mask variant's entry");
        assert_eq!(bytes.get(|_| unreachable!()).as_deref(), Some(&code(2)[..]), "held: not read again");
        drop(again);
        drop(hold);
        assert!(weak_of(&bytes).upgrade().is_none());
        assert!(bytes.get(|_| None).is_none(), "a failed read gives no code");
    }

    #[test]
    fn resident_code_is_never_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::resident(code(3));
        {
            let _hold = CodeHold::begin();
            assert_eq!(bytes.get(|_| unreachable!()).as_deref(), Some(&code(3)[..]));
        }
        assert!(weak_of(&bytes).upgrade().is_some());
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn nested_holds_keep_the_outer_making_s_code() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = SpirvBytes::cached(code(4), false);
        let outer = CodeHold::begin();
        bytes.get(|_| unreachable!()).unwrap();
        drop(CodeHold::begin());
        assert!(weak_of(&bytes).upgrade().is_some());
        drop(outer);
        assert!(weak_of(&bytes).upgrade().is_none());
    }

    #[test]
    fn without_a_shader_cache_a_reload_fails_gracefully() {
        assert!(reload_spirv(b"not a shader container", false).is_none());
        assert!(reload_spirv(b"not a shader container", true).is_none());
    }
}
