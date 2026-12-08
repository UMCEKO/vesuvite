#[allow(unused_imports)]
use super::*;

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether its code can store to buffer memory ([`store_kinds`]); true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`store_kinds`]); true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access ([`store_kinds`]); true when not known.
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
    /// Its shader cache entry, read again straight from there.
    cache_path: Option<std::path::PathBuf>,
    /// Its entry's key besides the container, so a read again by translation does not work it out anew.
    key_meta: Option<crate::shader_cache::SpirvKeyMeta>,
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
        SpirvBytes::new(Held::Resident(bytes), false, None, None)
    }

    pub(crate) fn cached(
        bytes: Arc<[u8]>,
        quad: bool,
        cache_path: Option<std::path::PathBuf>,
        key_meta: Option<crate::shader_cache::SpirvKeyMeta>,
    ) -> SpirvBytes {
        SpirvBytes::new(Held::Fresh(bytes), quad, cache_path, key_meta)
    }

    fn new(
        held: Held,
        quad: bool,
        cache_path: Option<std::path::PathBuf>,
        key_meta: Option<crate::shader_cache::SpirvKeyMeta>,
    ) -> SpirvBytes {
        if let Held::Resident(b) | Held::Fresh(b) = &held {
            KEPT[3].fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        SpirvBytes { held: Mutex::new(held), quad, cache_path, key_meta }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The code, read again by `reload` (given [`Self::quad`]) once let go; kept with `keep`, else held by a making.
    pub(crate) fn get(&self, keep: bool, reload: impl FnOnce(bool) -> Option<Arc<[u8]>>) -> Option<Arc<[u8]>> {
        if let Some(b) = Self::settle(&mut self.lock(), keep) {
            return Some(b);
        }
        let loaded = reload(self.quad)?;
        let mut held = self.lock();
        if let Some(b) = Self::settle(&mut held, keep) {
            return Some(b);
        }
        *held = Held::Released(Arc::downgrade(&loaded));
        Self::settle(&mut held, keep)
    }

    /// The code `held` still has, kept (`keep`) or held by this thread's making; none once it is gone.
    fn settle(held: &mut Held, keep: bool) -> Option<Arc<[u8]>> {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = match &*held {
            Held::Resident(b) => return Some(b.clone()),
            Held::Fresh(b) => b.clone(),
            Held::Released(weak) => weak.upgrade()?,
        };
        if keep {
            if matches!(held, Held::Released(_)) {
                KEPT[3].fetch_add(bytes.len() as u64, Relaxed);
                *held = Held::Fresh(bytes.clone());
            }
        } else if super::make::hold_code(&bytes) && matches!(held, Held::Fresh(_)) {
            KEPT[3].fetch_sub(bytes.len() as u64, Relaxed);
            *held = Held::Released(Arc::downgrade(&bytes));
        }
        Some(bytes)
    }

    /// Lets go of `bytes` just read, held by this thread's making if there is one, so they outlive it only there.
    fn let_go_held(&self, bytes: &Arc<[u8]>) {
        super::make::hold_code(bytes);
        self.let_go();
    }

    /// Lets go of code kept by [`Self::get`]: it lives on only while something else holds it.
    pub(crate) fn let_go(&self) {
        let mut held = self.lock();
        if let Held::Fresh(b) = &*held {
            KEPT[3].fetch_sub(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
            *held = Held::Released(Arc::downgrade(b));
        }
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
    /// Its SPIR-V (`shader` is its own, read again from the shader cache once let go).
    pub(crate) fn code(&self, shader: &Shader) -> Option<Arc<[u8]>> {
        let sb = self.spirv_bytes.as_ref()?;
        // Asked before the code's lock is taken, so the two locks never nest.
        let keep = super::make::prewarm_keeps(shader);
        let bytes = sb.get(keep, |quad| reload_spirv(&shader.container, quad, sb.cache_path.as_deref(), sb.key_meta))?;
        // A job's last reference may have ended between the ask and the read, leaving the code kept unpinned.
        if keep && !super::make::prewarm_is_pinned(shader) {
            sb.let_go_held(&bytes);
        }
        Some(bytes)
    }

    /// What the quad mask variant takes over from this, the program's own translation.
    fn reuse(&self) -> Option<Reuse> {
        let native = crate::shader_cache::NativeMeta {
            used: self.used.clone(),
            stores: self.stores,
            stores_by_address: self.stores_by_address,
            stores_images: self.stores_images,
            threads: self.threads,
        };
        Some((native, self.spirv_bytes.as_ref().and_then(|b| b.key_meta)))
    }
}

#[cfg(windows)]
impl Translated {
    fn reuse(&self) -> Option<Reuse> {
        None
    }
}

/// What a program's translation gives its quad mask variant's ([`translate`]): its native reading and key meta.
#[cfg(target_os = "linux")]
pub(super) type Reuse = (crate::shader_cache::NativeMeta, Option<crate::shader_cache::SpirvKeyMeta>);
#[cfg(windows)]
pub(super) type Reuse = std::convert::Infallible;

/// Reads of let-go SPIR-V back: their count and their time in ns.
#[cfg(target_os = "linux")]
pub(super) static SPIRV_RELOADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(target_os = "linux")]
impl Shader {
    /// Lets go of the translated SPIR-V it keeps ([`SpirvBytes::let_go`]).
    #[allow(dead_code)]
    pub(crate) fn let_go_code(&self) {
        for t in [self.translated.get(), self.quad.get()].into_iter().flatten().flatten() {
            if let Some(sb) = &t.spirv_bytes {
                sb.let_go();
            }
        }
    }
}

/// The SPIR-V of `container` as [`translate`] made it: from its entry at `cache_path`, else the cache again.
#[cfg(target_os = "linux")]
fn reload_spirv(
    container: &[u8],
    quad: bool,
    cache_path: Option<&std::path::Path>,
    key_meta: Option<crate::shader_cache::SpirvKeyMeta>,
) -> Option<Arc<[u8]>> {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let bytes = cache_path.and_then(crate::shader_cache::read_spirv_bytes_from_path).or_else(|| {
        match crate::shader_cache::spirv_shader_split(container, quad, key_meta, native_meta_from_container) {
            Ok(c) => Some(c.bytes),
            Err(e) => {
                tracing::warn!(error = %e, "shader: its SPIR-V, let go, does not read again from the shader cache");
                None
            }
        }
    });
    SPIRV_RELOADS[0].fetch_add(1, Relaxed);
    SPIRV_RELOADS[1].fetch_add(u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX), Relaxed);
    bytes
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
                let mut done = translate(&self.container, false, None);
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
                if self.stage != "pixel" {
                    return None;
                }
                let plain = self.translated()?;
                if plain.replaced {
                    tracing::warn!(
                        hash = %self.hash,
                        "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                         mask are drawn whole"
                    );
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.container, true, plain.reuse());
                drop(zone);
                match done {
                    Ok(t) => {
                        let first = (cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::TRACE))
                            && depth_first(&self.container);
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

/// The console programs of `container`; none for the PC layout.
fn programs_of(container: &[u8]) -> Result<Vec<larp_shader::NativeProgram>, String> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string()),
        None => Ok(Vec::new()),
    }
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
#[cfg(windows)]
pub(super) fn translate(container: &[u8], quad_masked: bool, _reused: Option<Reuse>) -> Result<Translated, String> {
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let programs = programs_of(container)?;
    let host = if quad_masked {
        crate::shader_cache::host_shader_quad_masked(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    Ok(native_half(host, programs))
}

/// [`translate`] on Linux: the console programs are read only when the shader cache has no entry for it.
#[cfg(target_os = "linux")]
pub(super) fn translate(container: &[u8], quad_masked: bool, reused: Option<Reuse>) -> Result<Translated, String> {
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let (reused_native, key_meta) = match reused {
        Some((native, key_meta)) => (Some(native), key_meta),
        None => (None, None),
    };
    let crate::shader_cache::CachedSpirv { shader, bytes, native, cache_path, key_meta } =
        crate::shader_cache::spirv_shader_split(container, quad_masked, key_meta, |c| match &reused_native {
            Some(native) => Ok(native.clone()),
            None => native_meta_from_container(c),
        })?;
    let spirv_bytes = if cache_path.is_some() {
        SpirvBytes::cached(bytes, quad_masked, cache_path, key_meta)
    } else {
        SpirvBytes::resident(bytes)
    };
    Ok(Translated {
        host: shader.to_host_shader(),
        used: native.used,
        stores: native.stores,
        stores_by_address: native.stores_by_address,
        stores_images: native.stores_images,
        threads: native.threads,
        replaced: false,
        spirv: Some(Arc::new(shader)),
        spirv_bytes: Some(spirv_bytes),
    })
}

/// What the pipeline reads of the console programs of `container`, each decoded once.
#[cfg(target_os = "linux")]
pub(super) fn native_meta_from_container(container: &[u8]) -> Result<crate::shader_cache::NativeMeta, String> {
    let (used, [stores, stores_by_address, stores_images], threads) = native_parts(programs_of(container)?);
    Ok(crate::shader_cache::NativeMeta { used, stores, stores_by_address, stores_images, threads })
}

/// The resources read, [`store_kinds`] (all true with no programs) and thread-group size of console programs.
fn native_parts(programs: Vec<larp_shader::NativeProgram>) -> (Vec<larp_shader::UsedResource>, [bool; 3], Option<[u32; 3]>) {
    use larp_shader::HwStage;
    let kinds = if programs.is_empty() {
        [true; 3]
    } else {
        programs.iter().map(store_kinds).fold([false; 3], |a, k| std::array::from_fn(|i| a[i] || k[i]))
    };
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .map(|p| p.used)
        .unwrap_or_default();
    (used, kinds, threads)
}

/// [`Translated`] of `host` and the console programs of its container.
pub(super) fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    let (used, [stores, stores_by_address, stores_images], threads) = native_parts(programs);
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

/// Whether a console program, decoded once, can store to buffers, by raw address and to images (unknown code: all).
fn store_kinds(program: &larp_shader::NativeProgram) -> [bool; 3] {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return [true; 3];
    };
    let mut kinds = [false; 3];
    for i in &code {
        let name = i.name();
        let store = || name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"));
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => kinds[0] |= store(),
            Encoding::Smem | Encoding::Flat | Encoding::Global | Encoding::Sop1 => {
                let writes = if matches!(i.encoding, Encoding::Sop1) {
                    name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"))
                } else {
                    store()
                };
                kinds[0] |= writes;
                kinds[1] |= writes;
            }
            Encoding::Mimg => kinds[2] |= name.is_none_or(|n| n.contains("store") || n.contains("atomic")),
            _ => {}
        }
        if kinds == [true; 3] {
            break;
        }
    }
    kinds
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
        let bytes = SpirvBytes::cached(original.clone(), false, None, None);
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        assert_eq!(bytes.get(false, |_| unreachable!()).as_deref(), Some(&original[..]));
        assert_eq!(KEPT[3].load(Relaxed), before + 64, "read outside a making: still kept");
        drop(original);
        let hold = CodeHold::begin();
        let held = bytes.get(false, |_| unreachable!()).unwrap();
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
        let bytes = SpirvBytes::cached(code(2), true, None, None);
        {
            let _hold = CodeHold::begin();
            bytes.get(false, |_| unreachable!()).unwrap();
        }
        assert!(weak_of(&bytes).upgrade().is_none());
        let mut reloads = Vec::new();
        let hold = CodeHold::begin();
        let again = bytes.get(false, |quad| {
            reloads.push(quad);
            Some(code(2))
        });
        assert_eq!(again.as_deref(), Some(&code(2)[..]));
        assert_eq!(reloads, [true], "read again once, from the quad mask variant's entry");
        assert_eq!(bytes.get(false, |_| unreachable!()).as_deref(), Some(&code(2)[..]), "held: not read again");
        drop(again);
        drop(hold);
        assert!(weak_of(&bytes).upgrade().is_none());
        assert!(bytes.get(false, |_| None).is_none(), "a failed read gives no code");
    }

    #[test]
    fn resident_code_is_never_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::resident(code(3));
        {
            let _hold = CodeHold::begin();
            assert_eq!(bytes.get(false, |_| unreachable!()).as_deref(), Some(&code(3)[..]));
        }
        assert!(weak_of(&bytes).upgrade().is_some());
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn nested_holds_keep_the_outer_making_s_code() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = SpirvBytes::cached(code(4), false, None, None);
        let outer = CodeHold::begin();
        bytes.get(false, |_| unreachable!()).unwrap();
        drop(CodeHold::begin());
        assert!(weak_of(&bytes).upgrade().is_some());
        drop(outer);
        assert!(weak_of(&bytes).upgrade().is_none());
    }

    #[test]
    fn without_a_shader_cache_a_reload_fails_gracefully() {
        assert!(reload_spirv(b"not a shader container", false, None, None).is_none());
        assert!(reload_spirv(b"not a shader container", true, None, None).is_none());
    }

    #[test]
    fn kept_code_outlives_the_making_until_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::cached(code(5), false, None, None);
        let hold = CodeHold::begin();
        let got = bytes.get(true, |_| unreachable!()).unwrap();
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Fresh(_)), "kept: still fresh in a making");
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(hold);
        let weak = weak_of(&bytes);
        bytes.let_go();
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Released(_)));
        assert_eq!(KEPT[3].load(Relaxed), before, "let go: no longer counted");
        assert!(weak.upgrade().is_some(), "alive while its reader holds it");
        drop(got);
        assert!(weak.upgrade().is_none(), "gone once nothing holds it");
        bytes.let_go();
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn kept_reads_repin_the_code_and_let_go_balances() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = SpirvBytes::cached(code(6), true, None, None);
        let before = KEPT[3].load(Relaxed) - 64;
        {
            let _hold = CodeHold::begin();
            bytes.get(false, |_| unreachable!()).unwrap();
            assert_eq!(KEPT[3].load(Relaxed), before);
            bytes.get(true, |_| unreachable!()).unwrap();
            assert!(matches!(*bytes.held.lock().unwrap(), Held::Fresh(_)), "still held: kept again, not read");
            assert_eq!(KEPT[3].load(Relaxed), before + 64);
        }
        bytes.let_go();
        assert_eq!(KEPT[3].load(Relaxed), before);
        assert!(weak_of(&bytes).upgrade().is_none());
        let mut reloads = Vec::new();
        let again = bytes.get(true, |quad| {
            reloads.push(quad);
            Some(code(6))
        });
        assert_eq!(again.as_deref(), Some(&code(6)[..]));
        assert_eq!(reloads, [true]);
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Fresh(_)), "read again and kept");
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(again);
        assert_eq!(bytes.get(true, |_| unreachable!()).as_deref(), Some(&code(6)[..]), "kept: not read again");
        bytes.let_go();
        assert_eq!(KEPT[3].load(Relaxed), before, "balanced");
        assert!(weak_of(&bytes).upgrade().is_none());
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn kept_read_found_unpinned_is_let_go_into_the_making() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let sb = SpirvBytes::cached(code(8), false, None, None);
        let hold = CodeHold::begin();
        let bytes = sb.get(true, |_| unreachable!()).unwrap();
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        sb.let_go_held(&bytes);
        assert_eq!(KEPT[3].load(Relaxed), before, "no longer counted once found unpinned");
        let weak = weak_of(&sb);
        drop(bytes);
        assert!(weak.upgrade().is_some(), "held by the making until it ends");
        sb.let_go_held(&weak.upgrade().unwrap());
        assert_eq!(KEPT[3].load(Relaxed), before, "a second let go changes nothing");
        drop(hold);
        assert!(weak.upgrade().is_none(), "dies once the making ends");
        drop(sb);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn resident_code_is_untouched_by_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::resident(code(7));
        bytes.let_go();
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Resident(_)));
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        assert_eq!(bytes.get(true, |_| unreachable!()).as_deref(), Some(&code(7)[..]));
        assert_eq!(bytes.get(false, |_| unreachable!()).as_deref(), Some(&code(7)[..]));
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }
}

#[cfg(test)]
mod store_kinds_tests {
    use super::*;
    use larp_shader::{HwStage, NativeProgram, native::StageIo};

    fn program(code: Vec<u8>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code,
        }
    }

    fn host() -> larp_shader::emit::HostShader {
        larp_shader::emit::HostShader {
            stage: HwStage::Ps,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    fn end_only() -> NativeProgram {
        program(0xbf81_0000u32.to_le_bytes().to_vec())
    }

    #[test]
    fn code_that_does_not_decode_can_store_anywhere() {
        assert_eq!(store_kinds(&program(vec![0; 3])), [true; 3]);
        assert_eq!(store_kinds(&end_only()), [false; 3], "s_endpgm alone stores nothing");
    }

    #[test]
    fn no_programs_can_store_anywhere() {
        let t = native_half(host(), Vec::new());
        assert!(t.stores && t.stores_by_address && t.stores_images);
        let t = native_half(host(), vec![end_only()]);
        assert!(!t.stores && !t.stores_by_address && !t.stores_images);
        let t = native_half(host(), vec![end_only(), program(vec![0; 3])]);
        assert!(t.stores && t.stores_by_address && t.stores_images, "any program's kinds count");
    }
}
