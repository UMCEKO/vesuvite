//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::path::Path;
#[cfg(target_os = "linux")]
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::{HostShader, StaticSampler, UserData};
#[cfg(target_os = "linux")]
use larp_shader::emit_spirv::{IoSemantic, RootBinding, RootDescKind, SpirvCapabilities, SpirvMeshInfo, SpirvShader};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open_deferred(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// The shader cache, its journal bound to this translator's [`build`], which also keys its entries.
fn bound_cache() -> Option<&'static Cache> {
    let cache = CACHE.get()?;
    cache.bind_generation(&build_hash_hex()[..32]);
    Some(cache)
}

/// Marks the end of a generation pass in the shader cache, if there is one.
#[allow(dead_code)]
pub(crate) fn mark_generation_complete() {
    if let Some(cache) = bound_cache() {
        cache.mark_generation_complete();
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then): known once the host is made, as it is now.
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

pub(crate) fn build_hash_hex() -> &'static str {
    static HEX: OnceLock<String> = OnceLock::new();
    HEX.get_or_init(|| build().iter().map(|b| format!("{b:02x}")).collect())
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    match bound_cache() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
    })
}

#[cfg(target_os = "linux")]
const SPIRV_MAGIC: &[u8; 4] = b"VSP2";

/// What a SPIR-V entry's key takes from its container besides the container itself.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpirvKeyMeta {
    /// `larp_shader::emit::differs_by_diagnostics` of the container.
    pub(crate) diagnostics: bool,
    /// `larp_shader::emit::rules_for` of the container.
    pub(crate) rules: [u8; 32],
}

/// What the pipeline reads of a container's console programs, kept in its SPIR-V entry.
#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NativeMeta {
    pub(crate) used: Vec<larp_shader::UsedResource>,
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) stores_images: bool,
    pub(crate) threads: Option<[u32; 3]>,
}

/// A SPIR-V translation, its code held once in `bytes` (`shader.spirv` is empty).
#[cfg(target_os = "linux")]
pub(crate) struct CachedSpirv {
    pub(crate) shader: SpirvShader,
    pub(crate) bytes: Arc<[u8]>,
    pub(crate) native: NativeMeta,
    /// Its shader cache entry; none without a shader cache or when the entry did not read back.
    pub(crate) cache_path: Option<PathBuf>,
    /// None without a shader cache, which is the only reader of it.
    pub(crate) key_meta: Option<SpirvKeyMeta>,
}

/// The SPIR-V translation of `container` and `compute_native` of it (run only on a miss), cached.
#[cfg(target_os = "linux")]
pub(crate) fn spirv_shader_split(
    container: &[u8],
    quad_masked: bool,
    precomputed_meta: Option<SpirvKeyMeta>,
    compute_native: impl Fn(&[u8]) -> Result<NativeMeta, String> + Send + Sync,
) -> Result<CachedSpirv, String> {
    let translate = |c: &[u8]| {
        if quad_masked {
            larp_shader::emit_spirv::translate_spirv_quad_masked(c)
        } else {
            larp_shader::emit_spirv::translate_spirv(c)
        }
        .map_err(|e| e.to_string())
    };
    let Some(cache) = bound_cache() else {
        return uncached_spirv(container, translate, &compute_native, None);
    };
    let key_meta = precomputed_meta.unwrap_or_else(|| SpirvKeyMeta {
        diagnostics: larp_shader::emit::differs_by_diagnostics(container),
        rules: larp_shader::emit::rules_for(container),
    });
    let mut header = [0u8; KEYED];
    header[..32].copy_from_slice(build());
    header[32] = u8::from(larp_shader::emit::host_uses_wave32());
    header[33] = u8::from(key_meta.diagnostics);
    header[34..].copy_from_slice(&key_meta.rules);
    let id = if quad_masked { "shader-quad-mask.spv" } else { "shader.spv" };
    let ran = AtomicBool::new(false);
    for _ in 0..2 {
        let path = cache
            .get_or_convert_parts(id, 2, &[&header, container], || {
                ran.store(true, Ordering::Relaxed);
                let shader = translate(container).map_err(anyhow::Error::msg)?;
                let native = compute_native(container).map_err(anyhow::Error::msg)?;
                let _zone = larp_tracy::zone!("shader cache: encode spirv");
                Ok(encode_spirv(&shader, &native))
            })
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read spirv");
            std::fs::read(&path).ok().and_then(|b| decode_spirv_split(&b))
        };
        if let Some((shader, bytes, native)) = read {
            let (counter, what) = if ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache (spirv): {what}");
            return Ok(CachedSpirv { shader, bytes, native, cache_path: Some(path), key_meta: Some(key_meta) });
        }
        tracing::debug!(path = %path.display(), "shader cache (spirv): entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    uncached_spirv(container, translate, &compute_native, Some(key_meta))
}

#[cfg(target_os = "linux")]
fn uncached_spirv(
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<SpirvShader, String>,
    compute_native: &impl Fn(&[u8]) -> Result<NativeMeta, String>,
    key_meta: Option<SpirvKeyMeta>,
) -> Result<CachedSpirv, String> {
    let mut shader = translate(container)?;
    let native = compute_native(container)?;
    let bytes = Arc::from(shader.spirv_bytes());
    shader.spirv = Vec::new();
    Ok(CachedSpirv { shader, bytes, native, cache_path: None, key_meta })
}

/// The SPIR-V code of the entry at `path`, read without its translation's other fields.
#[cfg(target_os = "linux")]
pub(crate) fn read_spirv_bytes_from_path(path: &Path) -> Option<Arc<[u8]>> {
    let bytes = std::fs::read(path).ok()?;
    let (magic, rest) = bytes.split_first_chunk::<4>()?;
    let (stage, rest) = rest.split_first_chunk::<4>()?;
    let (n, rest) = rest.split_first_chunk::<4>()?;
    if magic != SPIRV_MAGIC || STAGES.get(u32::from_le_bytes(*stage) as usize).is_none() {
        return None;
    }
    let len = (u32::from_le_bytes(*n) as usize).checked_mul(4)?;
    Some(Arc::from(rest.get(..len)?))
}

#[cfg(target_os = "linux")]
fn encode_semantics(out: &mut Vec<u8>, sems: &[IoSemantic]) {
    out.extend((sems.len() as u32).to_le_bytes());
    for s in sems {
        out.extend((s.name.len() as u32).to_le_bytes());
        out.extend(s.name.as_bytes());
        out.extend(s.index.to_le_bytes());
        out.push(s.kind);
        out.push(s.comp);
        out.extend(s.row.to_le_bytes());
        out.push(s.col);
        out.push(s.cols);
        out.extend(s.location.to_le_bytes());
        out.push(s.component);
        out.push(u8::from(s.per_primitive));
        out.extend(s.var_id.to_le_bytes());
    }
}

#[cfg(target_os = "linux")]
fn resource_code(kind: larp_shader::ResourceType) -> u32 {
    use larp_shader::ResourceType;
    match kind {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(v) => 4 + u32::from(v),
    }
}

#[cfg(target_os = "linux")]
fn resource_type(code: u32) -> Option<larp_shader::ResourceType> {
    use larp_shader::ResourceType;
    Some(match code {
        0 => ResourceType::Srv,
        1 => ResourceType::Sampler,
        2 => ResourceType::Cbv,
        3 => ResourceType::Uav,
        x => ResourceType::Other(u8::try_from(x - 4).ok()?),
    })
}

#[cfg(target_os = "linux")]
fn encode_native(out: &mut Vec<u8>, n: &NativeMeta) {
    out.extend((n.used.len() as u32).to_le_bytes());
    for u in &n.used {
        for v in [resource_code(u.kind), root_code(u.root), u.table_offset_dwords, u.lower_bound, u.stride] {
            out.extend(v.to_le_bytes());
        }
        out.extend([u.dwords, u.user_data, u.slot]);
    }
    out.extend([u8::from(n.stores), u8::from(n.stores_by_address), u8::from(n.stores_images)]);
    match n.threads {
        Some(threads) => {
            out.push(1);
            for v in threads {
                out.extend(v.to_le_bytes());
            }
        }
        None => out.push(0),
    }
}

#[cfg(target_os = "linux")]
fn encode_spirv(s: &SpirvShader, native: &NativeMeta) -> Vec<u8> {
    let mut out = SPIRV_MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.spirv.len() as u32);
    for &w in &s.spirv {
        word(&mut out, w);
    }
    match s.workgroup_size {
        Some([x, y, z]) => {
            out.push(1);
            word(&mut out, x);
            word(&mut out, y);
            word(&mut out, z);
        }
        None => out.push(0),
    }
    match s.required_subgroup_size {
        Some(v) => {
            out.push(1);
            word(&mut out, v);
        }
        None => out.push(0),
    }
    match s.mesh_info {
        Some(m) => {
            out.push(1);
            word(&mut out, m.max_vertices);
            word(&mut out, m.max_primitives);
            out.push(m.topology);
        }
        None => out.push(0),
    }
    out.push(u8::from(s.uses_bda_user_data));
    out.push(u8::from(s.uses_globals_table));
    out.push(s.rtas_mask);
    out.push(s.rt_instances_mask);
    out.extend(s.capabilities.0.to_le_bytes());
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter, u, v, w, t.mip_lod_bias.to_bits(), t.max_anisotropy,
            t.comparison, t.border, t.min_lod.to_bits(), t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    word(&mut out, s.root_bindings.len() as u32);
    for b in &s.root_bindings {
        out.push(b.kind as u8);
        out.push(b.slot);
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    encode_semantics(&mut out, &s.input_semantics);
    encode_semantics(&mut out, &s.output_semantics);
    encode_semantics(&mut out, &s.prim_output_semantics);
    encode_native(&mut out, native);
    out
}

/// An entry's translation, its code copied once into the returned bytes (`spirv` left empty).
#[cfg(target_os = "linux")]
fn decode_spirv_split(bytes: &[u8]) -> Option<(SpirvShader, Arc<[u8]>, NativeMeta)> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn byte(&mut self) -> Option<u8> {
            Some(self.take(1)?[0])
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn u64(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
        fn semantics(&mut self) -> Option<Vec<IoSemantic>> {
            let n = self.word()? as usize;
            let mut out = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                let name_len = self.word()? as usize;
                let name = std::str::from_utf8(self.take(name_len)?).ok()?.to_owned();
                out.push(IoSemantic {
                    name,
                    index: self.word()?,
                    kind: self.byte()?,
                    comp: self.byte()?,
                    row: self.word()?,
                    col: self.byte()?,
                    cols: self.byte()?,
                    location: self.word()?,
                    component: self.byte()?,
                    per_primitive: self.byte()? != 0,
                    var_id: self.word()?,
                });
            }
            Some(out)
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != SPIRV_MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let n = r.word()? as usize;
    let raw_spv = r.take(n.checked_mul(4)?)?;
    let workgroup_size = match r.byte()? {
        0 => None,
        1 => Some([r.word()?, r.word()?, r.word()?]),
        _ => return None,
    };
    let required_subgroup_size = match r.byte()? {
        0 => None,
        1 => Some(r.word()?),
        _ => return None,
    };
    let mesh_info = match r.byte()? {
        0 => None,
        1 => Some(SpirvMeshInfo { max_vertices: r.word()?, max_primitives: r.word()?, topology: r.byte()? }),
        _ => return None,
    };
    let uses_bda_user_data = r.byte()? != 0;
    let uses_globals_table = r.byte()? != 0;
    let rtas_mask = r.byte()?;
    let rt_instances_mask = r.byte()?;
    let capabilities = SpirvCapabilities(r.u64()?);
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let n = r.word()? as usize;
    let mut root_bindings = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let kind = match r.byte()? {
            0 => RootDescKind::Cbv,
            1 => RootDescKind::Srv,
            2 => RootDescKind::Uav,
            _ => return None,
        };
        root_bindings.push(RootBinding { kind, slot: r.byte()? });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let input_semantics = r.semantics()?;
    let output_semantics = r.semantics()?;
    let prim_output_semantics = r.semantics()?;
    let n = r.word()? as usize;
    let mut used = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        used.push(larp_shader::UsedResource {
            kind: resource_type(r.word()?)?,
            root: root_type(r.word()?),
            table_offset_dwords: r.word()?,
            lower_bound: r.word()?,
            stride: r.word()?,
            dwords: r.byte()?,
            user_data: r.byte()?,
            slot: r.byte()?,
        });
    }
    let stores = r.byte()? != 0;
    let stores_by_address = r.byte()? != 0;
    let stores_images = r.byte()? != 0;
    let threads = match r.byte()? {
        0 => None,
        1 => Some([r.word()?, r.word()?, r.word()?]),
        _ => return None,
    };
    if !r.0.is_empty() {
        return None;
    }
    let native = NativeMeta { used, stores, stores_by_address, stores_images, threads };
    let shader = SpirvShader {
        stage,
        spirv: Vec::new(),
        entry_point: "main",
        workgroup_size,
        required_subgroup_size,
        mesh_info,
        uses_bda_user_data,
        uses_globals_table,
        rtas_mask,
        rt_instances_mask,
        capabilities,
        user_data,
        samplers,
        static_samplers,
        root_bindings,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        input_semantics,
        output_semantics,
        prim_output_semantics,
    };
    Some((shader, Arc::from(raw_spv), native))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn native() -> NativeMeta {
        use larp_shader::{ResourceType, UsedResource};
        let used = |kind, root, slot| UsedResource {
            kind,
            root,
            table_offset_dwords: 12,
            lower_bound: 3,
            stride: 8,
            dwords: 8,
            user_data: 4,
            slot,
        };
        NativeMeta {
            used: vec![
                used(ResourceType::Srv, RootType::Table, 0),
                used(ResourceType::Sampler, RootType::ImmediateSampler, 1),
                used(ResourceType::Cbv, RootType::Descriptor, 2),
                used(ResourceType::Uav, RootType::ResourceHeap, 3),
                used(ResourceType::Other(250), RootType::Other(7), 4),
            ],
            stores: true,
            stores_by_address: false,
            stores_images: true,
            threads: Some([8, 4, 2]),
        }
    }

    fn temp_entry(name: &str, bytes: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("larp-vsp2-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).expect("write test entry");
        path
    }

    fn sample() -> SpirvShader {
        SpirvShader {
            stage: HwStage::Ms,
            spirv: vec![0x0723_0203, 0x0001_0600, 0x1234_5678],
            entry_point: "main",
            workgroup_size: Some([64, 2, 1]),
            required_subgroup_size: Some(32),
            mesh_info: Some(SpirvMeshInfo { max_vertices: 128, max_primitives: 64, topology: 2 }),
            uses_bda_user_data: true,
            uses_globals_table: true,
            rtas_mask: 0b0101,
            rt_instances_mask: 0b0010,
            capabilities: SpirvCapabilities(SpirvCapabilities::WAVE_OPS | SpirvCapabilities::MESH_SHADING),
            user_data: vec![UserData { index: 3, slot: 1, root: RootType::Table, dword: 8 }],
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 2, 3],
                mip_lod_bias: -0.5,
                max_anisotropy: 16,
                comparison: 4,
                border: 2,
                min_lod: 0.0,
                max_lod: 13.0,
            }],
            root_bindings: vec![
                RootBinding { kind: RootDescKind::Cbv, slot: 0 },
                RootBinding { kind: RootDescKind::Srv, slot: 2 },
                RootBinding { kind: RootDescKind::Uav, slot: 5 },
            ],
            root_cbvs: vec![0],
            root_srvs: vec![2],
            root_uavs: vec![5],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 0,
                constant_dword: 4,
                byte_offset: 32,
                shift: 5,
            }],
            half_views: vec![(1, 16)],
            half_accesses: 7,
            lds_meetings: [3, 1],
            constant_reads: vec![(0, 4, 16, 1)],
            slot_views: vec![(1, 2)],
            input_semantics: vec![IoSemantic {
                name: "POSITION".to_owned(),
                index: 0,
                kind: 0,
                comp: 9,
                row: 0,
                col: 0,
                cols: 3,
                location: 0,
                component: 0,
                per_primitive: false,
                var_id: 11,
            }],
            output_semantics: vec![IoSemantic {
                name: "TEXCOORD".to_owned(),
                index: 1,
                kind: 0,
                comp: 9,
                row: 1,
                col: 0,
                cols: 2,
                location: 1,
                component: 0,
                per_primitive: false,
                var_id: 22,
            }],
            prim_output_semantics: vec![IoSemantic {
                name: "PRIMID".to_owned(),
                index: 0,
                kind: 1,
                comp: 1,
                row: 2,
                col: 0,
                cols: 1,
                location: 2,
                component: 0,
                per_primitive: true,
                var_id: 33,
            }],
        }
    }

    #[test]
    fn spirv_encode_decode_round_trip() {
        let mut orig = sample();
        let encoded = encode_spirv(&orig, &native());
        let (decoded, bytes, decoded_native) = decode_spirv_split(&encoded).expect("decode_spirv_split");
        assert!(decoded.spirv.is_empty(), "the code is held once, in the bytes");
        assert_eq!(&bytes[..], orig.spirv_bytes());
        assert_eq!(decoded_native, native());
        orig.spirv = Vec::new();
        assert_eq!(decoded, orig);
        assert!(decode_spirv_split(&encoded[..encoded.len() - 1]).is_none());
        let mut longer = encoded.clone();
        longer.push(0);
        assert!(decode_spirv_split(&longer).is_none());
        let mut native = native();
        native.threads = None;
        native.used.clear();
        let (_, _, decoded_native) = decode_spirv_split(&encode_spirv(&decoded, &native)).expect("no threads, no used");
        assert_eq!(decoded_native, native);
    }

    #[test]
    fn spirv_bytes_read_straight_from_an_entry() {
        let code = vec![0x0723_0203, 0x0001_0600, 0xdead_beef, 0x1234_5678];
        let shader = SpirvShader { spirv: code, ..sample() };
        let encoded = encode_spirv(&shader, &native());
        let path = temp_entry("whole", &encoded);
        assert_eq!(read_spirv_bytes_from_path(&path).as_deref(), Some(shader.spirv_bytes()));
        let truncated = temp_entry("truncated", &encoded[..12 + 4 * 3]);
        assert!(read_spirv_bytes_from_path(&truncated).is_none(), "code cut short");
        let mut wrong = encoded.clone();
        wrong[..4].copy_from_slice(b"VSP1");
        let old = temp_entry("old", &wrong);
        assert!(read_spirv_bytes_from_path(&old).is_none(), "an older entry");
        let mut wrong = encoded.clone();
        wrong[4..8].copy_from_slice(&99u32.to_le_bytes());
        let stage = temp_entry("stage", &wrong);
        assert!(read_spirv_bytes_from_path(&stage).is_none(), "no such stage");
        let short = temp_entry("short", &encoded[..10]);
        assert!(read_spirv_bytes_from_path(&short).is_none(), "header cut short");
        assert!(read_spirv_bytes_from_path(&path.with_extension("missing")).is_none());
        for p in [path, truncated, old, stage, short] {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(all(test, windows))]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}
