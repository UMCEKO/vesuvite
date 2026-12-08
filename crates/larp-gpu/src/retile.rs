#![cfg(target_os = "linux")]
//! GPU retiling of title textures: the tiled bytes go up once, a compute pass writes each subresource's linear rows into device memory.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_formats::texture::RetileParams;
use larp_gpu_abi::{
    BackendError, BarrierAccess, BarrierSync, CmdListHandle, GlobalBarrier, HostBackend, MemoryKind, MemoryPool, RetilePassDesc,
};

use crate::host::OwnedBuffer;

const MIN_GPU_RETILE_BYTES: u64 = 16 * 1024;
const SLAB_BYTES: u64 = 16 << 20;
const PLACEMENT: u64 = 512;
const LUT_ALIGN: u64 = 16;

static UNSUPPORTED: AtomicBool = AtomicBool::new(false);
static FAILURE_WARNED: AtomicBool = AtomicBool::new(false);

struct Slab {
    buffer: OwnedBuffer,
    used: u64,
}

struct State {
    slab: Option<Slab>,
}

static STATE: Mutex<State> = Mutex::new(State { slab: None });

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn parse_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_GPU_RETILE").ok().as_deref()))
}

pub(crate) fn wanted(total: u64) -> bool {
    enabled() && !UNSUPPORTED.load(Ordering::Relaxed) && total >= MIN_GPU_RETILE_BYTES
}

pub(crate) struct RetileGroup<'a> {
    pub layout: &'a larp_formats::texture::Layout,
    pub parts: &'a [crate::texture::Part],
}

struct Geometry {
    offset: u64,
    row_pitch: u32,
    rows: u32,
    depth: u32,
}

struct Pass {
    params: RetileParams,
    lut_rel: Option<u64>,
    geometry: Geometry,
    depth_pitch: u32,
}

struct Plan {
    lo: u64,
    src_len: u64,
    luts: Vec<(u64, Vec<u32>)>,
    upload_total: u64,
    passes: Vec<Pass>,
}

fn build_plan(source_len: u64, total: u64, entries: Vec<(RetileParams, Vec<u32>, Geometry)>) -> Option<Plan> {
    if entries.is_empty() {
        return None;
    }
    let mut lo = u64::MAX;
    let mut hi = 0u64;
    for (p, _, g) in &entries {
        let elem_align = p.element_bytes.min(4);
        let fits = elem_align != 0
            && g.offset % 4 == 0
            && g.row_pitch % 4 == 0
            && g.rows >= p.height
            && g.depth >= p.depth
            && g.row_pitch >= p.row_pitch
            && p.height > 0
            && (p.depth <= 1 || p.slab_bytes % elem_align == 0);
        if !fits {
            return None;
        }
        let size = u64::from(g.row_pitch).checked_mul(u64::from(g.rows))?.checked_mul(u64::from(g.depth))?;
        let end = g.offset.checked_add(size)?;
        if end > total {
            return None;
        }
        lo = lo.min(p.base);
        hi = hi.max(p.base.checked_add(p.src_len)?);
    }
    let lo = lo & !3;
    if hi > source_len || lo > hi || hi - lo > u64::from(u32::MAX) {
        return None;
    }
    if entries.iter().any(|(p, _, _)| (p.base - lo) % u64::from(p.element_bytes.min(4)) != 0) {
        return None;
    }
    let src_len = hi - lo;
    let src_padded = src_len.next_multiple_of(4);
    if src_padded > u64::from(u32::MAX) {
        return None;
    }
    let mut cursor = src_padded;
    let mut placed: HashMap<Vec<u32>, u64> = HashMap::new();
    let mut passes = Vec::with_capacity(entries.len());
    for (params, lut, geometry) in entries {
        let lut_rel = if params.linear {
            None
        } else if lut.is_empty() {
            return None;
        } else if let Some(&at) = placed.get(&lut) {
            Some(at)
        } else {
            let at = cursor.next_multiple_of(LUT_ALIGN);
            cursor = at + lut.len() as u64 * 4;
            placed.insert(lut, at);
            Some(at)
        };
        let depth_pitch = geometry.row_pitch.checked_mul(geometry.rows)?;
        passes.push(Pass { params, lut_rel, geometry, depth_pitch });
    }
    let mut luts: Vec<(u64, Vec<u32>)> = placed.into_iter().map(|(lut, at)| (at, lut)).collect();
    luts.sort_by_key(|l| l.0);
    Some(Plan { lo, src_len, luts, upload_total: cursor, passes })
}

impl Plan {
    fn desc(&self, pass: &Pass, src_va: u64, dst_va: u64) -> RetilePassDesc {
        let p = &pass.params;
        RetilePassDesc {
            src_va,
            dst_va: dst_va + pass.geometry.offset,
            lut_va: pass.lut_rel.map_or(0, |at| src_va + at),
            element_bytes: p.element_bytes,
            width: p.width,
            height: p.height,
            depth: p.depth,
            row_pitch: pass.geometry.row_pitch,
            depth_pitch: pass.depth_pitch,
            base: (p.base - self.lo) as u32,
            slab_bytes: p.slab_bytes,
            pitch_blocks: p.pitch_blocks,
            align_log2: p.align_log2,
            block_log2: p.block_log2,
            tail: p.tail,
            thick: u32::from(p.thick),
            linear: u32::from(p.linear),
        }
    }

    /// Safety: `data` holds `upload_total` writable bytes and `bytes` reaches `lo + src_len`.
    unsafe fn fill(&self, bytes: &[u8], data: *mut u8) {
        let lo = self.lo as usize;
        let len = self.src_len as usize;
        // SAFETY: the caller's.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes[lo..lo + len].as_ptr(), data, len);
            std::ptr::write_bytes(data.add(len), 0, (self.src_len.next_multiple_of(4) as usize) - len);
            for (at, lut) in &self.luts {
                std::ptr::copy_nonoverlapping(lut.as_ptr().cast::<u8>(), data.add(*at as usize), lut.len() * 4);
            }
        }
    }
}

fn new_card_buffer(backend: &dyn HostBackend, size: u64) -> Option<OwnedBuffer> {
    let id = backend.create_buffer(MemoryKind::Card, MemoryPool::Bind, size, true, false).ok()?;
    Some(OwnedBuffer::new(id))
}

fn cut_destination(backend: &dyn HostBackend, len: u64) -> Option<(OwnedBuffer, u64)> {
    let len = len.next_multiple_of(PLACEMENT);
    if len > SLAB_BYTES {
        return Some((new_card_buffer(backend, len)?, 0));
    }
    let mut made: Option<OwnedBuffer> = None;
    loop {
        let mut s = state();
        if s.slab.as_ref().is_none_or(|slab| slab.used + len > SLAB_BYTES) {
            let Some(buffer) = made.take() else {
                drop(s);
                made = Some(new_card_buffer(backend, SLAB_BYTES)?);
                continue;
            };
            let spare = s.slab.replace(Slab { buffer, used: 0 });
            let slab = s.slab.as_mut()?;
            let at = slab.used;
            slab.used += len;
            let cut = (slab.buffer.clone(), at);
            drop(s);
            drop(spare);
            return Some(cut);
        }
        let slab = s.slab.as_mut()?;
        let at = slab.used;
        slab.used += len;
        return Some((slab.buffer.clone(), at));
    }
}

fn note_failure(what: &str, e: &BackendError) {
    if matches!(e, BackendError::Unsupported(_)) {
        if !UNSUPPORTED.swap(true, Ordering::Relaxed) {
            tracing::info!(error = %e, "gpu retile unsupported by the backend, detiling on the CPU");
        }
    } else if !FAILURE_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(error = %e, what, "gpu retile failed, detiling on the CPU (said once)");
    }
}

const MAX_GROUPS: u32 = 65_535;

/// Whether the backend's retile dispatch accepts `desc`, so recording it later cannot fail.
fn validate_pass_desc(desc: &RetilePassDesc) -> bool {
    if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
        return false;
    }
    let linear = desc.linear != 0;
    let needs_lut = !linear;
    if desc.src_va == 0 || desc.dst_va == 0 || (needs_lut && desc.lut_va == 0) {
        return false;
    }
    if desc.src_va % 4 != 0 || desc.dst_va % 4 != 0 || (needs_lut && desc.lut_va % 4 != 0) {
        return false;
    }
    if !matches!(desc.element_bytes, 1 | 2 | 4 | 8 | 16) {
        return false;
    }
    let elem_align = desc.element_bytes.min(4);
    if desc.base % elem_align != 0 || (desc.depth > 1 && desc.slab_bytes % elem_align != 0) {
        return false;
    }
    if desc.align_log2 >= 64 || desc.block_log2.iter().any(|&b| b >= 32) {
        return false;
    }
    if desc.row_pitch % 4 != 0 || (desc.depth > 1 && desc.depth_pitch % 4 != 0) {
        return false;
    }
    if u64::from(desc.row_pitch) < u64::from(desc.width) * u64::from(desc.element_bytes) {
        return false;
    }
    if desc.depth > 1 && u64::from(desc.depth_pitch) < u64::from(desc.row_pitch) * u64::from(desc.height) {
        return false;
    }
    let items = if desc.element_bytes >= 4 { desc.width } else { desc.width.saturating_mul(desc.element_bytes).div_ceil(4) };
    items.div_ceil(64) <= MAX_GROUPS && desc.height <= MAX_GROUPS && desc.depth <= MAX_GROUPS
}

/// The compute passes of one retiled texture and the upload memory they read, to keep until the list that records them has finished.
pub(crate) struct RetileJob {
    _upload: OwnedBuffer,
    passes: Vec<RetilePassDesc>,
}

/// A retile prepared but not recorded: the device buffer it fills, where in it, and the job that fills it.
pub(crate) struct Retiled {
    pub(crate) buffer: OwnedBuffer,
    pub(crate) at: u64,
    pub(crate) job: RetileJob,
}

/// Records the passes of `jobs` into `cmd`, then one compute-to-copy barrier; whether any pass was recorded.
pub(crate) fn record_jobs(backend: &dyn HostBackend, cmd: CmdListHandle, jobs: &[RetileJob]) -> bool {
    let mut recorded = false;
    for desc in jobs.iter().flat_map(|job| &job.passes) {
        match backend.cmd_retile(cmd, desc) {
            Ok(()) => recorded = true,
            Err(e) => note_failure("record", &e),
        }
    }
    if recorded {
        let barrier = GlobalBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
        };
        backend.cmd_barrier(cmd, &[barrier], &[], &[]);
    }
    recorded
}

/// Plans the retile of every part of every group from `bytes` into one device buffer laid out as the parts' footprints say, with the bytes uploaded and nothing recorded; the CPU detiles when this is `None`.
pub(crate) fn prepare_groups(bytes: &[u8], total: u64, groups: &[RetileGroup<'_>]) -> Option<Retiled> {
    if !wanted(total) || groups.is_empty() {
        return None;
    }
    let mut entries = Vec::new();
    for group in groups {
        for part in group.parts {
            let (params, lut) = group.layout.retile_params(part.mip, part.slice).ok()?;
            let f = &part.footprint;
            let geometry = Geometry { offset: f.offset, row_pitch: f.footprint.row_pitch, rows: part.rows, depth: f.footprint.depth };
            entries.push((params, lut, geometry));
        }
    }
    let plan = build_plan(bytes.len() as u64, total, entries)?;
    let host = crate::host::host()?;
    let backend = host.backend();
    let (dst, dst_at) = cut_destination(backend, total.next_multiple_of(4))?;
    let (upload, upload_at, data) = crate::texevents::upload_memory(plan.upload_total)?;
    // SAFETY: the cut holds `upload_total` bytes; the plan was checked against `bytes`.
    unsafe { plan.fill(bytes, data) };
    let src_base = backend.buffer_gpu_address(upload.id());
    let dst_base = backend.buffer_gpu_address(dst.id());
    let (Some(src_va), Some(dst_va)) = (src_base.checked_add(upload_at), dst_base.checked_add(dst_at)) else {
        return None;
    };
    if src_base == 0 || dst_base == 0 || src_va % 4 != 0 || dst_va % 4 != 0 {
        return None;
    }
    let passes: Vec<RetilePassDesc> = plan.passes.iter().map(|pass| plan.desc(pass, src_va, dst_va)).collect();
    if !passes.iter().all(validate_pass_desc) {
        note_failure("validate", &BackendError::InvalidArgument("retile pass descriptor".into()));
        return None;
    }
    Some(Retiled { buffer: dst, at: dst_at, job: RetileJob { _upload: upload, passes } })
}

pub(crate) fn prepare_parts(
    layout: &larp_formats::texture::Layout,
    bytes: &[u8],
    total: u64,
    parts: &[crate::texture::Part],
) -> Option<Retiled> {
    prepare_groups(bytes, total, &[RetileGroup { layout, parts }])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(base: u64, src_len: u64, linear: bool) -> RetileParams {
        RetileParams {
            element_bytes: 4,
            width: 16,
            height: 8,
            depth: 1,
            row_pitch: 64,
            depth_pitch: 512,
            base,
            slab_bytes: 0,
            pitch_blocks: 2,
            align_log2: 8,
            block_log2: [3, 3, 0],
            tail: [0; 3],
            thick: false,
            linear,
            src_len,
        }
    }

    fn geometry(offset: u64) -> Geometry {
        Geometry { offset, row_pitch: 256, rows: 8, depth: 1 }
    }

    #[test]
    fn env_toggle_defaults_on() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("false")));
        assert!(!parse_enabled(Some(" Off ")));
        assert!(!parse_enabled(Some("NO")));
    }

    #[test]
    fn span_is_aligned_and_luts_follow_it() {
        let lut = vec![1, 2, 3, 4];
        let mut p = params(7, 100, false);
        p.element_bytes = 1;
        p.row_pitch = 16;
        let plan = build_plan(1000, 4096, vec![(p, lut.clone(), geometry(0))]).unwrap();
        assert_eq!((plan.lo, plan.src_len), (4, 103));
        assert_eq!(plan.luts, vec![(112, lut)]);
        assert_eq!(plan.upload_total, 128);
        assert_eq!(plan.passes[0].lut_rel, Some(112));
        assert_eq!(plan.desc(&plan.passes[0], 1000, 5000).base, 3);
    }

    #[test]
    fn equal_luts_are_stored_once() {
        let lut = vec![9u32; 8];
        let entries = vec![
            (params(0, 64, false), lut.clone(), geometry(0)),
            (params(64, 64, false), lut.clone(), geometry(2048)),
            (params(128, 64, false), vec![5u32; 8], geometry(4096)),
        ];
        let plan = build_plan(256, 8192, entries).unwrap();
        assert_eq!(plan.luts.len(), 2);
        assert_eq!(plan.passes[0].lut_rel, plan.passes[1].lut_rel);
        assert_ne!(plan.passes[0].lut_rel, plan.passes[2].lut_rel);
        assert!(plan.luts.iter().all(|(at, _)| at % LUT_ALIGN == 0));
    }

    #[test]
    fn linear_parts_have_no_table() {
        let plan = build_plan(256, 4096, vec![(params(0, 128, true), Vec::new(), geometry(0))]).unwrap();
        assert_eq!(plan.passes[0].lut_rel, None);
        assert_eq!(plan.upload_total, 128);
        assert_eq!(plan.desc(&plan.passes[0], 100, 200).lut_va, 0);
    }

    #[test]
    fn desc_maps_the_pass() {
        let plan = build_plan(256, 8192, vec![(params(16, 64, false), vec![1; 4], geometry(1024))]).unwrap();
        let d = plan.desc(&plan.passes[0], 0x1000, 0x9000);
        assert_eq!((d.src_va, d.dst_va, d.lut_va), (0x1000, 0x9400, 0x1000 + 64));
        assert_eq!((d.row_pitch, d.depth_pitch, d.base), (256, 2048, 0));
        assert_eq!((d.element_bytes, d.width, d.height, d.depth), (4, 16, 8, 1));
        assert_eq!((d.block_log2, d.thick, d.linear), ([3, 3, 0], 0, 0));
    }

    #[test]
    fn pass_descriptors_are_validated_before_recording() {
        let plan = build_plan(256, 8192, vec![(params(0, 64, false), vec![1; 4], geometry(0))]).unwrap();
        let ok = plan.desc(&plan.passes[0], 0x1000, 0x9000);
        assert!(validate_pass_desc(&ok));
        let linear = build_plan(256, 4096, vec![(params(0, 128, true), Vec::new(), geometry(0))]).unwrap();
        assert!(validate_pass_desc(&linear.desc(&linear.passes[0], 0x1000, 0x9000)));
        let bad = |edit: fn(&mut RetilePassDesc)| {
            let mut d = ok;
            edit(&mut d);
            assert!(!validate_pass_desc(&d));
        };
        bad(|d| d.src_va = 0);
        bad(|d| d.dst_va = 0);
        bad(|d| d.lut_va = 0);
        bad(|d| d.dst_va += 2);
        bad(|d| d.width = 0);
        bad(|d| d.height = 0);
        bad(|d| d.depth = 0);
        bad(|d| d.element_bytes = 3);
        bad(|d| d.base = 2);
        bad(|d| d.align_log2 = 64);
        bad(|d| d.block_log2[1] = 32);
        bad(|d| d.row_pitch = 62);
        bad(|d| d.row_pitch = 32);
        bad(|d| d.width = 70_000 * 64);
        bad(|d| {
            d.depth = 2;
            d.depth_pitch = 4;
        });
    }

    #[test]
    fn unaddressable_plans_are_rejected() {
        let ok = || (params(0, 64, false), vec![1u32; 4], geometry(0));
        assert!(build_plan(64, 4096, vec![ok()]).is_some());
        assert!(build_plan(64, 4096, Vec::new()).is_none());
        assert!(build_plan(63, 4096, vec![ok()]).is_none());
        let mut unaligned = ok();
        unaligned.2.row_pitch = 250;
        assert!(build_plan(64, 4096, vec![unaligned]).is_none());
        let mut no_rows = ok();
        no_rows.2.rows = 0;
        assert!(build_plan(64, 4096, vec![no_rows]).is_none());
        let mut short = ok();
        short.2.rows = 4;
        assert!(build_plan(64, 4096, vec![short]).is_none());
        assert!(build_plan(64, 2047, vec![ok()]).is_none());
        let mut no_table = ok();
        no_table.1.clear();
        assert!(build_plan(64, 4096, vec![no_table]).is_none());
        let huge = (params(0, u64::from(u32::MAX) + 1, true), Vec::new(), geometry(0));
        assert!(build_plan(u64::MAX, 4096, vec![huge]).is_none());
        let overflow = (params(u64::MAX - 8, 64, true), Vec::new(), geometry(0));
        assert!(build_plan(u64::MAX, 4096, vec![overflow]).is_none());
        let mut odd_2bpe = ok();
        odd_2bpe.0.element_bytes = 2;
        odd_2bpe.0.base = 1;
        assert!(build_plan(128, 4096, vec![odd_2bpe]).is_none());
        let mut unaligned_4bpe = ok();
        unaligned_4bpe.0.base = 2;
        assert!(build_plan(128, 4096, vec![unaligned_4bpe]).is_none());
        let mut bad_slab = ok();
        bad_slab.0.element_bytes = 2;
        bad_slab.0.depth = 2;
        bad_slab.0.slab_bytes = 3;
        bad_slab.2.depth = 2;
        assert!(build_plan(128, 8192, vec![bad_slab]).is_none());
        let mut bad_offset = ok();
        bad_offset.2.offset = 2;
        assert!(build_plan(128, 4096, vec![bad_offset]).is_none());
    }
}
