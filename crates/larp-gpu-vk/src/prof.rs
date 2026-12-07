use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use ash::vk::Handle as _;
use larp_gpu_abi::QueueKind;

use super::device::VkDevice;
use super::pipeline::PipelineManager;

pub const MAX_QUERIES: u32 = 131072;

#[inline]
pub fn stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LARP_VK_STATS").ok().is_some_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true")
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProfileMode {
    Full,
    CmdBuf,
}

impl GpuProfileMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::CmdBuf => "cmdbuf",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuProfileConfig {
    mode: GpuProfileMode,
    targets: [u64; 2],
}

fn parse_profile_target(raw: &str) -> Option<[u64; 2]> {
    let n = raw.trim().parse::<u64>().ok()?;
    if n == 1 {
        Some([40, 140])
    } else if n > 1 {
        Some([n, n.saturating_add(120)])
    } else {
        None
    }
}

fn parse_gpu_profile_env(raw: Option<&str>) -> Option<GpuProfileConfig> {
    let t = raw?.trim();
    if t.is_empty()
        || t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no")
    {
        return None;
    }
    if t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("full")
    {
        return Some(GpuProfileConfig {
            mode: GpuProfileMode::Full,
            targets: [40, 140],
        });
    }
    if t.eq_ignore_ascii_case("cmdbuf") || t.eq_ignore_ascii_case("cmd") {
        return Some(GpuProfileConfig {
            mode: GpuProfileMode::CmdBuf,
            targets: [40, 140],
        });
    }
    if let Some((prefix, rest)) = t.split_once(':') {
        let p = prefix.trim();
        let mode = if p.eq_ignore_ascii_case("cmdbuf") || p.eq_ignore_ascii_case("cmd") {
            GpuProfileMode::CmdBuf
        } else if p.eq_ignore_ascii_case("full") {
            GpuProfileMode::Full
        } else {
            return None;
        };
        let targets = parse_profile_target(rest)?;
        return Some(GpuProfileConfig { mode, targets });
    }
    let n = t.parse::<u64>().ok()?;
    if n > 1 {
        Some(GpuProfileConfig {
            mode: GpuProfileMode::Full,
            targets: [n, n.saturating_add(120)],
        })
    } else {
        None
    }
}

fn gpu_profile_config() -> Option<GpuProfileConfig> {
    static CONFIG: OnceLock<Option<GpuProfileConfig>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let raw = std::env::var("LARP_VK_GPU_PROFILE").ok();
        parse_gpu_profile_env(raw.as_deref())
    })
}

#[inline]
pub fn gpu_profile_enabled() -> bool {
    gpu_profile_config().is_some()
}

#[inline]
pub fn gpu_profile_mode() -> Option<GpuProfileMode> {
    gpu_profile_config().map(|c| c.mode)
}

pub struct VkFrameStats {
    pub submits: AtomicU64,
    pub cmd_bufs: AtomicU64,
    pub barriers_enh: AtomicU64,
    pub barriers_enh_all_cmd: AtomicU64,
    pub barriers_leg_uav: AtomicU64,
    pub barriers_leg_other: AtomicU64,
    pub begin_rendering: AtomicU64,
    pub clears_rtv: AtomicU64,
    pub clears_dsv: AtomicU64,
    pub draws: AtomicU64,
    pub draws_ind: AtomicU64,
    pub mesh_draws: AtomicU64,
    pub mesh_ind: AtomicU64,
    pub dispatches: AtomicU64,
    pub dispatches_ind: AtomicU64,
    pub dispatches_ind_direct: AtomicU64,
    pub clamps_inline: AtomicU64,
    pub clamps_explicit: AtomicU64,
    pub blas_builds: AtomicU64,
    pub tlas_builds: AtomicU64,
    pub as_copies: AtomicU64,
    pub as_queries: AtomicU64,
    pub buf_copies: AtomicU64,
    pub img_copies: AtomicU64,
    pub img_copies_staged: AtomicU64,
}

impl VkFrameStats {
    pub const fn new() -> Self {
        Self {
            submits: AtomicU64::new(0),
            cmd_bufs: AtomicU64::new(0),
            barriers_enh: AtomicU64::new(0),
            barriers_enh_all_cmd: AtomicU64::new(0),
            barriers_leg_uav: AtomicU64::new(0),
            barriers_leg_other: AtomicU64::new(0),
            begin_rendering: AtomicU64::new(0),
            clears_rtv: AtomicU64::new(0),
            clears_dsv: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            draws_ind: AtomicU64::new(0),
            mesh_draws: AtomicU64::new(0),
            mesh_ind: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            dispatches_ind: AtomicU64::new(0),
            dispatches_ind_direct: AtomicU64::new(0),
            clamps_inline: AtomicU64::new(0),
            clamps_explicit: AtomicU64::new(0),
            blas_builds: AtomicU64::new(0),
            tlas_builds: AtomicU64::new(0),
            as_copies: AtomicU64::new(0),
            as_queries: AtomicU64::new(0),
            buf_copies: AtomicU64::new(0),
            img_copies: AtomicU64::new(0),
            img_copies_staged: AtomicU64::new(0),
        }
    }

    fn log_and_reset(&self, seq: u64) {
        let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / 60.0;
        let submits = take(&self.submits);
        let cmd_bufs = take(&self.cmd_bufs);
        let enh_bar = take(&self.barriers_enh);
        let all_cmd_bar = take(&self.barriers_enh_all_cmd);
        let leg_uav = take(&self.barriers_leg_uav);
        let leg_oth = take(&self.barriers_leg_other);
        let render_passes = take(&self.begin_rendering);
        let clr_rtv = take(&self.clears_rtv);
        let clr_dsv = take(&self.clears_dsv);
        let draws = take(&self.draws);
        let draws_ind = take(&self.draws_ind);
        let mesh = take(&self.mesh_draws);
        let mesh_ind = take(&self.mesh_ind);
        let disp = take(&self.dispatches);
        let disp_ind = take(&self.dispatches_ind);
        let disp_dir = take(&self.dispatches_ind_direct);
        let clamp_in = take(&self.clamps_inline);
        let clamp_ex = take(&self.clamps_explicit);
        let blas = take(&self.blas_builds);
        let tlas = take(&self.tlas_builds);
        let as_cpy = take(&self.as_copies);
        let as_qry = take(&self.as_queries);
        let buf_cpy = take(&self.buf_copies);
        let img_cpy = take(&self.img_copies);
        let img_cpy_staged = take(&self.img_copies_staged);
        tracing::info!(
            "vk_stats: frame_seq={seq} submits={submits:.1} cmd_bufs={cmd_bufs:.1} enh_bar={enh_bar:.1} all_cmd_bar={all_cmd_bar:.1} leg_uav={leg_uav:.1} leg_oth={leg_oth:.1} render_passes={render_passes:.1} clr_rtv={clr_rtv:.1} clr_dsv={clr_dsv:.1} draws={draws:.1} draws_ind={draws_ind:.1} mesh={mesh:.1} mesh_ind={mesh_ind:.1} disp={disp:.1} disp_ind={disp_ind:.1} disp_dir={disp_dir:.1} clamp_in={clamp_in:.1} clamp_ex={clamp_ex:.1} blas={blas:.1} tlas={tlas:.1} as_cpy={as_cpy:.1} as_qry={as_qry:.1} buf_cpy={buf_cpy:.1} img_cpy={img_cpy:.1} img_cpy_staged={img_cpy_staged:.1}"
        );
    }
}

impl Default for VkFrameStats {
    fn default() -> Self {
        Self::new()
    }
}

static STATS: VkFrameStats = VkFrameStats::new();
static FRAME_CMD_BUFS: AtomicU64 = AtomicU64::new(0);
static WORLD_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn inc_submits(_cmd_buf_count: u64) {
    if stats_enabled() {
        STATS.submits.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_cmd_bufs() {
    if stats_enabled() {
        STATS.cmd_bufs.fetch_add(1, Ordering::Relaxed);
    }
    if gpu_profile_enabled() {
        FRAME_CMD_BUFS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_barriers_enh(has_all_cmd: bool) {
    if stats_enabled() {
        STATS.barriers_enh.fetch_add(1, Ordering::Relaxed);
        if has_all_cmd {
            STATS.barriers_enh_all_cmd.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn inc_barriers_leg_uav() {
    if stats_enabled() {
        STATS.barriers_leg_uav.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_barriers_leg_other() {
    if stats_enabled() {
        STATS.barriers_leg_other.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_begin_rendering() {
    if stats_enabled() {
        STATS.begin_rendering.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_clears_rtv() {
    if stats_enabled() {
        STATS.clears_rtv.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_clears_dsv() {
    if stats_enabled() {
        STATS.clears_dsv.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_draws() {
    if stats_enabled() {
        STATS.draws.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_draws_ind() {
    if stats_enabled() {
        STATS.draws_ind.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_mesh_draws() {
    if stats_enabled() {
        STATS.mesh_draws.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_mesh_ind() {
    if stats_enabled() {
        STATS.mesh_ind.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_dispatches() {
    if stats_enabled() {
        STATS.dispatches.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_dispatches_ind() {
    if stats_enabled() {
        STATS.dispatches_ind.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_dispatches_ind_direct() {
    if stats_enabled() {
        STATS.dispatches_ind_direct.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_clamps_inline() {
    if stats_enabled() {
        STATS.clamps_inline.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_clamps_explicit() {
    if stats_enabled() {
        STATS.clamps_explicit.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_blas_builds() {
    if stats_enabled() {
        STATS.blas_builds.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_tlas_builds() {
    if stats_enabled() {
        STATS.tlas_builds.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_as_copies() {
    if stats_enabled() {
        STATS.as_copies.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_as_queries() {
    if stats_enabled() {
        STATS.as_queries.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_buf_copies() {
    if stats_enabled() {
        STATS.buf_copies.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_img_copies() {
    if stats_enabled() {
        STATS.img_copies.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_img_copies_staged() {
    if stats_enabled() {
        STATS.img_copies_staged.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StampKind {
    CmdBuf = 0,
    RenderPass = 1,
    Compute = 2,
    ComputeInd = 3,
    ComputeIndDirect = 4,
    ClampInline = 5,
    ClampExplicit = 6,
    BarrierEnh = 7,
    BarrierLegUav = 8,
    BarrierLegOther = 9,
    BlasBuild = 10,
    TlasBuild = 11,
    AsCopy = 12,
    AsQuery = 13,
    CopyBuf = 14,
    CopyImg = 15,
    ClearRtv = 16,
    ClearDsv = 17,
}

impl StampKind {
    const COUNT: usize = 18;

    const ALL: [Self; Self::COUNT] = [
        Self::CmdBuf,
        Self::RenderPass,
        Self::Compute,
        Self::ComputeInd,
        Self::ComputeIndDirect,
        Self::ClampInline,
        Self::ClampExplicit,
        Self::BarrierEnh,
        Self::BarrierLegUav,
        Self::BarrierLegOther,
        Self::BlasBuild,
        Self::TlasBuild,
        Self::AsCopy,
        Self::AsQuery,
        Self::CopyBuf,
        Self::CopyImg,
        Self::ClearRtv,
        Self::ClearDsv,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::CmdBuf => "CmdBuf",
            Self::RenderPass => "RenderPass",
            Self::Compute => "Compute",
            Self::ComputeInd => "ComputeInd",
            Self::ComputeIndDirect => "ComputeIndDirect",
            Self::ClampInline => "ClampInline",
            Self::ClampExplicit => "ClampExplicit",
            Self::BarrierEnh => "BarrierEnh",
            Self::BarrierLegUav => "BarrierLegUav",
            Self::BarrierLegOther => "BarrierLegOther",
            Self::BlasBuild => "BlasBuild",
            Self::TlasBuild => "TlasBuild",
            Self::AsCopy => "AsCopy",
            Self::AsQuery => "AsQuery",
            Self::CopyBuf => "CopyBuf",
            Self::CopyImg => "CopyImg",
            Self::ClearRtv => "ClearRtv",
            Self::ClearDsv => "ClearDsv",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StampScope {
    pub kind: StampKind,
    pub q_start: u32,
    pub q_end: u32,
    pub pso_raw: u32,
    pub meta: u32,
}

#[derive(Clone, Copy, Default)]
struct CategoryStats {
    count: u64,
    total_ms: f64,
    max_ms: f64,
}

pub struct GpuProfiler {
    device: Arc<VkDevice>,
    frame_seq: AtomicU64,
    active: AtomicBool,
    per_cmd_active: AtomicBool,
    drain_countdown: AtomicU32,
    pool_raw: AtomicU64,
    pool_lock: Mutex<()>,
    next_query: AtomicU32,
    scopes: Mutex<Vec<StampScope>>,
}

impl GpuProfiler {
    pub fn new(device: Arc<VkDevice>) -> Self {
        Self {
            device,
            frame_seq: AtomicU64::new(0),
            active: AtomicBool::new(false),
            per_cmd_active: AtomicBool::new(false),
            drain_countdown: AtomicU32::new(0),
            pool_raw: AtomicU64::new(vk::QueryPool::null().as_raw()),
            pool_lock: Mutex::new(()),
            next_query: AtomicU32::new(0),
            scopes: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    pub fn is_gpu_profile_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_per_cmd_profile_active(&self) -> bool {
        self.per_cmd_active.load(Ordering::Acquire)
    }

    fn alloc_query(&self, limit: u32) -> Option<u32> {
        let mut cur = self.next_query.load(Ordering::Relaxed);
        loop {
            if cur >= limit {
                return None;
            }
            match self.next_query.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(q) => return Some(q),
                Err(next) => cur = next,
            }
        }
    }

    #[inline]
    pub fn begin_cmdbuf_scope(&self, cmd: vk::CommandBuffer, queue: QueueKind) -> Option<u32> {
        if !self.active.load(Ordering::Acquire) || queue == QueueKind::Copy {
            return None;
        }
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        if pool == vk::QueryPool::null() {
            return None;
        }
        let q_start = self.alloc_query(MAX_QUERIES - 1)?;
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                pool,
                q_start,
            );
        }
        Some(q_start)
    }

    #[inline]
    pub fn end_cmdbuf_scope(&self, cmd: vk::CommandBuffer, queue: QueueKind, q_start: Option<u32>) {
        let Some(q_start) = q_start else {
            return;
        };
        if !self.active.load(Ordering::Acquire) || queue == QueueKind::Copy {
            return;
        }
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        if pool == vk::QueryPool::null() {
            return;
        }
        let Some(q_end) = self.alloc_query(MAX_QUERIES) else {
            return;
        };
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                pool,
                q_end,
            );
        }
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(StampScope {
                kind: StampKind::CmdBuf,
                q_start,
                q_end,
                pso_raw: 0,
                meta: 0,
            });
    }

    #[inline]
    pub fn begin_scope(
        &self,
        cmd: vk::CommandBuffer,
        queue: QueueKind,
        rendering_active: bool,
    ) -> Option<u32> {
        if !self.per_cmd_active.load(Ordering::Acquire)
            || queue == QueueKind::Copy
            || rendering_active
        {
            return None;
        }
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        if pool == vk::QueryPool::null() {
            return None;
        }
        let q_start = self.alloc_query(MAX_QUERIES - 1)?;
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                pool,
                q_start,
            );
        }
        Some(q_start)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn end_scope(
        &self,
        cmd: vk::CommandBuffer,
        queue: QueueKind,
        rendering_active: bool,
        q_start: Option<u32>,
        kind: StampKind,
        pso_raw: u32,
        meta: u32,
    ) {
        let Some(q_start) = q_start else {
            return;
        };
        let enabled = if kind == StampKind::CmdBuf {
            self.active.load(Ordering::Acquire)
        } else {
            self.per_cmd_active.load(Ordering::Acquire)
        };
        if !enabled || queue == QueueKind::Copy || rendering_active {
            return;
        }
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        if pool == vk::QueryPool::null() {
            return;
        }
        let Some(q_end) = self.alloc_query(MAX_QUERIES) else {
            return;
        };
        unsafe {
            self.device.raw.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                pool,
                q_end,
            );
        }
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(StampScope {
                kind,
                q_start,
                q_end,
                pso_raw,
                meta,
            });
    }

    pub fn on_frame_presented(&self, device: &VkDevice, pipelines: &PipelineManager) {
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
        if stats_enabled() && seq % 60 == 0 {
            STATS.log_and_reset(seq);
        }
        let Some(cfg) = gpu_profile_config() else {
            return;
        };
        let frame_cbs = FRAME_CMD_BUFS.swap(0, Ordering::Relaxed);
        if self.active.swap(false, Ordering::AcqRel) {
            self.per_cmd_active.store(false, Ordering::Release);
            self.drain_countdown.store(2, Ordering::Release);
        } else {
            let rem = self.drain_countdown.load(Ordering::Acquire);
            if rem > 0 {
                if rem == 1 {
                    self.drain_countdown.store(0, Ordering::Release);
                    self.finish_and_log_frame(device, pipelines, seq, cfg.mode);
                } else {
                    self.drain_countdown.store(rem - 1, Ordering::Release);
                }
            }
        }
        if frame_cbs >= 30 {
            let wseq = WORLD_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
            if cfg.targets.contains(&wseq) && self.drain_countdown.load(Ordering::Acquire) == 0 {
                self.arm_next_frame(device, seq, cfg.mode);
            }
        }
    }

    fn arm_next_frame(&self, device: &VkDevice, seq: u64, mode: GpuProfileMode) {
        if !device.has_host_query_reset {
            tracing::warn!(
                frame_seq = seq,
                "vk_gpu_profile: hostQueryReset unsupported, skipping GPU profile"
            );
            return;
        }
        let _guard = self.pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        if pool == vk::QueryPool::null() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(MAX_QUERIES);
            match unsafe { device.raw.create_query_pool(&info, None) } {
                Ok(created) => {
                    self.pool_raw.store(created.as_raw(), Ordering::Release);
                    pool = created;
                }
                Err(e) => {
                    tracing::warn!(
                        frame_seq = seq,
                        error = ?e,
                        "vk_gpu_profile: vkCreateQueryPool failed"
                    );
                    return;
                }
            }
        } else {
            device.wait_idle();
        }
        unsafe {
            device.raw.reset_query_pool(pool, 0, MAX_QUERIES);
        }
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.next_query.store(0, Ordering::Release);
        self.per_cmd_active
            .store(mode == GpuProfileMode::Full, Ordering::Release);
        self.active.store(true, Ordering::Release);
    }

    fn finish_and_log_frame(
        &self,
        device: &VkDevice,
        pipelines: &PipelineManager,
        seq: u64,
        mode: GpuProfileMode,
    ) {
        let mode_str = mode.as_str();
        device.wait_idle();
        let used = self.next_query.load(Ordering::Acquire).min(MAX_QUERIES);
        let scopes = {
            let mut guard = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        self.next_query.store(0, Ordering::Release);
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        if pool == vk::QueryPool::null() || used == 0 || scopes.is_empty() {
            tracing::info!(
                "vk_gpu_profile_summary: frame_seq={seq} mode={mode_str} cmd_bufs=0 wall_gpu_ms=0.000 active_cmdbuf_ms=0.000 inter_submit_gap_ms=0.000 sum_cmdbuf_ms=0.000 queries_used={used}"
            );
            return;
        }
        let mut results = vec![[0u64; 2]; used as usize];
        let query_res = unsafe {
            device.raw.get_query_pool_results(
                pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        match query_res {
            Ok(()) | Err(vk::Result::NOT_READY) => {}
            Err(e) => {
                tracing::warn!(
                    frame_seq = seq,
                    error = ?e,
                    "vk_gpu_profile: vkGetQueryPoolResults failed"
                );
                return;
            }
        }
        let tick_to_ms = device.caps.timestamp_period_ns as f64 / 1_000_000.0;
        let mut cats = [CategoryStats::default(); StampKind::COUNT];
        let mut cmd_intervals: Vec<(u64, u64)> = Vec::new();
        let mut individual: Vec<(f64, StampScope)> = Vec::with_capacity(scopes.len());
        for scope in scopes {
            let Some(&[t0, a0]) = results.get(scope.q_start as usize) else {
                continue;
            };
            let Some(&[t1, a1]) = results.get(scope.q_end as usize) else {
                continue;
            };
            if a0 == 0 || a1 == 0 {
                continue;
            }
            let ticks = t1.saturating_sub(t0);
            let dur_ms = ticks as f64 * tick_to_ms;
            let cat = &mut cats[scope.kind as usize];
            cat.count += 1;
            cat.total_ms += dur_ms;
            if dur_ms > cat.max_ms {
                cat.max_ms = dur_ms;
            }
            if scope.kind == StampKind::CmdBuf {
                if t1 >= t0 {
                    cmd_intervals.push((t0, t1));
                }
            } else {
                individual.push((dur_ms, scope));
            }
        }
        let cmd_bufs_count = cmd_intervals.len();
        let (wall_gpu_ms, active_cmdbuf_ms, inter_submit_gap_ms, sum_cmdbuf_ms) =
            if cmd_intervals.is_empty() {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                cmd_intervals.sort_unstable();
                let min_start = cmd_intervals[0].0;
                let max_end = cmd_intervals.iter().map(|&(_, e)| e).max().unwrap_or(min_start);
                let wall = max_end.saturating_sub(min_start) as f64 * tick_to_ms;
                let sum: f64 = cmd_intervals
                    .iter()
                    .map(|&(s, e)| e.saturating_sub(s) as f64 * tick_to_ms)
                    .sum();
                let mut active_ticks = 0u64;
                let mut cur_s = cmd_intervals[0].0;
                let mut cur_e = cmd_intervals[0].1;
                for &(s, e) in &cmd_intervals[1..] {
                    if s <= cur_e {
                        cur_e = cur_e.max(e);
                    } else {
                        active_ticks = active_ticks.saturating_add(cur_e.saturating_sub(cur_s));
                        cur_s = s;
                        cur_e = e;
                    }
                }
                active_ticks = active_ticks.saturating_add(cur_e.saturating_sub(cur_s));
                let active = active_ticks as f64 * tick_to_ms;
                let gap = (wall - active).max(0.0);
                (wall, active, gap, sum)
            };
        tracing::info!(
            "vk_gpu_profile_summary: frame_seq={seq} mode={mode_str} cmd_bufs={cmd_bufs_count} wall_gpu_ms={wall_gpu_ms:.3} active_cmdbuf_ms={active_cmdbuf_ms:.3} inter_submit_gap_ms={inter_submit_gap_ms:.3} sum_cmdbuf_ms={sum_cmdbuf_ms:.3} queries_used={used}"
        );
        for kind in StampKind::ALL {
            let c = cats[kind as usize];
            if c.count == 0 {
                continue;
            }
            let avg_us = (c.total_ms * 1000.0) / c.count as f64;
            let max_us = c.max_ms * 1000.0;
            tracing::info!(
                "vk_gpu_profile_cats: frame_seq={seq} kind={} count={} total_ms={:.3} avg_us={avg_us:.1} max_us={max_us:.1}",
                kind.name(),
                c.count,
                c.total_ms
            );
        }
        individual.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (idx, (dur_ms, scope)) in individual.into_iter().take(20).enumerate() {
            let name = if scope.pso_raw != 0 {
                pipelines
                    .get_pipeline_debug_name(scope.pso_raw)
                    .unwrap_or_else(|| "<unnamed>".to_string())
            } else {
                "-".to_string()
            };
            tracing::info!(
                "vk_gpu_profile_top: frame_seq={seq} rank={} kind={} dur_ms={dur_ms:.3} pso_id={} meta={} name={name}",
                idx + 1,
                scope.kind.name(),
                scope.pso_raw,
                scope.meta
            );
        }
    }
}

impl Drop for GpuProfiler {
    fn drop(&mut self) {
        let raw = self.pool_raw.swap(vk::QueryPool::null().as_raw(), Ordering::AcqRel);
        let pool = vk::QueryPool::from_raw(raw);
        if pool != vk::QueryPool::null() {
            self.device.wait_idle();
            unsafe {
                self.device.raw.destroy_query_pool(pool, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuProfileConfig, GpuProfileMode, parse_gpu_profile_env};

    #[test]
    fn parse_gpu_profile_env_disabled_and_invalid() {
        assert_eq!(parse_gpu_profile_env(None), None);
        assert_eq!(parse_gpu_profile_env(Some("")), None);
        assert_eq!(parse_gpu_profile_env(Some("   ")), None);
        assert_eq!(parse_gpu_profile_env(Some("0")), None);
        assert_eq!(parse_gpu_profile_env(Some(" 0 ")), None);
        assert_eq!(parse_gpu_profile_env(Some("false")), None);
        assert_eq!(parse_gpu_profile_env(Some("FALSE")), None);
        assert_eq!(parse_gpu_profile_env(Some("off")), None);
        assert_eq!(parse_gpu_profile_env(Some("no")), None);
        assert_eq!(parse_gpu_profile_env(Some("invalid")), None);
        assert_eq!(parse_gpu_profile_env(Some("cmdbuf:0")), None);
        assert_eq!(parse_gpu_profile_env(Some("cmdbuf:abc")), None);
        assert_eq!(parse_gpu_profile_env(Some("other:50")), None);
    }

    #[test]
    fn parse_gpu_profile_env_full_and_cmdbuf_modes() {
        let full_default = Some(GpuProfileConfig {
            mode: GpuProfileMode::Full,
            targets: [40, 140],
        });
        assert_eq!(parse_gpu_profile_env(Some("1")), full_default);
        assert_eq!(parse_gpu_profile_env(Some(" 1 ")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("true")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("TRUE")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("on")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("ON")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("full")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("FULL")), full_default);
        assert_eq!(
            parse_gpu_profile_env(Some("80")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::Full,
                targets: [80, 200],
            })
        );
        assert_eq!(
            parse_gpu_profile_env(Some("full:70")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::Full,
                targets: [70, 190],
            })
        );

        let cmdbuf_default = Some(GpuProfileConfig {
            mode: GpuProfileMode::CmdBuf,
            targets: [40, 140],
        });
        assert_eq!(parse_gpu_profile_env(Some("cmdbuf")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some("CMDBUF")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some(" CmdBuf ")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some("cmd")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some("CMD")), cmdbuf_default);
        assert_eq!(
            parse_gpu_profile_env(Some("cmdbuf:60")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::CmdBuf,
                targets: [60, 180],
            })
        );
        assert_eq!(
            parse_gpu_profile_env(Some("CMD:75")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::CmdBuf,
                targets: [75, 195],
            })
        );
        assert_eq!(GpuProfileMode::Full.as_str(), "full");
        assert_eq!(GpuProfileMode::CmdBuf.as_str(), "cmdbuf");
    }
}
