//! Where the card's time goes: as zones in the profiler (builds that are
//! its client, `larp_tracy::ON`), and in any build with
//! `LARP_CARD_TIMES` set as sums by what ran, printed with the frame
//! line ([`report`]). Nothing otherwise.
//!
//! A host list recorded while a profiler is connected, or with the sums
//! on, takes a timestamp
//! of the card's clock at its start ([`START`]) and wherever the work
//! recorded into it becomes another kind ([`mark`]): draws into another set of targets, dispatches of
//! another program, work of the layer's own, the title's next render
//! phase ([`title_records`]). Each of these places ends the host's render
//! pass anyway, or follows a call that did. The list's close takes the last
//! one and copies them all into a buffer of the list's that stays mapped.
//!
//! Nothing waits for them. When the list's flight lands
//! ([`landed`], the thread that lands flights) the values are there, and
//! each stretch between two of them goes to the profiler as a zone on the
//! row of the host queue that ran the list, inside a zone for the title's
//! phase where one was named.
//!
//! What a zone's length is: the time between two timestamps on one queue.
//! The card runs both queues at once, so a zone holds whatever the other
//! queue's work took from it.
//! A list holds at most [`limit`] marks; what it records past them is in
//! the last zone.
//!
//! The layer's own lists, those no title list is recorded into, take
//! timestamps the same way ([`layer`]): each is one kind of work under a
//! name of its own, its first timestamp at its start, the last at its
//! close ([`layer_close`]). They are the sends ahead of a submission's
//! lists on the graphics queue (uploads into texture objects, the texture
//! events' uploads, readback objects' bytes,
//! card copies brought up to date, copies between card copies), and among
//! its lists on its queue the title's waits recorded again, the state
//! preludes, the copies back behind the lists, the compare of card copies,
//! and the present's copy. Their marks are kept on the thread that
//! prepares the submission ([`LAYERS`]) and go with its flight
//! ([`layers_sent`]), whose landing lands them in the order the queues ran
//! them ([`layers_landed`]). The time between two lists' zones on a queue
//! is the card idle, or lists that take no timestamps: the copy queue's
//! (below), those of the layer's that are no flight's (the relay's fetch of card
//! copies' pieces, frame generation's), and every list of a submission
//! that was waited for at once, which lands nothing.
//!
//! The copy queue's lists take none. Its timestamps are a query heap of
//! their own kind, and under vkd3d-proton the copy queue is the card's
//! transfer-only queue family where it has one (`device.c`,
//! `VKD3D_QUEUE_FAMILY_TRANSFER`), while the runtime resets and reads a
//! timestamp heap with `vkCmdResetQueryPool` and
//! `vkCmdCopyQueryPoolResults` in the list's own command buffer
//! (`command.c`, `d3d12_command_list_EndQuery`, `_ResolveQueryData`),
//! commands Vulkan allows on graphics and compute queues only. With them
//! on the copy queue's lists the card stopped at the third frame on the
//! NVIDIA driver. What the copy queue costs the host queues is in the time
//! their submissions stand behind a wait for it ([`behind`]).
//!
//! The sums (`LARP_CARD_TIMES`, [`times`]): each stretch between two
//! timestamps is added to its mark's name when the list lands, by queue, and
//! the frame line is followed by the heaviest forty. Dispatches go under
//! their program, and with the sums on so do draws, under their pipeline's
//! programs (not their set of targets, the profiler's coarser zones): a
//! timestamp wherever the draws change pipeline. Under vkd3d-proton that
//! does not end its render pass: a timestamp whose index the list has not
//! used yet is written inside the open pass, its reset moved to the list's
//! start (`d3d12_command_list_EndQuery`). A stretch runs to the
//! next mark, so it holds what the title recorded after the work it is
//! named for (clears, copies, barriers) and the layer's own work there.
//! The layer's upscaler is the exception: a mark behind it
//! ([`AFTER_UPSCALER`]) ends its stretch where its work ends.
//! Marks a full list could not take are counted ([`FULL`]): their work is
//! in the stretch of the list's last mark. With the sums on, the time
//! between the end of one list and the start of the next on a queue goes
//! there too ([`BETWEEN`], [`between`]): what no timestamp accounts for.
//! It is told apart by how the next list came to the queue ([`sending`]):
//! between two lists of one submission, which the queue had together;
//! before a submission's first list, the part before the submission was
//! sent, where the queue had nothing to run, and the part after, where it
//! had the list and did not begin it, by the waits the queue was told to
//! make ahead of the submission ([`behind`]: for the copy queue's fence,
//! the other queue's, the relay's fetch), with how long the submission
//! had been sent when the list ahead of it ended: one sent long before
//! did not stand for work that was sent just ahead of it. What else stands where the queue
//! had the list: lists that take no timestamps, the host's own step from
//! one list to the next, and the read-back of the list before, which is
//! behind its last timestamp. That last is measured: one
//! close in [`PROBE_EVERY`] reads its timestamps back twice with a
//! timestamp between, and the report scales what the first took.

use crate::host::HostList;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12GraphicsCommandList, ID3D12QueryHeap,
    ID3D12Resource,
};
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
#[cfg(windows)]
use windows::core::Interface;

/// The mark at the start of a list ([`own`]): what the title records before
/// its first draw or dispatch there (clears, copies, barriers).
pub(crate) const START: &str = "list start, before a draw or dispatch";

/// The mark behind the layer's answer to the title's upscaler dispatch
/// ([`own`]; `crate::dlss`, `crate::fsr`): what the title records from
/// there to its next draw or dispatch (copies, clears, barriers), which
/// the stretches of the upscaler and of the layer's work with it would
/// hold otherwise.
pub(crate) const AFTER_UPSCALER: &str = "the title's work behind its upscaler dispatch";

/// Whether the card's time is summed by what ran (`LARP_CARD_TIMES`
/// set and not 0).
pub(crate) fn times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CARD_TIMES").is_ok_and(|value| !value.is_empty() && value != "0"))
}

/// Whether lists take timestamps at all in this run.
#[inline(always)]
fn on() -> bool {
    larp_tracy::ON || times()
}

/// Whether a draw is marked by its pipeline and not by its targets.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    times()
}

/// Marks a list keeps: one timestamp each and one at the close. By
/// pipeline a list marks far more often than for the profiler's zones.
fn limit() -> usize {
    if times() { 4095 } else { 255 }
}

/// Marks not taken since the last report because their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);

/// Frames presented since the last report: what the sums are divided by.
/// (The frame line's own count is of its last second only, and the line
/// and the report come every five.)
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// At each frame presented.
#[inline(always)]
pub(crate) fn frame() {
    if times() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// What the title is recording on this thread ([`title_records`]).
    static SCOPE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Says what the title records on this thread from here on (`None`:
/// nothing named), and what was said before: the name of a zone around
/// the work recorded meanwhile. For a hook around a stretch of the
/// title's recording, which puts back what it got.
pub fn title_records(what: Option<&'static str>) -> Option<&'static str> {
    SCOPE.replace(what)
}

#[cfg(windows)]
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    at: *const u64,
    count: u32,
}

#[cfg(target_os = "linux")]
struct Stamps {
    pool: larp_gpu_abi::QueryPoolHandle,
    back: larp_gpu_abi::BufferId,
    at: *const u64,
    count: u32,
}

#[cfg(target_os = "linux")]
impl Drop for Stamps {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_buffer(self.back);
            backend.destroy_query_pool(self.pool);
        }
    }
}

/// A place in a list where its work became another kind.
struct Mark {
    scope: Option<&'static str>,
    name: Cow<'static, str>,
}

#[derive(Default)]
struct Marks {
    stamps: Option<Stamps>,
    /// Mark `i` is at timestamp `i`.
    marks: Vec<Mark>,
    /// Whether this recording takes timestamps: a profiler was connected
    /// at its first mark.
    on: bool,
    /// Timestamps the close copied out (0: none): one for each mark and
    /// the close's.
    closed: usize,
    /// The close measured its read-back ([`PROBE_EVERY`]): one more
    /// timestamp is behind those, taken after a read-back.
    probed: bool,
}

// SAFETY: the pointer is into a mapped buffer the struct owns.
unsafe impl Send for Marks {}

/// A host list's marks.
#[derive(Default)]
pub(crate) struct OnList {
    /// What the last mark was for (0: none since the reset).
    key: AtomicU64,
    marks: Mutex<Marks>,
}

impl OnList {
    fn marks(&self) -> std::sync::MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// For a list taken into use again.
    pub(crate) fn reset(&self) {
        if !on() {
            return;
        }
        self.key.store(0, Ordering::Relaxed);
        let mut m = self.marks();
        m.marks.clear();
        (m.on, m.closed, m.probed) = (false, 0, false);
    }
}

#[cfg(windows)]
fn stamps(count: u32) -> Option<Stamps> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8 * 2,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; read-back buffer stays mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some(Stamps { heap: heap?, back: back?, at: at.cast(), count })
}

#[cfg(target_os = "linux")]
fn stamps(count: u32) -> Option<Stamps> {
    let backend = crate::backend::backend()?;
    let pool = backend.create_query_pool(larp_gpu_abi::QueryKind::Timestamp, count).ok()?;
    let Ok(back) = backend.create_buffer(
        larp_gpu_abi::MemoryKind::ReadBack,
        larp_gpu_abi::MemoryPool::Diagnostics,
        u64::from(count) * 8 * 2,
        false,
        false,
    ) else {
        backend.destroy_query_pool(pool);
        return None;
    };
    let Some(at) = backend.buffer_mapped_ptr(back) else {
        backend.destroy_buffer(back);
        backend.destroy_query_pool(pool);
        return None;
    };
    Some(Stamps { pool, back, at: at.cast(), count })
}

/// Before work of kind `what` (not 0) is recorded into `list`: a mark
/// named by `name` if the last one was for another kind or under another
/// phase of the title's.
#[inline(always)]
pub(crate) fn mark(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    if !on() {
        return;
    }
    let scope = SCOPE.get();
    let key = (what ^ scope.map_or(0, |s| (s.as_ptr() as u64).rotate_left(32))) | 1;
    if list.zones.key.load(Ordering::Relaxed) != key {
        #[cfg(windows)]
        marked(&list.list, &list.zones, key, scope, name());
        #[cfg(target_os = "linux")]
        marked(list.list, &list.zones, key, scope, name());
    }
}

/// [`mark`] for work of the layer's own, by its name.
#[inline(always)]
pub(crate) fn own(list: &HostList, name: &'static str) {
    mark(list, name.as_ptr() as u64, || Cow::Borrowed(name));
}

#[cfg(windows)]
type CmdRef<'a> = &'a ID3D12GraphicsCommandList;

#[cfg(target_os = "linux")]
type CmdRef<'a> = larp_gpu_abi::CmdListHandle;

fn marked(
    list: CmdRef<'_>,
    zones: &OnList,
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
) {
    zones.key.store(key, Ordering::Relaxed);
    let mut m = zones.marks();
    if m.marks.is_empty() {
        m.on = times() || larp_tracy::connected();
        if m.on && m.stamps.is_none() {
            m.stamps = stamps(limit() as u32 + 2);
            m.on = m.stamps.is_some();
        }
    }
    if !m.on {
        return;
    }
    if m.marks.len() == limit() {
        FULL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let at = m.marks.len() as u32;
    if let Some(stamps) = &m.stamps {
        #[cfg(windows)]
        unsafe {
            list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at)
        };
        #[cfg(target_os = "linux")]
        if let Some(backend) = crate::backend::backend() {
            backend.cmd_write_timestamp(list, stamps.pool, at);
        }
    }
    m.marks.push(Mark { scope, name });
}

pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    #[cfg(windows)]
    close_on(&list.list, &list.zones);
    #[cfg(target_os = "linux")]
    close_on(list.list, &list.zones);
}

fn close_on(list: CmdRef<'_>, zones: &OnList) {
    let mut m = zones.marks();
    let count = m.marks.len() as u32;
    if !m.on || count == 0 {
        return;
    }
    let Some(stamps) = &m.stamps else {
        return;
    };
    let probed = times() && PROBES.fetch_add(1, Ordering::Relaxed) % PROBE_EVERY == 0;
    #[cfg(windows)]
    unsafe {
        list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
        if probed {
            let half = u64::from(stamps.count) * 8;
            list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &stamps.back, half);
            list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count + 1);
        }
        list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1 + u32::from(probed), &stamps.back, 0);
    }
    #[cfg(target_os = "linux")]
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_write_timestamp(list, stamps.pool, count);
        if probed {
            let half = u64::from(stamps.count) * 8;
            backend.cmd_resolve_query_data(
                list,
                stamps.pool,
                larp_gpu_abi::QueryKind::Timestamp,
                0,
                count + 1,
                stamps.back,
                half,
            );
            backend.cmd_write_timestamp(list, stamps.pool, count + 1);
        }
        backend.cmd_resolve_query_data(
            list,
            stamps.pool,
            larp_gpu_abi::QueryKind::Timestamp,
            0,
            count + 1 + u32::from(probed),
            stamps.back,
            0,
        );
    }
    (m.closed, m.probed) = (count as usize + 1, probed);
}

/// A list's read-back of its timestamps is on the card behind its last
/// timestamp, in the time before the next list ([`between`]). One close in
/// this many measures it, on lists as they come.
const PROBE_EVERY: u64 = 8;

/// The closes since the start, for [`PROBE_EVERY`].
static PROBES: AtomicU64 = AtomicU64::new(0);

/// What the measured read-backs took since the last report, per host queue.
static READ_BACKS: [Mutex<Sum>; 2] = [const { Mutex::new(Sum { stretches: 0, ticks: 0, longest: 0 }) }; 2];

/// A list of the layer's own ([`layer`]), one recording of it: its one
/// mark, the host queue that runs it, and where among its submission's
/// lists it runs.
pub(crate) struct Layer {
    /// The list, for [`layer_close`] to find it by.
    list: usize,
    zones: OnList,
    queue: usize,
    /// Sent to the graphics queue at once, ahead of its submission's
    /// lists; else among them, on the submission's queue.
    ahead: bool,
    /// Among them: before the submission's title list of this place in
    /// the order they run (their number: behind all of them). Set by
    /// [`layers_before`].
    at: Option<usize>,
    /// Sent ahead: how it was sent, a submission of its own. Among the
    /// submission's lists, it is sent as they are.
    sent: Sending,
}

thread_local! {
    /// The layer's own lists recorded on this thread for the submission
    /// it prepares, in the order they were closed ([`layers_sent`] takes
    /// them).
    static LAYERS: RefCell<Vec<Layer>> = const { RefCell::new(Vec::new()) };
}

/// Layers whose runs were read, or will not be: their timestamps are
/// used again by the next [`layer`].
static SPARE: Mutex<Vec<Layer>> = Mutex::new(Vec::new());

pub(crate) fn layer(list: CmdRef<'_>, ahead: bool, name: &'static str) {
    if !on() || !(times() || larp_tracy::connected()) {
        return;
    }
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let mut layer = match spare {
        Some(layer) => layer,
        None => {
            let Some(stamps) = stamps(3) else {
                return;
            };
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None, sent: Sending::default() }
        }
    };
    layer.zones.reset();
    #[cfg(windows)]
    let raw = list.as_raw() as usize;
    #[cfg(target_os = "linux")]
    let raw = list.raw() as usize;
    (layer.list, layer.queue, layer.ahead, layer.at) = (raw, crate::queues::GRAPHICS, ahead, None);
    layer.sent = Sending::default();
    marked(list, &layer.zones, name.as_ptr() as u64 | 1, None, Cow::Borrowed(name));
    LAYERS.with(|l| l.borrow_mut().push(layer));
}

pub(crate) fn layer_close(list: CmdRef<'_>) {
    if !on() {
        return;
    }
    #[cfg(windows)]
    let at = list.as_raw() as usize;
    #[cfg(target_os = "linux")]
    let at = list.raw() as usize;
    LAYERS.with(|layers| {
        if let Some(layer) = layers.borrow_mut().iter_mut().rev().find(|x| x.list == at && x.zones.marks().closed == 0) {
            close_on(list, &layer.zones);
            if layer.ahead && times() {
                #[cfg(windows)]
                if let Some(host) = crate::host::host() {
                    layer.sent = Sending::now(host, crate::queues::GRAPHICS);
                }
                #[cfg(target_os = "linux")]
                {
                    layer.sent = Sending::now_linux(crate::queues::GRAPHICS);
                }
            }
        }
    });
}

/// A wait a host queue was told to make before it runs what is sent to it
/// from then on ([`behind`]): for the copy queue's fence.
pub(crate) const WAIT_COPY: u8 = 1;
/// For the other host queue's fence.
pub(crate) const WAIT_OTHER: u8 = 2;
/// The compute queue's, for the relay's fetch of card copies.
pub(crate) const WAIT_FETCH: u8 = 4;

/// The waits (`WAIT_`) put on each host queue since a submission's first
/// lists were last sent to it.
static WAITS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];

/// Host queue `queue` was told to make the wait `what` (a `WAIT_`): the
/// next submission sent to it stands behind it. With the sums on only.
pub(crate) fn behind(queue: usize, what: u8) {
    if times() {
        WAITS[queue].fetch_or(what, Ordering::Relaxed);
    }
}

/// What a submission stood behind, for the report: the waits `behind`
/// (`WAIT_` bits) put on its queue ahead of it.
fn behind_name(behind: u8) -> &'static str {
    match behind {
        0 => "no wait put on the queue",
        WAIT_COPY => "behind a wait for the copy queue",
        WAIT_OTHER => "behind a wait for the other queue",
        WAIT_FETCH => "behind a wait for the relay's fetch",
        _ => "behind waits of several kinds",
    }
}

/// How lists came to their queue: the submission they were sent as, by a
/// number of its own (0: none taken); what the queue's clock read before
/// the call that sent its first lists (0: not read); and the waits put on
/// the queue ahead of them (`WAIT_` bits).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sending {
    submission: u64,
    clock: u64,
    behind: u8,
}

#[cfg(target_os = "linux")]
fn queue_clock(queue: usize) -> Option<(u64, u64)> {
    let kind = if queue == crate::queues::COMPUTE {
        larp_gpu_abi::QueueKind::Compute
    } else {
        larp_gpu_abi::QueueKind::Graphics
    };
    crate::backend::backend()?.queue_clock(kind)
}

impl Sending {
    fn now(_host: &crate::host::Host, queue: usize) -> Self {
        static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
        #[cfg(windows)]
        let clock = _host.queue_clock(queue).map_or(0, |(now, _)| now);
        #[cfg(target_os = "linux")]
        let clock = queue_clock(queue).map_or(0, |(now, _)| now);
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock,
            behind: WAITS[queue].swap(0, Ordering::Relaxed),
        }
    }

    #[cfg(target_os = "linux")]
    fn now_linux(queue: usize) -> Self {
        static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock: queue_clock(queue).map_or(0, |(now, _)| now),
            behind: WAITS[queue].swap(0, Ordering::Relaxed),
        }
    }
}

thread_local! {
    /// How the submission this thread prepares was sent, from its first
    /// lists' send on.
    static SENT: Cell<Sending> = const { Cell::new(Sending { submission: 0, clock: 0, behind: 0 }) };
}

/// Before lists of the submission this thread prepares go to host queue
/// `queue`: noted at the first of them, for the time between lists
/// ([`between`]). With the sums on only.
pub(crate) fn sending(host: &crate::host::Host, queue: usize) {
    if !times() {
        return;
    }
    if SENT.get().submission == 0 {
        SENT.set(Sending::now(host, queue));
    } else {
        // A wait put between a submission's sends holds lists inside it,
        // not the next submission.
        WAITS[queue].store(0, Ordering::Relaxed);
    }
}

/// What [`sending`] noted for the submission this thread prepared, for its
/// flight, which lands its lists with it ([`landed`]).
pub(crate) fn sent_at() -> Sending {
    SENT.take()
}

/// In a submission's preparing on host queue `queue`, once the lists of
/// the layer's own that run before its title list of place `run` (in the
/// order they run) are recorded: those not placed yet are placed there.
pub(crate) fn layers_before(run: usize, queue: usize) {
    if !on() {
        return;
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow_mut().iter_mut().filter(|x| !x.ahead && x.at.is_none()) {
            (layer.at, layer.queue) = (Some(run), queue);
        }
    });
}

/// At the end of a submission's preparing on host queue `queue`, with
/// `runs` title lists: the lists of the layer's own it recorded, those not
/// placed yet behind every title list, in the order the queues run them
/// (the sends ahead first). For its flight, which lands them
/// ([`layers_landed`]).
pub(crate) fn layers_sent(runs: usize, queue: usize) -> Vec<Layer> {
    if !on() {
        return Vec::new();
    }
    layers_before(runs, queue);
    let mut layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    layers.sort_by_key(|l| (l.at.unwrap_or(0), !l.ahead));
    layers
}

/// At the end of a submission waited for at once, once it has run: the
/// lists of the layer's own it recorded are not read, as its title lists
/// are not.
pub(crate) fn layers_unread() {
    if !on() {
        return;
    }
    SENT.take();
    let layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(layers);
}

/// As a flight lands, before its title list of place `run` in the order
/// they ran (`usize::MAX`: behind the last): its lists of the layer's own
/// that ran before it ([`layers_sent`]), each as [`landed`] lands a list.
/// `sent`: the flight's [`sent_at`].
pub(crate) fn layers_landed(layers: &mut Vec<Layer>, run: usize, sent: Sending) {
    if layers.is_empty() {
        return;
    }
    let n = layers.iter().take_while(|l| l.at.unwrap_or(0) <= run).count();
    let done: Vec<Layer> = layers.drain(..n).collect();
    for layer in &done {
        landed_on(layer.queue, &layer.zones, if layer.ahead { layer.sent } else { sent });
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(done);
}

/// A host queue's row in the profiler, and when the profiler was last told
/// what the queue's clock reads.
struct Row {
    row: larp_tracy::CardRow,
    synced: Mutex<std::time::Instant>,
}

fn row(queue: usize) -> Option<&'static larp_tracy::CardRow> {
    static ROWS: [OnceLock<Option<Row>>; 2] = [const { OnceLock::new() }; 2];
    let clock = || {
        #[cfg(windows)]
        {
            crate::host::host()?.queue_clock(queue)
        }
        #[cfg(target_os = "linux")]
        {
            queue_clock(queue)
        }
    };
    let row = ROWS[queue]
        .get_or_init(|| {
            let made = clock().and_then(|(now, hz)| {
                let name = ["card: graphics queue", "card: compute queue"][queue];
                larp_tracy::CardRow::new(name, now as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if made.is_none() {
                tracing::warn!(queue, "card time zones: none for this queue; its clock could not be read against ours");
            }
            made.map(|row| Row { row, synced: Mutex::new(std::time::Instant::now()) })
        })
        .as_ref()?;
    let mut synced = row.synced.lock().unwrap_or_else(|e| e.into_inner());
    if synced.elapsed().as_secs() >= 1
        && let Some((now, _)) = clock()
    {
        row.row.sync(now as i64);
        *synced = std::time::Instant::now();
    }
    Some(&row.row)
}

/// After the card ran `list` on host queue `queue`, lists in the order it
/// ran them: the list's zones, to the profiler. `sent`: how the list's
/// submission was sent ([`sent_at`]).
pub(crate) fn landed(queue: usize, list: &HostList, sent: Sending) {
    if !on() {
        return;
    }
    landed_on(queue, &list.zones, sent);
}

/// [`landed`] for a list whose marks are `zones`.
fn landed_on(queue: usize, zones: &OnList, sent: Sending) {
    let m = zones.marks();
    let Some(stamps) = m.stamps.as_ref().filter(|_| m.closed == m.marks.len() + 1) else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied `closed` timestamps
    // into; the run is over.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, m.closed + usize::from(m.probed)) };
    if times() {
        sum(queue, &m.marks, t);
        // The list's end: its close, or behind the read-back a close that
        // measured it took first, so that the time to the next list holds
        // one read-back as any list's does.
        let mut end = t[m.closed - 1];
        if m.probed {
            READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()).add(t[m.closed].saturating_sub(end));
            end = end.max(t[m.closed]);
        }
        SPANS[queue].lock().unwrap_or_else(|e| e.into_inner()).spans.push(Span {
            start: t[0],
            end,
            sent,
            last: m.marks[m.marks.len() - 1].name.clone(),
        });
    }
    if !larp_tracy::ON || !larp_tracy::connected() {
        return;
    }
    let Some(row) = row(queue) else {
        return;
    };
    let same = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut i = 0;
    while i < m.marks.len() {
        let scope = m.marks[i].scope;
        let end = (i + 1..m.marks.len()).find(|&j| !same(m.marks[j].scope, scope)).unwrap_or(m.marks.len());
        if let Some(scope) = scope {
            row.begin(scope, t[i] as i64);
        }
        for k in i..end {
            row.begin(&m.marks[k].name, t[k] as i64);
            row.end(t[k + 1] as i64);
        }
        if scope.is_some() {
            row.end(t[end] as i64);
        }
        i = end;
    }
}

/// What the card's time by what ran holds of one kind of work on one queue
/// since the last report: its stretches, their ticks, the longest one's.
#[derive(Default, Clone, Copy)]
struct Sum {
    stretches: u64,
    ticks: u64,
    longest: u64,
}

/// [`Sum`]s by mark name, per host queue.
static SUMS: [Mutex<Option<std::collections::HashMap<String, Sum>>>; 2] = [const { Mutex::new(None) }; 2];

/// Adds a landed list's stretches to the sums of `queue`.
fn sum(queue: usize, marks: &[Mark], t: &[u64]) {
    let mut sums = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    for (k, mark) in marks.iter().enumerate() {
        let ticks = t[k + 1].saturating_sub(t[k]);
        let s = match sums.get_mut(mark.name.as_ref()) {
            Some(s) => s,
            None => sums.entry(mark.name.as_ref().to_owned()).or_default(),
        };
        s.stretches += 1;
        s.ticks += ticks;
        s.longest = s.longest.max(ticks);
    }
}

/// The name of the time on a queue between its lists ([`between`]).
const BETWEEN: &str = "between lists";

mod report;
#[allow(unused_imports)]
pub use report::*;
