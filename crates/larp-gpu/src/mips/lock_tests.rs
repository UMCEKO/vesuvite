#[allow(unused_imports)]
use super::*;
use std::cell::RefCell;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Condvar, MutexGuard, mpsc};
use std::time::{Duration, Instant};

/// One lock site's acquisitions on one kind of thread: how many, nanoseconds waited and held, the longest hold.
#[derive(Clone, Copy, Default, Debug)]
struct Held {
    count: u64,
    wait: u64,
    hold: u64,
    max: u64,
}

impl Held {
    fn add(&mut self, other: &Held) {
        self.count += other.count;
        self.wait += other.wait;
        self.hold += other.hold;
        self.max = self.max.max(other.max);
    }
}

/// By the thread's kind (its name's first word), the site's file and line.
type Sites = BTreeMap<(String, &'static str, u32), Held>;

thread_local! {
    static LOCAL: RefCell<Sites> = const { RefCell::new(BTreeMap::new()) };
}
static ALL: Mutex<Sites> = Mutex::new(BTreeMap::new());

/// An acquisition at `site`: asked at `asked`, got at `got`, held until now ([`held`]).
pub(super) fn note(site: &'static Location<'static>, asked: Instant, got: Instant) {
    let hold = got.elapsed().as_nanos() as u64;
    let one = Held { count: 1, wait: (got - asked).as_nanos() as u64, hold, max: hold };
    let kind = std::thread::current().name().and_then(|n| n.split_whitespace().next()).unwrap_or("other").to_owned();
    LOCAL.with(|l| l.borrow_mut().entry((kind, site.file(), site.line())).or_default().add(&one));
}

/// This thread's timings into the run's.
fn flush() {
    let mine = LOCAL.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    for (site, h) in mine {
        all.entry(site).or_default().add(&h);
    }
}

/// The tests here share the module's statics: one at a time.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn wrong() -> [u64; PREMISES] {
    std::array::from_fn(|i| WRONG[i].load(Relaxed))
}

fn range(kind: Kind, first: u32, size: u64, n: u64) -> Range {
    Range {
        kind,
        texinfo: 0x1000 + n as usize * 0x40,
        class: 0,
        desc: [0; 14],
        first,
        size,
        cpu_read: false,
        shifted: false,
        content: Some(Content { path: 0x5EED, index: n as u32 }),
    }
}

/// The reads still to land of `handle`'s open changes, and how many changes are open; none: no record.
fn open(handle: u64) -> Option<(u32, usize)> {
    with_mips(|m| record(m, handle).ok().map(|r| (r.changes.iter().map(|c| c.open).sum(), r.changes.len())))
}

fn buffers_of(handle: u64) -> usize {
    with_buffers(|b| b.values().filter(|b| b.handle == handle).count())
}

fn write(into: &Destination) {
    if let Destination::Buffer(h) = into {
        // SAFETY: the hold's bytes, which this request alone writes.
        unsafe { std::ptr::write_bytes(h.memory.at.add(h.from), 0x5A, h.len) };
    }
}

/// A storage request the workers run, or the end of the run.
enum Job {
    Read(Destination),
    Stop,
}

/// The storage queue: its jobs, and the requests landed so far.
#[derive(Default)]
struct Queue {
    jobs: Mutex<VecDeque<Job>>,
    ready: Condvar,
    landed: Mutex<u64>,
    progress: Condvar,
}

impl Queue {
    fn push(&self, job: Job) {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).push_back(job);
        self.ready.notify_one();
    }

    fn landed(&self) -> u64 {
        *self.landed.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Until a request lands after `seen` of them had.
    fn wait_past(&self, seen: u64) {
        let mut landed = self.landed.lock().unwrap_or_else(|e| e.into_inner());
        while *landed == seen {
            landed = self.progress.wait(landed).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// A storage worker: writes each request's bytes and says they landed, as `larp_hle` dstorage's do.
fn worker(q: &Queue) {
    loop {
        let job = {
            let mut jobs = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = jobs.pop_front() {
                    break job;
                }
                jobs = q.ready.wait(jobs).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Job::Read(into) = job else { break };
        write(&into);
        landed(into, true);
        *q.landed.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        q.progress.notify_all();
    }
    flush();
}

/// A view writer: views of the newest handle, as the title's render threads write them.
fn viewer(stop: &AtomicBool, newest: &AtomicU64) {
    let resource = [0u32; 14];
    while !stop.load(Relaxed) {
        let handle = newest.load(Relaxed);
        if handle != 0 {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (handle as u32, (handle >> 32) as u32);
            view_of(&resource, &desc, 0, false);
        }
        for _ in 0..256 {
            std::hint::spin_loop();
        }
    }
    flush();
}

/// What the stream tick hands out: textures, each 1 to 3 reads of `sizes` bytes, cut into requests of `chunk`; at most `window` not released.
#[derive(Clone, Copy)]
struct Load {
    textures: u64,
    sizes: (u64, u64),
    chunk: u64,
    window: usize,
}

fn next(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

/// The reads of one change of `handle`: registered, cut into requests and queued.
fn read(q: &Queue, handle: u64, lens: &[u64], chunk: u64) -> u64 {
    let mut offset = 0;
    let mut requests = 0;
    for &len in lens {
        let at = read_into(handle, offset, len) as usize;
        for from in (0..len).step_by(chunk as usize) {
            let n = chunk.min(len - from);
            q.push(Job::Read(destination(at + from as usize, n as usize)));
            requests += 1;
        }
        offset += len;
    }
    requests
}

/// The title's stream tick: hands out, reads, issues, grows in-place handles and releases those whose reads have landed.
fn stream(q: &Queue, load: &Load, newest: &AtomicU64) -> (Vec<u64>, u64) {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let (mut window, mut handles, mut requests) = (VecDeque::new(), Vec::new(), 0);
    for n in 0..load.textures {
        let mut size = || load.sizes.0 + next(&mut rng) % (load.sizes.1 - load.sizes.0 + 1);
        let lens: Vec<u64> = (0..1 + n % 3).map(|_| size()).collect();
        let grown = size();
        let in_place = n % 3 == 1;
        let total: u64 = lens.iter().sum::<u64>() + grown;
        let (kind, first) = if in_place { (Kind::InPlace, 2) } else { (Kind::Whole, 0) };
        let handle = hand_out(&range(kind, first, total, n));
        assert!(wants_reads(handle));
        requests += read(q, handle, &lens, load.chunk);
        issued(handle);
        if in_place {
            set_levels(handle, 1);
            requests += read(q, handle, &[grown], load.chunk);
            issued(handle);
        }
        newest.store(handle, Relaxed);
        window.push_back(handle);
        handles.push(handle);
        retire(q, &mut window, load.window);
    }
    retire(q, &mut window, 0);
    flush();
    (handles, requests)
}

/// Releases the oldest handles until `keep` are left, each once its reads have landed.
fn retire(q: &Queue, window: &mut VecDeque<u64>, keep: usize) {
    while window.len() > keep {
        let handle = window[0];
        let seen = q.landed();
        if reads_pending(handle) {
            q.wait_past(seen);
            continue;
        }
        assert_eq!(open(handle), Some((0, 0)), "handle {handle:#x}: every change complete once its reads landed");
        assert_eq!(buffers_of(handle), 0, "handle {handle:#x}: no buffer left once its reads landed");
        release(handle);
        window.pop_front();
    }
}

struct Run {
    wall: Duration,
    sites: Sites,
    handles: Vec<u64>,
    requests: u64,
}

fn run(load: &Load, workers: usize, viewers: usize) -> Run {
    flush();
    ALL.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let (q, stop, newest) = (Queue::default(), AtomicBool::new(false), AtomicU64::new(0));
    let began = Instant::now();
    let (handles, requests) = std::thread::scope(|s| {
        for i in 0..workers {
            std::thread::Builder::new().name(format!("dstorage {i}")).spawn_scoped(s, || worker(&q)).expect("a worker");
        }
        for i in 0..viewers {
            std::thread::Builder::new().name(format!("view {i}")).spawn_scoped(s, || viewer(&stop, &newest)).expect("a viewer");
        }
        let tick = std::thread::Builder::new().name("stream".into()).spawn_scoped(s, || stream(&q, load, &newest));
        let done = tick.expect("the stream tick").join().expect("the stream tick finished");
        stop.store(true, SeqCst);
        for _ in 0..workers {
            q.push(Job::Stop);
        }
        done
    });
    let wall = began.elapsed();
    let sites = std::mem::take(&mut *ALL.lock().unwrap_or_else(|e| e.into_inner()));
    Run { wall, sites, handles, requests }
}

/// `f` on its own thread; a panic if it has not returned in `limit` (a deadlock).
fn within<R: Send + 'static>(limit: Duration, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(limit).expect("finished in time (no deadlock)")
}

#[test]
fn eight_storage_workers_land_every_read_and_leave_consistent_state() {
    let _serial = serial();
    let before = wrong();
    let pending = BUFFERS.load(Relaxed);
    let load = Load { textures: 600, sizes: (1, 96 << 10), chunk: 8 << 10, window: 32 };
    let r = within(Duration::from_secs(120), move || run(&load, 8, 2));
    assert_eq!(r.handles.len(), 600);
    assert!(r.requests >= 600);
    let after = wrong();
    for kind in [UNKNOWN, OUTSIDE, UNLANDED, NO_CHANGE, OTHER_KIND] {
        assert_eq!(after[kind] - before[kind], 0, "premise {}", PREMISE_NAMES[kind]);
    }
    assert_eq!(BUFFERS.load(Relaxed), pending, "every buffer registered was landed and dropped");
    for &h in &r.handles {
        assert_eq!(open(h), None, "handle {h:#x} released");
        assert_eq!(buffers_of(h), 0);
    }
    with_mips(|m| {
        for &h in &r.handles {
            let (index, generation) = parts(h).expect("a handle's shape");
            let slot = &m.slots[index as usize];
            assert!(slot.generation != generation, "handle {h:#x}: its index moved on at its release");
        }
    });
}

/// One of eight threads that each register, land and complete their own reads; every eighth handle is released before its last request lands.
fn own_reads(thread: u64, textures: u64) -> (Vec<u64>, u64) {
    let mut rng = 0xA076_1D64_78BD_642Fu64 ^ (thread + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let (mut handles, mut early) = (Vec::new(), 0);
    for n in 0..textures {
        let lens: Vec<u64> = (0..1 + next(&mut rng) % 3).map(|_| 1 + next(&mut rng) % (24 << 10)).collect();
        let total: u64 = lens.iter().sum::<u64>() * 2;
        let in_place = n % 2 == 1;
        let (kind, first) = if in_place { (Kind::InPlace, 3) } else { (Kind::Whole, 0) };
        let handle = hand_out(&range(kind, first, total, thread << 32 | n));
        let mut requests = Vec::new();
        let register = |lens: &[u64], requests: &mut Vec<Destination>| {
            let mut offset = 0;
            for &len in lens {
                let at = read_into(handle, offset, len) as usize;
                for from in (0..len).step_by(4096) {
                    requests.push(destination(at + from as usize, 4096.min(len - from) as usize));
                }
                offset += len;
            }
        };
        register(&lens, &mut requests);
        if n % 4 == 0 {
            issued(handle);
        }
        if in_place {
            if n % 4 != 0 {
                issued(handle);
            }
            set_levels(handle, 2);
            register(&lens, &mut requests);
        }
        for i in (1..requests.len()).rev() {
            requests.swap(i, next(&mut rng) as usize % (i + 1));
        }
        let last = requests.pop().expect("a request");
        for d in requests {
            write(&d);
            landed(d, true);
        }
        if n % 8 == 7 {
            release(handle);
            early += 1;
            write(&last);
            landed(last, true);
        } else {
            write(&last);
            landed(last, true);
            if n % 4 != 0 || in_place {
                issued(handle);
            }
            assert!(!reads_pending(handle));
            assert_eq!(open(handle), Some((0, 0)), "handle {handle:#x}: complete once issued and landed");
            release(handle);
        }
        handles.push(handle);
    }
    flush();
    (handles, early)
}

#[test]
fn eight_threads_register_land_and_complete_their_own_reads() {
    let _serial = serial();
    let before = wrong();
    let pending = BUFFERS.load(Relaxed);
    let (handles, early) = within(Duration::from_secs(120), || {
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..8).map(|t| s.spawn(move || own_reads(t, 400))).collect();
            threads.into_iter().fold((Vec::new(), 0), |(mut all, early), t| {
                let (handles, e) = t.join().expect("a thread finished");
                all.extend(handles);
                (all, early + e)
            })
        })
    });
    assert_eq!(handles.len(), 8 * 400);
    let after = wrong();
    assert_eq!(after[UNLANDED] - before[UNLANDED], early, "only the handles released early had reads to land");
    for kind in [UNKNOWN, STALE, OUTSIDE, NO_CHANGE, OTHER_KIND] {
        assert_eq!(after[kind] - before[kind], 0, "premise {}", PREMISE_NAMES[kind]);
    }
    assert_eq!(BUFFERS.load(Relaxed), pending, "every buffer registered was landed and dropped");
    assert_eq!(with_buffers(|b| b.values().filter(|b| handles.contains(&b.handle)).count()), 0);
    let mut unique = handles.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), handles.len(), "a handle's index comes back at a new generation: no value twice");
    assert!(handles.iter().all(|&h| open(h).is_none()), "every handle released");
}

#[test]
fn landed_pieces_join_and_bytes_brought_twice_count_once() {
    let mut landed = BTreeMap::new();
    assert_eq!(cover(&mut landed, 10, 20), (10, false));
    assert_eq!(cover(&mut landed, 30, 40), (10, false));
    assert_eq!(cover(&mut landed, 20, 30), (10, false));
    assert_eq!(landed.into_iter().collect::<Vec<_>>(), [(10, 40)]);
    let mut landed = BTreeMap::new();
    cover(&mut landed, 0, 16);
    assert_eq!(cover(&mut landed, 8, 24), (8, true));
    assert_eq!(cover(&mut landed, 0, 24), (0, true));
}

#[test]
fn a_released_handle_is_stale_and_its_index_moves_to_a_new_generation() {
    let _serial = serial();
    let h = hand_out(&range(Kind::Whole, 0, 4096, 1));
    issued(h);
    assert_eq!(open(h), Some((0, 0)));
    release(h);
    let before = wrong();
    assert!(!reads_pending(h));
    assert!(wants_reads(h));
    release(h);
    let after = wrong();
    assert_eq!(after[STALE] - before[STALE], 2, "every use after the release is said stale");
    let (index, generation) = parts(h).expect("a handle's shape");
    with_mips(|m| {
        let slot = &m.slots[index as usize];
        assert!(slot.record.is_none());
        assert_eq!(slot.generation, generation.wrapping_add(1).max(1));
        assert!(m.free.contains(&index));
    });
    let before = wrong();
    assert!(!reads_pending(HANDLE | u64::from(index)), "generation 0 names no record");
    assert!(!reads_pending(0x1234), "not of a handle's shape");
    assert_eq!(wrong()[UNKNOWN] - before[UNKNOWN], 2);
}

#[test]
fn a_read_gets_zeroed_memory_and_completes_its_change_when_its_bytes_land() {
    let _serial = serial();
    let pending = BUFFERS.load(Relaxed);
    let h = hand_out(&range(Kind::Whole, 0, 3 << 16, 2));
    let at = read_into(h, 0, 3 << 16) as usize;
    // SAFETY: the buffer's memory, live until its bytes land.
    assert!(unsafe { std::slice::from_raw_parts(at as *const u8, 3 << 16) }.iter().all(|&b| b == 0));
    issued(h);
    assert_eq!(open(h), Some((1, 1)));
    let pieces: Vec<Destination> = (0..3).map(|i| destination(at + (i << 16), 1 << 16)).collect();
    assert!(pieces.iter().all(|d| matches!(d, Destination::Buffer(_))));
    let mut pieces = pieces.into_iter();
    for d in pieces.by_ref().take(2) {
        write(&d);
        landed(d, true);
        assert!(reads_pending(h), "a byte still to land");
    }
    let last = pieces.next().expect("the third piece");
    write(&last);
    landed(last, true);
    assert!(!reads_pending(h));
    assert_eq!(open(h), Some((0, 0)), "issued and landed: complete");
    assert_eq!(BUFFERS.load(Relaxed), pending);
    release(h);
}

#[test]
fn a_buffer_of_a_released_handle_is_dropped_when_its_bytes_land() {
    let _serial = serial();
    let pending = BUFFERS.load(Relaxed);
    let h = hand_out(&range(Kind::Whole, 0, 8192, 3));
    let at = read_into(h, 0, 8192) as usize;
    let d = destination(at, 8192);
    let before = wrong();
    release(h);
    assert_eq!(wrong()[UNLANDED] - before[UNLANDED], 1, "released with a read still to land");
    assert_eq!(buffers_of(h), 1, "kept until its bytes land");
    write(&d);
    landed(d, true);
    assert_eq!(buffers_of(h), 0);
    assert_eq!(BUFFERS.load(Relaxed), pending);
}

#[test]
fn a_request_past_a_buffer_is_refused_and_title_memory_is_the_titles() {
    let _serial = serial();
    let h = hand_out(&range(Kind::Whole, 0, 4096, 4));
    let at = read_into(h, 0, 4096) as usize;
    let before = wrong();
    assert!(matches!(destination(at + 2048, 4096), Destination::Refused));
    assert!(matches!(destination(at - 16, 32), Destination::Refused));
    assert_eq!(wrong()[OUTSIDE] - before[OUTSIDE], 2);
    let title = vec![0u8; 64];
    assert!(matches!(destination(title.as_ptr() as usize, 64), Destination::Title));
    let d = destination(at, 4096);
    write(&d);
    landed(d, true);
    issued(h);
    assert_eq!(open(h), Some((0, 0)));
    release(h);
}

#[test]
fn what_the_handles_lock_lets_go_is_dropped_after_it() {
    let _serial = serial();
    static FREE_AT_DROP: AtomicU64 = AtomicU64::new(0);
    struct Probe;
    impl Drop for Probe {
        fn drop(&mut self) {
            FREE_AT_DROP.store(if MIPS.try_lock().is_ok() { 1 } else { 2 }, SeqCst);
        }
    }
    with_mips(|m| m.store.gone.push(Box::new(Probe)));
    assert_eq!(FREE_AT_DROP.load(SeqCst), 1, "dropped, with the handles' lock free");
    assert!(with_mips(|m| m.store.gone.is_empty()));
}

#[test]
fn a_request_lands_while_the_handles_lock_is_held() {
    let _serial = serial();
    let h = hand_out(&range(Kind::Whole, 0, 8192, 5));
    let at = read_into(h, 0, 8192) as usize;
    let (held_tx, held_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        with_mips(|_| {
            held_tx.send(()).expect("the test waits");
            let _ = go_rx.recv_timeout(Duration::from_secs(30));
        })
    });
    held_rx.recv().expect("the holder has the lock");
    let into_buffer = within(Duration::from_secs(10), move || {
        let d = destination(at, 4096);
        let into_buffer = matches!(d, Destination::Buffer(_));
        write(&d);
        landed(d, true);
        into_buffer
    });
    go_tx.send(()).expect("the holder waits");
    holder.join().expect("the holder let go");
    assert!(into_buffer);
    assert_eq!(open(h), Some((1, 1)), "half its bytes landed");
    let d = destination(at + 4096, 4096);
    write(&d);
    landed(d, true);
    issued(h);
    assert_eq!(open(h), Some((0, 0)));
    release(h);
}

/// Prints each site's acquisitions of a run: by the thread's kind and the site.
fn report(name: &str, r: &Run) {
    println!("{name}: {} handles, {} requests in {:.1} ms", r.handles.len(), r.requests, r.wall.as_secs_f64() * 1e3);
    println!("  {:<10} {:<34} {:>9} {:>11} {:>11} {:>10} {:>10}", "thread", "site", "count", "wait ms", "hold ms", "mean us", "max us");
    let mut worker_wait = 0;
    for ((kind, file, line), h) in &r.sites {
        let site = format!("{}:{line}", file.rsplit('/').next().unwrap_or(file));
        let mean = h.hold as f64 / h.count.max(1) as f64 / 1e3;
        let (wait, hold, max) = (h.wait as f64 / 1e6, h.hold as f64 / 1e6, h.max as f64 / 1e3);
        println!("  {kind:<10} {site:<34} {:>9} {wait:>11.2} {hold:>11.2} {mean:>10.2} {max:>10.1}", h.count);
        if kind == "dstorage" {
            worker_wait += h.wait;
        }
    }
    println!("  storage workers waited {:.2} ms in all for the module's locks", worker_wait as f64 / 1e6);
}

/// The contention microbench: `cargo test -p larp-gpu --lib --release -- --ignored --nocapture mips::lock_tests::contention`.
#[test]
#[ignore]
fn contention() {
    let _serial = serial();
    let load = Load { textures: 3000, sizes: (64 << 10, 2 << 20), chunk: 64 << 10, window: 64 };
    for round in 0..3 {
        let r = within(Duration::from_secs(600), move || run(&load, 8, 2));
        report(&format!("round {round}"), &r);
    }
}
