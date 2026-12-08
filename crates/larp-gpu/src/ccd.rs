//! The layer's background workers on a host split between CCDs.
//!
//! On native Linux, the HLE's thread placement (`larp_hle::modules::placement`)
//! may split a host whose process spans two or more L3 cache domains (CCDs):
//! the title's threads and the layer's frame threads on one, the layer's
//! background workers on the others. It decides once, before any title code
//! runs, and gives this module the background's processors and the
//! process's ([`set_split`]). The pipeline compilers, the refresh workers
//! and the storage workers pin themselves as each starts
//! ([`pin_worker_thread_to_background_ccd`]); the pipeline compilers take
//! the whole process again while the title is held at its menu, where it
//! has little to do ([`pin_worker_thread`]). The refresh workers' jobs are
//! waited on by the thread that hands them out: they leave the title's CCD
//! to the title, not the frame.
//!
//! A Linux thread starts with its creator's mask, so a worker started by a
//! title thread would otherwise run on the title's CCD. A worker that started
//! before the split was decided, or a host that is not split, or Windows,
//! pins nothing.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

/// The background workers' processors; 0 while the host is not split.
static BACKGROUND: AtomicU64 = AtomicU64::new(0);

/// The process's processors, where the host is split.
static PROCESS: AtomicU64 = AtomicU64::new(0);

/// Pins made so far, and pins the host refused.
static PINS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Splits the host: `background`'s processors for the background workers,
/// of `process`'s, the process's (one bit for each of processors 0 to 63).
/// Called once by the thread placement on a split host.
pub fn set_split(background: u64, process: u64) {
    PROCESS.store(process, Relaxed);
    BACKGROUND.store(background, Release);
}

/// The background workers' processors and the process's, where the host is
/// split.
pub fn split_processors() -> Option<(u64, u64)> {
    let background = BACKGROUND.load(Acquire);
    (background != 0).then(|| (background, PROCESS.load(Relaxed)))
}

/// Processors a background pool runs on, as (in steady state, while the
/// title is held at its menu): the split's where the host is split,
/// otherwise `available`, the calling thread's, for both. (A pool sized from
/// its creator's processors would count the title's CCD where a title thread
/// starts it.)
pub fn worker_processors(available: usize) -> (usize, usize) {
    processors_of(split_processors(), available)
}

fn processors_of(split: Option<(u64, u64)>, available: usize) -> (usize, usize) {
    match split {
        Some((background, process)) => (
            background.count_ones() as usize,
            process.count_ones() as usize,
        ),
        None => (available, available),
    }
}

/// Pins the calling thread, a background worker, to the background's
/// processors. Returns whether it did: false where the host is not split,
/// on Windows, or where the host refused (said once).
pub fn pin_worker_thread_to_background_ccd() -> bool {
    pin_worker_thread(false)
}

/// Pins the calling thread, a background worker, to the whole process's
/// processors (`whole`) or to the background's ([`pin_worker_thread_to_background_ccd`]).
pub fn pin_worker_thread(whole: bool) -> bool {
    let Some((background, process)) = split_processors() else {
        return false;
    };
    pin_counted(if whole { process } else { background })
}

/// Pins the calling thread to `mask`, counting the pin or the refusal.
fn pin_counted(mask: u64) -> bool {
    match pin_current(mask) {
        Ok(()) => {
            PINS[0].fetch_add(1, Relaxed);
            true
        }
        Err(error) => {
            if PINS[1].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    %error,
                    mask = format_args!("{mask:#x}"),
                    "thread placement: the host refused to pin a background worker; it runs where its \
                     creator does"
                );
            }
            false
        }
    }
}

/// Pins made so far and pins the host refused.
pub fn background_pins() -> (u64, u64) {
    (PINS[0].load(Relaxed), PINS[1].load(Relaxed))
}

/// Confines the calling thread to `mask`'s processors (`sched_setaffinity`).
#[cfg(target_os = "linux")]
fn pin_current(mask: u64) -> std::io::Result<()> {
    // SAFETY: `cpu_set_t` is plain data; zeroed is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for cpu in (0..64).filter(|cpu| mask >> cpu & 1 == 1) {
        // SAFETY: `cpu` is below 64, inside `CPU_SETSIZE`.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    // SAFETY: `set` is a valid `cpu_set_t` of the size given; 0 is the calling thread.
    if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn pin_current(_mask: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// The calling thread's processors (`sched_getaffinity`), 0 to 63.
    fn current() -> u64 {
        // SAFETY: `cpu_set_t` is plain data; zeroed is the empty set.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `set` is a valid `cpu_set_t` of the size given.
        assert_eq!(
            unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) },
            0
        );
        // SAFETY: every index is below 64, inside `CPU_SETSIZE`.
        (0..64)
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .fold(0, |all, cpu| all | 1 << cpu)
    }

    /// The lowest and the highest of the calling thread's processors.
    fn ends() -> (u64, u64) {
        let allowed = current();
        assert_ne!(allowed, 0, "the test runs on some processor");
        (
            allowed & allowed.wrapping_neg(),
            1 << (63 - allowed.leading_zeros()),
        )
    }

    #[test]
    fn pinning_confines_the_calling_thread_to_the_mask() {
        // (On a thread of its own: the test harness's thread keeps its mask.)
        std::thread::spawn(|| {
            let (lowest, _) = ends();
            assert!(pin_counted(lowest), "a processor the thread may run on");
            assert_eq!(current(), lowest);
        })
        .join()
        .expect("the pinning thread");
    }

    #[test]
    fn a_worker_started_by_a_narrower_thread_takes_a_mask_of_its_own() {
        // A title thread bound to one CCD starts a worker: the worker starts
        // with the title's mask (Linux) and pins itself elsewhere.
        std::thread::spawn(|| {
            let all = current();
            let (lowest, highest) = ends();
            pin_current(lowest).expect("a processor the thread may run on");
            std::thread::spawn(move || {
                assert_eq!(
                    current(),
                    lowest,
                    "a Linux thread starts with its creator's mask"
                );
                assert!(pin_counted(highest));
                assert_eq!(current(), highest);
                assert!(pin_counted(all), "and may widen it again");
                assert_eq!(current(), all);
            })
            .join()
            .expect("the worker");
        })
        .join()
        .expect("the title thread");
    }

    #[test]
    fn pinning_to_no_usable_processor_is_refused_and_keeps_the_mask() {
        std::thread::spawn(|| {
            let before = current();
            assert!(!pin_counted(0), "an empty mask is refused");
            assert_eq!(current(), before);
        })
        .join()
        .expect("the pinning thread");
    }

    #[test]
    fn an_unsplit_host_pins_nothing() {
        assert_eq!(split_processors(), None);
        assert!(!pin_worker_thread_to_background_ccd());
        assert!(!pin_worker_thread(true));
    }

    #[test]
    fn pools_on_a_split_host_count_the_split_not_their_creator() {
        let (ccd0, ccd1) = (0x3_f03f, 0xfc_0fc0);
        assert_eq!(processors_of(Some((ccd1, ccd0 | ccd1)), 12), (12, 24));
        assert_eq!(processors_of(None, 24), (24, 24));
        assert_eq!(processors_of(None, 12), (12, 12));
    }
}
