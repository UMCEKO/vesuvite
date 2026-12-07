//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it);
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`larp-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.

mod after;
pub mod callhook;
mod console_insn;
#[cfg(windows)]
mod crash;
mod detour;
mod hooks;
#[cfg(target_os = "linux")]
pub mod linux;
pub mod prepare;
pub mod ps5_rumble;
mod relocate;
mod replay;
pub mod resolve;
#[cfg(windows)]
mod stacks;
#[cfg(windows)]
mod threads;
mod thunks;
#[cfg(windows)]
mod tls;
#[cfg(all(windows, feature = "diagnostics"))]
mod tls_watch;
pub mod vehicle_notch;
#[cfg(windows)]
mod windows;

pub use after::call_after;
#[cfg(windows)]
pub use crash::{
    locate, log_crash, log_crashes_to, note_title_output, report_crashes, report_unhandled,
};
pub use detour::{DetourError, call_site, call_stub, detour, near_data, patch, replace};
pub use hooks::{watchdog_heartbeat, watchdog_quit_flag};
#[cfg(target_os = "linux")]
pub use linux::teb::title_tls_index;
#[cfg(target_os = "linux")]
pub use linux::threads::{disable_thread_calls, dump_stacks, dump_stacks_on_schedule};
#[cfg(target_os = "linux")]
pub use linux::{
    BindReport, LoadedImage, MissingImport, SlotError, WithTitleDlls, load, load_title_dll,
    load_title_dlls, locate, log_crash, log_crashes_to, note_title_output, report_crashes,
    report_unhandled,
};
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use relocate::{MoveError, Moved, function_ends, move_data};
pub use replay::{
    MAX_ADDED, detour_found, replay_bytes, replay_dirty, replay_for, replay_install, replayed,
};
pub use resolve::{ImportResolver, Provenance, Resolution};
#[cfg(windows)]
pub use stacks::{dump_stacks, dump_stacks_on_schedule};
#[cfg(windows)]
pub use threads::disable_thread_calls;
pub use thunks::UnimplementedPolicy;
#[cfg(windows)]
pub use tls::title_tls_index;
#[cfg(all(windows, feature = "diagnostics"))]
pub use tls_watch::{TlsWatchCounts, tls_watch_counts};
#[cfg(windows)]
pub use windows::{
    BindReport, LoadedImage, MissingImport, SlotError, WithTitleDlls, load, load_title_dll,
    load_title_dlls,
};

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct TlsWatchCounts {
    pub threads_armed: u32,
    pub threads_not_set: u32,
    pub threads_not_firing: u32,
    pub hits: u64,
    pub small_hits: u64,
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub fn tls_watch_counts() -> TlsWatchCounts {
    TlsWatchCounts::default()
}

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
