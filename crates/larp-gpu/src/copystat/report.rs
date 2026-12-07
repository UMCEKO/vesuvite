#[allow(unused_imports)]
use super::*;

/// Logs the counters per frame, and the ranges that took most bytes. The
/// counters run from line to line, so they are divided by the frames
/// presented since the last line, not by `frames` (the frames of the last
/// second or more: a 4 s frame after an unlogged 4 s frame showed two
/// frames' counts as one's).
pub(crate) fn log(frames: f64) {
    let counted = COUNT[C::Frames as usize].swap(0, Relaxed);
    let frames = if counted > 0 { counted as f64 } else { frames };
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let faults = page_faults();
    let faults = faults - FAULTS.swap(faults, Relaxed).min(faults);
    let c: Vec<f64> = COUNT
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    let mb = |v: f64| v / 1e6;
    let ms = |v: f64| v / 1e3;
    tracing::debug!(
        "copies per frame: {:.1} submissions; {:.0} title copies {:.1} MB; {:.0} refreshes {:.1} MB, \
         {:.0} skipped {:.1} MB; {:.0} runs {:.1} ms; {:.0} queries {:.2} ms, moves {:.2} ms, \
         {:.2} MB unmapped; {:.0} page faults; {:.0} watches {:.2} ms, {:.1} MB checked, {:.1} MB \
         unchanged; {:.1} fallbacks; {:.0} guard faults",
        c[C::Submissions as usize],
        c[C::Copies as usize],
        mb(c[C::CopyBytes as usize]),
        c[C::Refreshes as usize],
        mb(c[C::RefreshBytes as usize]),
        c[C::Skipped as usize],
        mb(c[C::SkippedBytes as usize]),
        c[C::Runs as usize],
        ms(c[C::RunUs as usize]),
        c[C::Queries as usize],
        ms(c[C::QueryUs as usize]),
        ms(c[C::MoveUs as usize]),
        mb(c[C::Unmapped as usize]),
        faults as f64 / frames,
        c[C::Watches as usize],
        ms(c[C::WatchUs as usize]),
        mb(c[C::Checked as usize]),
        mb(c[C::Unchanged as usize]),
        c[C::Fallbacks as usize],
        c[C::GuardFaults as usize],
    );
    tracing::debug!(
        "recording per frame ({frames:.0} frames): {:.0} list calls {:.1} ms (all recording \
         threads); {:.1} ms waiting for pipelines; dynamic slots: {:.0} runs asked, {:.0} \
         refused, {:.1} ms searching; notes {:.1} ms; shader-written ranges: {:.0} steps in \
         {:.1} submissions, snapshots {:.1} ms, {:.1} MB compared back; sparse reads {:.1} ms; \
         guards {:.1} ms; {:.1} MB copied whole (memory not watched); {:.1} frame waits \
         sleeping {:.1} ms (all threads); ranges of shaders that cannot store to buffers: \
         {:.0} steps {:.1} MB left out",
        c[C::RecordCalls as usize],
        c[C::RecordNs as usize] / 1e6,
        ms(c[C::PipelineWaitUs as usize]),
        c[C::DynamicAsked as usize],
        c[C::DynamicRefused as usize],
        c[C::DynamicNs as usize] / 1e6,
        c[C::NoteNs as usize] / 1e6,
        c[C::GpuWrites as usize],
        c[C::BackSubmissions as usize],
        ms(c[C::SnapshotUs as usize]),
        mb(c[C::BackCompared as usize]),
        ms(c[C::SparseUs as usize]),
        ms(c[C::GuardUs as usize]),
        mb(c[C::WholeBytes as usize]),
        c[C::PaceWaits as usize],
        ms(c[C::PaceUs as usize]),
        c[C::GpuWritesLeftOut as usize],
        mb(c[C::GpuWritesLeftOutBytes as usize]),
    );
    let [aliased, mapped, many] = [0, 1, 2].map(|n| crate::watch::ALIASES[n].load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "other views of guarded blocks, since the start: {aliased} blocks guarded with other views of their bytes, \
         {mapped} noted written because a view of their bytes was mapped, {many} pages of more than {} views guarded at \
         one address",
        crate::watch::MANY_VIEWS
    );
    // Where the wall clock of a frame goes: the phases of a frame, the
    // processor time of the whole process, and what each submitting and
    // recording thread did.
    static CPU: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let (user, kernel) = process_times();
    let (user, kernel) = {
        let mut last = CPU.lock().unwrap_or_else(|e| e.into_inner());
        let spent = (user.saturating_sub(last.0), kernel.saturating_sub(last.1));
        *last = (user, kernel);
        (spent.0 as f64 / 1e3 / frames, spent.1 as f64 / 1e3 / frames)
    };
    tracing::debug!(
        "frame account per frame: after a present {:.1} ms until the first list call and {:.1} ms \
         until the first submission; {:.1} ms from the last submission to the present call; \
         lists reset in {:.1} ms; the process ran {user:.0} ms user + {kernel:.0} ms kernel on \
         all threads; what shaders wrote: {:.1} ms finding {:.0} pieces that differ, {:.1} ms \
         putting them back; {:.1} held \
         submissions run at the present with their waits not met; waits for memory values: \
         {:.0} looks {:.1} ms; {:.0} host lists made {:.1} ms, {:.0} dropped at their landing as not run by their \
         submission and {:.0} as over the idle pool's bounds; {:.0} parts of held submissions \
         ran alone that the next part could have run with",
        ms(c[C::UntilRecordUs as usize]),
        ms(c[C::UntilSubmitUs as usize]),
        ms(c[C::TailUs as usize]),
        c[C::ResetNs as usize] / 1e6,
        ms(c[C::BackScanUs as usize]),
        c[C::BackDiffer as usize],
        ms(c[C::BackSyncUs as usize]),
        c[C::Forced as usize],
        c[C::WaitChecks as usize],
        c[C::WaitCheckNs as usize] / 1e6,
        c[C::HostLists as usize],
        c[C::HostListNs as usize] / 1e6,
        c[C::HostListsNotRun as usize],
        c[C::HostListsOver as usize],
        c[C::PartsTogether as usize],
    );
    // What is copied whole, largest first: memory nobody tells us about.
    let whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut whole: Vec<_> = whole.into_iter().flatten().collect();
    whole.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    tracing::debug!(
        "  copied whole (memory not watched): {:.1} ms per frame in {} ranges; the largest follow",
        ms(c[C::WholeUs as usize]),
        whole.len()
    );
    for ((src, len), (n, us)) in whole.into_iter().take(6) {
        tracing::debug!(
            "  copied whole from {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame, {:.2} ms/frame",
            n as f64 / frames,
            (len as u64 * n) as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
    // The waiting for the card: many short waits or a few long ones, how
    // much of it is for submissions the title gets nothing back from, and
    // the longest one.
    let longest = std::mem::take(&mut *LONGEST.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  waiting for the card per frame: {:.1} submissions under 2 ms ({:.1} ms), {:.1} of 2-8 ms \
         ({:.1} ms), {:.1} of 8-32 ms ({:.1} ms), {:.1} longer ({:.1} ms); {:.1} submissions hand \
         nothing back to the title ({:.1} ms of the waiting); the longest since the last line: \
         {:.1} ms, {}",
        c[C::CardUnder2 as usize],
        ms(c[C::CardUnder2Us as usize]),
        c[C::Card2To8 as usize],
        ms(c[C::Card2To8Us as usize]),
        c[C::Card8To32 as usize],
        ms(c[C::Card8To32Us as usize]),
        c[C::CardOver32 as usize],
        ms(c[C::CardOver32Us as usize]),
        c[C::NothingBack as usize],
        ms(c[C::NothingBackUs as usize]),
        longest.0 as f64 / 1e3,
        longest.1
    );
    let by = WAITS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    by.sort_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
    for (what, (n, us)) in by.into_iter().take(12) {
        tracing::debug!(
            "  the card's time by what ran: {:.1} ms a frame in {:.1} submissions a frame: {}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            what.chars().take(700).collect::<String>()
        );
    }
    let by = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    by.sort_by_key(|&(_, (_, us, _))| std::cmp::Reverse(us));
    // All of them together, and by their first word: the forty lines below
    // are the heaviest only (100 of 226 ms waited in one run), and what the
    // commands do not account for is the layer's own lists (the card
    // copies' passes, preludes) and the waits themselves.
    if !by.is_empty() {
        let mut kinds: Vec<(String, u64, u64)> = Vec::new();
        for (what, (n, us, _)) in &by {
            let word = what.split(' ').next().unwrap_or("").to_owned();
            match kinds.iter_mut().find(|k| k.0 == word) {
                Some(k) => (k.1, k.2) = (k.1 + n, k.2 + us),
                None => kinds.push((word, *n, *us)),
            }
        }
        kinds.sort_by_key(|k| std::cmp::Reverse(k.2));
        let all: u64 = kinds.iter().map(|k| k.2).sum();
        let text: Vec<String> =
            kinds.iter().map(|(word, n, us)| format!("{word} {:.1} ms in {:.0}", *us as f64 / 1e3 / frames, *n as f64 / frames)).collect();
        tracing::debug!(
            "  the card's time by command (timing run), all {} kinds together: {:.1} ms a frame; by first word: {}",
            by.len(),
            all as f64 / 1e3 / frames,
            text.join(", ")
        );
    }
    if !by.is_empty() {
        crate::bvh::timing_line(&by, frames);
        let mem = std::mem::take(&mut *MEM_TIMED.lock().unwrap_or_else(|e| e.into_inner()));
        let part = |(n, us): (u64, u64)| format!("{:.1} ms in {:.0}", us as f64 / 1e3 / frames, n as f64 / frames);
        let words: Vec<String> = MEM_WORDS
            .iter()
            .zip(&mem[4..])
            .map(|(w, &v)| format!("{w} {}", part(v)))
            .collect();
        tracing::debug!(
            "  the card's time by where commands' buffers live (timing run): reading host copies in the PC's memory {}, \
             the rest {}; binding anything in the PC's memory that they read on every access (a copy, our directory of \
             title memory by address or our stride table there) {}, binding none {}; by what \
             they read (a command counts under each): {} (pcw: windows in the PC's memory, pcb: title buffers' copies \
             there, mapped: windows mapped in the card's memory, card: copies in the card's \
             memory, up: constant buffers filled in scratch memory, dir-pc/dir-card: our directory of title memory by \
             address, read before every access by address, faults-pc: our fault notes, written only where an access \
             finds no copy, strides-pc: our element strides by heap slot, read before every access through a view \
             picked from the heap; views picked from the heap by index are not looked at)",
            part(mem[0]),
            part(mem[1]),
            part(mem[2]),
            part(mem[3]),
            words.join(", ")
        );
    }
    // The slowest programs' bindings, noted by their commands since the
    // last report; and those whose commands note them until the next.
    let wanted: Vec<String> = by.iter().take(WHERE_COUNT).map(|(what, _)| what.clone()).collect();
    let seen = WHERE_SEEN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    for (rank, (what, (n, us, _))) in by.iter().take(WHERE_COUNT).enumerate() {
        if let Some((text, noted)) = seen.get(what) {
            tracing::debug!(
                "  where the slowest programs' memory is (timing run) #{}: {what}: {:.2} ms a frame in {:.1} commands \
                 a frame ({noted} noted since the last report; the last one): {text}",
                rank + 1,
                *us as f64 / 1e3 / frames,
                *n as f64 / frames,
            );
        }
    }
    *WHERE_WANTED.lock().unwrap_or_else(|e| e.into_inner()) = wanted;
    for (what, (n, us, longest)) in by.into_iter().take(40) {
        tracing::debug!(
            "  the card's time by command (timing run): {:.2} ms a frame in {:.1} commands a frame, the longest {:.2} ms: {what}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            longest as f64 / 1e3
        );
    }
    tracing::debug!(
        "  waits for every earlier shader write, per frame: {:.0} for the title's barrier groups, {:.0} \
         for its barriers on buffers; {:.0} indirect commands bounded (a dispatch of ours between two \
         such waits each)",
        c[C::WaitsForGroups as usize],
        c[C::WaitsForBuffers as usize],
        c[C::IndirectBounded as usize],
    );
    if c[C::TimedGroups as usize] > 0.0 {
        tracing::debug!(
            "  the timing run's waits past the timed commands, per frame: {:.1} lists waited for on their own; {:.1} ms \
             in the first list of each submission (with the card copies' list sent ahead of it), {:.1} ms in the others \
             (submission and wake-up, each list's start); {:.0} commands past a list's {} timestamps, not timed",
            c[C::TimedGroups as usize],
            ms(c[C::TimedOutsideFirstUs as usize]),
            ms(c[C::TimedOutsideUs as usize]),
            c[C::UntimedCommands as usize],
            crate::host::STAMPS
        );
    }
    crate::draw::window_report(frames);
    crate::barriers::stats::report(frames);
    #[cfg(windows)]
    crate::passes::report(frames);
    crate::rootsize::report(frames);
    crate::pipeline::blobs_report();
    crate::pipeline::live_quads_report();
    crate::draw::input_report(frames);
    crate::shadow::kept_report(frames);
    crate::heapfeed::report(frames);
    crate::pipeline::lane_reads_report();
    crate::pipeline::lds_meetings_report();
    crate::shader_replace::report();
    crate::writers::report();
    crate::vmcalls::report(frames);
    crate::pieces::report(frames);
    crate::bvh::report(frames);
    crate::dlss::report(frames);
    crate::sharpen::report(frames);
    crate::dlssfg::report(frames);
    crate::slfg::line(frames);
    crate::rt::report(frames);
    crate::loopreport::report();
    crate::query::report(frames);
    crate::texevents::report(frames);
    crate::formatviews::report(frames);
    crate::halves::report(frames);
    crate::copyback::report(frames);
    // What is compared after submissions, largest first, and how much of
    // it shaders had written.
    let compared = COMPARED.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut compared: Vec<_> = compared.into_iter().flatten().collect();
    compared.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    tracing::debug!("  compared after submissions: {} ranges; the largest follow", compared.len());
    for ((src, len), (n, written)) in compared.into_iter().take(8) {
        tracing::debug!(
            "  compared {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame, {:.3} MB/frame of it written back",
            n as f64 / frames,
            (len as u64 * n) as f64 / 1e6 / frames,
            written as f64 / 1e6 / frames
        );
    }
    let mut submitters = std::mem::take(&mut *SUBMITTERS.lock().unwrap_or_else(|e| e.into_inner()));
    submitters.sort_by_key(|s| std::cmp::Reverse(s.1.submissions));
    for &(id, s) in submitters.iter().take(4) {
        let per = |v: u64| v as f64 / 1e3 / frames;
        tracing::debug!(
            "  thread {id} submitted {:.1}x/frame: between its submissions {:.1} ms (running \
             {:.1} ms user + {:.1} ms kernel; {:.1} ms in list calls), in them {:.1} ms (running \
             {:.1} ms user + {:.1} ms kernel; {:.1} ms waiting for the submission lock itself, \
             {:.1} ms from holding it to the preparing: settles for flights in the air and the sweep)",
            s.submissions as f64 / frames,
            per(s.between),
            per(s.between_user),
            per(s.between_kernel),
            s.between_ours as f64 / 1e6 / frames,
            per(s.inside_wall),
            per(s.inside_user),
            per(s.inside_kernel),
            per(s.lock),
            per(s.before),
        );
    }
    let mut recorders = std::mem::take(&mut *RECORDERS.lock().unwrap_or_else(|e| e.into_inner()));
    recorders.sort_by_key(|r| std::cmp::Reverse(r.1));
    let busiest: Vec<String> = recorders
        .iter()
        .take(6)
        .map(|r| format!("thread {} {:.0} ms in {:.0} calls", r.0, r.1 as f64 / 1e6 / frames, r.2 as f64 / frames))
        .collect();
    tracing::debug!("  list calls by thread: {} threads; {}", recorders.len(), busiest.join(", "));
    log_threads(frames);
    log_memory();
    let ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut ranges: Vec<_> = ranges.into_iter().flatten().collect();
    // The same ranges by their time: what a refresh costs is mostly its
    // askings of the write watch and the guards, not its bytes.
    {
        let (n, us): (u64, u64) = ranges.iter().fold((0, 0), |a, &(_, (n, _, us, _))| (a.0 + n, a.1 + us));
        let mut by_time = ranges.clone();
        by_time.sort_by_key(|&(_, (_, _, us, _))| std::cmp::Reverse(us));
        let top: u64 = by_time.iter().take(10).map(|&(_, (_, _, us, _))| us).sum();
        tracing::debug!(
            "  refreshed ranges: {} distinct, {:.0} refreshes {:.1} ms a frame; the ten slowest {:.1} ms of it; \
             under 1 ms a refresh: {:.1} ms in {:.0}",
            by_time.len(),
            n as f64 / frames,
            us as f64 / 1e3 / frames,
            top as f64 / 1e3 / frames,
            by_time.iter().filter(|&&(_, (n, _, us, _))| us < 1000 * n.max(1)).map(|&(_, (_, _, us, _))| us).sum::<u64>() as f64
                / 1e3
                / frames,
            by_time.iter().filter(|&&(_, (n, _, us, _))| us < 1000 * n.max(1)).map(|&(_, (n, _, _, _))| n).sum::<u64>() as f64
                / frames,
        );
        for ((src, len), (n, bytes, us, _)) in by_time.into_iter().take(10) {
            tracing::debug!(
                "  slow refresh of {src:#x}+{len:#x}: {:.1}x/frame, {:.2} MB/frame asked, {:.2} ms/frame",
                n as f64 / frames,
                bytes as f64 / 1e6 / frames,
                us as f64 / 1e3 / frames
            );
        }
    }
    ranges.sort_by_key(|&(_, (_, bytes, _, _))| std::cmp::Reverse(bytes));
    for ((src, len), (n, bytes, us, _)) in ranges.into_iter().take(10) {
        #[cfg(windows)]
        let kind = {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(src as *const _, &mut info, size_of_val(&info)) };
            info.Type
        };
        #[cfg(target_os = "linux")]
        let kind = 0u32;
        tracing::debug!(
            "  copied from {src:#x}+{len:#x} (memory {kind:#x}): {:.1}x/frame, {:.2} MB/frame, {:.2} ms/frame",
            n as f64 / frames,
            bytes as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
    crate::regions::log(frames);
    crate::finals::report(frames);
    crate::shadow::padded_report(frames);
    crate::askwhy::report(frames);
}
