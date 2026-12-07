#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// The submit thread

/// The submission whose lists are being prepared, and how many so far.
pub(super) static IN_SUBMISSION: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// At the submission of `list` (its steps, `crate::host`): its watched
/// executions get their submission and frame, their constants' bytes now.
#[cfg(windows)]
pub(crate) fn submitted(list: &HostList) {
    submitted_list_id(list.id());
}

#[cfg(target_os = "linux")]
pub(crate) fn submitted(list_id: u64) {
    submitted_list_id(list_id);
}

#[cfg(target_os = "linux")]
pub(crate) fn clear(list_id: u64, resource: usize, what: impl FnOnce() -> String) {
    if config().is_none() {
        return;
    }
    let mut exec = Exec {
        id: NEXT.fetch_add(1, Relaxed),
        program: format!("clear:{resource:#x}"),
        what: what(),
        list: list_id,
        pos: 0,
        record_frame: crate::queue::presented() + 1,
        toggle: TOGGLE.load(Relaxed),
        submission: 0,
        in_submission: 0,
        frame: 0,
        full: true,
        copies: Vec::new(),
        consts: Vec::new(),
    };
    let mut pending = lock(&PENDING);
    let execs = pending.get_or_insert_with(HashMap::new).entry(list_id).or_default();
    exec.pos = execs.len() as u32;
    execs.push(exec);
}

pub(super) fn submitted_list_id(list_id: u64) {
    if !on() {
        return;
    }
    let ordinal = crate::host::started();
    let in_submission = {
        let mut s = lock(&IN_SUBMISSION);
        if s.0 != ordinal {
            *s = (ordinal, 0);
        }
        s.1 += 1;
        s.1 - 1
    };
    let Some(mut execs) = lock(&PENDING).as_mut().and_then(|p| p.remove(&list_id)) else {
        return;
    };
    let frame = crate::queue::presented() + 1;
    let folder = session_folder();
    for e in &mut execs {
        e.submission = ordinal;
        e.in_submission = in_submission;
        e.frame = frame;
        for k in &mut e.consts {
            let mut now = vec![0u8; k.size as usize];
            k.submit = crate::host::read_title(k.address as *const u8, &mut now).then_some(now);
        }
        // A toggle's execution after its session ended goes with the ring's.
        e.toggle &= folder.is_some();
    }
    if let Some(folder) = &folder {
        with_alloc(|a| {
            let mut set = |dest: &Dest| {
                if let Dest::Pool { chunk, offset, .. } = *dest
                    && let Some(entry) = a.chunks.get_mut(chunk).and_then(|ch| ch.entries.iter_mut().find(|e| e.offset == offset))
                {
                    entry.ordinal = Some(ordinal);
                    entry.path = Some(folder.join(format!("f{frame}-{}", entry.tail)));
                }
            };
            for e in &execs {
                for t in &e.copies {
                    if let Outcome::Copied(d) = &t.outcome {
                        set(d);
                    }
                }
                for k in &e.consts {
                    if let Ok(d) = &k.card {
                        set(d);
                    }
                }
            }
        });
    }
    let keep = RING_FRAMES;
    let mut frames = lock(&FRAMES);
    for e in execs {
        let into = if e.toggle { &mut frames.toggle } else { &mut frames.ring };
        let f = frame_in(into, frame);
        if e.full {
            f.execs.push(e);
        } else {
            match f.counted.iter_mut().find(|c| c.0 == e.program) {
                Some(c) => {
                    c.1 += 1;
                    c.3 = ordinal;
                }
                None => f.counted.push((e.program, 1, ordinal, ordinal)),
            }
        }
    }
    while frames.ring.len() > keep + 1 {
        frames.ring.pop_front();
    }
}

/// The title's frame heaps flipped (`crate::heapfeed::flipped`).
pub(crate) fn flip() {
    if !on() {
        return;
    }
    let ordinal = crate::host::started();
    let frame = crate::queue::presented() + 1;
    let mut frames = lock(&FRAMES);
    let into = if TOGGLE.load(Relaxed) { &mut frames.toggle } else { &mut frames.ring };
    frame_in(into, frame).flips.push(ordinal);
}
