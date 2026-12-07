#[allow(unused_imports)]
use super::*;

/// The index's text for `frames`. `valid`: for the ring, whether a copy at
/// a stream position is still there; `dropped`: for the toggle, the frames
/// (at recording) whose copies were dropped.
pub(super) fn index_text(frames: &[Frame], kind: &str, why: &str, valid: Option<&dyn Fn(u64) -> bool>, dropped: &[u64]) -> String {
    use std::fmt::Write;
    let mut t = String::new();
    if !kind.is_empty() {
        let _ = writeln!(t, "# pass record: {kind}; {why}");
        let _ = writeln!(
            t,
            "# watched: {}",
            config().map_or(String::new(), |c| c
                .watch
                .iter()
                .map(|w| format!("{}{}", w.prefix, if w.textures { "" } else { ":c" }))
                .collect::<Vec<_>>()
                .join(" "))
        );
        let _ = writeln!(
            t,
            "# lines: frame <n> flips <ordinals> present <ordinal> host-present <ordinal>; exec <id> frame <n> submission \
             <ordinal> list-in-submission <k> list <id> pos <p> recorded-at-frame <n> program <stage:hash,...> what <command> \
             (a clear by the title: program clear:<title resource>, what its value); \
             copy (file <name>|same-as exec <id> place <place>|refused <why>) role in|out place <place> resource <title> \
             host <host texture> format <texture format> footprint <format> size <w>x<h>x<d> box <x>,<y>,<w>,<h> pitch <p> \
             rows <r> state <hex>; constants place <place> address <hex> bytes <kept> view <size> bind <file|-> submission \
             <file|-> card (<file>|- <why>); counted <program> <count> submissions <first>..<last>"
        );
        let _ = writeln!(
            t,
            "# files: a name that is no file of the folder is a line of packs.txt: <name> <file> <first byte> <bytes>, and \
             for a texture <box w> <box h> <footprint format> <pitch> <rows>"
        );
    }
    let name = |e: &Exec, d: &Dest, tail: String| -> String {
        let there = match (d, valid) {
            (Dest::Ring { pos, .. }, Some(v)) => v(*pos),
            // Recorded for continuous recording that ended before its list's
            // submission: never written.
            (Dest::Pool { .. }, Some(_)) => false,
            _ => true,
        };
        let dropped_here = dropped.contains(&e.record_frame);
        if dropped_here {
            "- dropped (the frame's copies were dropped)".to_owned()
        } else if there {
            format!("f{}-{tail}", e.frame)
        } else {
            "- lost (overwritten in the ring, or recorded for continuous recording that had ended)".to_owned()
        }
    };
    for f in frames {
        let flips: Vec<String> = f.flips.iter().map(u64::to_string).collect();
        let _ = writeln!(
            t,
            "frame {} flips {} present {} host-present {}",
            f.frame,
            if flips.is_empty() { "-".to_owned() } else { flips.join(",") },
            f.present.map_or("-".to_owned(), |o| o.to_string()),
            f.host_present.map_or("-".to_owned(), |o| o.to_string()),
        );
        let mut execs: Vec<&Exec> = f.execs.iter().collect();
        execs.sort_by_key(|e| (e.submission, e.in_submission, e.pos));
        for e in execs {
            let _ = writeln!(
                t,
                "exec {} frame {} submission {} list-in-submission {} list {} pos {} recorded-at-frame {} program {} what {}",
                e.id, e.frame, e.submission, e.in_submission, e.list, e.pos, e.record_frame, e.program, e.what
            );
            for c in &e.copies {
                let file = match &c.outcome {
                    Outcome::Copied(d) => {
                        let n = name(e, d, c.tail(e.id));
                        if n.starts_with('-') { n } else { format!("file {n}") }
                    }
                    Outcome::Same(x, p) => format!("same-as exec {x} place {p}"),
                    Outcome::Refused(why) => format!("refused {why}"),
                };
                let _ = writeln!(
                    t,
                    "  copy {file} role {} place {} resource {:#x} host {:#x} format {} footprint {} size {}x{}x{} box {},{},{},{} \
                     pitch {} rows {} state {:#x}",
                    c.role,
                    c.place,
                    c.resource,
                    c.host,
                    c.format,
                    c.footprint,
                    c.size[0],
                    c.size[1],
                    c.size[2],
                    c.boxed[0],
                    c.boxed[1],
                    c.boxed[2],
                    c.boxed[3],
                    c.pitch,
                    c.rows,
                    c.state,
                );
            }
            for (k, c) in e.consts.iter().enumerate() {
                let card = match &c.card {
                    Ok(d) => name(e, d, format!("e{}-c{k}-card.bin", e.id)),
                    Err(why) => format!("- {why}"),
                };
                let _ = writeln!(
                    t,
                    "  constants place {} address {:#x} bytes {} view {} bind {} submission {} card {card}",
                    c.place,
                    c.address,
                    c.size,
                    c.view,
                    if c.bind.is_empty() { "- (not readable)".to_owned() } else { format!("f{}-e{}-c{k}-bind.bin", e.frame, e.id) },
                    if c.submit.is_some() { format!("f{}-e{}-c{k}-submit.bin", e.frame, e.id) } else { "- (not readable)".to_owned() },
                );
            }
        }
        for (program, n, first, last) in &f.counted {
            let _ = writeln!(t, "counted {program} {n} submissions {first}..{last}");
        }
    }
    t
}

// ----------------------------------------------------------------------------
// The toggle

pub(super) struct Session {
    pub(super) folder: PathBuf,
    pub(super) first: u64,
}

pub(super) static SESSION: Mutex<Option<Session>> = Mutex::new(None);
pub(super) static SESSION_WRITTEN: AtomicU64 = AtomicU64::new(0);

pub(super) fn session_folder() -> Option<PathBuf> {
    lock(&SESSION).as_ref().map(|s| s.folder.clone())
}

pub(super) fn toggle_on(c: &Config, frame: u64) {
    let first = frame + 1;
    let folder = base().join(format!("record-toggle-{first}"));
    if let Err(e) = std::fs::create_dir_all(&folder) {
        tracing::warn!(error = %e, folder = %folder.display(), "pass recorder: no folder for continuous recording");
        return;
    }
    let made = with_alloc(|a| {
        let want = (c.pool / c.chunk).max(2) as usize;
        while a.chunks.len() < want {
            match make_readback_buffer(c.chunk) {
                Some(buffer) => a.chunks.push(Chunk { buffer, used: 0, busy: false, sealed: None, writing: false, entries: Vec::new() }),
                None => break,
            }
        }
        a.assets.clear();
        a.dropped.clear();
        a.dropped_now = false;
        a.chunks.len()
    });
    if made == 0 {
        tracing::warn!("pass recorder: no read-back buffers for continuous recording");
        return;
    }
    SESSION_WRITTEN.store(0, Relaxed);
    let header = index_text(&[], "continuous recording", &format!("from frame {first}"), None, &[]);
    send(Job::Write(folder.join("index.txt"), None, header.into_bytes()));
    *lock(&SESSION) = Some(Session { folder: folder.clone(), first });
    // Writer started before any chunk is sealed.
    let _ = writer();
    TOGGLE.store(true, Relaxed);
    tracing::debug!(
        "pass recorder: continuous recording on from frame {first} into {} ({made} read-back chunks of {} MiB)",
        folder.display(),
        c.chunk >> 20
    );
}

pub(super) fn toggle_off(frame: u64, why: &str) {
    TOGGLE.store(false, Relaxed);
    with_alloc(seal);
    // The frames left: closed as they are (their executions were recorded
    // before the toggle went off).
    close_toggle_frames(u64::MAX);
    let s = lock(&SESSION).take();
    if let Some(s) = s {
        tracing::debug!(
            "pass recorder: continuous recording off at frame {frame} ({why}): frames {}..{frame} in {}, {} MiB written so \
             far (the writer finishes the rest)",
            s.first,
            s.folder.display(),
            SESSION_WRITTEN.load(Relaxed) >> 20,
        );
    }
}

/// The toggle's frames up to `upto`, all of whose lists were submitted: their
/// lines appended to the session's index, their constants written.
pub(super) fn close_toggle_frames(upto: u64) {
    let Some(folder) = session_folder() else { return };
    let closing: Vec<Frame> = {
        let mut frames = lock(&FRAMES);
        let n = frames.toggle.iter().take_while(|f| f.frame <= upto).count();
        frames.toggle.drain(..n).collect()
    };
    if closing.is_empty() {
        return;
    }
    add(at::TOGGLE_FRAMES, closing.len() as u64);
    let dropped = with_alloc(|a| a.dropped.clone());
    let text = index_text(&closing, "", "", None, &dropped);
    send(Job::Append(folder.join("index.txt"), text));
    for f in &closing {
        constant_files(&folder, f);
    }
}
