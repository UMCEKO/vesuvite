#[allow(unused_imports)]
use super::*;

/// A 16-bit float.
pub(super) fn half(h: u16) -> f32 {
    let (sign, exp, man) = (u32::from(h >> 15), u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
    let magnitude = match exp {
        0 => man as f32 / 1024.0 / 16384.0,
        31 => f32::INFINITY,
        _ => f32::from_bits(((exp + 112) << 23) | (man << 13)),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

pub(super) fn luma(format: u32, p: &[u8]) -> f32 {
    match format {
        28 | 29 => (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255.0,
        87 | 91 => (0.2126 * f32::from(p[2]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[0])) / 255.0,
        24 => {
            let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            let ch = |s: u32| ((v >> s) & 0x3ff) as f32 / 1023.0;
            0.2126 * ch(0) + 0.7152 * ch(10) + 0.0722 * ch(20)
        }
        10 => {
            let h = |i: usize| half(u16::from_le_bytes([p[2 * i], p[2 * i + 1]]));
            0.2126 * h(0) + 0.7152 * h(1) + 0.0722 * h(2)
        }
        _ => 0.0,
    }
}

/// The rows read back so far reduced to block means, and the newest three
/// frames compared: a flash's frame, its blocks and its score.
pub(super) fn flash_poll() -> Option<(u64, u32, f32)> {
    let finished = crate::host::finished();
    let mut guard = lock(&ROWS);
    let r = guard.as_mut()?;
    let mut read: Vec<(u64, Vec<f32>)> = Vec::new();
    for s in r.slots.iter_mut().filter(|s| s.pending && s.ordinal != 0 && s.ordinal <= finished) {
        s.pending = false;
        let Some(bpp) = bytes_per_texel(s.format) else { continue };
        let len = s.stride * u64::from(FLASH_ROWS);
        let (frame, width, format, stride) = (s.frame, s.width, s.format, s.stride);
        let mut means_out = None;
        with_mapped_read(&s.buffer, len as usize, |bytes| {
            let columns = FLASH_COLUMNS as usize;
            let bands = (FLASH_ROWS / 4) as usize;
            let mut sums = vec![0f32; bands * columns];
            let mut counts = vec![0u32; bands * columns];
            for row in 0..FLASH_ROWS as usize {
                let line = &bytes[row * stride as usize..];
                for x in 0..width as usize {
                    let b = (row / 4) * columns + x * columns / width as usize;
                    sums[b] += luma(format, &line[x * bpp as usize..][..bpp as usize]);
                    counts[b] += 1;
                }
            }
            means_out = Some(sums.iter().zip(&counts).map(|(s, &n)| s / n.max(1) as f32).collect());
        });
        if let Some(means) = means_out {
            read.push((frame, means));
        }
    }
    read.sort_by_key(|r| r.0);
    let mut found = None;
    for (frame, means) in read {
        if r.history.back().is_some_and(|h| h.0 + 1 != frame || h.1.len() != means.len()) {
            r.history.clear();
        }
        r.history.push_back((frame, means));
        while r.history.len() > 3 {
            r.history.pop_front();
        }
        if r.history.len() < 3 {
            continue;
        }
        let (a, b, cc) = (&r.history[0].1, &r.history[1].1, &r.history[2].1);
        let mut blocks = 0;
        let mut best = 0f32;
        for i in 0..b.len() {
            let (d1, d2, d3) = ((b[i] - a[i]).abs(), (b[i] - cc[i]).abs(), (a[i] - cc[i]).abs());
            if d3 < AGREE {
                let score = d1.min(d2);
                best = best.max(score);
                if d1 > JUMP && d2 > JUMP {
                    blocks += 1;
                }
            }
        }
        if best > f32::from_bits(BEST.load(Relaxed)) {
            BEST.store(best.to_bits(), Relaxed);
        }
        if blocks >= FLASH_BLOCKS && found.is_none() {
            found = Some((r.history[1].0, blocks, best));
        }
    }
    found
}

// ----------------------------------------------------------------------------
// The report

/// The report's line, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let n: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let f = |i: usize| n[i] as f64 / frames;
    let waiting: u64 = with_alloc(|a| a.chunks.iter().filter(|ch| ch.busy && ch.sealed.is_some()).map(|ch| ch.used).sum());
    tracing::debug!(
        "  pass recorder, per frame: {:.1} watched executions, {:.1} in full, {:.1} counted only; texture copies {:.1} \
         ({:.1} MiB), refused {:.2} at the frame's cap, {:.2} for room, {:.2} while saving, {:.2} the list had no use of, {:.2} \
         multisampled or other, {:.2} dropped with their frame; {:.1} inputs copied before this frame, {:.1} asset \
         textures copied before this session; constant ranges {:.1} ({:.2} over the cap, {:.2} cut short), {:.1} read on \
         the card, {:.1} not; ring {:.1} MiB a frame of {} MiB; {:.2} executions on lists never submitted; flash detector: {:.2} \
         frames read, {:.2} with no free slot, largest score {:.3}; triggers since the start: {} flashes, {} not \
         saved, {} saves written; toggle {}: {:.2} frames closed, {} dropped, {:.1} MiB queued to the writer and {:.1} \
         written, backlog {:.1} MiB, {:.2} copies lost",
        f(at::WATCHED),
        f(at::FULL),
        f(at::COUNTED),
        f(at::COPIES),
        f(at::COPY_BYTES) / f64::from(1 << 20),
        f(at::CAP),
        f(at::ROOM),
        f(at::FROZEN),
        f(at::STATE),
        f(at::KIND),
        f(at::DROPPED),
        f(at::SAME),
        f(at::ASSET),
        f(at::CONSTS),
        f(at::CONSTS_CAP),
        f(at::CONSTS_CUT),
        f(at::CARD),
        f(at::CARD_NONE),
        f(at::RING_BYTES) / f64::from(1 << 20),
        config().map_or(0, |c| c.ring >> 20),
        f(at::PENDING_LOST),
        f(at::ROWS),
        f(at::ROWS_BUSY),
        f32::from_bits(BEST.swap(0, Relaxed)),
        TRIGGERS[0].load(Relaxed),
        TRIGGERS[1].load(Relaxed),
        TRIGGERS[2].load(Relaxed),
        if TOGGLE.load(Relaxed) { "on" } else { "off" },
        f(at::TOGGLE_FRAMES),
        n[at::TOGGLE_DROPPED],
        f(at::QUEUED_BYTES) / f64::from(1 << 20),
        f(at::WRITTEN_BYTES) / f64::from(1 << 20),
        (QUEUED.load(Relaxed) + waiting) as f64 / f64::from(1 << 20),
        f(at::LOST),
    );
}
