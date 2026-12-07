use super::*;

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go
// on from each other: the title copies it from one to the next. A context
// with one keeps what its decoder carries when its input runs out, instead
// of flushing it into the output; a context enabled with one written so
// goes on from it, so the seam is not decoded from a cold state.
//
// The title sizes the buffer for the hardware's own state, which need not
// hold our decoder's carry (half a frame per channel, about 1 KiB stereo):
// writing it all could run past the buffer into the title's memory, or not
// fit the buffer's heap block and be lost. So the carry itself stays with
// us, and the buffer holds only a small marker naming it
// (`CARRY_MARK_BYTES`): whether the title passes the buffer's address on or
// copies its bytes, the marker reaches the next context.
//
// shortcut: a voice that ends on a context with an overlap buffer loses
// its last half frame (5 ms at 48 kHz), which the next context would have
// added to.

pub(super) const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
pub(super) const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
pub(super) const ADVANCE_XMA_READ: u32 = 18;

pub(super) const BLOCK_BYTES: usize = 256;
pub(super) const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
pub(super) const INPUT_INVALID: u32 = 4;

/// The marker in an overlap buffer: a tag, the channel count, three bytes
/// unused, then the key of the carry we keep for it.
pub(super) const CARRY_TAG: [u8; 4] = *b"VXO2";
pub(super) const CARRY_MARK_BYTES: usize = 16;
/// Carries kept at most; past this the oldest go (a voice that never went
/// on from its buffer).
pub(super) const CARRIES_KEPT: usize = 1024;

/// The carries named by overlap-buffer markers, by key; keys only grow, so
/// the first is the oldest.
pub(super) struct Carries {
    next: u64,
    pub(super) kept: BTreeMap<u64, xma::Carry>,
}

pub(super) static CARRIES: Mutex<Carries> = Mutex::new(Carries { next: 1, kept: BTreeMap::new() });

/// The key a marker names, if `bytes` hold one for `channels`.
fn carry_mark(bytes: &[u8], channels: usize) -> Option<u64> {
    (bytes[..4] == CARRY_TAG && usize::from(bytes[4]) == channels)
        .then(|| u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
}

/// Keeps what `decoder` carries for the context's overlap buffer: whether
/// it was kept (there is a buffer, in the heap, with room for the marker).
pub(super) fn save_carry(context: ContextWords, decoder: &xma::Decoder) -> bool {
    let address = context.get(8);
    let channels = decoder.channels();
    if address == 0 {
        return false;
    }
    let Some(out) = heap_bytes(address, CARRY_MARK_BYTES) else {
        return false;
    };
    let mut carries = lock(&CARRIES);
    // A marker already there names a carry nobody went on from: replaced.
    if let Some(old) = carry_mark(out, channels) {
        carries.kept.remove(&old);
    }
    let key = carries.next;
    carries.next += 1;
    carries.kept.insert(key, decoder.carry());
    while carries.kept.len() > CARRIES_KEPT {
        carries.kept.pop_first();
    }
    out[..4].copy_from_slice(&CARRY_TAG);
    out[4] = channels as u8;
    out[5..8].fill(0);
    out[8..16].copy_from_slice(&key.to_le_bytes());
    true
}

/// A decoder that goes on from the carry the context's overlap buffer
/// names, if a context of the same channels kept one there; the marker is
/// cleared and the carry dropped, so a buffer is gone on from once.
pub(super) fn resume_carry(context: ContextWords, channels: usize, rate: u32) -> Option<xma::Decoder> {
    let address = context.get(8);
    if address == 0 {
        return None;
    }
    let bytes = heap_bytes(address, CARRY_MARK_BYTES)?;
    let key = carry_mark(bytes, channels)?;
    bytes[..4].fill(0);
    let carry = lock(&CARRIES).kept.remove(&key)?;
    let mut decoder = xma::Decoder::new(channels, rate);
    decoder.resume(&carry).then_some(decoder)
}

pub(super) struct Voice {
    pub(super) decoder: Option<xma::Decoder>,
    pub(super) pcm: VecDeque<i16>,
    /// Persistent scratch buffers reused across decoded frames and flushes.
    pub(super) scratch: Vec<i16>,
    pub(super) frame_buf: Vec<u8>,
    /// Samples per channel still to drop (start or loop subframe skips).
    pub(super) skip: usize,
    pub(super) ended: bool,
    pub(super) trace: Trace,
}

const SLOT_INACTIVE: u8 = 0;
pub(super) const SLOT_ACTIVE: u8 = 1;
const SLOT_DRAINED: u8 = 2;

/// What a voice did, for the debug log when it is disabled.
pub(super) struct Trace {
    pub(super) since: Instant,
    /// Samples per channel written to the ring.
    pub(super) produced: usize,
    pub(super) frames: u32,
    pub(super) bad_frames: u32,
    /// The loudest sample written.
    pub(super) peak: i16,
    /// Milliseconds after enabling when the input ran out.
    pub(super) ended_ms: Option<u128>,
}

/// Counts read commands independently of the decoder's state.
#[derive(Clone, Copy, Default)]
pub(super) struct Taken {
    pub(super) blocks: usize,
    takes: u32,
    partial_takes: u32,
}

/// The mixer's read command must not wait for decoding: it only takes
/// `ring`, held only for live context snapshots and masked word updates.
/// All Rust accesses to shared context words use it; volatile alone does
/// not synchronize a read with the mixer's writes. Decoding uses a local
/// snapshot. A decoder pass takes `voice` for one block before moving to
/// the next context, so an empty voice gets a turn before another is filled.
/// When both locks are needed, take `voice` before `ring`.
/// Scheduling ported from the 67a25de source snapshot; decoder semantics,
/// overlap carry, input refill and ring-boundary fixes remain ours.
#[derive(Default)]
pub(super) struct Slot {
    pub(super) voice: Mutex<Option<Voice>>,
    pub(super) ring: Mutex<Taken>,
    /// Lock-free state (`SLOT_INACTIVE` / `SLOT_ACTIVE` / `SLOT_DRAINED`) so
    /// `pump` and `voice_log` skip idle slots without locking `voice`.
    pub(super) state: AtomicU8,
}

pub(super) struct Xma {
    /// Host address of the context array.
    pub(super) array: usize,
    /// One entry per context, with separate decoding and ring locks.
    pub(super) slots: Vec<Slot>,
}

impl Xma {
    pub(super) const EMPTY: Xma = Xma {
        array: 0,
        slots: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
pub(super) static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

pub(super) fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
pub(super) struct Context(pub(super) *mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    pub(super) fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    pub(super) fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    pub(super) fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    /// The caller holds this slot's ring lock. Copying all words here
    /// also makes diagnostic reads use the same synchronization protocol.
    pub(super) fn snapshot(self, _ring: &MutexGuard<'_, Taken>) -> ContextWords {
        ContextWords(std::array::from_fn(|word| self.get(word)))
    }
}

/// A worker's private view of the shared words, captured under `ring`.
/// Different fields in a word are still the same memory location: the
/// mixer's writable-bit update conflicts with an unguarded format read.
#[derive(Clone, Copy)]
pub(super) struct ContextWords(pub(super) [u32; 16]);

impl ContextWords {
    fn get(&self, word: usize) -> u32 {
        self.0[word]
    }

    pub(super) fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.0[word] = (self.get(word) & !mask) | ((value << shift) & mask);
    }

    fn channels(&self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }

    pub(super) fn rate(&self) -> u32 {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        RATES[self.field(1, 27, 2) as usize]
    }
}

/// Decode from a private snapshot without holding `ring`. Changes to
/// cursor/error/input state are applied immediately, but only their bit
/// fields are merged into the live words under the short ring lock.
/// Never write back a whole stale snapshot over the mixer's updates.
pub(super) struct DecoderContext<'a> {
    live: Context,
    pub(super) words: ContextWords,
    ring: &'a Mutex<Taken>,
}

impl<'a> DecoderContext<'a> {
    pub(super) fn new(live: Context, ring: &'a Mutex<Taken>) -> Self {
        let words = live.snapshot(&lock(ring));
        Self { live, words, ring }
    }

    fn get(&self, word: usize) -> u32 {
        self.words.get(word)
    }

    pub(super) fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        self.words.field(word, shift, bits)
    }

    pub(super) fn channels(&self) -> usize {
        self.words.channels()
    }

    pub(super) fn rate(&self) -> u32 {
        self.words.rate()
    }

    pub(super) fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        self.words.set_field(word, shift, bits, value);
        let _ring = lock(self.ring);
        // Word 0 is shared too: the mixer reads its ring-size field while
        // decoding changes its input-valid bits or loop count.
        self.live.set_field(word, shift, bits, value);
    }
}

impl Xma {
    pub(super) fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.slots.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let mut voice = lock(&slot.voice);
        let words = {
            let mut ring = lock(&slot.ring);
            context.set_field(2, 26, 6, 0);
            *ring = Taken::default();
            context.snapshot(&ring)
        };
        tracing::debug!(
            index,
            words = ?words.0[..10].iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, words);
        // Going on from the context before it, if that one kept its carry.
        let channels = words.channels();
        let decoder = resume_carry(words, channels, words.rate());
        if decoder.is_some() {
            tracing::debug!(index, "XMA voice goes on from its overlap buffer");
        }
        *voice = Some(Voice {
            decoder,
            pcm: VecDeque::with_capacity(xma::FRAME_SAMPLES * channels),
            scratch: Vec::with_capacity(xma::FRAME_SAMPLES * channels),
            frame_buf: Vec::with_capacity(xma::PACKET_BYTES),
            skip: words.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        });
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        drop(voice);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let (voice, taken, words) = {
            let mut voice = lock(&slot.voice);
            let ring = lock(&slot.ring);
            slot.state.store(SLOT_INACTIVE, Ordering::Release);
            (voice.take(), *ring, context.snapshot(&ring))
        };
        let Some(voice) = voice else {
            return;
        };
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels(),
            takes = taken.takes,
            partial_takes = taken.partial_takes,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            read_bit = words.field(2, 0, 26),
            input_bits = words.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
    }

    /// Moves the title's read block on, which frees output space.
    pub(super) fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // Only short context snapshots/updates share this lock. The
        // decoder never holds it over decoding or copying output samples.
        let mut taken = lock(&self.slots[index as usize].ring);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        taken.blocks += blocks as usize;
        taken.takes += 1;
        taken.partial_takes += u32::from(blocks < size);
        drop(taken);
        wake_decoder();
    }

    /// Fill enabled contexts one block per round, releasing the voice's
    /// lock between blocks. Reuse the worker's list between passes.
    pub(super) fn pump(&self, busy: &mut Vec<u32>) {
        if self.array == 0 {
            return;
        }
        let start = Instant::now();
        busy.clear();
        busy.extend((0..self.slots.len() as u32).filter(|&i| {
            self.slots[i as usize].state.load(Ordering::Acquire) != SLOT_INACTIVE
        }));
        let mut active = 0;
        let mut first = true;
        while !busy.is_empty() {
            busy.retain(|&index| {
                let Some(context) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let state = slot.state.load(Ordering::Acquire);
                if state == SLOT_INACTIVE {
                    return false;
                }
                if state == SLOT_DRAINED {
                    let ring = lock(&slot.ring);
                    if context.field(0, 20, 2) == 0 {
                        return false;
                    }
                    drop(ring);
                }
                let mut voice = lock(&slot.voice);
                let Some(voice) = &mut *voice else {
                    return false;
                };
                active += u32::from(first);
                let more = step(context, voice, &slot.ring);
                let next_state = if voice.ended && voice.pcm.is_empty() {
                    SLOT_DRAINED
                } else {
                    SLOT_ACTIVE
                };
                slot.state.store(next_state, Ordering::Release);
                more
            });
            first = false;
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
        }
    }
}

/// Decode and publish at most one output block. The mixer can advance its
/// read position throughout decoding; shared words are read from a snapshot.
pub(super) fn step(context: Context, voice: &mut Voice, ring: &Mutex<Taken>) -> bool {
    let mut decoding = DecoderContext::new(context, ring);
    let size = decoding.field(0, 22, 5);
    if size == 0 || decoding.field(1, 31, 1) == 0 {
        return false;
    }
    // Preserve complete-block publication and the bounded empty-step guard
    // for skipped frames, input boundaries and malformed looping streams.
    for _ in 0..8 {
        if voice.pcm.len() >= SAMPLES_PER_BLOCK || !decode(&mut decoding, voice) {
            break;
        }
    }
    if voice.pcm.is_empty() || (voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    // Keep our out-of-range ring-offset fix. Only the decoder moves this
    // write position; samples are ready before the ring lock is taken.
    let write = decoding.field(0, 27, 5) % size;
    let address = decoding.get(7) as usize + write as usize * BLOCK_BYTES;
    let Some(out) = heap_bytes(address as u32, BLOCK_BYTES) else {
        return false;
    };
    let take = voice.pcm.len().min(SAMPLES_PER_BLOCK);
    let (s0, s1) = voice.pcm.as_slices();
    let n0 = take.min(s0.len());
    let n1 = take - n0;
    let dst = out.as_chunks_mut::<2>().0;
    let mut peak = voice.trace.peak;
    for (dst_pair, &sample) in dst[..n0].iter_mut().zip(&s0[..n0]) {
        peak = peak.max(sample.saturating_abs());
        *dst_pair = sample.to_le_bytes();
    }
    for (dst_pair, &sample) in dst[n0..n0 + n1].iter_mut().zip(&s1[..n1]) {
        peak = peak.max(sample.saturating_abs());
        *dst_pair = sample.to_le_bytes();
    }
    if take < SAMPLES_PER_BLOCK {
        dst[take..].fill([0, 0]);
    }
    voice.trace.peak = peak;
    voice.pcm.drain(..take);
    voice.trace.produced += SAMPLES_PER_BLOCK / decoding.channels();
    publish(context, size, (write + 1) % size, ring);
    true
}

/// Recheck the live read position. A mixer read during decoding may have
/// freed room, so using the snapshot here could lose that update.
pub(super) fn publish(context: Context, size: u32, write: u32, ring: &Mutex<Taken>) {
    let _ring = lock(ring);
    context.set_field(0, 27, 5, write);
    // Keep our read-offset wrap fix too: an out-of-range read block must
    // not leave a looping stream filling forever.
    if write == context.field(9, 0, 5) % size {
        context.set_field(1, 31, 1, 0);
    }
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode.
pub(super) fn decode(context: &mut DecoderContext<'_>, voice: &mut Voice) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // The title can refill either input while the context stays enabled.
        // Flush the previous tail once and leave the ring idle until a valid
        // buffer is published. The decoder resets its overlap when flushed.
        if valid == 0 {
            return false;
        }
        voice.ended = false;
        if context.field(2, 26, 5) == INPUT_INVALID {
            context.set_field(2, 26, 6, 0);
        }
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: what the decoder carries goes to the overlap
            // buffer for the context after this one (the decoder keeps it
            // too, should the title refill this one); without a buffer, the
            // overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder
                && !save_carry(context.words, decoder)
            {
                voice.scratch.clear();
                decoder.flush(&mut voice.scratch);
                voice.pcm.extend(&voice.scratch);
            }
            voice.ended = true;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    let Some(data) = heap_bytes(address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let mut at = context.field(2, 0, 26) as usize;
    if at < 32 {
        at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
    }
    let Some(frame) = xma::read_frame_into(data, at, &mut voice.frame_buf) else {
        // This input is used up.
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let decoder = voice.decoder.get_or_insert_with(|| xma::Decoder::new(channels, context.rate()));
    voice.scratch.clear();
    voice.trace.frames += 1;
    if let Err(e) = decoder.decode(&voice.frame_buf, frame.bits, &mut voice.scratch) {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&voice.frame_buf[..voice.frame_buf.len().min(8)],
                %e,
                "XMA frame did not decode"
            );
        }
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        voice.scratch.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(voice.scratch.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&voice.scratch[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

/// `LARP_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, context: ContextWords) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = std::env::var_os("LARP_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| context.get(w).to_le_bytes()).collect();
    let input = heap_bytes(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.xma")), input.unwrap_or_default());
}

/// The ms of `LARP_VOICE_LOG=<ms>`, shared with the Opus decoder's log.
#[cfg(feature = "diagnostics")]
pub(crate) fn voice_log_ms() -> Option<u128> {
    static MS: OnceLock<Option<u128>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("LARP_VOICE_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&ms| ms > 0)
    })
}

/// `LARP_VOICE_LOG=<ms>`: every `ms`, a line per enabled voice with the
/// samples per channel decoded into its ring and taken from it by the title
/// since it was enabled. A voice heard while these stand still would hold a
/// lip sync clip that follows its play position.
#[cfg(feature = "diagnostics")]
pub(super) fn voice_log(xma: &Xma) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(ms) = voice_log_ms() else {
        return;
    };
    let mut last = lock(&LAST);
    if last.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    *last = Some(Instant::now());
    drop(last);
    for (index, slot) in xma.slots.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_INACTIVE {
            continue;
        }
        let Some(context) = xma.context(index as u32) else {
            continue;
        };
        let voice = lock(&slot.voice);
        let Some(voice) = voice.as_ref() else {
            continue;
        };
        let (taken, words) = {
            let ring = lock(&slot.ring);
            (*ring, context.snapshot(&ring))
        };
        let taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels();
        tracing::info!(
            index,
            ms = voice.trace.since.elapsed().as_millis(),
            produced = voice.trace.produced,
            taken,
            read_bit = words.field(2, 0, 26),
            ended = voice.ended,
            "XMA voice position"
        );
    }
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from. The thread runs at
/// `LARP_XMA_PRIORITY=<-2..2>` (not given: above normal). The GPU's
/// helper and submission threads run above normal too
/// (`LARP_HELPER_PRIORITY=1`), and on a CPU of 8 cores their ten-odd
/// threads starved the decoder: a voice's output ring ran dry under a
/// submission's load and the audio lagged and stuttered (#1970). At the
/// helpers' level it takes its turn again; a user of many cores who
/// rather keeps the decoder out of the way of everything sets 0.
fn wake_decoder() {
    static DECODER: OnceLock<std::thread::Thread> = OnceLock::new();
    static PARKED: AtomicBool = AtomicBool::new(false);
    static DIRTY: AtomicBool = AtomicBool::new(false);
    let thread = DECODER.get_or_init(|| {
        let priority = std::env::var("LARP_XMA_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map_or(1, |p| p.clamp(-2, 2));
        tracing::info!(priority, "XMA decoder: thread (LARP_XMA_PRIORITY)");
        std::thread::Builder::new()
            .name("larp XMA decoder".into())
            .spawn(move || {
                if priority != 0 {
                    crate::os::sys::set_current_thread_priority(priority);
                }
                let mut busy = Vec::new();
                loop {
                    DIRTY.store(false, Ordering::SeqCst);
                    #[cfg(feature = "diagnostics")]
                    voice_log(&xma());
                    xma().pump(&mut busy);
                    if DIRTY.load(Ordering::Acquire) {
                        continue;
                    }
                    PARKED.store(true, Ordering::SeqCst);
                    if !DIRTY.load(Ordering::SeqCst) {
                        // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                        std::thread::park_timeout(std::time::Duration::from_millis(2));
                    }
                    PARKED.store(false, Ordering::Release);
                }
            })
            .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
    });
    DIRTY.store(true, Ordering::SeqCst);
    if PARKED.load(Ordering::SeqCst) && PARKED.swap(false, Ordering::AcqRel) {
        thread.unpark();
    }
}

/// Runs an XMA command; false for one this does not know.
pub(super) fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.slots.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

