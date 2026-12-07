use super::*;

#[test]
fn xma_contexts_decode_into_their_output_rings() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut request = ShapeContexts {
        counts: [0, 0, 0, 0, 4, 0],
        arrays: [std::ptr::null_mut(); 6],
        apu: [0; 6],
    };
    assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
    let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: two packets were allocated.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(
        ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
        S_OK
    );
    // SAFETY: the ring was just allocated.
    unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

    // As the title sets one up: two packets, input 0 valid, a ring of
    // four blocks, writable, 48 kHz mono, reading from the first frame.
    context.set(0, 2 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(5, input_apu);
    context.set(7, output_apu);

    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: just created.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
    let submit = |command: u32, words: &[u32]| {
        assert_eq!(
            (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
            S_OK
        );
    };
    submit(ENABLE_XMA, &[1]);
    xma().pump(&mut Vec::new());
    // Full: all four blocks written (silence), the write block wrapped
    // onto the read block, and the ring no longer writable.
    assert_eq!(observed_context(1).field(0, 27, 5), 0);
    assert_eq!(observed_context(1).field(1, 31, 1), 0);
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
    assert!(ring.iter().all(|&b| b == 0));

    // Read four blocks at a time until the input has run out and the
    // ring keeps room (the decoding thread may fill it too).
    for _ in 0..20 {
        submit(ADVANCE_XMA_READ, &[1, 4]);
        xma().pump(&mut Vec::new());
        let words = observed_context(1);
        if words.field(2, 31, 1) == 1 && words.field(1, 31, 1) == 1 {
            break;
        }
    }
    // Six frames and the flushed tail: 3,328 samples, 26 blocks.
    let produced = |x: &Xma| lock(&x.slots[1].voice).as_ref().map(|v| v.trace.produced);
    assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
    assert_eq!(observed_context(1).field(0, 20, 2), 0, "input used up");
    assert_eq!(observed_context(1).field(2, 26, 5), INPUT_INVALID);

    // A count near `u32::MAX` wraps the read block like any other
    // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
    // used to overflow.
    set_context_field(1, 9, 0, 5, 3);
    submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
    assert_eq!(observed_context(1).field(9, 0, 5), 2);

    // Refill the other input without disabling the voice. The next
    // block must take a fresh snapshot, notice the new valid bit and
    // packet count, and clear the old input-exhaustion flags.
    {
        let state = xma();
        let _ring = lock(&state.slots[1].ring);
        context.set(6, input_apu);
        context.set_field(1, 0, 12, 2);
        context.set_field(0, 21, 1, 1);
    }
    xma().pump(&mut Vec::new());
    assert!(produced(&xma()).unwrap() > 26 * SAMPLES_PER_BLOCK);
    let words = observed_context(1);
    assert_eq!(words.field(4, 31, 1), 1, "switched to the refilled input");
    assert_eq!(words.field(2, 26, 6), 0, "input exhaustion flags cleared");

    submit(DISABLE_XMA, &[1]);
    assert_eq!(produced(&xma()), None);
    (m.release)(acp);
    ApuFree(input);
    ApuFree(output);
    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
}

/// A context with an overlap buffer keeps its carry there when its
/// input runs out, instead of flushing it; the next context of the voice
/// goes on from it, once.
#[test]
fn consecutive_contexts_go_on_through_the_overlap_buffer() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: two packets were allocated.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
    // A small buffer in a block of its own, smaller than the whole
    // carry: it used to be refused there, so the carry was never kept.
    let (mut overlap, mut overlap_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut overlap, &mut overlap_apu, 0x100, 0x80, 2), S_OK);
    // SAFETY: the buffer just allocated.
    unsafe { overlap.cast::<u8>().write_bytes(0x55, 0x100) };

    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // Two packets, input 0 valid, 48 kHz mono, an overlap buffer.
    context.set(0, 2 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(5, input_apu);
    context.set(8, overlap_apu);
    let mut voice = Voice {
        decoder: None,
        pcm: VecDeque::new(),
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: false,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    };
    let ring = Mutex::new(Taken::default());
    let mut decoding = DecoderContext::new(context, &ring);
    for _ in 0..32 {
        if !decode(&mut decoding, &mut voice) || voice.ended {
            break;
        }
    }
    assert!(voice.ended);
    // Six frames, and no tail: it went to the buffer.
    assert_eq!(voice.pcm.len(), 6 * xma::FRAME_SAMPLES);
    // SAFETY: the buffer just allocated.
    let kept = unsafe { std::slice::from_raw_parts(overlap.cast::<u8>(), 0x100) }.to_vec();
    assert_eq!((&kept[..4], kept[4]), (&CARRY_TAG[..], 1));
    assert!(kept[CARRY_MARK_BYTES..].iter().all(|&b| b == 0x55), "written past the marker");

    // The next context, given the same buffer, goes on from it; once.
    let mut next = [0u32; 16];
    let following = Context(next.as_mut_ptr());
    following.set(1, 3 << 27);
    following.set(8, overlap_apu);
    let following = following.snapshot(&lock(&ring));
    assert!(resume_carry(following, 1, following.rate()).is_some());
    assert!(resume_carry(following, 1, following.rate()).is_none(), "gone on from once");
    // A context of other channels does not take it.
    assert!(save_carry(decoding.words, voice.decoder.as_ref().unwrap()));
    assert!(resume_carry(following, 2, 48_000).is_none());

    // A title that copies the buffer's bytes to another buffer: the
    // marker goes with them, and the carry with it.
    let (mut copy, mut copy_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut copy, &mut copy_apu, 0x100, 0x80, 2), S_OK);
    // SAFETY: both buffers are 0x100 bytes.
    unsafe { std::ptr::copy_nonoverlapping(overlap.cast::<u8>(), copy.cast::<u8>(), 0x100) };
    let following = overlap_context(copy_apu);
    assert!(resume_carry(following, 1, following.rate()).is_some(), "went on from the copy");
    ApuFree(input);
    ApuFree(overlap);
    ApuFree(copy);
}

/// A context of 48 kHz mono reading its overlap from `apu`, as a
/// worker sees it.
fn overlap_context(apu: u32) -> ContextWords {
    let mut words = [0u32; 16];
    words[1] = 3 << 27;
    words[8] = apu;
    ContextWords(words)
}

/// Past `CARRIES_KEPT` carries the oldest is dropped: its marker then
/// names nothing, so the context starts afresh rather than going on
/// from a carry of another voice; newer markers still go on.
#[test]
fn the_oldest_carry_is_dropped_and_its_marker_fails_closed() {
    let _serial = lock(&CONTEXT_TESTS);
    let decoder = xma::Decoder::new(1, 48_000);
    let (mut a, mut a_apu) = (std::ptr::null_mut(), 0);
    let (mut b, mut b_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut a, &mut a_apu, 0x100, 0x80, 2), S_OK);
    assert_eq!(ApuAlloc(&mut b, &mut b_apu, 0x100, 0x80, 2), S_OK);
    lock(&CARRIES).kept.clear();
    let (context_a, context_b) = (overlap_context(a_apu), overlap_context(b_apu));

    assert!(save_carry(context_a, &decoder));
    // Each save into `b` over a cleared marker leaves the one before
    // behind, as a buffer the title reused for something else would.
    for _ in 0..CARRIES_KEPT {
        // SAFETY: the buffer just allocated.
        unsafe { b.cast::<u8>().write_bytes(0, CARRY_MARK_BYTES) };
        assert!(save_carry(context_b, &decoder));
    }
    assert_eq!(lock(&CARRIES).kept.len(), CARRIES_KEPT);

    let kept_before = lock(&CARRIES).kept.len();
    assert!(resume_carry(context_a, 1, 48_000).is_none(), "dropped");
    // SAFETY: the buffer just allocated.
    let tag = unsafe { std::slice::from_raw_parts(a.cast::<u8>(), 4) };
    assert_eq!(tag, [0; 4], "the stale marker is cleared");
    assert_eq!(
        lock(&CARRIES).kept.len(),
        kept_before,
        "no other carry taken"
    );
    assert!(resume_carry(context_a, 1, 48_000).is_none());

    // The newest goes on, once.
    assert!(resume_carry(context_b, 1, 48_000).is_some());
    assert!(resume_carry(context_b, 1, 48_000).is_none());
    lock(&CARRIES).kept.clear();
    ApuFree(a);
    ApuFree(b);
}

/// Releasing the contexts drops every kept carry: a marker left in a
/// buffer from before does not go on in the contexts allocated after.
#[test]
fn releasing_the_contexts_drops_the_carries() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut request = ShapeContexts {
        counts: [0, 0, 0, 0, 1, 0],
        arrays: [std::ptr::null_mut(); 6],
        apu: [0; 6],
    };
    assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
    let (mut buffer, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut buffer, &mut apu, 0x100, 0x80, 2), S_OK);
    let context = overlap_context(apu);
    assert!(save_carry(context, &xma::Decoder::new(1, 48_000)));
    assert!(!lock(&CARRIES).kept.is_empty());

    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    assert!(lock(&CARRIES).kept.is_empty());
    assert!(resume_carry(context, 1, 48_000).is_none());
    ApuFree(buffer);
}

