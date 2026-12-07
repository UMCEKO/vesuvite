use super::*;

/// A loop over the first two frames, which ends after the second
/// frame's second subframe and starts two subframes into the first.
/// Each end of the loop is cut in its own frame.
#[test]
fn a_loop_skips_subframes_of_its_first_frame() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: two packets were allocated.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

    // Frames start at bits 32, 63 and 94 of each packet.
    let (first, second, third) = (32, 63, 94);
    let (end_subframe, skip_subframes) = (1, 2);
    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // Two packets, one loop, input 0 valid; 48 kHz mono.
    context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
    context.set(
        1,
        1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
    );
    context.set(2, first);
    context.set(3, first);
    context.set(4, second);
    context.set(5, input_apu);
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
    let mut step = |expect_next: u32| {
        let before = voice.pcm.len();
        assert!(decode(&mut decoding, &mut voice));
        assert_eq!(context.field(2, 0, 26), expect_next);
        voice.pcm.len() - before
    };
    let subframe = xma::SUBFRAME_SAMPLES;
    // Before the loop: the first frame whole.
    assert_eq!(step(second), 4 * subframe);
    // The loop's last frame: its first two subframes, then back.
    assert_eq!(step(first), 2 * subframe, "the loop's last frame");
    assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
    // The loop's first frame again: without its first two subframes.
    assert_eq!(step(second), 2 * subframe, "the loop's first frame");
    // No loops left: both frames whole, and on to the third.
    assert_eq!(step(third), 4 * subframe);
    ApuFree(input);
}

#[test]
fn full_message_queues_count_drops() {
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: just created.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 16, 2), S_OK);
    let mask = COMMAND_COMPLETED;
    assert_eq!(
        (m.submit)(
            acp,
            REGISTER_MESSAGES,
            0,
            u32::MAX,
            (&raw const mask).cast(),
            0
        ),
        S_OK
    );
    for id in 1..=4 {
        assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
    }
    assert_eq!((m.message_count)(acp), 2);
    let mut message = Message {
        kind: 0,
        dropped: 0,
        usec: 0,
        data: [0; 16],
    };
    assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
    assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
    assert!((m.pop_message)(acp, &mut message));
    let dropped = message.dropped;
    assert_eq!(dropped, 2);
    (m.release)(acp);
}

#[test]
fn startup_as_fmod_does_it() {
    let _serial = lock(&CONTEXT_TESTS);
    // Context arrays: rate conversion, DMA and XMA.
    let mut request = ShapeContexts {
        counts: [0x200, 0, 0, 0x400, 0x200, 0],
        arrays: [std::ptr::null_mut(); 6],
        apu: [0; 6],
    };
    assert_eq!(size_of::<ShapeContexts>(), 0x60);
    assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
    let arrays = request.arrays;
    assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
    assert!(arrays[1].is_null());
    // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
    unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

    // Connect, register every message but frame starts, then wait for
    // the registration to be acknowledged.
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: just created.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
    let mask = 0xfe_u32;
    let data = (&raw const mask).cast();
    assert_eq!(
        (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
        S_OK
    );
    let mut message = Message {
        kind: 0,
        dropped: 0,
        usec: 0,
        data: [0; 16],
    };
    assert!((m.pop_message)(acp, &mut message));
    let (kind, dropped) = (message.kind, message.dropped);
    assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
    assert_eq!(
        u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
        1
    );
    assert!(!(m.pop_message)(acp, &mut message));
    assert_eq!((m.disconnect)(acp), S_OK);
    assert_eq!((m.message_count)(acp), 1, "disconnected");
    (m.release)(acp);
    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
}

#[test]
fn step_copies_wrapped_pcm_ring_via_as_slices() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2), S_OK);

    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // 2 output blocks, writable, 48 kHz mono, no valid input (ended=true tail drain).
    context.set(0, 2 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(7, output_apu);
    context.set(9, 1);

    let mut pcm = VecDeque::with_capacity(SAMPLES_PER_BLOCK + 16);
    let cap = pcm.capacity();
    let keep_first = 16usize;
    let pop_count = cap - 32;
    for _ in 0..pop_count {
        pcm.push_back(0);
    }
    for i in 0..keep_first as i16 {
        pcm.push_back((i - 64) * 10);
    }
    for _ in 0..pop_count {
        pcm.pop_front();
    }
    for i in keep_first as i16..SAMPLES_PER_BLOCK as i16 {
        pcm.push_back((i - 64) * 10);
    }
    let (s0, s1) = pcm.as_slices();
    assert!(!s0.is_empty() && !s1.is_empty(), "expected wrapped VecDeque slices");

    let mut voice = Voice {
        decoder: None,
        pcm,
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: true,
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
    assert!(step(context, &mut voice, &ring));
    assert!(voice.pcm.is_empty());
    assert_eq!(voice.trace.peak, 640);
    // SAFETY: output holds at least one 256-byte block.
    let written = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), BLOCK_BYTES) };
    for (i, chunk) in written.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(i16::from_le_bytes(*chunk), (i as i16 - 64) * 10);
    }
    ApuFree(output);
}
