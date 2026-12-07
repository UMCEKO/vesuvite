use super::*;

/// Run real decoding while the mixer's read command updates the same
/// context. Also run this under ThreadSanitizer: progress alone does
/// not detect unsynchronized volatile reads/writes of shared words.
#[test]
fn xma_decode_and_mixer_reads_share_context_safely() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: the input allocation holds both packets.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2), S_OK);
    let mut voice = queued_voice(0);
    voice.ended = false;
    let state = std::sync::Arc::new(Xma {
        array: words.as_mut_ptr() as usize,
        slots: vec![Slot {
            voice: Mutex::new(Some(voice)),
            ring: Mutex::new(Taken::default()),
            state: AtomicU8::new(SLOT_ACTIVE),
        }],
    });
    let context = state.context(0).unwrap();
    context.set(0, 2 | 20 << 12 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, 63);
    context.set(5, input_apu);
    context.set(7, output_apu);
    let start = std::sync::Arc::new(std::sync::Barrier::new(2));
    let decoder = state.clone();
    let decoder_start = start.clone();
    let worker = std::thread::spawn(move || {
        decoder_start.wait();
        let mut busy = Vec::new();
        for _ in 0..1000 {
            decoder.pump(&mut busy);
            #[cfg(feature = "diagnostics")]
            voice_log(&decoder);
            std::thread::yield_now();
        }
    });
    start.wait();
    for _ in 0..1000 {
        state.advance_read(0, 1);
        std::thread::yield_now();
    }
    worker.join().unwrap();
    assert_eq!(lock(&state.slots[0].ring).blocks, 1000);
    assert!(lock(&state.slots[0].voice).as_ref().unwrap().trace.frames > 0);
    ApuFree(input);
    ApuFree(output);
}

#[test]
fn xma_snapshot_keeps_format_and_merges_only_changed_fields() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = Xma { array: words.as_mut_ptr() as usize, slots: vec![Slot::default()] };
    let context = state.context(0).unwrap();
    context.set(0, 2 | 1 << 20 | 4 << 22 | 3 << 27);
    // Input 1 size, loop end/start skips, initial skip, 48 kHz stereo;
    // the output starts full (writable is clear).
    context.set(1, 3 | 2 << 12 | 5 << 17 | 2 << 24 | 3 << 27 | 1 << 29);
    let mut decoding = DecoderContext::new(context, &state.slots[0].ring);
    // The snapshot is alive, but holds no ring guard: the mixer can
    // free a block and set writable immediately.
    state.advance_read(0, 1);
    {
        let _ring = lock(&state.slots[0].ring);
        // Model live changes after the snapshot was taken.
        context.set_field(0, 0, 12, 9);
        context.set_field(0, 27, 5, 2);
    }
    decoding.set_field(0, 20, 1, 0);
    let live = context.snapshot(&lock(&state.slots[0].ring));
    assert_eq!(decoding.channels(), 2);
    assert_eq!(decoding.rate(), 48_000);
    assert_eq!(decoding.field(1, 0, 12), 3);
    assert_eq!(decoding.field(1, 12, 2), 2);
    assert_eq!(decoding.field(1, 17, 3), 5);
    assert_eq!(decoding.field(1, 24, 3), 2);
    assert_eq!(decoding.field(1, 31, 1), 0, "format reads use the private snapshot");
    assert_eq!(live.field(1, 31, 1), 1, "the mixer's update survives");
    assert_eq!(live.field(9, 0, 5), 1);
    assert_eq!(live.field(0, 20, 1), 0, "decoder change was applied");
    assert_eq!(live.field(0, 0, 12), 9, "unrelated live fields were not overwritten");
    assert_eq!(live.field(0, 27, 5), 2);
}

#[test]
fn xma_publication_uses_the_live_read_position() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = Xma { array: words.as_mut_ptr() as usize, slots: vec![Slot::default()] };
    let context = state.context(0).unwrap();
    context.set(0, 4 << 22 | 3 << 27);
    context.set(1, 1 << 31);
    let ring = &state.slots[0].ring;
    let decoding = DecoderContext::new(context, ring);
    assert_eq!(decoding.field(9, 0, 5), 0);
    // A write wrapping to 0 would fill the ring against the snapshot's
    // old read position. A mixer read during decoding makes room.
    state.advance_read(0, 1);
    publish(context, 4, 0, ring);
    let live = context.snapshot(&lock(ring));
    assert_eq!(live.field(0, 27, 5), 0);
    assert_eq!(live.field(9, 0, 5), 1);
    assert_eq!(live.field(1, 31, 1), 1, "do not lose the mixer's freed space");
    // Publication still marks a ring full when its LIVE positions meet.
    state.advance_read(0, 3);
    publish(context, 4, 0, ring);
    assert_eq!(context.snapshot(&lock(ring)).field(1, 31, 1), 0);
}

#[test]
fn xma_read_commands_do_not_wait_for_decoder_state() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = std::sync::Arc::new(Xma {
        array: words.as_mut_ptr() as usize,
        slots: vec![Slot::default()],
    });
    let context = state.context(0).unwrap();
    context.set(0, 4 << 22);
    let decoding = lock(&state.slots[0].voice);
    let reader = state.clone();
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        reader.advance_read(0, 1);
        done.send(()).unwrap();
    });
    let completed = finished.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
    // Always release/join before asserting, so a regression does not
    // leave a thread using the context after its storage is released.
    drop(decoding);
    worker.join().unwrap();
    assert!(completed, "the mixer waited for the decoder's voice lock");
    assert_eq!(context.field(9, 0, 5), 1);
    assert_eq!(context.field(1, 31, 1), 1);
    assert_eq!(lock(&state.slots[0].ring).blocks, 1);
}

fn queued_voice(blocks: usize) -> Voice {
    Voice {
        decoder: None,
        pcm: std::iter::repeat_n(0, blocks * SAMPLES_PER_BLOCK).collect(),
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
    }
}

#[test]
fn xma_visits_the_next_voice_before_refilling_the_first() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 32];
    let state = std::sync::Arc::new(Xma {
        array: words.as_mut_ptr() as usize,
        slots: (0..2).map(|_| Slot {
            voice: Mutex::new(Some(queued_voice(4))),
            ring: Mutex::new(Taken::default()),
            state: AtomicU8::new(SLOT_ACTIVE),
        }).collect(),
    });
    let mut outputs = Vec::new();
    for i in 0..2 {
        let (mut output, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut output, &mut apu, 4 * BLOCK_BYTES as u32, 256, 2), S_OK);
        outputs.push(output);
        let context = state.context(i).unwrap();
        context.set(0, 4 << 22);
        context.set(1, 1 << 31);
        context.set(7, apu);
    }
    // Block voice 1. Voice 0 must publish only its first block before
    // the scheduler visits voice 1, regardless of CPU timing.
    let second = lock(&state.slots[1].voice);
    let decoder = state.clone();
    let worker = std::thread::spawn(move || decoder.pump(&mut Vec::new()));
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let first = loop {
        let produced = state.slots[0].voice.try_lock().ok()
            .and_then(|v| v.as_ref().map(|v| v.trace.produced));
        if produced.is_some_and(|n| n > 0) || Instant::now() >= deadline {
            break produced;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    drop(second);
    worker.join().unwrap();
    outputs.into_iter().for_each(|p| ApuFree(p));
    assert_eq!(first, Some(SAMPLES_PER_BLOCK), "one voice filled before the next got a turn");
}

/// A read block past the end of the ring (6 on a ring of four) is block
/// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
/// pass ends. It used to fill the ring for good, holding the voice.
#[test]
fn xma_read_blocks_past_the_ring_end_wrap() {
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

    // As in `xma_contexts_decode_into_their_output_rings`, but looping
    // forever from the first frame to the last, and read block 6.
    context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
    context.set(5, input_apu);
    context.set(7, output_apu);
    context.set(9, 6);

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
    // A pass on a thread of its own (the decoding thread runs them too),
    // so that one that never ends fails this test instead of hanging it.
    let (done, passed) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        xma().pump(&mut Vec::new());
        let _ = done.send(());
    });
    let five = std::time::Duration::from_secs(5);
    let wait = || passed.recv_timeout(five).is_ok();
    let ended = wait();
    if !ended {
        // End it as a full ring would, to release the contexts below.
        set_context_field(1, 1, 31, 1, 0);
        assert!(wait(), "the XMA pass did not end on a full ring either");
    }
    let words = observed_context(1);
    let (write, writable) = (words.field(0, 27, 5), words.field(1, 31, 1));
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

    submit(DISABLE_XMA, &[1]);
    (m.release)(acp);
    ApuFree(input);
    ApuFree(output);
    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    assert!(ended, "the XMA pass never ended");
    // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
    assert_eq!((write, writable), (2, 0));
    assert!(ring[..0x200].iter().all(|&b| b == 0));
    assert!(ring[0x200..].iter().all(|&b| b == 0x55));
}

/// A write block past the end of the ring (6 on a ring of four) is block
/// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
/// used to write block 6 first, past the ring's end.
#[test]
fn xma_write_blocks_past_the_ring_end_wrap() {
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
        ApuAlloc(&mut output, &mut output_apu, 0x800, 0x100, 2),
        S_OK
    );
    // SAFETY: the allocation was just made: the ring (four blocks) and a guard
    // area after it, which the pass must not touch.
    unsafe { output.cast::<u8>().write_bytes(0x55, 0x800) };

    // As in `xma_contexts_decode_into_their_output_rings`, but looping
    // forever from the first frame to the last; write block 6, read block 1.
    context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
    context.set(5, input_apu);
    context.set(7, output_apu);
    context.set(9, 1);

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
    // A pass on a thread of its own (the decoding thread runs them too),
    // so that one that never ends fails this test instead of hanging it.
    let (done, passed) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        xma().pump(&mut Vec::new());
        let _ = done.send(());
    });
    let five = std::time::Duration::from_secs(5);
    let wait = || passed.recv_timeout(five).is_ok();
    let ended = wait();
    if !ended {
        // End it as a full ring would, to release the contexts below.
        set_context_field(1, 1, 31, 1, 0);
        assert!(wait(), "the XMA pass did not end on a full ring either");
    }
    let words = observed_context(1);
    let (write, writable) = (words.field(0, 27, 5), words.field(1, 31, 1));
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

    submit(DISABLE_XMA, &[1]);
    (m.release)(acp);
    ApuFree(input);
    ApuFree(output);
    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    assert!(ended, "the XMA pass never ended");
    // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
    // nothing past the ring.
    assert_eq!((write, writable), (1, 0));
    assert!(ring[0x400..].iter().all(|&b| b == 0x55), "written past the ring");
    let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
    assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
    assert!(block(1).iter().all(|&b| b == 0x55));
}

