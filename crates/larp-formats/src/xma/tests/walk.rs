use super::*;

/// A damaged packet whose first frame says it is 0 bits long: finding
/// the frame after a later one must give up, not walk in place forever
/// (found by random-input testing).
#[test]
fn a_zero_length_frame_before_the_start_ends_the_search() {
    let mut data = vec![0u8; PACKET_BYTES];
    // Two frames, the first at payload bit 0; its 15-bit length stays 0.
    put_bits(&mut data, 0, 32, 2 << 26);
    let start = HEADER_BITS + 100;
    put_bits(&mut data, start, LENGTH_BITS, 200);
    let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
    assert_eq!(frame.bits, 200);
    assert_eq!(frame.next, None);
}

/// A frame that crosses a packet where no frame begins (a full
/// continuation) and ends in another such packet, followed by padding: the
/// next frame is the first one of the next packet that has frames, not the
/// padding the frame ended in.
#[test]
fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
    let mut data = vec![0u8; 4 * PACKET_BYTES];
    let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
    put_bits(&mut data, 0, 32, header(2, 0));
    // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
    put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
    put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
    put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
    // A first frame of 16000 bits, then one from the end of its payload
    // through packets 1 and 2.
    let second = HEADER_BITS + 16000;
    put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
    let tail = PACKET_BITS - second;
    let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
    put_bits(&mut data, second, LENGTH_BITS, bits as u32);
    put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
    let first = read_frame(&data, HEADER_BITS).unwrap();
    assert_eq!(first.next, Some(second));
    let frame = read_frame(&data, second).unwrap();
    assert_eq!(frame.bits, bits);
    assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
    assert_eq!(read_frame(&data, 3 * PACKET_BITS + HEADER_BITS).unwrap().next, None);
}

#[test]
fn packet_rejects_out_of_range_indices_and_partial_headers() {
    assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
    assert!(packet(&[0; 3], 0).is_none());
}

#[test]
fn payload_bytes_match_bit_reads_at_packet_edges() {
    let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
    data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
    data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
    for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
        for pos in edge - 8..=edge {
            let mut bytes = Cursor { data: &data, pos };
            let mut bits = Cursor { data: &data, pos };
            let expected = bits.bits(8).map(|v| v as u8);
            assert_eq!(bytes.byte(), expected, "bit {pos}");
            if expected.is_some() {
                assert_eq!(bytes.pos, bits.pos);
            }
        }
    }
}

#[test]
fn packet_headers_and_frame_walk() {
    // Two packets: frame A (100 bits) and B (16300 bits, crossing into
    // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
    // padding.
    let mut data = vec![0xffu8; 2 * PACKET_BYTES];
    let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
    let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
    let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
        for i in 0..width as usize {
            let bit = (value >> (width as usize - 1 - i)) & 1;
            let p = at + i;
            data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    for &(at, v, w) in &bits {
        put(&mut data, at, v, w);
    }
    put(&mut data, 32, 100, 15);
    put(&mut data, 132, 16300, 15);
    let c_start = PACKET_BITS + 32 + 48;
    put(&mut data, c_start, 60, 15);
    let a = read_frame(&data, 32).unwrap();
    assert_eq!((a.bits, a.next), (100, Some(132)));
    let b = read_frame(&data, 132).unwrap();
    assert_eq!((b.bits, b.next), (16300, Some(c_start)));
    // Its last bits come from after packet 1's header.
    assert_eq!(b.data.len(), 16300usize.div_ceil(8));
    assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
    let c = read_frame(&data, c_start).unwrap();
    assert_eq!(c.bits, 60);
    // C was packet 1's only frame: the next would be in packet 2.
    assert_eq!(c.next, None);
}

/// `read_frame` from any bit of a buffer of noise and past it, and
/// `packet` at any index: a frame read stays inside its limits.
#[test]
fn noise_offsets_read_a_frame_or_nothing() {
    let mut noise = Noise(0x6a09_e667_f3bc_c908);
    for round in 0..24 {
        let packets = 1 + round % 3;
        let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
        let all = data.len() * 8;
        let edges = [
            0,
            1,
            HEADER_BITS - 1,
            HEADER_BITS,
            PACKET_BITS - LENGTH_BITS as usize,
            PACKET_BITS - 1,
            PACKET_BITS,
            all - 1,
            all,
            all + 1,
            usize::MAX / 2,
            usize::MAX - PACKET_BITS + 1,
            usize::MAX,
        ];
        let mut starts = edges.to_vec();
        starts.extend((0..32).map(|_| noise.below(all)));
        for start in starts {
            if let Some(frame) = read_frame(&data, start) {
                let lengths = LENGTH_BITS as usize + 1..0x7fff;
                assert!(lengths.contains(&frame.bits), "start {start}");
                assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                if let Some(next) = frame.next {
                    assert!(next > start && next / 8 < data.len(), "start {start}");
                }
            }
        }
        let far = usize::MAX / PACKET_BYTES;
        for index in [0, packets - 1, packets, far, usize::MAX] {
            assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
        }
    }
}

/// Walks and decodes saved input buffers (`LARP_XMA_STREAMS=<dir>` of
/// `*.xma` files with their `*.ctx` context words, made outside the
/// repository): the frames walked from the first packet must be the
/// frames the packet headers count, and every frame must decode.
#[test]
#[ignore = "needs streams outside the repository"]
fn walks_saved_streams() {
    let dir = std::env::var("LARP_XMA_STREAMS").unwrap();
    let mut bad = 0;
    let mut streams = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "xma") {
            continue;
        }
        streams += 1;
        let data = std::fs::read(&path).unwrap();
        let counted: u32 = (0..data.len() / PACKET_BYTES)
            .map(|i| packet(&data, i).unwrap().frames)
            .sum();
        // Context word 1: sample rate in bits 27-28, stereo in bit 29.
        let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
        let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
        let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
        let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
        let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
        let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
        while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
            pcm.clear();
            errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
            peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
            walked += 1;
            at = frame.next;
        }
        println!(
            "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
            path.display(),
            data.len() / PACKET_BYTES
        );
        bad += u32::from(walked != counted || errors > 0);
    }
    assert!(streams > 0, "LARP_XMA_STREAMS contains no .xma files");
    assert_eq!(bad, 0);
}

#[test]
fn read_frame_into_reuses_buffer_and_matches_read_frame() {
    let mut data = vec![0u8; 2 * PACKET_BYTES];
    // Two packets with header frames=2, first_frame_bit=0, skip=0.
    data[0..4].copy_from_slice(&(2u32 << 26).to_be_bytes());
    data[PACKET_BYTES..PACKET_BYTES + 4].copy_from_slice(&(1u32 << 26).to_be_bytes());
    // Write two simple frames in packet 0 at bit 32 (40 bits) and bit 72 (48 bits).
    let write_len = |buf: &mut [u8], bit_pos: usize, len: u16| {
        for b in 0..15 {
            let bit = ((len >> (14 - b)) & 1) as u8;
            let p = bit_pos + b;
            buf[p / 8] |= bit << (7 - (p % 8));
        }
    };
    write_len(&mut data, 32, 40);
    data[6] = 0xAB;
    write_len(&mut data, 72, 48);
    data[12] = 0xCD;
    let mut scratch = Vec::new();
    let m0 = read_frame_into(&data, 32, &mut scratch).unwrap();
    let f0 = read_frame(&data, 32).unwrap();
    assert_eq!((m0.bits, m0.start, m0.next), (f0.bits, f0.start, f0.next));
    assert_eq!(scratch, f0.data);
    let cap = scratch.capacity();
    let m1 = read_frame_into(&data, m0.next.unwrap(), &mut scratch).unwrap();
    let f1 = read_frame(&data, f0.next.unwrap()).unwrap();
    assert_eq!((m1.bits, m1.start, m1.next), (f1.bits, f1.start, f1.next));
    assert_eq!(scratch, f1.data);
    assert_eq!(scratch.capacity(), cap);
}

#[test]
fn read_frame_into_reserves_need_before_reading_bytes() {
    // Truncated buffer with a valid 512-bit (64-byte) frame header at bit 32:
    // byte reading fails before pushing all 64 bytes, so `scratch.capacity() >= 64`
    // proves `read_frame_into` reserved `need` up front rather than `need - cap`.
    let mut truncated = vec![0u8; 8];
    put_bits(&mut truncated, HEADER_BITS, LENGTH_BITS, 512);
    let need = 512usize.div_ceil(8);
    let mut scratch = vec![0x5Au8; 40];
    let cap = scratch.capacity();
    assert!(cap > 0 && cap < need && need - cap < cap);
    assert!(read_frame_into(&truncated, HEADER_BITS, &mut scratch).is_none());
    assert!(scratch.is_empty());
    assert!(scratch.capacity() >= need);

    // Verify a valid 512-bit (64-byte) frame starting from cap=40 < need=64.
    let mut data = vec![0u8; PACKET_BYTES];
    put_bits(&mut data, 0, 32, 1 << 26);
    put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 512);
    data[6..68].fill(0x5A);
    let mut scratch = Vec::with_capacity(40);
    let cap = scratch.capacity();
    assert!(cap > 0 && cap < need && need - cap < cap);
    let meta = read_frame_into(&data, HEADER_BITS, &mut scratch).unwrap();
    let frame = read_frame(&data, HEADER_BITS).unwrap();
    assert_eq!((meta.bits, meta.start, meta.next), (frame.bits, frame.start, frame.next));
    assert_eq!(scratch, frame.data);
    assert!(scratch.capacity() >= need);
}

