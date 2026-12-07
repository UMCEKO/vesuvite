use super::*;

/// A decoder resumed from another's carry goes on as that one would:
/// the same overlap (to one 16-bit step) and block lengths, so the same
/// tail; other channel counts and bad block lengths are refused.
#[test]
fn a_carried_stream_goes_on_in_another_decoder() {
    let mut first = Decoder::new(2, 48_000);
    for c in 0..2 {
        first.ch[c].prev_block_len = 256 >> c;
        for i in 0..FRAME_SAMPLES / 2 {
            first.ch[c].out[i] = ((i as f32 / 40.0).sin() * 0.5) * if c == 0 { 1.0 } else { -0.25 };
        }
    }
    let carry = first.carry();
    assert_eq!((carry.block_len, carry.samples.len()), ([256, 128], FRAME_SAMPLES));
    let mut next = Decoder::new(2, 48_000);
    assert!(next.resume(&carry));
    assert_eq!((next.ch[0].prev_block_len, next.ch[1].prev_block_len), (256, 128));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    first.flush(&mut a);
    next.flush(&mut b);
    assert!(a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 1), "the same tail");
    assert!(a.iter().any(|&s| s != 0));

    assert!(!Decoder::new(1, 48_000).resume(&carry), "another channel count");
    let bad = Carry { block_len: [100, 256], ..carry };
    assert!(!Decoder::new(2, 48_000).resume(&bad), "not a block length");
}

/// What a hand-built stereo frame decodes to, pinned in source: the
/// other decode tests check sizes and that noise does not panic, so a
/// wrong scale, quantiser step or stereo transform still passed them.
/// The second decode of the frame is a whole one (the first overlaps
/// silence). Its channels are compared by their energy and a few
/// samples, with room for float rounding.
#[test]
fn a_stereo_frame_decodes_to_its_pinned_samples() {
    let (mut decoder, frame, bits) = stereo_frame();
    let mut pcm = Vec::new();
    decoder.decode(&frame, bits, &mut pcm).unwrap();
    pcm.clear();
    decoder.decode(&frame, bits, &mut pcm).unwrap();
    assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
    let energy = |ch: usize| pcm.iter().skip(ch).step_by(2).map(|&s| i64::from(s).pow(2)).sum::<i64>();
    // The two channels carry the same coefficients: the stereo transform
    // (`(l - r, l + r)`) leaves the first silent and doubles the second.
    assert_eq!(energy(0), 0);
    let (got, want) = (energy(1), 1_250_019_378i64);
    assert!((got - want).abs() <= want / 1000, "energy {got}, pinned {want}");
    for (i, want) in [(0, -5), (1, 9), (64, -10), (255, 1645), (256, 3816), (511, 12)] {
        let got = pcm[2 * i + 1];
        assert!((i32::from(got) - want).abs() <= 2, "sample {i}: {got}, pinned {want}");
    }
}

/// Baseline/comparison benchmark for XMA frame extraction, VLC lookups,
/// and valid stereo frame decoding:
/// `cargo test --release -p larp-formats xma_throughput -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn xma_throughput() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let (stream, written) = noise_stream(&mut noise, 64, 0);
    let first_at = HEADER_BITS + packet(&stream, 0).unwrap().first_frame_bit as usize;
    let rounds = 400;
    let mut best_walk = f64::MAX;
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            let mut at = Some(first_at);
            let mut n = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&stream, bit)) {
                std::hint::black_box(frame.data.len());
                n += 1;
                at = frame.next;
            }
            assert_eq!(n, written);
        }
        best_walk = best_walk.min(started.elapsed().as_secs_f64() * 1e9 / (rounds * written) as f64);
    }

    // VLC hot loop benchmark over pseudo-random 32-bit prefixes across all 7 tables.
    let c = codes();
    let tables = [&c.scale, &c.scale_rl, &c.coef[0], &c.coef[1], &c.vec4, &c.vec2, &c.vec1];
    let vlc_buf = noise.bytes(4096, 0);
    let vlc_iters = 50_000;
    let mut best_vlc = f64::MAX;
    for _ in 0..5 {
        let mut sum = 0i64;
        let started = std::time::Instant::now();
        for step in 0..vlc_iters {
            let mut b = Bits {
                data: &vlc_buf,
                pos: (step * 17) % ((vlc_buf.len() - 8) * 8),
                end: vlc_buf.len() * 8,
            };
            for t in tables {
                sum = sum.wrapping_add(i64::from(t.read(&mut b)));
            }
        }
        std::hint::black_box(sum);
        best_vlc = best_vlc.min(started.elapsed().as_secs_f64() * 1e9 / (vlc_iters * tables.len()) as f64);
    }

    let (mut decoder, frame, total_bits) = stereo_frame();
    let mut pcm = Vec::with_capacity(FRAME_SAMPLES * 2);
    decoder.decode(&frame, total_bits, &mut pcm).unwrap();

    let decode_rounds = 10_000;
    let mut best_dec = f64::MAX;
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..decode_rounds {
            pcm.clear();
            let _ = decoder.decode(std::hint::black_box(&frame), total_bits, &mut pcm);
            std::hint::black_box(&pcm);
        }
        best_dec = best_dec.min(started.elapsed().as_secs_f64() * 1e9 / decode_rounds as f64);
    }
    println!("xma: read_frame {best_walk:.1} ns/frame | vlc {best_vlc:.2} ns/sym | decode {best_dec:.0} ns/frame");
}

/// Packets of noise, streams of frames of noise, and such streams with
/// headers and bits damaged: walking the frames from the first packet
/// and decoding each, mono and stereo, gives a frame of samples per
/// frame and ends within the frames the buffer can hold (each is over
/// 15 bits and the walk only moves on).
#[test]
fn noise_packets_walk_and_decode() {
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    for round in 0..60 {
        let packets = 1 + round % 4;
        let density = [0, 0, 1, 2][round / 3 % 4];
        let (mut data, written) = match round % 3 {
            0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
            _ => noise_stream(&mut noise, packets, density),
        };
        if round % 3 == 2 {
            for _ in 0..1 + noise.below(3) {
                let p = noise.below(packets);
                set_bits(&mut data, p * PACKET_BITS, 32, noise.next() as u32);
            }
            for _ in 0..noise.below(16) {
                let bit = noise.below(data.len() * 8);
                data[bit / 8] ^= 0x80 >> (bit % 8);
            }
        }
        let budget = data.len() * 8 / 16;
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let per_frame = FRAME_SAMPLES * channels;
            let (mut pcm, mut frames) = (Vec::new(), 0);
            let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                frames += 1;
                let moves_on = frame.next.is_none_or(|next| next > frame.start);
                assert!(frames <= budget && moves_on, "round {round}");
                let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                at = frame.next;
            }
            if round % 3 == 1 {
                // A clean stream: every frame is walked.
                assert_eq!(frames, written, "round {round}");
            }
            decoder.flush(&mut pcm);
            assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
        }
    }
}

/// Frames of noise, mono and stereo at each sample rate, with bit
/// counts up to the end of the data: every decode gives one frame of
/// samples, whether the frame decodes or not.
#[test]
fn noise_frames_decode_to_a_frame_of_samples() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    for channels in [1, 2] {
        for rate in [24_000, 32_000, 44_100, 48_000] {
            let mut decoder = Decoder::new(channels, rate);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                let bits = match round % 2 {
                    0 => data.len() * 8,
                    _ => noise.below(data.len() * 8 + 1),
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, {rate} Hz, round {round}"
                );
                if round % 16 == 15 {
                    decoder.reset();
                }
            }
            pcm.clear();
            decoder.flush(&mut pcm);
            assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
        }
    }
}

/// Bit counts past the end of a frame's data, up to `usize::MAX`: the
/// decoding ends, with a frame of samples. A stereo tile header that ran
/// out of data used to loop on the zeros past it for good (found by
/// this test).
#[test]
fn noise_frames_with_bit_counts_past_the_data() {
    let mut noise = Noise(0xd1b5_4a32_d192_ed03);
    for channels in [1, 2] {
        let mut decoder = Decoder::new(channels, 48_000);
        let mut pcm = Vec::new();
        for round in 0..48 {
            let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
            let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
            let bits = match round % 3 {
                0 => data.len() * 8 + 1 + noise.below(1 << 16),
                1 => usize::MAX / 2 + noise.below(1 << 20),
                _ => usize::MAX,
            };
            pcm.clear();
            let _ = decoder.decode(&data, bits, &mut pcm);
            assert_eq!(
                pcm.len(),
                FRAME_SAMPLES * channels,
                "{channels} channels, round {round}"
            );
        }
    }
}

/// Decodes a stream's packets and compares with a reference decode of
/// the same file (16-bit PCM): `LARP_XMA_REFERENCE=<dir>` holding
/// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
/// outside the repository).
#[test]
#[ignore = "needs reference files outside the repository"]
fn matches_a_reference_decoder() {
    let dir = std::path::PathBuf::from(std::env::var("LARP_XMA_REFERENCE").unwrap());
    for (name, channels) in [("mono", 1), ("stereo", 2)] {
        let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
        let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect();
        let mut decoder = Decoder::new(channels, 48_000);
        let mut pcm = Vec::new();
        let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
        let mut errors = 0;
        while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
            errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
            at = frame.next;
        }
        // Find the decoder delay, then measure the error.
        let best = (0..2048 / channels)
            .map(|d| {
                let n = reference.len().min(pcm.len() - d * channels);
                let e: f64 = (0..n)
                    .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                    .sum();
                (e, d, n)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
        let snr = 10.0 * (signal / best.0.max(1.0)).log10();
        println!(
            "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
            pcm.len() / channels,
            best.1
        );
        assert!(errors == 0 && snr > 40.0);
    }
}

#[test]
fn bad_frame_in_later_subframe_outputs_silence() {
    let c = codes();
    let mut frame = vec![0u8; 64];
    let mut bw = 0usize;
    let put_at = |buf: &mut [u8], pos: &mut usize, bits: u32, n: u32| {
        set_bits(buf, *pos, n, bits);
        *pos += n as usize;
    };
    put_at(&mut frame, &mut bw, 0, LENGTH_BITS);
    put_at(&mut frame, &mut bw, 1, 1); // fixed
    put_at(&mut frame, &mut bw, 1, 1);
    put_at(&mut frame, &mut bw, 0, 1); // subframe 0 = 256 samples
    put_at(&mut frame, &mut bw, 1, 1);
    put_at(&mut frame, &mut bw, 0, 1); // subframe 1 = 256 samples
    put_at(&mut frame, &mut bw, 0, 8); // drc
    put_at(&mut frame, &mut bw, 0, 1); // trim
    // Subframe 0: valid 256-sample subframe with a non-zero coefficient so
    // `window_overlap` writes non-zero samples into `ch[0].out[..FRAME_SAMPLES / 2]`.
    put_at(&mut frame, &mut bw, 0, 1); // ext fill
    put_at(&mut frame, &mut bw, 0, 1); // reserved = 0
    put_at(&mut frame, &mut bw, 1, 1); // transmit_coefs = true
    put_at(&mut frame, &mut bw, 1, 1); // transmit_num_vec_coeffs = true
    let vec_bits = log2(256usize.div_ceil(4)) + 1;
    put_at(&mut frame, &mut bw, 0, vec_bits); // num_vec_coeffs = 0
    put_at(&mut frame, &mut bw, 20, 6); // quant_step delta = +20
    let mut dec = Decoder::new(1, 48_000);
    let bands = dec.num_sfb[1];
    put_at(&mut frame, &mut bw, 0, 2); // sf step = 1
    put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32); // all deltas = 0
    let &(c0_nz, c0_nz_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 2).unwrap();
    let &(c0_end, c0_end_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 1).unwrap();
    put_at(&mut frame, &mut bw, 0, 1); // table = 0
    put_at(&mut frame, &mut bw, c0_nz >> (32 - c0_nz_len), c0_nz_len as u32);
    put_at(&mut frame, &mut bw, 1, 1); // positive sign
    put_at(&mut frame, &mut bw, c0_end >> (32 - c0_end_len), c0_end_len as u32);
    // Subframe 1: fail on the reserved bit after subframe 0 already ran.
    put_at(&mut frame, &mut bw, 0, 1); // ext fill
    put_at(&mut frame, &mut bw, 1, 1); // reserved = 1 -> Err("reserved bit")
    let total_bits = bw + 8;
    set_bits(&mut frame, 0, LENGTH_BITS, total_bits as u32);

    let mut out = Vec::new();
    assert!(dec.decode(&frame, total_bits, &mut out).is_err());
    assert_eq!((dec.ch[0].cur_subframe, dec.ch[0].prev_block_len), (1, 256));
    assert_eq!(out.len(), FRAME_SAMPLES);
    assert!(out.iter().all(|&s| s == 0));

    out.clear();
    dec.flush(&mut out);
    assert_eq!(out.len(), FRAME_SAMPLES / 2);
    assert!(out.iter().all(|&s| s == 0));

    // Even with non-zero prior overlap, a failing frame clears the whole channel output.
    let mut dec = Decoder::new(1, 48_000);
    dec.ch[0].out[..FRAME_SAMPLES / 2].fill(0.25);
    out.clear();
    assert!(dec.decode(&frame, total_bits, &mut out).is_err());
    assert_eq!(out.len(), FRAME_SAMPLES);
    assert!(out.iter().all(|&s| s == 0));
}
