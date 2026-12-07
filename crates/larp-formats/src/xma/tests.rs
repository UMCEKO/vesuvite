use super::*;

mod decode;
mod walk;

/// Writes `value` as `n` bits, MSB first, at bit `pos`.
fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
    for i in 0..n as usize {
        if value >> (n as usize - 1 - i) & 1 == 1 {
            data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
        }
    }
}

/// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
/// the standard formula, negated).
fn imdct_reference(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    (0..n)
        .map(|j| {
            let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
            -(input
                .iter()
                .enumerate()
                .map(|(k, &x)| x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos())
                .sum::<f64>() as f32)
        })
        .collect()
}

#[test]
fn fast_imdct_matches_the_direct_sum() {
    for n in [128usize, 256, 512] {
        let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
        let mut fast = vec![0f32; n];
        imdct_half(&input, &mut fast, 1.0);
        let reference = imdct_reference(&input);
        for (a, b) in fast.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
        }
    }
}

/// The transform as it was before [`Rotations`]: every rotation worked
/// out again on each call, the FFT on two fresh buffers.
fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    let m = n / 2;
    let mut re = vec![0f64; m];
    let mut im = vec![0f64; m];
    for k in 0..m {
        let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
        let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
        (re[k], im[k]) = (a * c - b * s, a * s + b * c);
    }
    let mut j = 0;
    for i in 1..m {
        let mut bit = m >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= m {
        let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
        for start in (0..m).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
        }
        len <<= 1;
    }
    for k in 0..m {
        let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
        let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
        out[n - 1 - 2 * k] = (wr as f32) * scale;
        out[2 * k] = -(wi as f32) * scale;
    }
}

/// Pseudo-random coefficients spread over many magnitudes, as dequantised
/// subframes are.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            mantissa * 2f32.powi((state % 24) as i32 - 4)
        })
        .collect()
}

/// The tables change nothing: every subframe size (and sizes the decoder
/// never uses, which build their tables on the spot) gives the bits the
/// untabled transform gives.
#[test]
fn tabled_imdct_gives_the_same_bits() {
    for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
        for seed in 0..16 {
            let input = noise(n, seed * 7919 + n as u64);
            let scale = 2.0 / n as f32 / 32768.0;
            let mut tabled = vec![0f32; n];
            let mut untabled = vec![0f32; n];
            imdct_half(&input, &mut tabled, scale);
            imdct_half_untabled(&input, &mut untabled, scale);
            let tabled: Vec<u32> = tabled.iter().map(|v| v.to_bits()).collect();
            let untabled: Vec<u32> = untabled.iter().map(|v| v.to_bits()).collect();
            assert_eq!(tabled, untabled, "n {n}, seed {seed}");
        }
    }
    let mut out = [0f32; 0];
    imdct_half(&[], &mut out, 1.0);
}

/// The cached tables are the ones the sizes ask for.
#[test]
fn cached_rotations_match_their_sizes() {
    for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
        let fresh = Rotations::new(n);
        assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
        assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
        assert_eq!(r.reversed, fresh.reversed);
        assert_eq!(
            (&r.twiddle_re, &r.twiddle_im),
            (&fresh.twiddle_re, &fresh.twiddle_im)
        );
        assert_eq!(r.pre_re.len(), n / 2);
        assert_eq!(r.twiddle_re.len(), n / 2 - 1);
        // The order is a permutation that undoes itself.
        for (i, &to) in r.reversed.iter().enumerate() {
            assert_eq!(r.reversed[to as usize] as usize, i);
        }
    }
}

/// Release benchmark of one inverse transform per subframe size, tabled
/// against untabled:
/// `cargo test --release -p larp-formats imdct_throughput -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn imdct_throughput() {
    for n in [128usize, 256, 512] {
        let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
        let mut out = vec![0f32; n];
        let rounds = 20_000;
        let mut time = |f: fn(&[f32], &mut [f32], f32)| {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let started = std::time::Instant::now();
                for i in 0..rounds {
                    f(
                        std::hint::black_box(&inputs[i % inputs.len()]),
                        &mut out,
                        1.0,
                    );
                    std::hint::black_box(&out);
                }
                best = best.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
            }
            best
        };
        let before = time(imdct_half_untabled);
        let after = time(imdct_half);
        println!(
            "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
            before / after
        );
    }
}

/// Every 2-level O(1) VLC table gives the exact same symbol and bit length
/// as prefix binary search on every code boundary and across random inputs.
#[test]
fn vlc_tables_match_prefix_binary_search() {
    let c = codes();
    let tables = [
        &c.scale,
        &c.scale_rl,
        &c.coef[0],
        &c.coef[1],
        &c.vec4,
        &c.vec2,
        &c.vec1,
    ];
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    for t in tables {
        let mut probes = Vec::with_capacity(t.codes.len() * 3 + 4096);
        for &(code, _, _) in &t.codes {
            probes.push(code.wrapping_sub(1));
            probes.push(code);
            probes.push(code.wrapping_add(1));
        }
        for _ in 0..4096 {
            probes.push(noise.next() as u32);
        }
        for v in probes {
            let i = t.codes.partition_point(|entry| entry.0 <= v) - 1;
            let (_, exp_len, exp_sym) = t.codes[i];
            let data = v.to_be_bytes();
            let mut bits = Bits {
                data: &data,
                pos: 0,
                end: 32,
            };
            let got_sym = t.read(&mut bits);
            assert_eq!((got_sym, bits.pos), (exp_sym, exp_len as usize), "v={v:#010x}");
        }
    }
}

/// A valid 512-sample stereo frame exercising the tile header, scale
/// factors, vec4 and coefficient codes, the stereo transform and the
/// IMDCT: the decoder for it, the frame and its bits.
fn stereo_frame() -> (Decoder, Vec<u8>, usize) {
    let c = codes();
    let mut frame = vec![0u8; 512];
    let mut bw = 0usize;
    let put_at = |buf: &mut [u8], pos: &mut usize, bits: u32, n: u32| {
        set_bits(buf, *pos, n, bits);
        *pos += n as usize;
    };
    put_at(&mut frame, &mut bw, 0, LENGTH_BITS);
    put_at(&mut frame, &mut bw, 1, 1); // fixed
    put_at(&mut frame, &mut bw, 0, 1); // 512
    put_at(&mut frame, &mut bw, 0, 1); // post_proc_transform=false
    put_at(&mut frame, &mut bw, 0, 8); // drc
    put_at(&mut frame, &mut bw, 0, 1); // trim
    put_at(&mut frame, &mut bw, 0, 1); // ext fill
    put_at(&mut frame, &mut bw, 0, 1); // reserved
    put_at(&mut frame, &mut bw, 0, 1); // chan_xform outer
    put_at(&mut frame, &mut bw, 0, 1); // transform=true
    put_at(&mut frame, &mut bw, 1, 1); // transform_band all true
    put_at(&mut frame, &mut bw, 1, 1); // ch0 transmit_coefs
    put_at(&mut frame, &mut bw, 1, 1); // ch1 transmit_coefs
    put_at(&mut frame, &mut bw, 1, 1); // transmit_num_vec_coeffs=true
    put_at(&mut frame, &mut bw, 16, 8); // ch0 num_vec_coeffs = 64
    put_at(&mut frame, &mut bw, 16, 8); // ch1 num_vec_coeffs = 64
    put_at(&mut frame, &mut bw, 0, 6); // quant_step delta=0
    put_at(&mut frame, &mut bw, 0, 3); // modifier_len=0
    put_at(&mut frame, &mut bw, 0, 1); // ch0 mod=false
    put_at(&mut frame, &mut bw, 0, 1); // ch1 mod=false
    let decoder = Decoder::new(2, 48_000);
    let bands = decoder.num_sfb[0];
    // Scale factors: 2 channels x `bands` bands, code 1 is delta=0.
    put_at(&mut frame, &mut bw, 0, 2); // ch0 sf step=1
    put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
    put_at(&mut frame, &mut bw, 0, 2); // ch1 sf step=1
    put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
    let &(c0_end, c0_end_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 1).unwrap();
    let &(c0_nz, c0_nz_len, _) = c.coef[0].codes.iter().find(|c| c.2 > 1).unwrap();
    let &(v4_nz, v4_nz_len, v4_sym) = c.vec4.codes.iter().find(|c| c.2 > 0).unwrap();
    let nz_v4: u32 = [0, 4, 8, 12].into_iter().filter(|sh| (v4_sym >> sh) & 0xf != 0).count() as u32;
    for _ in 0..2 {
        put_at(&mut frame, &mut bw, 0, 1); // table=0
        for _ in 0..16 {
            put_at(&mut frame, &mut bw, v4_nz >> (32 - v4_nz_len), v4_nz_len as u32);
            put_at(&mut frame, &mut bw, 0xA & ((1 << nz_v4) - 1), nz_v4);
        }
        for _ in 0..16 {
            put_at(&mut frame, &mut bw, c0_nz >> (32 - c0_nz_len), c0_nz_len as u32);
            put_at(&mut frame, &mut bw, 1, 1);
        }
        put_at(&mut frame, &mut bw, c0_end >> (32 - c0_end_len), c0_end_len as u32);
    }
    let total_bits = bw + 8;
    set_bits(&mut frame, 0, LENGTH_BITS, total_bits as u32);
    (decoder, frame, total_bits)
}

/// Windowed MDCT blocks of a signal, put back together the way the
/// decoder does (half IMDCT, then window and overlap), give the signal.
#[test]
fn imdct_and_window_reconstruct_a_signal() {
    let n = 256;
    let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    // The 2n-sample sine window; its rising half is `sine_window(n)`.
    let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
    let mut out = vec![0f32; n * 7];
    for block in 0..5 {
        let base = block * n;
        let coeffs: Vec<f32> = (0..n)
            .map(|k| {
                (0..2 * n)
                    .map(|i| {
                        let t = i as f64 + 0.5 + n as f64 / 2.0;
                        // FFmpeg's forward MDCT pairs with its inverse
                        // by sign.
                        -signal[base + i] as f64
                            * window(i)
                            * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        // The half output is the middle of the 2n window.
        let at = base + n / 2;
        imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
        if block > 0 {
            window_overlap(&mut out[at - n / 2..at + n / 2], &sine_window(n));
        }
    }
    for i in n..5 * n {
        assert!((out[i] - signal[i]).abs() < 1e-3, "{i}: {} vs {}", out[i], signal[i]);
    }
}

/// Deterministic noise: xorshift64, as in BCPack's noise test.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
    /// mostly ones (2), which take other paths through a frame.
    fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                let r = self.next();
                let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                match density {
                    0 => a,
                    1 => a & b & c,
                    _ => a | b | c,
                }
            })
            .collect()
    }
}

/// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
    for i in 0..n as usize {
        let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
        data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
    }
}

/// `packets` packets of one stream: back-to-back frames of noise after
/// their length fields, 300 to 4299 bits long (so every packet but the
/// last has a frame start, and at most 55 do), then padding of ones.
/// The headers count the frames that begin in each packet. Also gives
/// the number of frames.
fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
    const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
    let mut data = noise.bytes(packets * PACKET_BYTES, density);
    // Where payload bit `q` of the stream is in the buffer.
    let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
    let mut headers = vec![(0u32, 0u32); packets];
    let (mut q, mut frames) = (0, 0);
    loop {
        let len = 300 + noise.below(4000);
        if q + len > packets * PAYLOAD {
            break;
        }
        let header = &mut headers[q / PAYLOAD];
        if header.0 == 0 {
            header.1 = (q % PAYLOAD) as u32;
        }
        header.0 += 1;
        for i in 0..LENGTH_BITS {
            let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
            set_bits(&mut data, at(q + i as usize), 1, bit);
        }
        q += len;
        frames += 1;
    }
    for padding in q..packets * PAYLOAD {
        set_bits(&mut data, at(padding), 1, 1);
    }
    for (p, &(count, first)) in headers.iter().enumerate() {
        set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
    }
    (data, frames)
}
