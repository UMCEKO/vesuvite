//! Parity of the optimized convolution against the frozen base implementation, plus a microbench.

use super::reference::RefConv;
use super::*;
use std::hint::black_box;
use std::time::Instant;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn make_ir(partitions: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..partitions * FFT_SIZE)
        .map(|i| rng.next() * 0.5 / (1.0 + (i / FFT_SIZE) as f32))
        .collect()
}

fn conv_for(ir: &[f32]) -> ConvolutionState {
    let desc = StreamDesc {
        kind: CONVOLUTION,
        options: 0,
        frames: BLOCK_SIZE as u32,
        channels: 1,
        ir_floats: ir.len() as u32,
        ir: ir.as_ptr(),
    };
    ConvolutionState::from_desc(&desc).expect("mono 1024 convolution")
}

fn worst_error(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0.0f32, |m, (g, w)| m.max((g - w).abs() / scale))
}

#[test]
fn convolution_matches_frozen_reference_across_partition_counts() {
    let mut worst = 0.0f32;
    for (partitions, seed) in [(1usize, 1u64), (2, 2), (3, 3), (7, 4), (16, 5), (64, 6)] {
        let ir = make_ir(partitions, seed);
        let mut new = conv_for(&ir);
        let mut old = RefConv::new(&ir);
        assert_eq!(new.num_partitions, old.num_partitions);
        let mut rng = Lcg(seed ^ 0xABCD);
        for block in 0..(2 * partitions + 5) {
            let input: Vec<f32> = (0..BLOCK_SIZE).map(|_| rng.next()).collect();
            let gains = [0.25 + 0.01 * block as f32, 1.0 - 0.02 * block as f32];
            let (mut got, mut want) = (vec![0.0; BLOCK_SIZE], vec![0.0; BLOCK_SIZE]);
            new.process(&input, &mut got, gains);
            old.process(&input, &mut want, gains);
            let err = worst_error(&got, &want);
            worst = worst.max(err);
            assert!(err <= 1e-5, "P={partitions} block {block}: worst relative error {err}");
        }
    }
    eprintln!("dsp convolution max relative error vs reference: {worst:e}");
}

fn spectrum_input(seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..BLOCK_SIZE).map(|_| rng.next()).collect()
}

#[test]
fn forward_real_matches_the_full_complex_transform() {
    let plan = fft_plan();
    let reference = super::reference::RefPlan::new();
    let mut worst = 0.0f32;
    for seed in 1..6 {
        let input = spectrum_input(seed);
        let mut want_re = [0.0f32; FFT_SIZE];
        let mut want_im = [0.0f32; FFT_SIZE];
        want_re[..BLOCK_SIZE].copy_from_slice(&input);
        reference.fft(&mut want_re, &mut want_im, false);
        let (mut zr, mut zi) = ([0.0f32; CFFT_SIZE], [0.0f32; CFFT_SIZE]);
        let (mut got_re, mut got_im) = ([0.0f32; HALF_BINS], [0.0f32; HALF_BINS]);
        forward_real(plan, &input, &mut zr, &mut zi, &mut got_re, &mut got_im);
        worst = worst.max(worst_error(&got_re, &want_re[..HALF_BINS]));
        worst = worst.max(worst_error(&got_im, &want_im[..HALF_BINS]));
    }
    eprintln!("forward_real max relative error vs complex FFT: {worst:e}");
    assert!(worst <= 1e-5, "{worst}");
}

#[test]
fn inverse_real_matches_the_mirrored_complex_transform() {
    let plan = fft_plan();
    let reference = super::reference::RefPlan::new();
    let mut worst = 0.0f32;
    for seed in 1..6 {
        let mut rng = Lcg(seed);
        let y_re: [f32; HALF_BINS] = std::array::from_fn(|_| rng.next());
        let y_im: [f32; HALF_BINS] = std::array::from_fn(|_| rng.next());
        let mut want_re = [0.0f32; FFT_SIZE];
        let mut want_im = [0.0f32; FFT_SIZE];
        want_re[..HALF_BINS].copy_from_slice(&y_re);
        want_im[..HALF_BINS].copy_from_slice(&y_im);
        for b in 1..HALF_BINS {
            want_re[FFT_SIZE - b] = want_re[b];
            want_im[FFT_SIZE - b] = -want_im[b];
        }
        want_re[HALF_BINS] = 0.0;
        want_im[HALF_BINS] = 0.0;
        reference.fft(&mut want_re, &mut want_im, true);
        let (mut zr, mut zi) = ([0.0f32; CFFT_SIZE], [0.0f32; CFFT_SIZE]);
        inverse_real(plan, &y_re, &y_im, &mut zr, &mut zi);
        let got: Vec<f32> = zr.iter().zip(&zi).flat_map(|(&r, &i)| [r, i]).collect();
        worst = worst.max(worst_error(&got, &want_re));
    }
    eprintln!("inverse_real max relative error vs complex FFT: {worst:e}");
    assert!(worst <= 1e-5, "{worst}");
}

#[test]
fn complex_fft_roundtrips() {
    let plan = fft_plan();
    let orig_re: [f32; CFFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
    let orig_im: [f32; CFFT_SIZE] = std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
    let (mut re, mut im) = (orig_re, orig_im);
    fft(plan, &mut re, &mut im, false);
    fft(plan, &mut re, &mut im, true);
    let inv_n = 1.0 / (CFFT_SIZE as f32);
    for i in 0..CFFT_SIZE {
        assert!((re[i] * inv_n - orig_re[i]).abs() < 1e-4 && (im[i] * inv_n - orig_im[i]).abs() < 1e-4, "bin {i}");
    }
}

#[test]
fn accumulate_is_bit_exact_for_any_partition_count_and_head() {
    for n in [1usize, 2, 3, 4, 5, 8, 9] {
        let ir = make_ir(n, n as u64);
        let mut conv = conv_for(&ir);
        let mut rng = Lcg(n as u64 * 31);
        conv.ring_re.iter_mut().for_each(|v| *v = rng.next());
        conv.ring_im.iter_mut().for_each(|v| *v = rng.next());
        for head in 0..n {
            conv.accumulate(head);
            let mut want_re = [0.0f32; HALF_BINS];
            let mut want_im = [0.0f32; HALF_BINS];
            for k in 0..n {
                let slot = (head + n - k) % n;
                for b in 0..HALF_BINS {
                    let (xr, xi) = (conv.ring_re[slot * HALF_BINS + b], conv.ring_im[slot * HALF_BINS + b]);
                    let (hr, hi) = (conv.ir_re[k * HALF_BINS + b], conv.ir_im[k * HALF_BINS + b]);
                    want_re[b] += xr * hr - xi * hi;
                    want_im[b] += xr * hi + xi * hr;
                }
            }
            assert!(conv.acc_re.iter().zip(&want_re).all(|(a, b)| a.to_bits() == b.to_bits()), "n={n} head={head} re");
            assert!(conv.acc_im.iter().zip(&want_im).all(|(a, b)| a.to_bits() == b.to_bits()), "n={n} head={head} im");
        }
    }
}

#[test]
fn portable_and_dispatched_paths_agree_bit_for_bit() {
    let ir = make_ir(6, 5);
    let (mut dispatched, mut portable) = (conv_for(&ir), conv_for(&ir));
    for seed in 0..9 {
        let input = spectrum_input(seed);
        let (mut a, mut b) = (vec![0.0; BLOCK_SIZE], vec![0.0; BLOCK_SIZE]);
        dispatched.process(&input, &mut a, [0.3, 0.9]);
        portable.process_portable(&input, &mut b, [0.3, 0.9]);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "block {seed}");
    }
}

#[test]
fn convolution_silence_and_impulse_match_reference() {
    let ir = make_ir(5, 9);
    let mut new = conv_for(&ir);
    let mut old = RefConv::new(&ir);
    let mut impulse = vec![0.0f32; BLOCK_SIZE];
    impulse[0] = 1.0;
    let zeros = vec![0.0f32; BLOCK_SIZE];
    for block in 0..12 {
        let input = if block == 0 { &impulse } else { &zeros };
        let (mut got, mut want) = (vec![0.0; BLOCK_SIZE], vec![0.0; BLOCK_SIZE]);
        new.process(input, &mut got, [1.0, 1.0]);
        old.process(input, &mut want, [1.0, 1.0]);
        assert!(worst_error(&got, &want) <= 1e-5, "block {block}");
    }
}

fn ns_per_call(mut f: impl FnMut()) -> f64 {
    for _ in 0..300 {
        f();
    }
    let iterations = 1000u32;
    let mut best = f64::MAX;
    for _ in 0..9 {
        let start = Instant::now();
        for _ in 0..iterations {
            f();
        }
        best = best.min(start.elapsed().as_nanos() as f64 / f64::from(iterations));
    }
    best
}

#[test]
#[ignore = "microbench: cargo test --release -- --ignored --nocapture"]
fn bench_dsp_process_and_submit() {
    let mut rng = Lcg(77);
    let input: Vec<f32> = (0..BLOCK_SIZE).map(|_| rng.next()).collect();
    let mut output = vec![0.0f32; BLOCK_SIZE];
    for partitions in [1usize, 8, 32, 96] {
        let ir = make_ir(partitions, 3);
        let mut old = RefConv::new(&ir);
        let mut new = conv_for(&ir);
        let before = ns_per_call(|| old.process(black_box(&input), black_box(&mut output), [0.5, 1.0]));
        let after = ns_per_call(|| new.process(black_box(&input), black_box(&mut output), [0.5, 1.0]));
        eprintln!("dsp process P={partitions:<3} before {before:>9.0} ns/call  after {after:>9.0} ns/call  x{:.2}", before / after);
    }
    let ir = make_ir(32, 3);
    let mut dsp_mem = vec![0u8; 0x1_0000];
    let mut dsp = std::ptr::null_mut();
    assert_eq!(XDspConnectWithMaximumStreamLimit(dsp_mem.as_mut_ptr().cast(), 0x1_0000, 1, 4, 1, &mut dsp), S_OK);
    let desc = StreamDesc {
        kind: CONVOLUTION,
        options: 0,
        frames: BLOCK_SIZE as u32,
        channels: 1,
        ir_floats: ir.len() as u32,
        ir: ir.as_ptr(),
    };
    let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
    assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
    let cmd = Command { gains: [0.5, 1.0], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
    let mut ticket = 0u32;
    let submit = ns_per_call(|| {
        black_box(XDspSubmitCommand(stream, &cmd, &mut ticket));
    });
    eprintln!("dsp XDspSubmitCommand P=32 {submit:>9.0} ns/call (after only; submit adds status publication to process)");
    assert_eq!(XDspDeactivate(stream), S_OK);
    assert_eq!(XDspDisconnect(dsp), S_OK);
}
