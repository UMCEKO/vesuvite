//! Frozen copy of the pre-optimization convolution (base `018c3af`), the parity reference.

use super::{BLOCK_SIZE, FFT_LOG2, FFT_SIZE, HALF_BINS, IFFT_SCALE};

pub struct RefPlan {
    bit_rev: [u16; FFT_SIZE],
    fwd_re: Vec<f32>,
    fwd_im: Vec<f32>,
    inv_re: Vec<f32>,
    inv_im: Vec<f32>,
}

impl RefPlan {
    pub fn new() -> Self {
        let mut bit_rev = [0u16; FFT_SIZE];
        let shift = u16::BITS - FFT_LOG2;
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i as u16).reverse_bits() >> shift;
        }
        let (mut fwd_re, mut fwd_im, mut inv_re, mut inv_im) = (vec![], vec![], vec![], vec![]);
        for stage in 0..FFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_re.push(c);
                fwd_im.push(-s);
                inv_re.push(c);
                inv_im.push(s);
            }
        }
        Self { bit_rev, fwd_re, fwd_im, inv_re, inv_im }
    }

    pub fn fft(&self, re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE], inverse: bool) {
        for i in 0..FFT_SIZE {
            let j = self.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse {
            (self.inv_re.as_slice(), self.inv_im.as_slice())
        } else {
            (self.fwd_re.as_slice(), self.fwd_im.as_slice())
        };
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
        for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
            let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
            let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
            rc[0] = a0r + t0r;
            ic[0] = a0i + t0i;
            rc[2] = a0r - t0r;
            ic[2] = a0i - t0i;
            rc[1] = a1r + t1r;
            ic[1] = a1i + t1i;
            rc[3] = a1r - t1r;
            ic[3] = a1i - t1i;
        }
        for stage in 2..FFT_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr = &tw_re[(half - 1)..(half - 1 + half)];
            let wi = &tw_im[(half - 1)..(half - 1 + half)];
            for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
        }
    }
}

#[inline(always)]
fn butterfly_block(are: &mut [f32], aim: &mut [f32], bre: &mut [f32], bim: &mut [f32], wr: &[f32], wi: &[f32]) {
    let len = are.len().min(aim.len()).min(bre.len()).min(bim.len()).min(wr.len()).min(wi.len());
    let (are, aim, bre, bim) = (&mut are[..len], &mut aim[..len], &mut bre[..len], &mut bim[..len]);
    let (wr, wi) = (&wr[..len], &wi[..len]);
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        are[k] = ar + tr;
        aim[k] = ai + ti;
        bre[k] = ar - tr;
        bim[k] = ai - ti;
    }
}

pub struct RefConv {
    plan: RefPlan,
    ir_re: Vec<f32>,
    ir_im: Vec<f32>,
    pub num_partitions: usize,
    ring_re: Vec<f32>,
    ring_im: Vec<f32>,
    ring_head: usize,
    fft_re: Box<[f32; FFT_SIZE]>,
    fft_im: Box<[f32; FFT_SIZE]>,
}

impl RefConv {
    pub fn new(ir: &[f32]) -> Self {
        let num_partitions = ir.len() / FFT_SIZE;
        let mut ir_re = Vec::with_capacity(num_partitions * HALF_BINS);
        let mut ir_im = Vec::with_capacity(num_partitions * HALF_BINS);
        for p in 0..num_partitions {
            let part = &ir[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            for b in 0..HALF_BINS {
                ir_re.push(part[2 * b]);
                ir_im.push(part[2 * b + 1]);
            }
        }
        Self {
            plan: RefPlan::new(),
            ir_re,
            ir_im,
            num_partitions,
            ring_re: vec![0.0; num_partitions * HALF_BINS],
            ring_im: vec![0.0; num_partitions * HALF_BINS],
            ring_head: 0,
            fft_re: Box::new([0.0; FFT_SIZE]),
            fft_im: Box::new([0.0; FFT_SIZE]),
        }
    }

    pub fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        self.fft_re[..BLOCK_SIZE].copy_from_slice(&input[..BLOCK_SIZE]);
        self.fft_re[BLOCK_SIZE..].fill(0.0);
        self.fft_im.fill(0.0);
        self.plan.fft(&mut self.fft_re, &mut self.fft_im, false);

        let head = self.ring_head;
        let head_offset = head * HALF_BINS;
        self.ring_re[head_offset..head_offset + HALF_BINS].copy_from_slice(&self.fft_re[..HALF_BINS]);
        self.ring_im[head_offset..head_offset + HALF_BINS].copy_from_slice(&self.fft_im[..HALF_BINS]);

        let split = head_offset + HALF_BINS;
        let (ring_re_first, ring_re_second) = self.ring_re.split_at(split);
        let (ring_im_first, ring_im_second) = self.ring_im.split_at(split);
        let (ir_re_first, ir_re_second) = self.ir_re.split_at(split);
        let (ir_im_first, ir_im_second) = self.ir_im.split_at(split);

        let acc_re = &mut self.fft_re[..HALF_BINS];
        let acc_im = &mut self.fft_im[..HALF_BINS];
        acc_re.fill(0.0);
        acc_im.fill(0.0);
        for (rr, ri, ir, ii) in [
            (ring_re_first, ring_im_first, ir_re_first, ir_im_first),
            (ring_re_second, ring_im_second, ir_re_second, ir_im_second),
        ] {
            for (((xr, xi), ir_p), ii_p) in rr
                .chunks_exact(HALF_BINS)
                .rev()
                .zip(ri.chunks_exact(HALF_BINS).rev())
                .zip(ir.chunks_exact(HALF_BINS))
                .zip(ii.chunks_exact(HALF_BINS))
            {
                for b in 0..HALF_BINS {
                    let (xr, xi, ir_v, ii_v) = (xr[b], xi[b], ir_p[b], ii_p[b]);
                    acc_re[b] += xr * ir_v - xi * ii_v;
                    acc_im[b] += xr * ii_v + xi * ir_v;
                }
            }
        }

        self.ring_head = if head + 1 == self.num_partitions { 0 } else { head + 1 };

        self.fft_re[HALF_BINS] = 0.0;
        self.fft_im[HALF_BINS] = 0.0;
        for b in 1..HALF_BINS {
            self.fft_re[FFT_SIZE - b] = self.fft_re[b];
            self.fft_im[FFT_SIZE - b] = -self.fft_im[b];
        }
        self.plan.fft(&mut self.fft_re, &mut self.fft_im, true);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        for (i, (dst, &re)) in output[..BLOCK_SIZE]
            .iter_mut()
            .zip(&self.fft_re[BLOCK_SIZE..FFT_SIZE])
            .enumerate()
        {
            let gain = gain_start + gain_step * (i as f32);
            *dst = re * IFFT_SCALE * gain;
        }
    }
}
