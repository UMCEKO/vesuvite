use super::*;

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation.
pub(super) fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    if n < 2 {
        return;
    }
    let m = n / 2;
    let built;
    let rotations = match rotations().get(log2(n).wrapping_sub(7) as usize) {
        Some(r) if r.pre_re.len() == m => r,
        _ => {
            built = Rotations::new(n);
            &built
        }
    };
    match m {
        64 => {
            let (mut re, mut im) = ([0f64; 64], [0f64; 64]);
            imdct_half_inner(input, out, scale, rotations, &mut re, &mut im);
        }
        128 => {
            let (mut re, mut im) = ([0f64; 128], [0f64; 128]);
            imdct_half_inner(input, out, scale, rotations, &mut re, &mut im);
        }
        256 => {
            let (mut re, mut im) = ([0f64; 256], [0f64; 256]);
            imdct_half_inner(input, out, scale, rotations, &mut re, &mut im);
        }
        _ => imdct_half_heap(input, out, scale, rotations, m),
    }
}

#[cold]
#[inline(never)]
fn imdct_half_heap(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    m: usize,
) {
    let mut re = vec![0f64; m];
    let mut im = vec![0f64; m];
    imdct_half_inner(input, out, scale, rotations, &mut re, &mut im);
}

#[inline(always)]
fn imdct_half_inner(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    re: &mut [f64],
    im: &mut [f64],
) {
    let m = re.len();
    let n = m * 2;
    let input = &input[..n];
    let out = &mut out[..n];
    let im = &mut im[..m];
    // Pre-rotation, each point stored at its bit-reversed place, which is
    // where the FFT's input permutation would move it.
    let pre = rotations
        .pre_re
        .iter()
        .zip(&rotations.pre_im)
        .zip(&rotations.reversed);
    for ((front, back), ((&c, &s), &to)) in input
        .chunks_exact(2)
        .zip(input.chunks_exact(2).rev())
        .zip(pre)
    {
        let (a, b) = (front[0] as f64, back[1] as f64);
        let to = to as usize;
        re[to] = a * c - b * s;
        im[to] = a * s + b * c;
    }
    rotations.butterflies(re, im);
    if m.is_multiple_of(2) {
        let half = m / 2;
        let (out_lo, out_hi) = out.split_at_mut(m);
        let (re0, re1) = re.split_at(half);
        let (im0, im1) = im.split_at(half);
        let (pr0, pr1) = rotations.post_re[..m].split_at(half);
        let (pi0, pi1) = rotations.post_im[..m].split_at(half);
        for ((((lo, hi), (&re_k, &im_k)), &c), &s) in out_lo
            .chunks_exact_mut(2)
            .zip(out_hi.chunks_exact_mut(2).rev())
            .zip(re0.iter().zip(im0))
            .zip(pr0)
            .zip(pi0)
        {
            let (wr, wi) = (re_k * c - im_k * s, re_k * s + im_k * c);
            // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
            hi[1] = (wr as f32) * scale;
            lo[0] = -(wi as f32) * scale;
        }
        for ((((hi, lo), (&re_k, &im_k)), &c), &s) in out_hi
            .chunks_exact_mut(2)
            .zip(out_lo.chunks_exact_mut(2).rev())
            .zip(re1.iter().zip(im1))
            .zip(pr1)
            .zip(pi1)
        {
            let (wr, wi) = (re_k * c - im_k * s, re_k * s + im_k * c);
            lo[1] = (wr as f32) * scale;
            hi[0] = -(wi as f32) * scale;
        }
    } else {
        let post = rotations.post_re.iter().zip(&rotations.post_im);
        for (k, ((&re_k, &im_k), (&c, &s))) in re.iter().zip(im.iter()).zip(post).enumerate() {
            let (wr, wi) = (re_k * c - im_k * s, re_k * s + im_k * c);
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }
}

impl Rotations {
    pub(super) fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT
    /// (`exp(-2πi nk/N)`) on points already in bit-reversed order.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let m = re.len().min(im.len());
        if m < 2 {
            return;
        }
        let re = &mut re[..m];
        let im = &mut im[..m];
        // Stage len = 2 (half = 1): twiddle is (1.0, 0.0).
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        let mut len = 4;
        if len <= m {
            // Stage len = 4 (half = 2): two butterflies per block.
            let (cr0, ci0) = (self.twiddle_re[1], self.twiddle_im[1]);
            let (cr1, ci1) = (self.twiddle_re[2], self.twiddle_im[2]);
            for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
                let (tr0, ti0) = (rc[2] * cr0 - ic[2] * ci0, rc[2] * ci0 + ic[2] * cr0);
                let (tr1, ti1) = (rc[3] * cr1 - ic[3] * ci1, rc[3] * ci1 + ic[3] * cr1);
                let (ar0, ai0) = (rc[0], ic[0]);
                let (ar1, ai1) = (rc[1], ic[1]);
                rc[0] = ar0 + tr0;
                ic[0] = ai0 + ti0;
                rc[2] = ar0 - tr0;
                ic[2] = ai0 - ti0;
                rc[1] = ar1 + tr1;
                ic[1] = ai1 + ti1;
                rc[3] = ar1 - tr1;
                ic[3] = ai1 - ti1;
            }
            len = 8;
        }
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            for (rc, ic) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }
}

/// One block of butterflies: `a + w·b` into `a`, `a − w·b` into `b`.
#[inline(always)]
fn butterfly_block(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let len = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let are = &mut are[..len];
    let aim = &mut aim[..len];
    let bre = &mut bre[..len];
    let bim = &mut bim[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let (tr, ti) = (br * cr - bi * ci, br * ci + bi * cr);
        bre[k] = ar - tr;
        bim[k] = ai - ti;
        are[k] = ar + tr;
        aim[k] = ai + ti;
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
pub(super) fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}
