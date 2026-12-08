use super::*;

const CENTER_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct MixStats {
    pub peak: f32,
    pub clipped: u32,
    pub non_finite: u32,
}

pub(super) fn bed_gains(obj_type: u32) -> (f32, f32) {
    match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (1.0, 0.0),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (0.0, 1.0),
        AUDIO_OBJECT_TYPE_SIDE_LEFT
        | AUDIO_OBJECT_TYPE_BACK_LEFT
        | AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT
        | AUDIO_OBJECT_TYPE_TOP_BACK_LEFT => (0.85, 0.15),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT
        | AUDIO_OBJECT_TYPE_BACK_RIGHT
        | AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT
        | AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT => (0.15, 0.85),
        _ => (CENTER_GAIN, CENTER_GAIN),
    }
}

/// Adds a mono object into an interleaved stereo mix; `samples` is already limited to the frames the object supplied.
pub(super) fn accumulate(mix: &mut [f32], samples: &[f32], gain_l: f32, gain_r: f32) {
    if !gain_l.is_finite() || !gain_r.is_finite() {
        return;
    }
    for (frame, &s) in mix.chunks_exact_mut(2).zip(samples) {
        if gain_l != 0.0 {
            frame[0] += s * gain_l;
        }
        if gain_r != 0.0 {
            frame[1] += s * gain_r;
        }
    }
}

/// Makes the mix safe to queue: non-finite samples become silence and everything is held inside [-1, 1] so the device never sees garbage.
pub(super) fn finalize(mix: &mut [f32]) -> MixStats {
    let mut stats = MixStats::default();
    for s in mix.iter_mut() {
        if !s.is_finite() {
            stats.non_finite += 1;
            *s = 0.0;
            continue;
        }
        stats.peak = stats.peak.max(s.abs());
        if s.abs() > 1.0 {
            stats.clipped += 1;
            *s = s.clamp(-1.0, 1.0);
        }
    }
    stats
}

const METER_WINDOW_PASSES: u32 = 200;

#[derive(Default)]
struct Meter {
    passes: u32,
    peak: f32,
    sum_sq: f64,
    samples: u64,
    clipped: u64,
    non_finite: u64,
}

impl Meter {
    fn add(&mut self, mix: &[f32], stats: MixStats) -> Option<Meter> {
        self.passes += 1;
        self.peak = self.peak.max(stats.peak);
        self.sum_sq += mix.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>();
        self.samples += mix.len() as u64;
        self.clipped += u64::from(stats.clipped);
        self.non_finite += u64::from(stats.non_finite);
        (self.passes >= METER_WINDOW_PASSES).then(|| std::mem::take(self))
    }

    fn rms(&self) -> f32 {
        if self.samples == 0 {
            return 0.0;
        }
        (self.sum_sq / self.samples as f64).sqrt() as f32
    }
}

static METER: Mutex<Meter> = Mutex::new(Meter {
    passes: 0,
    peak: 0.0,
    sum_sq: 0.0,
    samples: 0,
    clipped: 0,
    non_finite: 0,
});

/// Logs the output level once per metering window, and as a warning when the title handed us out-of-range samples.
pub(super) fn report(mix: &[f32], stats: MixStats) {
    let window = METER.lock().unwrap_or_else(|e| e.into_inner()).add(mix, stats);
    let Some(window) = window else {
        return;
    };
    let (peak, rms) = (window.peak, window.rms());
    if window.clipped > 0 || window.non_finite > 0 {
        tracing::warn!(
            peak,
            rms,
            clipped = window.clipped,
            non_finite = window.non_finite,
            "spatial audio: the title's mix exceeded full scale"
        );
    } else {
        tracing::debug!(peak, rms, "spatial audio: output level");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(frames: usize, amplitude: f32) -> Vec<f32> {
        (0..frames)
            .map(|i| amplitude * (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin())
            .collect()
    }

    #[test]
    fn stereo_beds_route_to_one_channel_at_unity() {
        assert_eq!(bed_gains(AUDIO_OBJECT_TYPE_FRONT_LEFT), (1.0, 0.0));
        assert_eq!(bed_gains(AUDIO_OBJECT_TYPE_FRONT_RIGHT), (0.0, 1.0));
        let mut mix = vec![0.0; 960];
        let s = sine(480, 0.5);
        accumulate(&mut mix, &s, 1.0, 0.0);
        for (i, v) in s.iter().enumerate() {
            assert_eq!(mix[i * 2], *v);
            assert_eq!(mix[i * 2 + 1], 0.0);
        }
    }

    #[test]
    fn every_bed_type_is_at_most_constant_power() {
        let types = [
            AUDIO_OBJECT_TYPE_FRONT_LEFT,
            AUDIO_OBJECT_TYPE_FRONT_RIGHT,
            AUDIO_OBJECT_TYPE_FRONT_CENTER,
            AUDIO_OBJECT_TYPE_LOW_FREQUENCY,
            AUDIO_OBJECT_TYPE_SIDE_LEFT,
            AUDIO_OBJECT_TYPE_SIDE_RIGHT,
            AUDIO_OBJECT_TYPE_BACK_LEFT,
            AUDIO_OBJECT_TYPE_BACK_RIGHT,
            AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT,
            AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT,
            AUDIO_OBJECT_TYPE_TOP_BACK_LEFT,
            AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT,
            AUDIO_OBJECT_TYPE_BACK_CENTER,
            AUDIO_OBJECT_TYPE_DYNAMIC,
        ];
        for t in types {
            let (l, r) = bed_gains(t);
            assert!(l * l + r * r <= 1.0 + 1e-6, "type {t:#x} gains ({l}, {r})");
        }
    }

    #[test]
    fn accumulate_stops_at_the_shorter_input() {
        let mut mix = vec![0.0; 8];
        accumulate(&mut mix, &[1.0, 1.0], 1.0, 1.0);
        assert_eq!(mix, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let mut short_mix = vec![0.0; 2];
        accumulate(&mut short_mix, &[0.5, 0.5, 0.5], 1.0, 1.0);
        assert_eq!(short_mix, [0.5, 0.5]);
    }

    #[test]
    fn finalize_leaves_in_range_audio_untouched() {
        let mut mix: Vec<f32> = sine(960, 0.9);
        let before = mix.clone();
        let stats = finalize(&mut mix);
        assert_eq!(mix, before);
        assert_eq!((stats.clipped, stats.non_finite), (0, 0));
        assert!(stats.peak <= 0.9 + 1e-6 && stats.peak > 0.89);
    }

    #[test]
    fn finalize_clamps_overs_and_silences_non_finite() {
        let mut mix = vec![2.5, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25, 1.0, -1.0];
        let stats = finalize(&mut mix);
        assert_eq!(mix, [1.0, -1.0, 0.0, 0.0, 0.0, 0.25, 1.0, -1.0]);
        assert_eq!(stats.clipped, 2);
        assert_eq!(stats.non_finite, 3);
        assert_eq!(stats.peak, 3.0);
        assert!(mix.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn many_full_scale_voices_stay_inside_full_scale() {
        let mut mix = vec![0.0; 960];
        let s = sine(480, 1.0);
        for _ in 0..128 {
            let (l, r) = bed_gains(AUDIO_OBJECT_TYPE_DYNAMIC);
            accumulate(&mut mix, &s, l, r);
        }
        let stats = finalize(&mut mix);
        assert!(stats.clipped > 0);
        assert!(mix.iter().all(|v| v.abs() <= 1.0));
    }
}
