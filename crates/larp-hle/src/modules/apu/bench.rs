//! Microbench splitting the decode cost into the third-party decoder and our wrapper.

use super::*;
use opus_pure::{Application, OpusEncoder};
use std::hint::black_box;
use std::time::Instant;

fn packet(channels: usize, application: Application, budget: usize) -> Vec<u8> {
    let mut seed = 0x1234_5678u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 9) as f32 / (1u32 << 23) as f32 - 0.5
    };
    let pcm: Vec<f32> = (0..960)
        .flat_map(|i| {
            let t = i as f32 / 48_000.0;
            let v = 0.3 * (t * 220.0 * std::f32::consts::TAU).sin()
                + 0.2 * (t * 1760.0 * std::f32::consts::TAU).sin()
                + 0.05 * noise();
            std::iter::repeat_n(v, channels)
        })
        .collect();
    let mut encoder = OpusEncoder::new(48_000, channels, application).unwrap();
    let mut out = [0u8; 1500];
    let out = &mut out[..budget];
    let mut n = 0;
    for _ in 0..4 {
        n = encoder.encode(&pcm, 960, out).unwrap();
    }
    out[..n].to_vec()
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
fn bench_apu_decode_and_process() {
    let cases = [
        ("stereo audio 160B", 2usize, Application::Audio, 160usize),
        ("stereo audio 400B", 2, Application::Audio, 400),
        ("mono voip 60B", 1, Application::Voip, 60),
    ];
    for (name, channels, application, budget) in cases {
        let packet = packet(channels, application, budget);
        let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
        let mut raw = vec![0.0f32; MAX_FRAMES * channels];
        let decode = ns_per_call(|| {
            black_box(decoder.decode(black_box(&packet), MAX_FRAMES, &mut raw).unwrap());
        });
        let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
        let exact = ns_per_call(|| {
            black_box(decoder.decode(black_box(&packet), 960, &mut raw[..960 * channels]).unwrap());
        });
        let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
        let mut scratch = Vec::new();
        let scratch_ns = ns_per_call(|| {
            black_box(decode_into_scratch(&mut decoder, black_box(&packet), &mut scratch, 0, 960).unwrap().len());
        });

        let connect = ConnectInput { process: DECODE_OPUS, streams: 2, commands_per_stream: 4, memory: 0x4_0000, frames_per_output: 0, options: 1 };
        let mut output = ConnectOutput { memory: std::ptr::null_mut(), result_event: std::ptr::null_mut() };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&connect, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();
        let id = |kind| CommandId { kind, stream: 0, sequence: 0, options: 0, context: 0 };
        let activate = Activate {
            id: id(ACTIVATE),
            channels: channels as u32,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()), S_OK);
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, packet.len()) };
        let command = Process {
            id: id(PROCESS),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: packet.len() as u32,
            input: base,
            output_length: 0x1_0000,
            output: base.wrapping_add(0x2_0000),
        };
        let full = ns_per_call(|| {
            assert_eq!(XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut()), S_OK);
            assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        });
        assert_eq!(XApuDisconnect(handle), S_OK);
        eprintln!(
            "apu {name:<20} raw decode {decode:>8.0} (frame_size=960: {exact:>8.0})  decode_into_scratch {scratch_ns:>8.0}  enqueue+dequeue {full:>8.0} ns/call  wrapper share {:.1}%",
            (full - decode) / full * 100.0
        );
    }
}

#[test]
#[ignore = "microbench: cargo test --release -- --ignored --nocapture"]
fn bench_apu_convert_paths() {
    let stereo = packet(2, Application::Audio, 400);
    for (name, process, chunk, options, pitch) in [
        ("decode+convert interleaved", DECODE_CONVERT_OPUS, 1024u32, 1u32, 1.0f32),
        ("decode+convert deinterleaved", DECODE_CONVERT_OPUS, 1024, 1 | DEINTERLEAVED_OUTPUT, 0.9),
        ("pcm convert interleaved", CONVERT_PCM, 1024, 1, 1.1),
    ] {
        let connect = ConnectInput { process, streams: 2, commands_per_stream: 4, memory: 0x4_0000, frames_per_output: chunk, options };
        let mut output = ConnectOutput { memory: std::ptr::null_mut(), result_event: std::ptr::null_mut() };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&connect, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();
        let id = |kind| CommandId { kind, stream: 0, sequence: 0, options: FLUSH, context: 0 };
        let activate = Activate {
            id: id(ACTIVATE),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: pitch,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()), S_OK);
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        let pcm: Vec<f32> = (0..960 * 2).map(|i| ((i / 2) as f32 * 0.03).sin() * 0.4).collect();
        let (input, input_length) = if process == CONVERT_PCM {
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(pcm.as_ptr().cast::<u8>(), base, pcm.len() * 4) };
            (base, (pcm.len() * 4) as u32)
        } else {
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(stereo.as_ptr(), base, stereo.len()) };
            (base, stereo.len() as u32)
        };
        let command = Process {
            id: id(PROCESS),
            pitch_ramp: 0.001,
            target_pitch: pitch,
            first_frame: 0,
            frame_count: 960,
            input_length,
            input,
            output_length: 0x1_0000,
            output: base.wrapping_add(0x2_0000),
        };
        let full = ns_per_call(|| {
            assert_eq!(XApuEnqueueCommand(handle, (&raw const command).cast(), std::ptr::null_mut()), S_OK);
            assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        });
        assert_eq!(XApuDisconnect(handle), S_OK);
        eprintln!("apu convert {name:<30} enqueue+dequeue {full:>8.0} ns/call");
    }
}
