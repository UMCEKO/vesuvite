use super::*;

use std::time::Instant;

use larp_formats::texture::{Desc, Dimension, Layout, RetileParams, Swizzle};
use larp_gpu_abi::{BackendError, BufferId, GlobalBarrier, RetilePassDesc};

const FILL: u8 = 0xA5;
const REGION_ALIGN: u64 = 256;

const SWIZZLES_2D: [Swizzle; 7] = [
    Swizzle::LINEAR,
    Swizzle::SW_256B_S,
    Swizzle::SW_256B_D,
    Swizzle::SW_4KB_S,
    Swizzle::SW_4KB_D,
    Swizzle::SW_64KB_S,
    Swizzle::SW_64KB_D,
];

const FORMATS_2D: [(u32, u32); 7] = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (8, 4), (16, 4)];

#[derive(Default)]
struct Stats {
    descs: usize,
    subresources: usize,
    dispatches: usize,
    tails: usize,
    thick: usize,
    linear: usize,
    tight_pitch: usize,
    padded_pitch: usize,
    bytes_checked: u64,
}

struct Job {
    mip: u32,
    slice: u32,
    params: RetileParams,
    lut: Vec<u32>,
    lo: u64,
    src_off: u64,
    lut_off: u64,
    dst_off: u64,
    row_pitch: u32,
    want: Vec<u8>,
}

fn pattern(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.truncate(len);
    out
}

fn tex(
    dimension: Dimension,
    [width, height, depth]: [u32; 3],
    element_bytes: u32,
    block: u32,
    swizzle: Swizzle,
) -> Desc {
    let largest = width.max(height).max(if dimension == Dimension::Tex3d { depth } else { 1 });
    Desc {
        dimension,
        width,
        height,
        depth,
        mips: 32 - largest.leading_zeros(),
        element_bytes,
        block,
        samples: 1,
        swizzle,
    }
}

fn subresources(layout: &Layout) -> Vec<(u32, u32)> {
    let slices = if layout.desc.dimension == Dimension::Tex3d { 1 } else { layout.slices };
    (0..layout.desc.mips)
        .flat_map(|mip| (0..slices).map(move |slice| (mip, slice)))
        .collect()
}

fn prepare(layout: &Layout, seq: usize, stats: &mut Stats) -> (Vec<u8>, Vec<Job>) {
    let d = layout.desc;
    let bpe = d.element_bytes as usize;
    let d3 = d.dimension == Dimension::Tex3d;
    let mut tiled = vec![0u8; layout.size as usize];
    let mut wants = Vec::new();
    for (i, (mip, slice)) in subresources(layout).into_iter().enumerate() {
        let m = &layout.mips[mip as usize];
        let depth = if d3 { m.depth as usize } else { 1 };
        let row_bytes = m.width as usize * bpe;
        let want = pattern(
            (seq as u64) << 32 | u64::from(mip) << 16 | u64::from(slice) << 4 | (i as u64 & 15),
            row_bytes * m.height as usize * depth,
        );
        layout
            .tile(&mut tiled, mip, slice, &want, row_bytes, row_bytes * m.height as usize)
            .unwrap_or_else(|e| panic!("{d:?} tile m={mip} s={slice}: {e:?}"));
        wants.push((mip, slice, want));
    }

    let mut jobs = Vec::new();
    let mut up = 0u64;
    let mut dst = 0u64;
    for (i, (mip, slice, want)) in wants.into_iter().enumerate() {
        let m = &layout.mips[mip as usize];
        let row_bytes = m.width as usize * bpe;
        let depth = if d3 { m.depth } else { 1 };
        let mut cpu = vec![0u8; want.len()];
        layout
            .detile(&tiled, mip, slice, &mut cpu, row_bytes, row_bytes * m.height as usize)
            .unwrap_or_else(|e| panic!("{d:?} detile m={mip} s={slice}: {e:?}"));
        assert_eq!(cpu, want, "{d:?} m={mip} s={slice}: CPU tile/detile round trip");

        let (params, lut) = layout
            .retile_params(mip, slice)
            .unwrap_or_else(|e| panic!("{d:?} retile_params m={mip} s={slice}: {e:?}"));
        let tight = (i + seq) % 2 == 1;
        let row_pitch = if tight {
            (params.width * params.element_bytes).next_multiple_of(4)
        } else {
            (params.width * params.element_bytes).next_multiple_of(256)
        };
        let lo = params.base & !3;
        let hi = (params.base + params.src_len).next_multiple_of(4);
        let src_off = up;
        up += (hi - lo).next_multiple_of(REGION_ALIGN);
        let lut_off = up;
        up += (lut.len() as u64 * 4).next_multiple_of(REGION_ALIGN);
        let dst_off = dst;
        dst += (u64::from(row_pitch) * u64::from(params.height) * u64::from(depth))
            .next_multiple_of(REGION_ALIGN);

        stats.subresources += 1;
        stats.tails += usize::from(m.tail.is_some());
        stats.thick += usize::from(params.thick);
        stats.linear += usize::from(params.linear);
        if tight && row_pitch != (params.width * params.element_bytes).next_multiple_of(256) {
            stats.tight_pitch += 1;
        } else {
            stats.padded_pitch += 1;
        }
        jobs.push(Job {
            mip,
            slice,
            params,
            lut,
            lo,
            src_off,
            lut_off,
            dst_off,
            row_pitch,
            want,
        });
    }
    (tiled, jobs)
}

fn create(backend: &VulkanBackend, kind: MemoryKind, pool: MemoryPool, size: u64, uav: bool) -> BufferId {
    backend
        .create_buffer(kind, pool, size.max(256), uav, false)
        .expect("create_buffer failed")
}

fn run_jobs(backend: &VulkanBackend, d: &Desc, tiled: &[u8], jobs: &[Job], stats: &mut Stats) {
    let up_data = jobs
        .iter()
        .map(|j| j.lut_off + (j.lut.len() as u64 * 4).next_multiple_of(REGION_ALIGN))
        .max()
        .unwrap_or(0);
    let dst_total = jobs
        .iter()
        .map(|j| {
            j.dst_off
                + (u64::from(j.row_pitch) * u64::from(j.params.height) * u64::from(j.params.depth))
                    .next_multiple_of(REGION_ALIGN)
        })
        .max()
        .unwrap_or(0);
    let fill_off = up_data;

    let upload = create(backend, MemoryKind::Upload, MemoryPool::Upload, fill_off + dst_total, false);
    let card = create(backend, MemoryKind::Card, MemoryPool::Bind, dst_total, true);
    let readback = create(backend, MemoryKind::ReadBack, MemoryPool::ReadBack, dst_total, false);

    let up_ptr = backend.buffer_mapped_ptr(upload).expect("upload must be host-mapped");
    let rb_ptr = backend.buffer_mapped_ptr(readback).expect("readback must be host-mapped");
    unsafe {
        std::ptr::write_bytes(up_ptr, 0, up_data as usize);
        std::ptr::write_bytes(up_ptr.add(fill_off as usize), FILL, dst_total as usize);
        std::ptr::write_bytes(rb_ptr, 0x11, dst_total as usize);
        for j in jobs {
            let end = (j.params.base + j.params.src_len).min(tiled.len() as u64);
            let src = &tiled[j.lo as usize..end as usize];
            std::ptr::copy_nonoverlapping(src.as_ptr(), up_ptr.add(j.src_off as usize), src.len());
            std::ptr::copy_nonoverlapping(
                j.lut.as_ptr().cast::<u8>(),
                up_ptr.add(j.lut_off as usize),
                j.lut.len() * 4,
            );
        }
    }

    let up_va = backend.buffer_gpu_address(upload);
    let card_va = backend.buffer_gpu_address(card);
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, card, 0, upload, fill_off, dst_total);
    backend.cmd_barrier(
        cmd,
        &[GlobalBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
        }],
        &[],
        &[],
    );
    for j in jobs {
        let p = &j.params;
        let pass = RetilePassDesc {
            src_va: up_va + j.src_off,
            dst_va: card_va + j.dst_off,
            lut_va: if p.linear { 0 } else { up_va + j.lut_off },
            element_bytes: p.element_bytes,
            width: p.width,
            height: p.height,
            depth: p.depth,
            row_pitch: j.row_pitch,
            depth_pitch: j.row_pitch * p.height,
            base: (p.base - j.lo) as u32,
            slab_bytes: p.slab_bytes,
            pitch_blocks: p.pitch_blocks,
            align_log2: p.align_log2,
            block_log2: p.block_log2,
            tail: p.tail,
            thick: u32::from(p.thick),
            linear: u32::from(p.linear),
        };
        backend
            .cmd_retile(cmd, &pass)
            .unwrap_or_else(|e| panic!("{d:?} cmd_retile m={} s={}: {e}", j.mip, j.slice));
        stats.dispatches += 1;
    }
    backend.cmd_barrier(
        cmd,
        &[GlobalBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
        }],
        &[],
        &[],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, card, 0, dst_total);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let got = unsafe { std::slice::from_raw_parts(rb_ptr, dst_total as usize) };
    for j in jobs {
        verify(d, j, got, stats);
    }

    backend.destroy_cmd_list(cmd);
    for b in [upload, card, readback] {
        backend.destroy_buffer(b);
    }
}

fn verify(d: &Desc, j: &Job, got: &[u8], stats: &mut Stats) {
    let p = &j.params;
    let row_bytes = (p.width * p.element_bytes) as usize;
    for z in 0..p.depth as usize {
        for y in 0..p.height as usize {
            let at = j.dst_off as usize
                + z * (j.row_pitch * p.height) as usize
                + y * j.row_pitch as usize;
            let want_at = (z * p.height as usize + y) * row_bytes;
            let g = &got[at..at + row_bytes];
            let w = &j.want[want_at..want_at + row_bytes];
            if g != w {
                let x = g.iter().zip(w).position(|(a, b)| a != b).unwrap_or(0);
                panic!(
                    "{d:?} m={} s={} row_pitch={} mismatch at y={y} z={z} byte {x} (element {}): gpu {:#04x} cpu {:#04x}",
                    j.mip,
                    j.slice,
                    j.row_pitch,
                    x / p.element_bytes as usize,
                    g[x],
                    w[x],
                );
            }
            stats.bytes_checked += row_bytes as u64;
        }
    }
}

fn check_desc(backend: &VulkanBackend, desc: Desc, stats: &mut Stats) {
    let layout = Layout::new(&desc).unwrap_or_else(|e| panic!("{desc:?} Layout::new: {e:?}"));
    let (tiled, jobs) = prepare(&layout, stats.descs, stats);
    run_jobs(backend, &desc, &tiled, &jobs, stats);
    stats.descs += 1;
}

fn report(name: &str, started: Instant, s: &Stats) {
    println!(
        "{name}: {} descs, {} subresources, {} dispatches ({} tail, {} thick, {} linear, {} tight-pitch, {} 256-pitch), {} bytes compared in {:?}",
        s.descs,
        s.subresources,
        s.dispatches,
        s.tails,
        s.thick,
        s.linear,
        s.tight_pitch,
        s.padded_pitch,
        s.bytes_checked,
        started.elapsed(),
    );
}

#[test]
fn vk_retile_2d_and_bc_matches_cpu() {
    let started = Instant::now();
    let backend = create_backend();
    let mut stats = Stats::default();
    let shapes: [[u32; 3]; 4] = [[37, 29, 1], [73, 51, 3], [131, 67, 1], [257, 129, 2]];
    for swizzle in SWIZZLES_2D {
        for (bpe, block) in FORMATS_2D {
            for shape in shapes {
                check_desc(&backend, tex(Dimension::Tex2d, shape, bpe, block, swizzle), &mut stats);
            }
        }
    }
    assert!(stats.tails > 0, "matrix must reach mip tails");
    assert!(stats.tight_pitch > 0 && stats.padded_pitch > 0, "both pitch modes must run");
    assert!(stats.linear > 0 && stats.thick == 0);
    report("vk_retile_2d_and_bc", started, &stats);
}

#[test]
fn vk_retile_3d_and_1d_matches_cpu() {
    let started = Instant::now();
    let backend = create_backend();
    let mut stats = Stats::default();
    let shapes_3d: [[u32; 3]; 3] = [[35, 19, 19], [16, 16, 64], [37, 29, 13]];
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
        for bpe in [1u32, 2, 4, 8, 16] {
            for shape in shapes_3d {
                check_desc(&backend, tex(Dimension::Tex3d, shape, bpe, 1, swizzle), &mut stats);
            }
        }
    }
    let thick_before_1d = stats.thick;
    assert!(stats.thick > 0, "matrix must run thick 3D");
    assert!(stats.tails > 0, "3D matrix must reach mip tails");
    assert!(stats.linear > 0, "matrix must run linear 3D");

    let shapes_1d: [[u32; 3]; 3] = [[137, 1, 3], [1000, 1, 1], [1, 1, 2]];
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_256B_S, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
        for bpe in [1u32, 2, 4, 8, 16] {
            for shape in shapes_1d {
                check_desc(&backend, tex(Dimension::Tex1d, shape, bpe, 1, swizzle), &mut stats);
            }
        }
    }
    assert_eq!(stats.thick, thick_before_1d, "1D must not be thick");
    report("vk_retile_3d_and_1d", started, &stats);
}

#[test]
fn vk_retile_validation_and_noop() {
    let backend = create_backend();
    let src = create(&backend, MemoryKind::Card, MemoryPool::Bind, 4096, true);
    let dst = create(&backend, MemoryKind::Card, MemoryPool::Bind, 4096, true);
    let src_va = backend.buffer_gpu_address(src);
    let dst_va = backend.buffer_gpu_address(dst);

    let tiled = RetilePassDesc {
        src_va,
        dst_va,
        lut_va: src_va,
        element_bytes: 4,
        width: 8,
        height: 8,
        depth: 1,
        row_pitch: 32,
        depth_pitch: 256,
        base: 0,
        slab_bytes: 0,
        pitch_blocks: 1,
        align_log2: 8,
        block_log2: [3, 3, 0],
        tail: [0; 3],
        thick: 0,
        linear: 0,
    };
    let linear = RetilePassDesc { lut_va: 0, linear: 1, ..tiled };

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");

    for ok in [
        tiled,
        linear,
        RetilePassDesc { width: 0, src_va: 0, dst_va: 0, ..tiled },
        RetilePassDesc { height: 0, element_bytes: 3, ..tiled },
        RetilePassDesc { depth: 0, row_pitch: 30, ..tiled },
        RetilePassDesc { element_bytes: 2, row_pitch: 16, base: 2, ..linear },
        RetilePassDesc { element_bytes: 1, row_pitch: 8, base: 3, ..linear },
    ] {
        backend
            .cmd_retile(cmd, &ok)
            .unwrap_or_else(|e| panic!("{ok:?} must be accepted: {e}"));
    }

    let bad = [
        ("element_bytes 3", RetilePassDesc { element_bytes: 3, ..tiled }),
        ("element_bytes 0", RetilePassDesc { element_bytes: 0, ..tiled }),
        ("element_bytes 32", RetilePassDesc { element_bytes: 32, ..tiled }),
        ("zero src_va", RetilePassDesc { src_va: 0, ..tiled }),
        ("zero dst_va", RetilePassDesc { dst_va: 0, ..tiled }),
        ("zero src_va linear", RetilePassDesc { src_va: 0, ..linear }),
        ("zero dst_va linear", RetilePassDesc { dst_va: 0, ..linear }),
        ("missing lut_va", RetilePassDesc { lut_va: 0, ..tiled }),
        ("misaligned row_pitch", RetilePassDesc { row_pitch: 34, ..tiled }),
        ("misaligned row_pitch linear", RetilePassDesc { row_pitch: 30, ..linear }),
        (
            "misaligned depth_pitch",
            RetilePassDesc { depth: 2, depth_pitch: 258, ..tiled },
        ),
        ("misaligned src_va", RetilePassDesc { src_va: src_va + 2, ..tiled }),
        ("misaligned dst_va", RetilePassDesc { dst_va: dst_va + 1, ..tiled }),
        ("misaligned lut_va", RetilePassDesc { lut_va: src_va + 2, ..tiled }),
        ("misaligned base", RetilePassDesc { base: 2, ..tiled }),
        (
            "misaligned base 2bpe",
            RetilePassDesc { element_bytes: 2, row_pitch: 16, base: 1, ..linear },
        ),
        (
            "misaligned slab_bytes 2bpe",
            RetilePassDesc {
                element_bytes: 2,
                depth: 2,
                row_pitch: 16,
                depth_pitch: 128,
                slab_bytes: 1,
                ..linear
            },
        ),
        (
            "misaligned slab_bytes 4bpe",
            RetilePassDesc { depth: 2, slab_bytes: 2, ..tiled },
        ),
        ("shift align_log2 out of range", RetilePassDesc { align_log2: 64, ..tiled }),
        (
            "shift block_log2 out of range",
            RetilePassDesc { block_log2: [32, 0, 0], ..tiled },
        ),
        ("row_pitch below width", RetilePassDesc { row_pitch: 28, ..tiled }),
        (
            "depth_pitch below slice",
            RetilePassDesc { depth: 2, depth_pitch: 128, ..tiled },
        ),
        (
            "group limit",
            RetilePassDesc { height: u32::MAX, ..linear },
        ),
    ];
    for (what, desc) in bad {
        match backend.cmd_retile(cmd, &desc) {
            Err(BackendError::InvalidArgument(_)) => {}
            other => panic!("{what}: expected InvalidArgument, got {other:?}"),
        }
    }

    backend.close_cmd_list(cmd).expect("close_cmd_list failed");
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(src);
    backend.destroy_buffer(dst);
}
