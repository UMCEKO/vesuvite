use super::*;

use larp_gpu_abi::BufferId;
use larp_shader::emit_spirv::{SpirvOptions, SpirvShader, translate_spirv_with_options};

const SENTINEL: u32 = 0xDEAD_BEEF;
const OUT_WORDS: usize = 128;
const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;
const THRESHOLD: u32 = 40;
const SPIRV_VAL: &str = "/usr/bin/spirv-val";

fn put32(v: &mut [u8], at: usize, x: u32) {
    v[at..at + 4].copy_from_slice(&x.to_le_bytes());
}

fn put64(v: &mut [u8], at: usize, x: u64) {
    v[at..at + 8].copy_from_slice(&x.to_le_bytes());
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in d {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn zlib_stored(d: &[u8]) -> Vec<u8> {
    let n = u16::try_from(d.len()).expect("stored deflate block holds at most 64 KiB");
    let mut z = vec![0x78, 0x01, 0x01];
    z.extend_from_slice(&n.to_le_bytes());
    z.extend_from_slice(&(!n).to_le_bytes());
    z.extend_from_slice(d);
    z.extend_from_slice(&adler32(d).to_be_bytes());
    z
}

fn layout_entry(root: u32, sgprs: u32, user_data: u8, slot: u8) -> [u8; 20] {
    let mut e = [0u8; 20];
    put32(&mut e, 0, root);
    put32(&mut e, 8, sgprs);
    e[16] = user_data;
    e[17] = slot;
    e
}

fn used_entry(kind: u8, root: u8, user_data: u8, slot: u8) -> [u8; 20] {
    let mut e = [0u8; 20];
    e[0] = kind;
    e[1] = root;
    e[17] = user_data;
    e[18] = slot;
    e
}

fn fssm(code: &[u32], threads: [u32; 3]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const REC: usize = 0x80;
    const LAYOUT: usize = 0x140;
    const USED: usize = 0x180;
    const CODE: usize = 0x200;
    const RSRC2_SIX_USER_SGPRS: u32 = 12;
    let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut p = vec![0u8; CODE + code_bytes.len()];
    put64(&mut p, 0, 6);
    for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        put64(&mut p, off, ABSENT);
    }
    put64(&mut p, 0x60, REC as u64);
    put64(&mut p, REC, CODE as u64);
    put64(&mut p, REC + 0x08, code_bytes.len() as u64);
    put32(&mut p, REC + 0x14, 0);
    put64(&mut p, REC + 0x28, LAYOUT as u64);
    put64(&mut p, REC + 0x30, USED as u64);
    put32(&mut p, REC + 0x38, 2);
    put32(&mut p, REC + 0x3c, 1);
    put32(&mut p, REC + 0x50, 8);
    let stage = REC + 0x54;
    put32(&mut p, stage + 0x24, RSRC2_SIX_USER_SGPRS);
    for (i, t) in threads.iter().enumerate() {
        put32(&mut p, stage + 0x28 + 4 * i, *t);
    }
    p[LAYOUT..LAYOUT + 20].copy_from_slice(&layout_entry(0, 4, 0, 0));
    p[LAYOUT + 20..LAYOUT + 40].copy_from_slice(&layout_entry(1, 2, 4, 1));
    p[USED..USED + 20].copy_from_slice(&used_entry(3, 1, 4, 1));
    p[CODE..].copy_from_slice(&code_bytes);
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(p.len() as u64).to_le_bytes());
    out.extend_from_slice(&p);
    out
}

fn container(fssm: &[u8]) -> Vec<u8> {
    let z = zlib_stored(fssm);
    let mut blob = b"XBCH".to_vec();
    blob.extend_from_slice(&3u32.to_le_bytes());
    blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    blob.extend_from_slice(&z);
    let mut dxil = vec![0u8; 0x30];
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    put32(&mut dxil, 0x1c, 1);
    put32(&mut dxil, 0x20, 0x24);
    put32(&mut dxil, 0x24, 0x0d);
    put32(&mut dxil, 0x28, 0x30);
    put32(&mut dxil, 0x2c, blob.len() as u32);
    dxil.extend_from_slice(&blob);
    let mut c = b"DXBC".to_vec();
    c.extend_from_slice(&[0u8; 16]);
    c.extend_from_slice(&1u16.to_le_bytes());
    c.extend_from_slice(&0u16.to_le_bytes());
    let total = 0x24 + 8 + dxil.len();
    c.extend_from_slice(&(total as u32).to_le_bytes());
    c.extend_from_slice(&1u32.to_le_bytes());
    c.extend_from_slice(&0x24u32.to_le_bytes());
    c.extend_from_slice(b"DXIL");
    c.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
    c.extend_from_slice(&dxil);
    c
}

fn gfx10_program() -> Vec<u32> {
    vec![
        (0x3e << 25) | (0xc1 << 17) | 168,
        (0x17d << 23) | (2 << 16) | (0x10 << 8) | 106,
        (0x35 << 26) | (0x360 << 16) | 3,
        256 | (160 << 9),
        0x7e04_0202,
        0x4a04_0403,
        (0x25 << 25) | (2 << 17) | (2 << 9) | 256,
        (0x1a << 25) | (1 << 17) | 130,
        (0x17d << 23) | (6 << 16) | (0x24 << 8) | 106,
        (0x37 << 26) | (0x1c << 18) | (2 << 14),
        (4 << 16) | (2 << 8) | 1,
        0xbf81_0000,
    ]
}

fn translate_paired(threads: u32) -> SpirvShader {
    let c = container(&fssm(&gfx10_program(), [threads, 1, 1]));
    let opts = SpirvOptions {
        pair_lanes: true,
        ..SpirvOptions::default()
    };
    translate_spirv_with_options(&c, &opts).expect("lane-paired translation failed")
}

fn spirv_val_passes(shader: &SpirvShader) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    if !std::path::Path::new(SPIRV_VAL).exists() {
        return;
    }
    let mut child = Command::new(SPIRV_VAL)
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child
        .stdin
        .take()
        .expect("spirv-val stdin")
        .write_all(shader.spirv_bytes())
        .expect("write spirv to spirv-val");
    let out = child.wait_with_output().expect("wait for spirv-val");
    assert!(
        out.status.success(),
        "spirv-val rejected the paired shader: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn expected_words(threads: u32) -> Vec<u32> {
    let mut out = vec![SENTINEL; OUT_WORDS];
    for wave in 0..threads / 64 {
        let base = wave * 64;
        let popcount = (base..base + 64).filter(|&t| t > THRESHOLD).count() as u32;
        let lane32 = base + 32;
        for t in base..base + 64 {
            if t > THRESHOLD {
                out[t as usize] = popcount.wrapping_add(lane32).wrapping_add(t);
            }
        }
    }
    out
}

fn mapped_buffer(backend: &VulkanBackend, kind: MemoryKind, pool: MemoryPool) -> BufferId {
    backend
        .create_buffer(kind, pool, OUT_BYTES, false, false)
        .expect("create_buffer failed")
}

fn run_on_gpu(threads: u32, shader: &SpirvShader) -> Vec<u32> {
    let backend = create_backend();
    let hash = 0x7732_7001_0000 + u64::from(threads);
    let pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(shader.spirv_bytes()),
                hash,
                required_subgroup_size: shader.required_subgroup_size,
            },
            schema: StageBindingSchema::default(),
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed");

    let zero = mapped_buffer(&backend, MemoryKind::Upload, MemoryPool::Upload);
    let sink = mapped_buffer(&backend, MemoryKind::Upload, MemoryPool::Upload);
    let globals = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 128, false, false)
        .expect("create globals failed");
    let root_bytes = 96 + 16 * shader.root_bindings.len().max(1) as u64;
    let root_table = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, root_bytes, false, false)
        .expect("create root table failed");
    let init = mapped_buffer(&backend, MemoryKind::Upload, MemoryPool::Upload);
    let out = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, OUT_BYTES, true, false)
        .expect("create out failed");
    let readback = mapped_buffer(&backend, MemoryKind::ReadBack, MemoryPool::ReadBack);

    let ptr = |b| backend.buffer_mapped_ptr(b).expect("buffer must be host-mapped");
    let out_va = backend.buffer_gpu_address(out);
    unsafe {
        std::ptr::write_bytes(ptr(zero), 0, OUT_BYTES as usize);
        std::ptr::write_bytes(ptr(sink), 0, OUT_BYTES as usize);
        std::ptr::write_bytes(ptr(globals), 0, 128);
        std::ptr::write_bytes(ptr(root_table), 0, root_bytes as usize);
        std::ptr::write_bytes(ptr(readback), 0xAA, OUT_BYTES as usize);
        let globals_ptr = ptr(globals);
        globals_ptr
            .add(112)
            .cast::<u64>()
            .write_unaligned(backend.buffer_gpu_address(zero));
        globals_ptr
            .add(120)
            .cast::<u64>()
            .write_unaligned(backend.buffer_gpu_address(sink));
        let init_words = std::slice::from_raw_parts_mut(ptr(init).cast::<u32>(), OUT_WORDS);
        init_words.fill(SENTINEL);
        for (idx, _) in shader.root_bindings.iter().enumerate() {
            let entry = ptr(root_table).add(96 + idx * 16);
            entry.cast::<u64>().write_unaligned(out_va);
            entry.add(8).cast::<u32>().write_unaligned(OUT_BYTES as u32);
        }
    }
    assert!(
        !shader.root_bindings.is_empty(),
        "shader must bind the root UAV through the root table"
    );

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, out, 0, init, 0, OUT_BYTES);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
            buffer: out,
            offset: 0,
            size: OUT_BYTES,
        }],
    );
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_set_root_cbv(cmd, true, 0, backend.buffer_gpu_address(globals));
    backend.cmd_set_root_cbv(cmd, true, 1, backend.buffer_gpu_address(root_table));
    backend.cmd_set_root_constants(cmd, true, 0, &[0u32; 28], 0);
    backend.cmd_dispatch(cmd, 1, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            buffer: out,
            offset: 0,
            size: OUT_BYTES,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, out, 0, OUT_BYTES);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let words = unsafe { std::slice::from_raw_parts(ptr(readback).cast::<u32>(), OUT_WORDS) }.to_vec();

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    for b in [zero, sink, globals, root_table, init, out, readback] {
        backend.destroy_buffer(b);
    }
    words
}

fn check_paired_matches_wave64_reference(threads: u32) {
    let shader = translate_paired(threads);
    assert_eq!(shader.workgroup_size, Some([threads / 2, 1, 1]));
    assert_eq!(shader.required_subgroup_size, Some(32));
    spirv_val_passes(&shader);

    let got = run_on_gpu(threads, &shader);
    let want = expected_words(threads);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            g, w,
            "dword {i} (threads={threads}): got {g:#010x}, want {w:#010x}"
        );
    }
}

#[test]
fn vk_lane_pairs_one_wave_matches_wave64_reference() {
    check_paired_matches_wave64_reference(64);
}

#[test]
fn vk_lane_pairs_two_waves_matches_wave64_reference() {
    check_paired_matches_wave64_reference(128);
}
