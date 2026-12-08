use super::*;

use larp_gpu_abi::BufferId;
use larp_shader::emit_spirv::{SpirvShader, translate_spirv};

const SENTINEL: u32 = 0xDEAD_BEEF;
const OUT_WORDS: usize = 16;
const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;
const THREADS: u32 = 256;
const WAVES: u32 = THREADS / 64;
const PREFIX_SUMS: [u32; 4] = [22, 44, 66, 88];

const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const VCC_LO: u32 = 106;
const VGPR: u32 = 256;
const OP_CBRANCH_SCC1: u32 = 5;
const OP_CBRANCH_EXECZ: u32 = 8;
const OP_BARRIER: u32 = 10;
const OP_WAITCNT: u32 = 12;
const OP_ENDPGM: u32 = 1;

const fn imm(n: u32) -> u32 {
    128 + n
}

const fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    (0x17d << 23) | (dst << 16) | (op << 8) | src
}

const fn sop2(op: u32, dst: u32, src1: u32, src0: u32) -> u32 {
    0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
}

const fn sopc(op: u32, src1: u32, src0: u32) -> u32 {
    (0x17e << 23) | (op << 16) | (src1 << 8) | src0
}

const fn sopp(op: u32, simm: i16) -> u32 {
    0xbf80_0000 | (op << 16) | (simm as u16 as u32)
}

const fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    (0x3f << 25) | (dst << 17) | (op << 9) | src
}

const fn vop2(op: u32, dst: u32, vsrc1: u32, src0: u32) -> u32 {
    (op << 25) | (dst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
    (0x3e << 25) | (op << 17) | (vsrc1 << 9) | src0
}

const fn vop3_head(op: u32, dst: u32) -> u32 {
    (0x35 << 26) | (op << 16) | dst
}

const fn ds_head(op: u32) -> u32 {
    (0x36 << 26) | (op << 18)
}

const fn rel(at: usize, target: usize) -> i16 {
    (target as isize - at as isize - 1) as i16
}

// Models eae3498e6553afa8: 22 of 64 lanes (5 low, 17 high) count into one LDS dword per console wave, then thread 0 prefix-sums them.
fn program() -> Vec<u32> {
    let mut c: Vec<u32> = Vec::new();
    c.push(vop2(0x1b, 1, 0, imm(63)));
    c.push(vop2(0x25, 2, 1, imm(17)));
    c.push(vop2(0x1b, 2, 2, imm(63)));
    c.push(vopc(0xc4, 2, imm(22)));
    c.push(sop1(0x24, 6, VCC_LO));
    let skip_counted = c.len();
    c.push(0);
    c.push(sop1(0x10, 8, EXEC_LO));
    c.push(vop3_head(0x365, 3));
    c.push(EXEC_LO | (imm(0) << 9));
    c.push(vop3_head(0x366, 3));
    c.push(EXEC_HI | ((VGPR + 3) << 9));
    c.push(vopc(0xc2, 3, imm(0)));
    c.push(sop1(0x24, 10, VCC_LO));
    let skip_first = c.len();
    c.push(0);
    c.push(vop2(0x16, 4, 0, imm(6)));
    c.push(vop2(0x1a, 4, 4, imm(2)));
    c.push(vop1(1, 5, 8));
    c.push(ds_head(0x0d));
    c.push((5 << 8) | 4);
    c[skip_first] = sopp(OP_CBRANCH_EXECZ, rel(skip_first, c.len()));
    c.push(sop2(0x11, EXEC_LO, 10, EXEC_LO));
    c[skip_counted] = sopp(OP_CBRANCH_EXECZ, rel(skip_counted, c.len()));
    c.push(sop2(0x11, EXEC_LO, 6, EXEC_LO));
    c.push(sopp(OP_WAITCNT, 0xc07fu16 as i16));
    c.push(sopp(OP_BARRIER, 0));
    c.push(vopc(0xc2, 0, imm(0)));
    c.push(sop1(0x24, 12, VCC_LO));
    let skip_scan = c.len();
    c.push(0);
    c.push(sop1(3, 14, imm(0)));
    c.push(sop1(3, 15, imm(0)));
    c.push(vop1(1, 6, imm(0)));
    let top = c.len();
    c.push(ds_head(0x36));
    c.push((7 << 24) | 6);
    c.push(sopp(OP_WAITCNT, 0xc07fu16 as i16));
    c.push(vop1(2, 16, VGPR + 7));
    c.push(sop2(0, 15, 16, 15));
    c.push(vop1(1, 8, 15));
    c.push(ds_head(0x0d));
    c.push((8 << 8) | 6);
    c.push((0x37 << 26) | (0x1c << 18) | (2 << 14));
    c.push((4 << 16) | (8 << 8) | 6);
    c.push(vop2(0x25, 6, 6, imm(4)));
    c.push(sop2(0, 14, imm(1), 14));
    c.push(sopc(0x0a, imm(4), 14));
    let back = c.len();
    c.push(sopp(OP_CBRANCH_SCC1, rel(back, top)));
    c[skip_scan] = sopp(OP_CBRANCH_EXECZ, rel(skip_scan, c.len()));
    c.push(sop2(0x11, EXEC_LO, 12, EXEC_LO));
    c.push(sopp(OP_ENDPGM, 0));
    c
}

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

fn fssm(code: &[u32]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const REC: usize = 0x80;
    const LAYOUT: usize = 0x140;
    const USED: usize = 0x180;
    const CODE: usize = 0x200;
    const SIX_USER_SGPRS: u32 = 12;
    const LDS_512_BYTES: u32 = 1 << 15;
    const VGPRS: u32 = 16;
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
    put32(&mut p, REC + 0x50, VGPRS);
    let stage = REC + 0x54;
    put32(&mut p, stage + 0x24, SIX_USER_SGPRS | LDS_512_BYTES);
    for (i, t) in [THREADS, 1, 1].iter().enumerate() {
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

fn mapped_buffer(backend: &VulkanBackend, kind: MemoryKind, pool: MemoryPool) -> BufferId {
    backend
        .create_buffer(kind, pool, OUT_BYTES, false, false)
        .expect("create_buffer failed")
}

fn run_on_gpu(backend: &VulkanBackend, shader: &SpirvShader) -> Vec<u32> {
    let hash = 0x7732_7002_0000 + u64::from(THREADS);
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

    let zero = mapped_buffer(backend, MemoryKind::Upload, MemoryPool::Upload);
    let sink = mapped_buffer(backend, MemoryKind::Upload, MemoryPool::Upload);
    let globals = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 128, false, false)
        .expect("create globals failed");
    let root_bytes = 96 + 16 * shader.root_bindings.len().max(1) as u64;
    let root_table = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, root_bytes, false, false)
        .expect("create root table failed");
    let init = mapped_buffer(backend, MemoryKind::Upload, MemoryPool::Upload);
    let out = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, OUT_BYTES, true, false)
        .expect("create out failed");
    let readback = mapped_buffer(backend, MemoryKind::ReadBack, MemoryPool::ReadBack);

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
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let words = unsafe { std::slice::from_raw_parts(ptr(readback).cast::<u32>(), OUT_WORDS) }.to_vec();

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    for b in [zero, sink, globals, root_table, init, out, readback] {
        backend.destroy_buffer(b);
    }
    words
}

#[test]
fn vk_stall_guard_lds_wave_count_is_not_split_per_host_wave() {
    let backend = create_backend();
    larp_shader::emit::set_host_max_wave(backend.capabilities().max_wave_size.max(32));

    let c = container(&fssm(&program()));
    let shader = translate_spirv(&c).expect("stall-guard LDS translation failed");
    if larp_shader::emit::host_uses_wave32() {
        assert_eq!(shader.required_subgroup_size, Some(32));
        assert!(
            shader.lds_meetings[0] > 0,
            "split waves must meet around the LDS counts: {:?}",
            shader.lds_meetings
        );
    } else {
        assert_eq!(shader.required_subgroup_size, Some(64));
    }

    let got = run_on_gpu(&backend, &shader);
    assert_eq!(
        got[..PREFIX_SUMS.len()],
        PREFIX_SUMS,
        "a 64-lane count split into 32-lane halves gives 5 or 17 per console wave, never 22 ({WAVES} waves)"
    );
    assert!(
        got[PREFIX_SUMS.len()..].iter().all(|&w| w == SENTINEL),
        "stray stores past the prefix sums: {got:x?}"
    );
}
