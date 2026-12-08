use super::*;

use larp_gpu_abi::BufferId;
use larp_shader::emit_spirv::{SpirvOptions, SpirvShader, translate_spirv_with_options};

const SENTINEL: u32 = 0xDEAD_BEEF;
const STRIDE: usize = 128;
const WAVE_COUNTS: [u32; 2] = [1, 2];
const HASH_BASE: u64 = 0xA401_0000;

const VCC_LO: u32 = 106;
const VCC_HI: u32 = 107;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const LITERAL: u32 = 255;
const OP_WAITCNT: u32 = 12;
const OP_BARRIER: u32 = 10;

const V_LANE: u32 = 1;
const V_PREFIX: u32 = 9;
const V_VAL: u32 = 8;
const V_DATA: u32 = 7;
const V_ADDR: u32 = 14;
const V_STORE: u32 = 15;
const V_WAVE: u32 = 24;

const ODD: u64 = 0xAAAA_AAAA_AAAA_AAAA;
const PATTERNS: [u64; 6] = [
    0x0000_0000_8000_8D01,
    0x8421_0001_0000_0000,
    0x8000_0001_8000_0001,
    0xAAAA_AAAA_5555_5555,
    u64::MAX,
    0x0000_0001_0000_0000,
];
const EXEC_CASES: [u64; 4] = [
    0xFFFF_FFFF_0000_0000,
    0x0000_0000_FFFF_FFFF,
    0x8000_0000_8000_0000,
    0x0001_FFFF_0000_001F,
];
const READ_LANES: [u32; 8] = [0, 1, 17, 31, 32, 33, 48, 63];
const QUAD_PICKS: [[u32; 4]; 3] = [[1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];
const BALLOT_NAMES: [&str; 7] = [
    "ballot_lo",
    "ballot_hi",
    "bit_count",
    "find_lsb",
    "leading_zeros",
    "find_msb",
    "prefix_count",
];

const fn imm(n: u32) -> u32 {
    128 + n
}

const fn vgpr(n: u32) -> u32 {
    256 + n
}

const fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    (0x17d << 23) | (dst << 16) | (op << 8) | src
}

const fn sop2(op: u32, dst: u32, src1: u32, src0: u32) -> u32 {
    0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
}

const fn sopp(op: u32, simm: u32) -> u32 {
    0xbf80_0000 | (op << 16) | simm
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

const fn vop3(op: u32, dst: u32, s0: u32, s1: u32) -> [u32; 2] {
    [(0x35 << 26) | (op << 16) | dst, s0 | (s1 << 9)]
}

const fn ds_head(op: u32) -> u32 {
    (0x36 << 26) | (op << 18)
}

const fn quad_ctrl(pick: [u32; 4]) -> u32 {
    pick[0] | (pick[1] << 2) | (pick[2] << 4) | (pick[3] << 6)
}

struct Asm {
    code: Vec<u32>,
    slots: usize,
}

impl Asm {
    fn new() -> Self {
        let mut a = Asm {
            code: Vec::new(),
            slots: 0,
        };
        a.push(vop2(0x1b, V_LANE, 0, imm(63)));
        a.push(vop2(0x1a, V_ADDR, 0, imm(2)));
        a.push(vop2(0x16, V_WAVE, 0, imm(6)));
        a.push2(vop3(0x143, V_VAL, vgpr(0), imm(61)));
        let last = a.code.len() - 1;
        a.code[last] |= imm(37) << 18;
        a
    }

    fn push(&mut self, w: u32) {
        self.code.push(w);
    }

    fn push2(&mut self, w: [u32; 2]) {
        self.code.extend_from_slice(&w);
    }

    fn mov_literal(&mut self, dst: u32, value: u32) {
        self.push(vop1(1, dst, LITERAL));
        self.push(value);
    }

    fn store(&mut self, vreg: u32) {
        self.push(vop2(0x25, V_STORE, V_ADDR, LITERAL));
        self.push((self.slots * STRIDE * 4) as u32);
        self.push((0x37 << 26) | (0x1c << 18) | (2 << 14));
        self.push((4 << 16) | (vreg << 8) | V_STORE);
        self.slots += 1;
    }

    fn store_sgpr(&mut self, s: u32) {
        self.push(vop1(1, V_DATA, s));
        self.store(V_DATA);
    }

    fn vcc_from_mask(&mut self, m: u64) {
        self.mov_literal(2, m as u32);
        self.mov_literal(3, (m >> 32) as u32);
        self.push(vopc(0xc2, V_WAVE, imm(1)));
        self.push(vop2(0x01, 25, 3, vgpr(2)));
        self.push(vop2(0x01, 26, 2, vgpr(3)));
        self.push(vopc(0xc1, V_LANE, imm(31)));
        self.push(vop2(0x01, 4, 26, vgpr(25)));
        self.push(vop2(0x1b, 5, V_LANE, imm(31)));
        self.push(vop2(0x16, 6, 4, vgpr(5)));
        self.push(vop2(0x1b, 6, 6, imm(1)));
        self.push(vopc(0xc2, 6, imm(1)));
    }

    fn vcc_odd_lanes(&mut self) {
        self.push(vop2(0x1b, 6, V_LANE, imm(1)));
        self.push(vopc(0xc2, 6, imm(1)));
    }

    fn mbcnt(&mut self, dst: u32, lo: u32, hi: u32) {
        self.push2(vop3(0x365, dst, lo, imm(0)));
        self.push2(vop3(0x366, dst, hi, vgpr(dst)));
    }

    fn prefix_count(&mut self, lo: u32, hi: u32) {
        self.mbcnt(V_PREFIX, lo, hi);
        self.store(V_PREFIX);
    }

    fn ballot_block(&mut self) {
        self.push(sop1(4, 8, VCC_LO));
        self.store_sgpr(8);
        self.store_sgpr(9);
        self.push(sop1(0x10, 10, VCC_LO));
        self.store_sgpr(10);
        self.push(sop1(0x14, 11, VCC_LO));
        self.store_sgpr(11);
        self.push(sop1(0x16, 12, VCC_LO));
        self.store_sgpr(12);
        self.push(sop2(1, 13, 12, imm(63)));
        self.store_sgpr(13);
        self.prefix_count(VCC_LO, VCC_HI);
    }

    fn lds_wave_addr(&mut self, dst: u32) {
        self.push(vop2(0x16, dst, 0, imm(6)));
        self.push(vop2(0x1a, dst, dst, imm(4)));
    }

    fn finish(mut self) -> (Vec<u32>, usize) {
        self.push(0xbf81_0000);
        (self.code, self.slots)
    }
}

fn full_exec_program() -> (Vec<u32>, usize) {
    let mut a = Asm::new();
    for &m in &PATTERNS {
        a.vcc_from_mask(m);
        a.ballot_block();
    }
    for &lane in &READ_LANES {
        a.push2(vop3(0x360, 20, vgpr(V_VAL), imm(lane)));
        a.store_sgpr(20);
    }
    a.push(vop1(2, 21, vgpr(V_VAL)));
    a.store_sgpr(21);
    a.push(vop1(1, 17, imm(0)));
    for k in 0..64 {
        a.push2(vop3(0x360, 22, vgpr(V_VAL), imm(k)));
        a.push(vop1(1, 18, 22));
        a.push(vopc(0xc2, V_LANE, imm(k ^ 32)));
        a.push(vop2(0x01, 17, 18, vgpr(17)));
    }
    a.store(17);
    for pick in QUAD_PICKS {
        a.push(vop1(1, 10, 0xFA));
        a.push(V_VAL | (quad_ctrl(pick) << 8) | (0xF << 24) | (0xF << 28));
        a.store(10);
    }
    for pick in QUAD_PICKS {
        a.push(ds_head(0x35) | 0x8000 | quad_ctrl(pick));
        a.push((11 << 24) | V_VAL);
        a.push(sopp(OP_WAITCNT, 0xc07f));
        a.store(11);
    }
    a.push2(vop3(0x143, 19, vgpr(V_LANE), imm(5)));
    let last = a.code.len() - 1;
    a.code[last] |= imm(3) << 18;
    a.push(vop2(0x1b, 19, 19, imm(15)));
    a.push(vop1(1, 16, imm(0)));
    a.push(sop1(3, 24, imm(0)));
    for b in 0..4 {
        a.push(vop2(0x16, 12, 19, imm(b)));
        a.push(vop2(0x1b, 12, 12, imm(1)));
        a.push(vopc(0xc2, 12, imm(1)));
        a.mbcnt(13, VCC_LO, VCC_HI);
        a.push(vop2(0x1a, 13, 13, imm(b)));
        a.push(vop2(0x25, 16, 16, vgpr(13)));
        a.push(sop1(0x10, 23, VCC_LO));
        a.push(sop2(0x1e, 23, imm(b), 23));
        a.push(sop2(0, 24, 23, 24));
    }
    a.store(16);
    a.store_sgpr(24);
    a.finish()
}

fn exec_masked_program(lds: bool) -> (Vec<u32>, usize) {
    let mut a = Asm::new();
    for (i, &e) in EXEC_CASES.iter().enumerate() {
        a.vcc_from_mask(e);
        a.push(sop1(0x24, 30, VCC_LO));
        a.push(sop1(0x10, 26, EXEC_LO));
        a.push(vop1(2, 21, vgpr(V_VAL)));
        a.store_sgpr(21);
        a.vcc_odd_lanes();
        a.ballot_block();
        a.prefix_count(EXEC_LO, EXEC_HI);
        if lds && i == 3 {
            a.push(vopc(0xc2, V_PREFIX, imm(0)));
            a.push(sop1(0x24, 32, VCC_LO));
            a.lds_wave_addr(4);
            a.push(vop2(0x16, 6, 0, imm(6)));
            a.push(vop2(0x1a, 6, 6, imm(8)));
            a.push(vop2(0x25, 5, 6, 26));
            a.push(ds_head(0x0d));
            a.push((5 << 8) | 4);
            a.push(sop1(4, EXEC_LO, 32));
        }
        a.push(sop1(4, EXEC_LO, 30));
        if lds && i == 3 {
            a.push(sopp(OP_WAITCNT, 0xc07f));
            a.push(sopp(OP_BARRIER, 0));
            a.lds_wave_addr(4);
            a.push(ds_head(0x36));
            a.push((V_DATA << 24) | 4);
            a.push(sopp(OP_WAITCNT, 0xc07f));
            a.store(V_DATA);
        }
    }
    a.finish()
}

const fn val(tid: u32) -> u32 {
    tid.wrapping_mul(61).wrapping_add(37)
}

const fn sum_term(lane: u32) -> u32 {
    (lane * 5 + 3) & 15
}

fn wave_mask(m: u64, tid: u32) -> u64 {
    if tid / 64 == 1 { m.rotate_left(32) } else { m }
}

fn ballot_words(m: u64, lane: u32) -> [u32; 7] {
    let (ff1, clz) = if m == 0 {
        (u32::MAX, u32::MAX)
    } else {
        (m.trailing_zeros(), m.leading_zeros())
    };
    [
        m as u32,
        (m >> 32) as u32,
        m.count_ones(),
        ff1,
        clz,
        63u32.wrapping_sub(clz),
        (m & ((1u64 << lane) - 1)).count_ones(),
    ]
}

#[derive(Default)]
struct Expect {
    names: Vec<&'static str>,
    slots: Vec<Vec<u32>>,
}

impl Expect {
    fn slot(&mut self, name: &'static str, threads: u32, f: impl Fn(u32) -> Option<u32>) {
        let mut words = vec![SENTINEL; STRIDE];
        for tid in 0..threads {
            if let Some(x) = f(tid) {
                words[tid as usize] = x;
            }
        }
        self.names.push(name);
        self.slots.push(words);
    }

    fn flat(&self) -> Vec<u32> {
        self.slots.concat()
    }
}

fn full_exec_expect(threads: u32) -> Expect {
    let mut x = Expect::default();
    for &m in &PATTERNS {
        for (k, name) in BALLOT_NAMES.iter().enumerate() {
            x.slot(name, threads, |t| Some(ballot_words(wave_mask(m, t), t % 64)[k]));
        }
    }
    for &lane in &READ_LANES {
        x.slot("read_lane_at", threads, |t| Some(val(t / 64 * 64 + lane)));
    }
    x.slot("read_first_lane", threads, |t| Some(val(t / 64 * 64)));
    x.slot("cross_half_exchange", threads, |t| Some(val(t ^ 32)));
    for pick in QUAD_PICKS {
        x.slot("quad_swap_dpp", threads, |t| {
            Some(val((t & !3) | pick[(t & 3) as usize]))
        });
    }
    for pick in QUAD_PICKS {
        x.slot("quad_swap_swizzle", threads, |t| {
            Some(val((t & !3) | pick[(t & 3) as usize]))
        });
    }
    x.slot("prefix_sum", threads, |t| {
        Some((0..t % 64).map(sum_term).sum())
    });
    x.slot("wave_sum", threads, |_| Some((0..64).map(sum_term).sum()));
    x
}

fn exec_masked_expect<const LDS: bool>(threads: u32) -> Expect {
    let mut x = Expect::default();
    for (i, &case) in EXEC_CASES.iter().enumerate() {
        let on = move |t: u32| (wave_mask(case, t) >> (t % 64)) & 1 == 1;
        x.slot("read_first_lane_exec", threads, |t| {
            on(t).then(|| val(t / 64 * 64 + wave_mask(case, t).trailing_zeros()))
        });
        for (k, name) in BALLOT_NAMES.iter().enumerate() {
            x.slot(name, threads, |t| {
                on(t).then(|| ballot_words(wave_mask(case, t) & ODD, t % 64)[k])
            });
        }
        x.slot("active_rank", threads, |t| {
            on(t).then(|| (wave_mask(case, t) & ((1u64 << (t % 64)) - 1)).count_ones())
        });
        if LDS && i == 3 {
            x.slot("lds_wave_count", threads, |t| {
                Some(case.count_ones() | (t / 64) << 8)
            });
        }
    }
    x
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

fn fssm(code: &[u32], threads: u32, lds: bool) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const REC: usize = 0x80;
    const LAYOUT: usize = 0x140;
    const USED: usize = 0x180;
    const CODE: usize = 0x200;
    const SIX_USER_SGPRS: u32 = 12;
    const LDS_512_BYTES: u32 = 1 << 15;
    const VGPRS: u32 = 32;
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
    let rsrc2 = SIX_USER_SGPRS | if lds { LDS_512_BYTES } else { 0 };
    put32(&mut p, stage + 0x24, rsrc2);
    for (i, t) in [threads, 1, 1].iter().enumerate() {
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Pairs,
    Exchange,
}

fn assert_decodes_to(code: &[u32], wanted: &[&str]) {
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = larp_shader::gfx10::decode(&bytes).expect("decode synthetic program");
    for want in wanted {
        assert!(
            decoded.iter().any(|i| i.name() == Some(*want)),
            "synthetic program does not encode {want}"
        );
    }
}

fn host_wave() -> u32 {
    shared_backend().capabilities().max_wave_size.max(32)
}

fn translate(code: &[u32], threads: u32, lds: bool, path: Path, label: &str) -> SpirvShader {
    static HOST_WAVE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let c = container(&fssm(code, threads, lds));
    let opts = SpirvOptions {
        pair_lanes: path == Path::Pairs,
        ..SpirvOptions::default()
    };
    struct HostWaveGuard(u32);
    impl Drop for HostWaveGuard {
        fn drop(&mut self) {
            larp_shader::emit::set_host_max_wave(self.0);
        }
    }
    let host = host_wave();
    let shader = {
        let _held = HOST_WAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = if larp_shader::emit::host_uses_wave32() { 32 } else { 0 };
        let _restore = HostWaveGuard(prev);
        larp_shader::emit::set_host_max_wave(if path == Path::Pairs { 64 } else { host });
        let r = translate_spirv_with_options(&c, &opts);
        r.unwrap_or_else(|e| panic!("{label}: translation failed: {e:?}"))
    };
    validate_spirv_bytes(shader.spirv_bytes(), label);
    if host == 32 {
        assert_eq!(shader.required_subgroup_size, Some(32), "{label}");
        let group = if path == Path::Pairs { threads / 2 } else { threads };
        assert_eq!(shader.workgroup_size, Some([group, 1, 1]), "{label}");
        if lds && path == Path::Exchange {
            assert!(
                shader.lds_meetings[0] > 0,
                "{label}: split waves must meet around the LDS accesses: {:?}",
                shader.lds_meetings
            );
        }
    } else {
        assert_eq!(shader.required_subgroup_size, Some(64), "{label}");
    }
    shader
}

fn mapped_buffer(backend: &VulkanBackend, bytes: u64, kind: MemoryKind, pool: MemoryPool) -> BufferId {
    backend
        .create_buffer(kind, pool, bytes, false, false)
        .expect("create_buffer failed")
}

fn run_on_gpu(backend: &VulkanBackend, shader: &SpirvShader, hash: u64, words: usize) -> Vec<u32> {
    let bytes = (words * 4) as u64;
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

    let zero = mapped_buffer(backend, bytes, MemoryKind::Upload, MemoryPool::Upload);
    let sink = mapped_buffer(backend, bytes, MemoryKind::Upload, MemoryPool::Upload);
    let globals = mapped_buffer(backend, 128, MemoryKind::Upload, MemoryPool::Upload);
    let root_bytes = 96 + 16 * shader.root_bindings.len().max(1) as u64;
    let root_table = mapped_buffer(backend, root_bytes, MemoryKind::Upload, MemoryPool::Upload);
    let init = mapped_buffer(backend, bytes, MemoryKind::Upload, MemoryPool::Upload);
    let out = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, bytes, true, false)
        .expect("create out failed");
    let readback = mapped_buffer(backend, bytes, MemoryKind::ReadBack, MemoryPool::ReadBack);

    let ptr = |b| backend.buffer_mapped_ptr(b).expect("buffer must be host-mapped");
    let out_va = backend.buffer_gpu_address(out);
    assert!(
        !shader.root_bindings.is_empty(),
        "shader must bind the root UAV through the root table"
    );
    unsafe {
        std::ptr::write_bytes(ptr(zero), 0, bytes as usize);
        std::ptr::write_bytes(ptr(sink), 0, bytes as usize);
        std::ptr::write_bytes(ptr(globals), 0, 128);
        std::ptr::write_bytes(ptr(root_table), 0, root_bytes as usize);
        std::ptr::write_bytes(ptr(readback), 0xAA, bytes as usize);
        let globals_ptr = ptr(globals);
        globals_ptr
            .add(112)
            .cast::<u64>()
            .write_unaligned(backend.buffer_gpu_address(zero));
        globals_ptr
            .add(120)
            .cast::<u64>()
            .write_unaligned(backend.buffer_gpu_address(sink));
        std::slice::from_raw_parts_mut(ptr(init).cast::<u32>(), words).fill(SENTINEL);
        for idx in 0..shader.root_bindings.len() {
            let entry = ptr(root_table).add(96 + idx * 16);
            entry.cast::<u64>().write_unaligned(out_va);
            entry.add(8).cast::<u32>().write_unaligned(bytes as u32);
        }
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, out, 0, init, 0, bytes);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
            buffer: out,
            offset: 0,
            size: bytes,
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
            size: bytes,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, out, 0, bytes);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let got = unsafe { std::slice::from_raw_parts(ptr(readback).cast::<u32>(), words) }.to_vec();

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    for b in [zero, sink, globals, root_table, init, out, readback] {
        backend.destroy_buffer(b);
    }
    got
}

fn assert_matches(got: &[u32], want: &Expect, label: &str) {
    let flat = want.flat();
    let bad: Vec<String> = got
        .iter()
        .zip(&flat)
        .enumerate()
        .filter(|(_, (g, w))| g != w)
        .take(8)
        .map(|(i, (g, w))| {
            format!(
                "{} tid {}: got {g:#010x}, want {w:#010x}",
                want.names[i / STRIDE],
                i % STRIDE
            )
        })
        .collect();
    assert!(bad.is_empty(), "{label} diverges from the wave64 reference:\n{}", bad.join("\n"));
}

fn check(
    backend: &VulkanBackend,
    code: &[u32],
    lds: bool,
    path: Path,
    program: u64,
    expect: fn(u32) -> Expect,
) {
    for waves in WAVE_COUNTS {
        let threads = waves * 64;
        let label = format!("{path:?} program {program} threads {threads}");
        let hash = HASH_BASE + program * 0x10 + (path as u64) * 0x4 + u64::from(waves);
        let shader = translate(code, threads, lds, path, &label);
        let want = expect(threads);
        let got = run_on_gpu(backend, &shader, hash, want.slots.len() * STRIDE);
        assert_matches(&got, &want, &label);
    }
}

#[test]
fn vk_subgroups_ballot_lanes_and_prefix_match_wave64_reference_on_both_paths() {
    let backend = shared_backend();
    let (code, slots) = full_exec_program();
    assert_eq!(slots, full_exec_expect(64).slots.len());
    assert_decodes_to(
        &code,
        &[
            "s_bcnt1_i32_b64",
            "s_ff1_i32_b64",
            "s_flbit_i32_b64",
            "v_readlane_b32",
            "v_readfirstlane_b32",
            "v_mbcnt_lo_u32_b32",
            "v_mbcnt_hi_u32_b32",
            "v_mov_b32",
            "ds_swizzle_b32",
        ],
    );
    let paths = if host_wave() == 32 {
        vec![Path::Pairs, Path::Exchange]
    } else {
        vec![Path::Exchange]
    };
    for path in paths {
        check(backend, &code, false, path, 1, full_exec_expect);
    }
}

#[test]
fn vk_subgroups_exec_masked_halves_and_lds_match_wave64_reference() {
    let backend = shared_backend();
    let (code, slots) = exec_masked_program(true);
    assert_eq!(slots, exec_masked_expect::<true>(64).slots.len());
    assert_decodes_to(
        &code,
        &["s_and_saveexec_b64", "v_readfirstlane_b32", "ds_write_b32", "ds_read_b32", "s_barrier"],
    );
    check(backend, &code, true, Path::Exchange, 2, exec_masked_expect::<true>);
    let (code, slots) = exec_masked_program(false);
    assert_eq!(slots, exec_masked_expect::<false>(64).slots.len());
    let paths = if host_wave() == 32 {
        vec![Path::Pairs, Path::Exchange]
    } else {
        vec![Path::Exchange]
    };
    for path in paths {
        check(backend, &code, false, path, 3, exec_masked_expect::<false>);
    }
}
