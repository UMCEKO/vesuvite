# Vulkan / SPIR-V Shader Debugging & Fixing Guide

Use this playbook when diagnosing or fixing a rendering artifact, wave64->wave32 mismatch, broken shader replacement, or a slow pipeline on native Linux Vulkan (RTX 4090, subgroup size 32) without repeating discovery. §7 is the fan-out playbook for optimising the slowest pipelines in parallel.

## 1. Identify & Classify the Offending Shader

1. **Map frame passes to shader hashes and names:**
   - Capture one frame with `LARP_DUMP_TARGETS=1 LARP_DUMP_WORLD_OFFSET=<offset> LARP_DUMP_DIR=/projects/.hz-tmp/larp-vk/<dir>`.
   - `passes.txt` logs compute passes as `stages=[compute:<hash16>:<repl>]`: `0` = translated by `larp-shader`, `1` = hand-written replacement in `shaders/replace/<hash16>.<stage>.hlsl`.
   - Get containers and SPIR-V for every shader at once with §7.2 step 2 (about 70s). For a single container, cut it out by offset (§7.2 step 3). Format of `<cache>/pipelines/created-shaders.bin`: magic `VICPSHD1`, then repeated `[u32 len][bytes]`; `hash16 = blake3(bytes).to_hex()[..16]`.
2. **Run a 1-2s offline wave64->wave32 probe (no game launch):**
   - `LARP_HOST_MAX_WAVE=32 larp translate --spirv --validate --list <hash>.dxbc` (any Linux release build, e.g. `/projects/.hz-tmp/larp-vk/target/release/larp`). From Rust: `larp_shader::emit::set_host_max_wave(32)`, then `emit_spirv::translate_spirv(container)`.
   - Inspect `p.wave64`, `cs.threads`, `spv.workgroup_size`, `spv.required_subgroup_size`, and `spv.lds_meetings`.
   - Cross-check `crates/larp-shader/src/emit/by_hash/whole.rs` (`Rule::LanePairs`, `WaveWide`) and `crates/larp-shader/src/emit/by_hash/stripped_gone.rs`.
   - `lds_meetings=[0, 0]` alone is **not** a red flag: it only counts barriers around LDS accesses (`ds_*`), so a shader with no LDS always shows `[0, 0]`. The probe output also cannot tell you which `retry.rs` path produced the module. Trace it instead (§1a).
   - **Real red flag:** `wave_local()` refuses the program, yet `retry.rs` still lowers it with `with_local_waves` or `with_local_waves_any`, so each host wave of 32 acts as its own wave and 64-lane ballots, counts and first-lane writes give per-half results. See §6.1.
3. **Read the console ISA:** `larp shader-info --disasm <hash>.dxbc` (the Linux release binary works). Grep for `v_mbcnt`, `s_bcnt1`, `s_ff1`, `v_readlane`, `v_readfirstlane`, `v_permlane`, `dpp`, `s_or_saveexec_b64 -1` (a whole-wave section), `ds_*`, `s_barrier`. A `v_readfirstlane` followed by `v_cmp_eq` / `s_and_saveexec` / `s_andn2_wrexec` and a loop is a waterfall loop, which is exact per host wave.
4. **For replaced shaders (`repl=1`):**
   - Compare `emit::translate(c)` vs `emit_spirv::translate_spirv(c)` `user_data` and `samplers` (Linux skips the binding check in `crates/larp-gpu/src/shader_replace/apply.rs:127-145`).
   - Check `crates/larp-shader/src/emit_spirv/validate/remap.rs` (`OpMemoryModel PhysicalStorageBuffer64 Vulkan`, `Workgroup` barrier/memory semantics, BDA bounds, TLAS/heap remaps).
   - Read `shaders/replace/README.md` before writing or modifying any replacement HLSL.

### 1a. Trace which `retry.rs` path a shader took (about 30s build)

A ready-made patch and probe are in `/projects/.hz-tmp/larp-vk/f2_repro/retry_trace/`. Apply them to a **copy** of the crate, never to the worktree:

```sh
D=/tmp/rtrace/ws; mkdir -p $D/crates $D/apps/probe/src
cp Cargo.toml Cargo.lock rust-toolchain.toml $D/; cp -r .cargo crates/larp-shader crates/larp-tracy $D/crates/ 2>/dev/null; mv $D/crates/.cargo $D/
T=/projects/.hz-tmp/larp-vk/f2_repro/retry_trace
(cd $D && patch -p1 < $T/retry_trace.patch)
cp $T/probe_Cargo.toml $D/apps/probe/Cargo.toml; cp $T/probe_main.rs $D/apps/probe/src/main.rs
(cd $D && CARGO_TARGET_DIR=/tmp/rtrace/target cargo build --release -p probe)
/tmp/rtrace/target/release/probe <spv_out_dir> <hash>.dxbc ...   # writes <hash>.spv, trace on stderr
```

What the trace prints:
- `PLAN`: one line per lowering attempt, with `local`, `local_any`, `split_wave64`, `split_lds`, `subgroup` and `exch_bytes`.
- `RETRY_IDIOM`: the `wave_local()` verdict, with the offset and reason when it refuses.
- `RETRY_PATH line=N`: the original `retry.rs` line whose `return` was taken (`148` = the original program).

Check the SPIR-V with `spirv-dis`: count `OpGroupNonUniform*` and `OpControlBarrier`, and look at what `OpStore`s into `Workgroup` variables under a ballot / `FindILsb` guard.

## 2. Fast Standalone Repro (1-2s on RTX 4090)

- Keep temporary `.dxbc` files and scratch harnesses in `/projects/.hz-tmp/larp-vk/<task>_repro/` (never inside the git repo; never commit game dumps or copyrighted binaries).
- Validate every emitted or remapped SPIR-V module with `spirv-val --target-env vulkan1.3`.

## 3. Clean Root Fix & Hard Invariants

- Fix the root cause in `crates/larp-shader/`, `crates/larp-gpu-vk/`, `crates/larp-gpu/`, or a clean Vulkan-native replacement in `shaders/replace/` — never use settings/config workarounds or silent fallbacks.
- When modifying `crates/larp-shader/`:
  - Treat as `Cache: FULL`.
  - Register any new module outside `emit/by_hash/*.rs` and `emit/sites/table.rs` in `larp_shader::sources()` (`crates/larp-shader/src/lib.rs`).
  - Verify both **wave32 (NVIDIA)** (`set_host_max_wave(32)`) and **wave64 (AMD)** (`set_host_max_wave(64)`) lowering plus `spirv-val --target-env vulkan1.3`.
  - `emit_spirv` reuses DXIL's analyses (`crate::emit::lower::*`). A change to a shared helper (`lds_meetings`, `lds_left_out`, `wave_local`, `all_lane_blocks`) changes DXIL on Windows too: check both backends.
- Keep every `.rs` file strictly `< 1,000` lines; zero `/* */` blocks and zero consecutive `//` lines in added/edited Rust code; never weaken PR #376 PSO blob scoping (`crates/larp-gpu/src/pipeline/blobs.rs`); pure LF + `bash -n` on `linux/*`; never name trademarked game titles in code or commits.

## 4. Permanent Synthetic Regression Tests

- Add a fast unit test (`larp-shader` / `larp-gpu` / `larp-gpu-vk`). For wave lowering, `crates/larp-shader/src/emit_spirv/tests/wave_barriers.rs` has the pattern: `with_host_wave32(true|false, ..)`, a hand-encoded `NativeProgram`, `translate_spirv_built`, then `lds_meetings`, `count_spv_op(op::CONTROL_BARRIER)`, `validate_spirv`, `run_spirv_val`. DXIL for the same program: `crate::emit::emit(&c, &nat, &p, &st, &io, &res)`.
- Add a real-GPU synthetic `vk_smoke` test (`crates/larp-gpu-vk/tests/vk_smoke/`, following `lane_pairs.rs`) that executes on the RTX 4090 in `< 2s` and fails if the bug regresses. Create the backend first (it sets the host wave size), and make the expected output impossible under the bug: for example, give the two 32-lane halves different populations, so a race can never produce the full count.

## 5. Verification & 4K Visual Proof

- Full test matrix:
  - `cargo test -p larp-shader`
  - `cargo test -p larp-gpu-abi`
  - `cargo test -p larp-gpu-vk --lib`
  - `cargo test -p larp-gpu --lib -- --test-threads=4`
  - `cargo test -p larp-gpu-vk --test vk_smoke -- --test-threads=1`
  - `cargo xwin check -p larp`
  - `cargo xwin check -p larp-gpu --features diagnostics`
- Final real-game 4K capture (only after standalone repro + tests pass):
  - Build with `CREW_CARGO=0 CARGO_TARGET_DIR=/projects/.hz-tmp/larp-vk/target_<name>`.
  - Run headless (`unset WAYLAND_DISPLAY WAYLAND_SOCKET DISPLAY`), **always** `SDL_AUDIO_DRIVER=dummy SDL_AUDIODRIVER=dummy`, `systemd-run --user --scope -p MemoryMax=28G`, `LARP_SHADER_REPLACE=<spv_dir>`, `LARP_DUMP_WORLD_OFFSET=700`, `LARP_DUMP_TARGETS=1`, `LARP_VK_GPU_PROFILE=full:700`.
  - Use a **fresh/isolated `LARP_CACHE_DIR`** whenever `Cache: FULL` changed so stale cached SPIR-V is never reused.
  - Stop cleanly with `pkill -INT -x larp` (wait up to 12s, then `pkill -KILL -x larp`) and visually inspect the captured PNG.

## 6. Known Findings (do not re-research)

Line numbers are as of `cbbae65`. Evidence (trace log, ISA listings, SPIR-V) is in `/projects/.hz-tmp/larp-vk/f2_repro/retry_trace/`.

### 6.1 `retry.rs` uses `with_local_waves` on programs that `wave_local()` refused

- In `crates/larp-shader/src/emit_spirv/retry.rs:75-116` (`for exact in [true, false]`), the test `if idiom(p, st) == exact` (`:96`) runs `with_local_waves` on the **`exact=false`** pass, which means it runs precisely when `wave_local()` (`crates/larp-shader/src/emit/lower/waves.rs:15`) has refused the program.
- `done()` (`retry.rs:40-42`) only checks that `required_subgroup_size != Some(64)`, so the result is accepted.
- `with_local_waves_any` (`retry.rs:117-133`) is the next fallback after that.
- `with_local_waves`'s own comment admits the cost (`waves.rs:747-750`): "where a count or sum goes is not checked … gets its half's result".
- A program reaches this path only after the original program is stuck at subgroup 64. `WaveWide` retries need exactly 64 threads (`retry.rs:188-192`), and lane pairs need a multiple of 64 threads, no LDS, and a `Rule::LanePairs` row (`emit_spirv/program.rs:371-391`, `retry.rs:16`).
- DXIL runs the same `exact=false` step (`emit/forms.rs:112-162`) but does not misbehave, for two reasons:
  1. In DXIL's local mode the plan still adds LDS barriers, or keeps 64 lanes when it cannot (`emit/lower/setup.rs:63,91-210`). SPIR-V's `plan.rs:59-61` sets `wave = 32` before any LDS check.
  2. DXIL refuses lane reads, masks read as data, constant masks and wave-wide branches in a half-wave (`self.local`). SPIR-V has no `local` flag at all.
- Not yet measured: how many other programs in `created-shaders.bin` take this path. Run the §1a probe over every CS and grep for `RETRY_IDIOM exact=false` followed by `RETRY_PATH line=101|112|124|132`.

### 6.2 F2: whole 16×16 shadow tiles black or flickering (prison window scene, frame 12424)

**Root cause:** `eae3498e6553afa8` `CS_CalcRasterClassificationListCounts` (15 groups × 1024 threads, one thread per tile) takes the §6.1 path (`RETRY_PATH line=101`). `wave_local` refuses it at `0xf8c` with "a count or sum over the wave used as data".

What the console ISA does, per class c in 0..24 (`0xf48-0xfa4`):
- `s_ff1_i32_b64 exec` finds the first lane, and `v_mbcnt` gives each lane its number 0..63.
- `s_bcnt1_i32_b64` counts the lanes of the 64-lane wave in class c.
- That first lane does a **plain** `ds_write_b32` (not an atomic) of the count to LDS dword `c*32 + (tid>>6)`.
- Thread 0 then adds the counts up over the 16 waves and stores the group's totals (stride 100) at element `s6` of table +0x40.

The emitted SPIR-V uses a subgroup-scope `OpGroupNonUniformBallot`, the first lane from `FindILsb`, and `SubgroupLocalInvocationId`. Both host waves of each console wave therefore `OpStore` their own 32-lane count to the same `Workgroup` dword `(LocalInvocationId.x >> 6) + (c << 5)`. Whichever lands last wins, so the counts come out too low and change from run to run.

Downstream chain (dispatch order from `passes.txt`, ops 8963-8971):
- `eae3498e` (per-group counts)
- `1b665832ef2a0ca6`: 25 threads, adds the counts up over the groups. Exact: one host wave.
- `b8f3f7979d6bbc50` `CS_WriteRasterClassificationResults`: HLSL replacement that combines the two host waves through `xch`, so it is correct. It writes its full count starting at the too-small group start offset.
- `413a52a2e694f25c`: one thread, writes the indirect dispatch arguments.

Tile entries overlap or fall off the end of each class list, so whole tiles are never shaded, or are shaded by the wrong variant. The race explains the flicker.

**Checked and not at fault** (no need to re-check):

| Shader | Path | Why it is fine |
|---|---|---|
| `9991e29feaa26e3e` CS_ShadowTileClassify `[8,6,1]` | original (`:148`) | 3× `v_readfirstlane` of uniform values; no LDS, ballot or mbcnt. `wave64` is the console default (48 threads = one wave, 16 lanes idle); `lds_meetings=[0,0]` because there is no LDS. |
| `7b2c3c1db2298f44` CS_ShadowTileBalanceRTCost `[8,6,1]` | original | all 15 `v_readfirstlane` are waterfall loops |
| `5741294cf872ffb9` / `f11c3ddeaeb7d602` CS_ShadowRevealTiles* | original, split LDS | `ds_max_u32` in one wave; SPIR-V has a barrier before the write, before the atomic and after it |
| `1b665832ef2a0ca6`, `413a52a2e694f25c` | original | 25 threads / 1 thread: one host wave |
| `b8f3f7979d6bbc50` | replacement | adds the two host waves' counts together (`shaders/replace/b8f3f7979d6bbc50.compute.hlsl:229-260`) |

**Exact path taken, but outputs not checked on a GPU:**
- `0c028454b58543f0` CS_ShadowUnifiedClearRaster: one group per tile; min and max over the whole wave plus first-lane LDS writes; split exchange with `lds_meetings=[2,2]`.
- `0ea6fac38d096770` CS_DenoiseShadowMaskLDSPacked: an LDS table filled by lanes < 9; `lds_meetings=[2,26]`.

**Fix options (owner decision pending):**
1. A replacement `shaders/replace/eae3498e6553afa8.compute.hlsl`. The counting and adding-up code in `b8f3f7979d6bbc50.compute.hlsl:229-284` is the same logic, already exchanged correctly through `xch`. Goes in the `Cache: FULL` milestone.
2. **Root fix (spec drafted):** make SPIR-V match DXIL.
   - `plan.rs`: no local-mode short-circuit; `own_barriers` only with `local_waves()`; a `local` flag so cross-lane ops stay per host wave while LDS still gets `split_lds` barriers.
   - DXIL's half-wave refusals.
   - The missing `ir::without_stall_guard` retry (`emit/forms.rs:203-221`, whose comment names `eae3498e`, `67353810417f6c19` and `4e9b58cc637d9272`) at the end of the `stuck` block in `retry.rs`.
   - DXIL itself translates `eae3498e` with `lds_meetings=[405, 12]`. The test synthetic and the `vk_smoke` model are in the spec.

### 6.3 SPIR-V features DXIL has that `emit_spirv` lacks

Check this list before assuming the two backends behave the same:

- `STRIPPED_GONE` (`gone` / `gone_slot` / `settle_left`, `emit/lower/guards.rs:222-500`). SPIR-V keeps the left-out `s_cbranch_execz` as a no-op (`emit_spirv/instruction.rs:42`), so a wave with no lanes left walks the region.
- `with_made` (`Rule::WaveWideMade`). SPIR-V treats it as `WaveWide` (`retry.rs:53-56`).
- `with_idle_lds_reads`: no port needed. SPIR-V clamps every LDS index (`lower_mem/flat_lds.rs:568-569`), and the guarded result is dropped.
- DXIL's `LANE_MASK` → `widen_with` / `with_split_joins` retry and its threading retry (`emit/forms.rs:227-269`).
- SPIR-V counts a `v_readfirstlane` that is not a waterfall loop as crossing halves (`plan.rs:41,67`); DXIL does not (`setup.rs:67-98`).

## 7. Fan-out Playbook: Optimising the Slowest Pipelines

Goal: one orchestrator spends about 15 minutes producing a **dossier row per hot pipeline**, then hands each row to a worker that edits right away. All the research is in this section; workers should not need to rediscover tools, formats or file ownership.

### 7.0 Read this before choosing targets (measured at `cbbae65`, frame 12424, prison scene, 2560×1440)

```
wall_gpu_ms=119.970 active_cmdbuf_ms=41.780 inter_submit_gap_ms=78.190 cmd_bufs=210
Compute 3476 scopes 13.086 ms | ComputeIndDirect 1004 / 17.319 ms | RenderPass 94 / 9.110 ms
ClampExplicit 994 / 3.755 ms | BlasBuild 66 / 1.831 ms | CopyImg 122 / 1.699 ms | barriers < 0.4 ms
```

- **About 65% of GPU wall time is idle gaps between submits.** `wave21_gpu_profile.log` shows the same (80 of 129 ms). Pipeline work can win at most `active_cmdbuf_ms`. Treat gap reduction (submission and CPU side, `crates/larp-gpu-vk/src/cmd/`, queue submit) as its own track, not a shader lane.
- **Full mode inflates small scopes.** `full` writes two `ALL_COMMANDS` timestamps around every dispatch, and the average Compute scope is 3.8 µs. Rank with `full`, but quote before/after totals from `LARP_VK_GPU_PROFILE=cmdbuf:<n>`, which stamps only whole command buffers.
- **The top list ranks single scopes, not pipelines.** `vk_gpu_profile_top` prints the 20 longest scopes (`crates/larp-gpu-vk/src/prof.rs:874-889`). A pipeline that runs 500 dispatches at 20 µs (10 ms in total) never shows up. Seam S1 (§7.5) fixes this.
- **RenderPass names are approximate.** A render pass is one scope: `meta` is the draw count, and the name is the graphics pipeline bound **when the pass began** (`cmd/rendering.rs:316-318`), possibly left over from the previous pass. Per-draw cost inside a pass is not measured; use the leave-out test in §7.3 for class R.
- **Copy-queue work is never timed** (`prof.rs:604-611`).

### 7.1 Capture (one game run, about 6 min)

Use the §5 command line with `LARP_VK_GPU_PROFILE=full:700`, which profiles the world frames numbered 700 and 820 (`prof.rs:45-54`), and keep the log:
- Pin the build commit and use a fresh `LARP_CACHE_DIR`.
- Use the same scene and offset for every before/after run. Frame numbers drift with cache warmth (see the capture-pitfalls memory), so profile a spread of offsets and use the same one before and after.
- Profile lines are `vk_gpu_profile_summary|cats|top: frame_seq=N …`, with ANSI colour codes. Strip them with `sed -E 's/\x1b\[[0-9;]*m//g'`.
- Pipeline names look like `[compute <hash16>]` or `[mesh <h>, pixel <h>]` (`crates/larp-gpu/src/pipeline/host/build.rs:51`, `Shader`'s `Debug` impl in `pipeline.rs:69`).

### 7.2 Build every dossier row (about 2 min, offline)

```sh
K=/projects/.hz-tmp/larp-vk/perf_<name>; mkdir -p $K/spv
LARP=/projects/.hz-tmp/larp-vk/target/release/larp            # or a fresh build of the commit under test
# 1. Profile rows: see step 4.
# 2. SPIR-V for every created shader, as the RTX 4090 gets it (19,055 containers in 71s at --jobs 16):
LARP_HOST_MAX_WAVE=32 LARP_EMIT_DUMP=$K/spv LARP_SHADER_REPLACE=0 \
  $LARP translate --spirv --list --jobs 16 ~/.cache/larp/cache/pipelines/created-shaders.bin > $K/translate.txt
#    file names: <src>_0x<offset>__<hash16>__<code8>_<Cs|Ps|Vs|Ms>.spv  (the offset is into created-shaders.bin)
# 3. One console container (the DXBC size is the u32 at +24):
python3 -I -c 'import sys,struct;f=open(sys.argv[1],"rb");o=int(sys.argv[2],16);f.seek(o+24);n=struct.unpack("<I",f.read(4))[0];f.seek(o);open(sys.argv[3],"wb").write(f.read(n))' \
  ~/.cache/larp/cache/pipelines/created-shaders.bin 0x<offset> $K/<hash>.dxbc
$LARP shader-info --disasm $K/<hash>.dxbc > $K/<hash>.isa
# 4. Dossier rows (TSV), one per (rank, shader stage):
bash /projects/.hz-tmp/larp-vk/perf_fanout/dossier.sh <run.log> $K/spv <worktree> [frame_seq] > $K/dossier.tsv
```

`dossier.sh` (scratch kit, not in git) prints these columns: `frame rank kind dur_ms meta stage hash local_size words barriers subgroup_ops loops replaced by_hash`.
- `barriers` / `subgroup_ops` / `loops` are static counts of `OpControlBarrier`, `OpGroupNonUniform*` and `OpLoopMerge`.
- `replaced` is an existing `shaders/replace/<hash>.*.hlsl`.
- `by_hash` lists the `emit/by_hash*` tables that name the hash.

Subgroup size and `lds_meetings` are not in the SPIR-V. Get them per hash with §1 step 2, and the retry path with §1a.

**Seed backlog** (frame 12424, `cbbae65`; regenerate before you dispatch):

| rank | kind | ms | shader(s) | static shape | first class guess |
|---|---|---|---|---|---|
| 1 | RenderPass (180 draws) | 1.226 | vertex `25ebc92075b62822`, pixel `1cd9bc634417a981` | PS 68k words, 88 subgroup ops | R |
| 2 | Compute | 1.153 | `b0095eb50222e808` 256×1×1 | **29 barriers**, 18 subgroup ops | B |
| 3 | ComputeIndDirect | 1.076 | `919bafe017d59512` 32×1×1 | 92k words, 8 loops, no barriers | A |
| 4, 7 | RenderPass | 0.872 + 0.787 | mesh `87836f07b3b98e3d`, pixel `cc6def9058a4bc0a` | PS 121k words, **613 subgroup ops** | R / S |
| 5 | RenderPass (359 draws) | 0.870 | mesh `b7a81f5b96f4ca93`, pixel `43e24028d4a1faef` | small | R |
| 8 | ComputeIndDirect | 0.719 | `bba90b2f0ff2eada` 32×1×1 | 70k words, 7 loops | A |
| 9 | Compute | 0.590 | `5cf00dc39042edaf` 32×1×1 | 112k words, 91 subgroup ops | S |
| 10 | ComputeIndDirect | 0.572 | `9f1e01df5796c330` 32×1×1 | **300k words, 30 loops** | A |
| 11 | ComputeIndDirect | 0.572 | `7a071f906f98311b` 32×1×1 | 124k words, 13 loops | A |
| 14 | Compute | 0.479 | `df11dcd012cd7382` 64×1×1 | 28k words, 1 barrier | A |
| 15 | ComputeIndDirect | 0.467 | `0ae69044bfd15035` 32×1×1 | **368k words, 32 loops**, 131 subgroup ops | A |
| 19 | Compute | 0.402 | `0a5ecfee6b79e13b` 64×1×1 | **156 barriers**, `whole.rs` + `idle_lds_reads.rs` | B |
| 6 / 16 / 20 | CopyImg / BlasBuild / AsQuery | 0.853 / 0.449 / 0.402 | host-side | — | H |

None of these has a replacement yet. 32×1×1 groups are native wave32 programs, so the split-wave classes (B, and part of S) do not apply to them.

### 7.3 Classify each row, then pick the lever

| class | signature in the dossier / ISA | lever | owned files (one lane each) | lane kind |
|---|---|---|---|---|
| **B: split-wave barrier storm** | wave64 CS translated at subgroup 32, `barriers` ≫ the console's `s_barrier` count, high `lds_meetings[0]` | per shader: a replacement HLSL written for wave32 (pattern: `b8f3f7979d6bbc50.compute.hlsl` `xch`). In the translator: more meetings left out (`emit/lower/waves.rs` `lds_left_out`), or fewer exchange rounds (`emit_spirv/lower_wave/sections.rs:50`, `exchange_pairs`). | replacement: `shaders/replace/<hash>.*` only. Translator: one lane per helper; changes DXIL too (§3). | replacement: implementer; translator: high-reasoning-implementer |
| **A: ALU or loop heavy** | large `words`, many `loops`, few barriers | first check that loops end by their own test: a `diagnostics` build with `LARP_LOOP_REPORT=1` names loops that run to the limit (`emit/mod.rs:148-176`). Otherwise a replacement HLSL, or a translator peephole in `emit_spirv/opt/` (measure with `LARP_SHADER_OPT`, `emit/mod.rs:183-200`) | `shaders/replace/<hash>.*`, or one `emit_spirv/opt/*.rs` pass per lane | implementer |
| **S: subgroup-op heavy** | high `subgroup_ops` (ballots, broadcasts, shuffles from lowered `v_mbcnt` / DPP / masks) | find which wave idiom (`emit_spirv/lower_wave/cross_lane.rs`, `shape.rs`) emits them; if it is one idiom across many hashes, fix that lowering once; otherwise a replacement | one lowering function per lane, plus a test in `emit_spirv/lower_wave/tests.rs` | high-reasoning-implementer |
| **R: render pass** | `kind=RenderPass` | localise first: `LARP_LEAVE_OUT=<hash>` on each pixel or mesh hash of the pass, then compare the pass's `dur_ms`. The leave-out test is confounded for tile-list programs (capture-pitfalls memory). Then class A or S on that shader. | as A/S | implementer |
| **H: host-side** | `CopyImg`, `BlasBuild`, `AsQuery`, `Clamp*`, `Barrier*` categories | `cmd/indirect.rs` / `cmd/passes.rs` (clamps, AS builds, queries), `cmd/rendering.rs` (barriers: compare `LARP_VK_BARRIER_NARROW=1` / `LARP_VK_UAV_NARROW=1`), copies in `cmd/` | one `cmd/*.rs` file per lane | implementer |
| **G: submit gaps** | `inter_submit_gap_ms` ≫ `active_cmdbuf_ms` | submission batching and CPU stalls: profile with Tracy (`larp_tracy` zones), not with GPU timestamps | separate track | high-reasoning-implementer |

Parallelism rules:
- **Replacement lanes are fully parallel.** Each owns only `shaders/replace/<hash>.*`; rebuild the replacements with the existing build.
- **Translator lanes are parallel per lowering function, not per shader.** Two hot shaders with the same cause go to **one** lane. Every translator lane is `Cache: FULL` and must report wave32 and wave64 output (§3).
- **Never** give two lanes the same file. `emit/lower/waves.rs`, `emit_spirv/lower_wave/plan.rs` and `emit_spirv/retry.rs` are single-owner hot spots; F2's fix (§6.2) owns `plan.rs` and `retry.rs` until it lands.

### 7.4 Worker brief template (fill every field; the worker does no other research)

```
Target: <kind> <hash16> (<stage>), rank <r>, <dur_ms> ms at frame <seq>, build <commit>, scene <offset>
Dossier: local_size=<..> words=<..> barriers=<..> subgroup_ops=<..> loops=<..> subgroup=<32|64> lds_meetings=<..> retry_path=<line>
Class / lever: <B|A|S|R|H> / <exact change>
Artifacts: $K/<hash>.dxbc  $K/<hash>.isa  $K/spv/*__<hash>__*.spv
Owned files: <exact list>; do not touch anything else
Acceptance:
  - perf: cmdbuf-mode active_cmdbuf_ms and this pipeline's full-mode dur_ms, before/after, same commit base, same scene and offset, fresh LARP_CACHE_DIR
  - correctness: 4K PNG at the same offset, visually unchanged; spirv-val --target-env vulkan1.3
  - translator lanes: unit test + wave64 output unchanged (set_host_max_wave(64)); replacement lanes: shaders/replace/README.md rules
Report: numbers table, files changed, anything that went outside the owned files
```

### 7.5 Seams that make the next round cheaper (not built yet)

- **S1: per-pipeline totals in the profiler.** In `crates/larp-gpu-vk/src/prof.rs` `finish_and_log_frame`, group `individual` by `pso_raw` and log `vk_gpu_profile_pso: frame_seq= rank= pso_id= count= total_ms= max_us= name=` for the top 40 by `total_ms`. This one file is under 1,000 lines (979 now: move the parsing tests out first if needed). Then `dossier.sh` ranks by total time, not by single scopes.
- **S2: subgroup size and `lds_meetings` in the SPIR-V dump.** Add `wg=`, `subgroup=` and `lds=` to the `--list` line in `apps/larp/src/translate/spirv.rs:43,51`, so §7.2 step 2 alone fills every column.
