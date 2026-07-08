# regcmd ISA Reference

The consolidated reverse-engineering reference for the RK35xx NPU register-command (regcmd)
matmul path — the durable "lab notebook" behind `src/npu.c`. Validated on **RK3588**; the ISA is
shared across the family, the numeric limits are per-SoC (see [Adding an SoC](https://github.com/oRKLLM/ork-driver/blob/main/docs/ADDING_AN_SOC.md)).

## Submission model

- Driven through the in-tree **`rknpu` DRM driver**, ioctls on **`/dev/dri/card1`** — the
  PRIMARY card node, **not** `renderD129` (raw `RKNPU_SUBMIT` only works on the card node).
- A matmul is a **regcmd program** (a list of register writes) placed in a DMA buffer; a
  `rknpu_task` descriptor points at it; `RKNPU_SUBMIT` runs it on a core.
- `rknpu_task`: `enable_mask=0xd`, `int_mask=0x300`, `int_clear=0x1ffff`, `regcfg_amount=108`,
  `regcmd_addr=<dma>`. `rknpu_submit`: `flags=0x5`, `task_number=1`,
  `subcore_task[0]={0,1}`, `core_mask=0x1`.

## regcmd encoding

Each entry is a `(word0, word1)` u32 pair:

```
reg_offset = word0 & 0xffff
block_id   = word1 >> 16
value      = ((word1 & 0xffff) << 16) | (word0 >> 16)
```

Blocks: **`0x0201`** CNA (feature/conv engine), **`0x0801`** DPU, **`0x1001`** PPU / core
output, **`0x0101`** PC (program control). Patching note: some regs (e.g. `0x1040`) appear in
the template **more than once** — patch **all** matching `(reg,block)` entries; the NPU uses a
later copy, so first-match-only leaves a stale value (only shows up on multi-M-tile shapes).

## Key registers

| reg (block) | meaning | value |
| :--- | :--- | :--- |
| `0x1024` (0201) | K dims | `((K-1)<<16)\|K` |
| `0x1030` (0201) | weight byte amount | `K*N*2` (fp16) / `K*N` (int8) |
| `0x1034` (0201) | K stride | `K*2` (fp16) / `K` (int8) |
| `0x1044` (0201) | K passes | `K/32` (fp16) / `ceil(K/64)` (int8) |
| `0x1088` (0201) | K | `K` |
| `0x107c` (0201) | **CBUF entries per activation slice** (NVDLA `D_ENTRY_PER_SLICE`) | `K/8` (fp16) / `K/16` (int8) / `K/16` (int4) — elements/entry = 8 / 16 / 16 |
| `0x1020 / 0x102c / 0x1084` (0201) | M (rows) | `M`, `0x10000\|M` |
| `0x1010` (0201) | **rows per internal M-tile** | `16 * min(M+1, R)` |
| `0x1040` (0201) | **M-tile schedule** | see below |
| `0x1038` (0201) | N | `0x1010000 \| N` |
| `0x1070` (0201) | feature (A) IOVA | dma |
| `0x1110` (0201) | weight (B) IOVA | dma |
| `0x4020` (1001) | output (C) IOVA | dma |
| `0x4034 / 0x405c` (1001), `0x3014` (0801) | output M dims | `M-1`, `(M-1)<<16` |
| `0x403c / 0x4058 / 0x4038` (1001), `0x3018` (0801) | output N dims | `N-1`, `(N/4)-1` |
| `0x000d / 0x000f` (1001), `0x00810000` | **CORE_CTRL (execution start)** | `0x000d` (start), `0x000f` (start and **WAIT** for MAC array to finish) |
| `0x0101:0x10` (0101) | PC-chain: next regcmd addr | dma / 0 to end |
| `0x0101:0x14` (0101) | PC-chain amount | `0x37` (non-last) / `0` (last) |

### `0x107c` — entries per activation slice (NVDLA `D_ENTRY_PER_SLICE`)
Sizes the CBUF slice for the K input channels: **value = K / (elements per CBUF entry)**, where
elements/entry = **8 (fp16), 16 (int8), 16 (int4)** — a 128-bit entry for fp16/int8, and int4 **reuses
int8's 16-element entry** (only 64 of 128 bits used; it does *not* double-pack to 32/entry). fp16 (`K/8`)
and int8 (`K/16`) are the production-validated values; int4 (`K/16`) matches int8 and was confirmed by fuzz
(Exp-2026-07-07). This register **gates int4 native multi-M batch mode**: at `K/16` it opens the activation
budget to `rows×K ≤ 16384`, enabling `min(M/2, 16384/K)` rows/submit (8 @ K=2048, 32 @ K=512). A dense int4
entry (`K/32`) — if the HW supports it — would double that; open RE (see [Reverse-Engineering-Roadmap]).

### The M-tiling scheduler (`0x1010`, `0x1040`)

The NPU iterates M in internal tiles of **R rows** within one submit. `R = cbuf_elems/K`
(RK3588: `cbuf_elems=32768` fp16, `65536` int8 — int8 packs 2× rows/CBUF).

- `0x1010 = 16 * min(M+1, R)`.
- `0x1040` (clean power-of-2 K): `base - slope*(mg-1)`, where `lg=log2(K/256)`,
  `base=0xb1-15*(2^lg-1)`, `slope=15*2^lg`, `mg=max(1, M/64)`, floored at `0x1b`.
  int8 uses the same formula at **effective K = K/2**.
- **Decode (M=1): `0x1010=0x20`, `0x1040=0xb1`** — one submit for any K **up to ≈10752 elements**
  (raw, dtype-independent; see below). Larger K still needs K-split.
- The `0x2000` bit in `0x1040` is a **"subsequent M-tile" flag** (used when PC-chaining M-tiles),
  **not** a K-accumulate — see ruled-out interpretations.

## Operand tile layouts

- **Feature (A):** flat `[M][K]` row-major fp16.
- **fp16 weights (B):** `[Ntile][Ktile][16][32]` — N-tile=16, K-tile=32, transposed within tile.
  `B[(k0+kt*32+kk)][n0+nt*16+nl]` → `bb[nt*KT*16*32 + kt*16*32 + nl*32 + kk]`.
- **int8 weights:** `[Ntile][Ktile][32][32]` — N-tile=32.
- **Output (C):** flat `[M][N]` fp32.

## Limits & tiling (RK3588)

| limit | value | handling |
| :--- | :--- | :--- |
| rows per M-tile | `R = 32768/K` (fp16) | internal M-scheduler, or software M-tile |
| contraction slice | `K ≤ 2048` per slice | K-split, accumulate fp32 partials host-side |
| **output width** | **`N ≤ 8192`** | N-tiling (N>8192 silently wrong otherwise) |
| **single-op K (M≤R)** | **raw K ≤ 10752** | dtype- & N-independent; larger K → K-split |

**The single-op K ceiling is a raw contraction-length cap at K=10752 exactly** (= 21×512 = 336 fp16
/ 168 int8 K-tiles) — *not* a tile count. Confirmed by `tools/ksubmit_probe` (RK3588): **K=10752
correct, K=10784 wedges** the submit; **dtype-independent** (fp16 dies in the same raw band, 8192 OK
/ 11008 wedge) and **N-independent** (K=10752 OK at N=512/2048/8192). Near but under `cbuf_elems/3`
(32768/3 ≈ 10923; 3×10752 = 32256), though not an exact 3K≤cbuf rule. An earlier guess that the cap
was 256 K-tiles (→ int8 reaching K=16384) was **refuted** by the probe: int8 K=11008 is only 172
tiles yet wedges. This is a hardware limit the closed runtime obeys too (not an ork-driver encoding
bug). See
[Performance → Decode single-submit experiment](Performance#decode-single-submit-experiment--the-k-ceiling-and-the-iova-blocker).

The single-op large-K scheduler for general M (M>R) follows a **nonlinear CBUF heuristic**
(R: K=1024→48, 2048→32, 4096→24, 6144→16, 8192→9; base `0x1040`: 0x84,0x48,0x2a,0x39,0x48,0x66,0x84)
— no clean closed form; the K-split hybrid sidesteps it and is the production path.

## State gotchas

- **Cold start:** the first submit to a freshly-allocated output buffer returns **stale** data.
  Run it twice once (a warmup), and re-warm whenever the output buffer is reallocated.
- **Feature address caching:** the NPU caches feature state by address across sequential submits.
  A single **stable** reused feature buffer is correct; **rotating** buffers corrupts results
  (corruption grows with pool depth). Opposite of the multi-task-in-one-submit case.
- **int8 cold-start wedge → fixed with a reset:** the *first* int8 (w8a8) submit after entering
  int8 mode **wedges** (the job never completes; the kernel logs `job timeout … task counter: 0`
  on `mask: 0x1`, soft-resets, recovers). The int8 regcmd mode is stateful. **Fix:** issue
  `RKNPU_ACT_RESET` (action 6) when entering int8 mode — it primes the NPU so the first submit
  completes; cost is one benign `soft reset` line, no job-timeout. fp16 never wedges (it
  cold-starts *stale*, fixed by the warmup re-run, not a reset). So: reset only on int8 entry;
  warmup (one throwaway submit, result discarded) for the fresh-buffer stale read on both.
- **Multi-core submit — works, but two crash traps.** Targeting one core is `core_mask=1<<i`
  (0x1/0x2/0x4); running all cores = round-robin single-core submits, like librkllmrt.
  1. **Populate all `subcore_task[0..2]`** (each `{task_start,1}`) even for one core. `core_mask`
     != `0x1` with only `subcore_task[0]` set → NULL deref in `rknpu_job_subcore_commit` → Oops.
  2. **Keep the per-submit `RKNPU_ACT_RESET` as wedge recovery.** It clears the **job-queue** state
     after a timed-out submit, not just int8 cold-start. Removing it (RESET once) and then firing
     many short-timeout/wedging submits — worse, concurrently across cores — corrupts the queue →
     hang in `rknpu_job_next` with **IRQs disabled + RCU stall** (hard hang, power-cycle required).
     RESET after any wedge before the next submit; never storm concurrent submits over wedging values.
  Validated working on all 3 cores; gives 1.69× decode (see [Performance](Performance)).

## Methodology

**Capture → diff → decode.** Run Rockchip's `librknnrt` matmul under the
[`regcmd_capture.c`](https://github.com/oRKLLM/ork-driver/blob/main/tools/regcmd_capture.c)
LD_PRELOAD shim, byte-compare its regcmd/buffers against our synthesized version **with
identical random data**, localize the first divergence, decode that register/layout, repeat.
Uniform-data probes hide layout bugs (they pass while random data diverges) — always diff with
random data.

## Ruled out (don't re-walk these)

- **Kernel driver task batching (`task_number > 1`)** → `-EINVAL` or timeout. The upstream driver's `subcore_task` array management and IRQ masks are broken for multi-task queueing.
- **Hardware Chaining via `PC_DATA_ADDR`** → Stack corruption or race conditions. Jumping between completely separate blocks of `108` pairs without pausing the parser causes the MAC array to get out of sync. **Solution:** Concatenate all tasks into a *single* `regcmd` array and write `CORE_CTRL = 0x000f` between tasks. This starts the MAC array *and* instructs the parser to wait for completion before proceeding, achieving zero-overhead chaining as a single `task_number = 1` job.
- **Cross-submit accumulation via the `0x2000` bit** → wrong (yields last-slice-only). The
  on-chip accumulator resets between submits; accumulation only works within one chained submit.
- **"PC_DATA accumulation buffer" theory** → disproved. A full regcmd diff of librknnrt's two
  chained ops at K=4096 shows they differ only in feature/output address (same weights): they
  are **M-tiles each doing the full K**, not K-slices accumulating. `0x2000` is the M-tile flag.
- **General-M large-K via M-tile PC-chaining** works but re-reads the full weights per M-tile
  (~22× for M=512,K=4096) → bandwidth-bound, slower than K-split on RK3588. Kept as a reference
  primitive for future NPUs with more bandwidth.

### `0x1068` (0201) — int8 output row-offset (`D_DST` Y-offset analog)
Found by the i8fuzz sweep (2026-07-08). 0 in the captured int8 regcmd (`REGCMD_I8`). Setting it to `v`
shifts EVERY output row uniformly: `physrow = m + v` (m=logical row). Confirmed at K=512/M=8/N=64: v=1 → rows
at physrow 1..8, v=4 → 4..11, etc. (rows shifted past the M-row output buffer are lost). It's a destination
base-row offset, NOT a batch stride — do not confuse with int4's `0x405c` batch trigger. (`0x1014`/`0x1028`
also perturb int8 output layout — stride/count-related — but not coherently.)

## Domain-1001 matmul engine (0x40xx block) — vendor RKNN matmul-API capture (2026-07-08)
Captured programmatically from librknnrt's `rknn_matmul_run` across all runnable types × a shape grid
(tools: ~/rknn_sdk/mm_cap.c + rknpu_dump.so + decode_reg). The RKNN matmul API emits ONE self-contained
engine block: **domain 1001, addrs 0x4004–0x412c (~47 reg writes, regcfg_amount=108)**. No CNA (0x10xx)
or CDMA/CSC (0x50xx/0x60xx) block appears — this matmul engine is BANKLESS streaming.

### (value,target) encoding (calibrated from regcmd_i8.h)
Each entry = 2 u32: `addr=w0&0xffff`, `value=((w1&0xffff)<<16)|(w0>>16)`, `domain=w1>>16`
(0x0201=CNA, 0x0801=DPU, 0x1001=this matmul/PPU engine).

### Register semantics (from shape-sweep diffs)
| reg | meaning |
|---|---|
| 0x4010 | **precision/mode**: fp16→f32 a8000002 · fp16→f16 48000002 · int8→i32 80000000 · int8→i8 0 · int4→i16 38000006 |
| 0x4020 / 0x4010[hi] | A base address (steps per task/tile) |
| 0x4034 | **row count = M-1** (in-task batch) |
| 0x405c[31:16] | **batch dim = M-1** (same reg as int4 "stride"); 0 in multi-task int4 |
| 0x403c | output width: (N-1)|((N-1)<<16) |
| 0x4058 | N-1 |
| 0x4038 | output tiling: (N/4-1)|((N/4-1)<<16); nonzero only when in-task M>1 |
| 0x4050 | weight stride: int8 0x7fc, int4 0x7fe |
| K | NOT in the regcmd — carried by the task descriptor; only the A base addr moves with K |
| const | 0x4004=0xe, 0x400c=0x1e4, 0x4024=0x10, 0x4040=0x53, 0x4060=0x53, 0x4070=0x383, 0x40c0=0x80 |

### TWO distinct batch mechanisms (major finding)
- **int8 / fp16 (types 1,2,3,4): in-task batch.** M rows in a SINGLE task via 0x4034=M-1 & 0x405c=(M-1)<<16.
  1 submit, 1 real regcmd block (108 regs). This IS our int8 M-scheduler — same block, same encoding.
- **int4 (type 10, needs B_layout=1 native): MULTI-TASK submit.** M=32 → **task_number=96 (32 tasks/core × 3
  cores) in ONE submit ioctl**; each task = 1 row (0x405c=0). task[0,1] full (108 regs), task[2+] lightweight
  **12-reg incremental** (update A addr only). The vendor amortizes submit overhead by packing many tasks
  per submit, NOT by 0x405c row-count.

### ⇒ REFUTES the old batch_probe finding "kernel rejects task_number>1"
The vendor submits task_number=96 and it runs. Multi-task-per-submit IS supported; our batch_probe must
have malformed the descriptor. **Lever:** packing multiple independent matmuls' tasks into one submit could
amortize the ~submit-floor that dominates M=1 decode / per-expert MoE GEMV dispatch — a real follow-up.

### Platform support matrix (RK3588, rknn_matmul_api) — SYMMETRIC MODES ONLY
Probed every enum type via create(); RK3588 rejects all MIXED-precision types with
`rknn_matmul_create_dynamic_shape, unsupported matmul dtype : <T> in this platform` (ret -5).
- **SUPPORTED (symmetric MAC only):** 1 fp16×fp16→f32, 2 int8×int8→i32, 3 int8×int8→i8,
  4 fp16×fp16→f16, 10 int4×int4→i16 (requires B_layout=1 native prepack).
- **UNSUPPORTED on RK3588 (-5, NOT a prepack issue):** 5 fp16×int8→f32, 6 fp16×int8→f16,
  7 fp16×int4→f32 (**w4a16**), 8 fp16×int4→f16 (**w4a16**), 11 int8×int4→i32 (**w4a8**),
  12 fp16×int4→bf16 (**w4a16**), 15 (UNKNOW). 9 (int8→f32) inconclusive (no create error, no run).

**⇒ Confirms the datapath is SYMMETRIC-ONLY: no native w4a16 / w4a8 / w8a16 on RK3588.** The RKNN enum
is cross-platform header boilerplate (RK3562/66/68/76/88); other SoCs may support the mixed modes.
"w4a16" as used by rkllm = int4 weight STORAGE decompressed to a symmetric compute precision (fp16 or
int8) before the MAC — a storage/bandwidth scheme, not a native NPU matmul mode. Sensitive-tensor
precision on RK3588 = use the native fp16×fp16 path (type 1/4) for those tensors.

### D_BANK: not here
D_BANK (CBUF weight/data bank split; NVDLA CDMA 0x50bc/CSC 0x605c) does NOT appear in this bankless matmul
engine. It belongs to the conv/CNA (domain 201) path — capture a single-conv .rknn (RKNN toolkit) to find it.

## Conv path (domain 2001 / 0x50xx CDMA block) + D_BANK is IMPLICIT on RK3588 (2026-07-08)
Captured single-Conv .rknn (tools/re/models/build_conv.py) on the board via run_rknn + rknpu_dump.so,
sweeping Cout/Cin (weight) and H/W (data). Conv = domain 1001 (0x40xx core engine, 51 regs) + **domain
2001 (0x50xx CDMA/input-feed block, 18 regs)** — the 0x50xx block the matmul-API path never emits.

domain-2001 semantics (from sweep diffs): 0x5004=0xe (mode const), 0x500c=H-1, 0x5010=W-1,
0x5014=Cout-1, 0x5020=input base addr, 0x5044=stride/size, 0x5068=input fill. Everything tracks a
DIMENSION linearly. (0x40xx in conv: 0x4030/0x4034/0x405c=spatial, 0x4024/0x40c0=output byte-size,
0x4058/0x403c=Cout-1.)

**D_BANK: there is NO programmable bank register on RK3588.** Decisive test: conv_big (Cin256 Cout1024
weight ~4.7MB >> 1MB CBUF) still emits 1 submit / 3-core split / no extra tasks and NO new register —
the 0x50xx block changed only dimensionally. int8 conv uses the IDENTICAL register set as fp16 (no
added bank/requant block). No literal 0x50bc/0x605c anywhere. ⇒ unlike NVDLA (explicit D_BANK at CDMA
0x50bc), RK3588's rknpu **partitions CBUF implicitly** — the regcmd carries only layer dims + DMA
addresses/strides; the weight/data bank split and the streaming of an oversized weight are derived by
the driver/HW, NOT set by a register. CONSEQUENCE: the int4 ~8-row batch cap is NOT liftable via a bank
knob (it doesn't exist); the vendor's real int4-batch lever is the multi-task submit (task_number=rows).
