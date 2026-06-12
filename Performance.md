# Performance

Throughput of the ork-driver NPU stack, measured by `examples/bench.c` (`make bench`) — an
end-to-end GQA transformer, matmul on NPU, ops on CPU. **RK3588**, governors at `performance`
(CPU + DDR 2112 MHz — decode is bandwidth-bound, so the DDR governor matters; see
[NPU Inference Optimization](https://github.com/oRKLLM/oRKLLM/wiki/NPU-Inference-Optimization)).

## Head-to-head vs `librkllmrt` — same model, same quant, same board

**Qwen3-1.7B, w8a8, RK3588** (governors at `performance`). librkllmrt ran the real
`Qwen3-1.7B-Base-rk3588-w8a8-v1.2.3.rkllm` (its own perf stats); ork-driver ran `make bench` at
Qwen3-1.7B's exact config (H=2048, 28 layers, GQA 16/8, HD=128, FFN=6144, vocab=151936).

| runtime | decode | prefill |
| :--- | :--- | :--- |
| **librkllmrt** (closed) | **5.70 tok/s** | **136.6 tok/s** |
| **ork-driver int8** (open) | 2.34 tok/s (~41%) | 34.3 tok/s (~25%) |
| ork-driver fp16 | 1.98 tok/s | 36.6 tok/s |

**The open stack is within ~2.4× (decode) / ~4× (prefill) of the closed runtime on a real model.**
A strong baseline for a from-scratch open driver, with clear room to close the gap:
- **Prefill gap (4×) is mostly multi-core.** Prefill is compute-bound; librkllmrt uses all 3 NPU
  cores, ork-driver uses core 0 only → ~3×. (3-core is risky RE — see below.)
- **Decode gap (2.4×) is hybrid overhead.** ork-driver does ops on the CPU + quant/dequant + fp32
  activation copies + per-submit/N-tile overhead (the 151936-vocab LM head alone is 19 N-slices).
  Real per-channel int8 quant (vs the bench's dummy scale) and on-NPU ops would narrow it.

> Method: librkllmrt timed via a tiny `dlopen` harness using oRKLLM's reverse-engineered RKLLM
> ABI (`rkllm_init`/`rkllm_run`, reading `RKLLMResult.perf`); ork-driver via `make bench … i8`.
> ork-driver int8 here uses a *dummy* per-tensor quant scale — timing is representative, output
> isn't validated; a fully fair end-to-end comparison comes with the llama.cpp-rockchip
> integration loading the same real quantized weights.

## ork-driver internal baseline — relative fp16 vs int8 (~1.5B config)

| dtype | decode | prefill |
| :--- | :--- | :--- |
| **fp16** | 4.52 tok/s (221 ms/tok) | 77.8 tok/s |
| **int8/w8a8** | **7.12 tok/s (140 ms/tok)** | 82.4 tok/s |

## What the numbers mean (and which levers matter)

**Decode is NOT memory-bound on the open stack — but it's not dominated by submit count either.**
A decode step (M=1) reads every weight once with little arithmetic per byte, so the *hardware*
ceiling is memory bandwidth. librkllmrt hits it: 5.70 tok/s × ~1.7 GB ≈ **~9.7 GB/s**. ork-driver
int8 at 2.34 tok/s ≈ **~4.0 GB/s — ~40% of that ceiling** on the *identical* w8a8 bytes, so it's
leaving ~60% of bandwidth idle in overhead. `examples/bench.c` decode profiling decomposes the
402 ms/tok (K-split baseline) as:

- **~21% (72 ms) bench-harness CPU** — fp32→int8 quant, int32→fp32 dequant, CPU RMSNorm/RoPE/
  softmax/SwiGLU, per-call malloc. This is the *bench wrapper*, not the library; a real integration
  keeping activations int8/on-device removes most of it.
- **~79% (336 ms) inside `ork_mm_run`** — the NPU submits + per-submit DMA syncs + the weight read.
  librkllmrt does the same weight bytes in ~175 ms, so this is ~1.6× the closed runtime even
  excluding the wrapper.

A key correction from the **decode single-submit experiment** (below): cutting the submit count
**2.5×** (540→215/token) sped decode only **1.23×** (432→348 ms). So per-submit overhead is *small*
(~0.16 ms/submit); the bulk of `ork_mm_run` is the actual weight read + DMA cache syncs, not submit
count. Decode levers, re-ranked by this evidence:

- **Kill the fp32 quant↔int8 round-trip + CPU op time** (the 21% wrapper) — **primary** lever.
- **Reduce per-submit DMA syncs / keep activations on-device** — the `bsync` cache flush/invalidate
  per submit is part of the `ork_mm_run` overhead.
- **CPU/NPU overlap** — run the next step's CPU ops while the NPU runs the current matmul.
- **Decode single-submit (fewer submits)** — real but *smaller* than first predicted (1.23×); only
  worth it once it can be done **without doubling weight memory** (see IOVA blocker below).
- **3-core does NOT help decode** (the 3 NPU cores share one memory controller); it's a prefill lever.

**Prefill is compute-bound** (each weight reused M times). The 4× gap to librkllmrt is mostly
**multi-core** — librkllmrt uses all 3 NPU cores, ork-driver core 0 (≈3×) — plus CPU-op overlap.

## Decode single-submit experiment — the K ceiling and the IOVA blocker

**Idea:** decode (M=1) K-splits each matmul into 2–6 submits that accumulate in software, even
though the NPU does any in-range K in one submit for M=1. Doing each matmul as **one full-K submit
per N-slice** cuts the token's submit count ~2.5× (540→215).

**Result (Qwen3-1.7B int8, RK3588):** decode 2.34 → **2.87 tok/s** (432 → 348 ms/tok, **1.23×**,
~50% of librkllmrt). Correct (validated vs CPU). But two findings made it not shippable as built:

**1. The single-submit K ceiling is a raw contraction-length cap: K=10752 exactly, not a tile
count.** Confirmed by `tools/ksubmit_probe` (sweeps K, validates each single submit vs CPU). int8
sweep on RK3588, pinned to 32-element steps: **K=10752 OK (correct), K=10784 wedges** (submit
timeout). 10752 = 21×512 = **336 fp16 K-tiles = 168 int8 K-tiles** — i.e. the limit is on **raw K**,
*dtype-independent* (fp16 dies in the same raw band: 8192 OK, 11008 wedge) **and N-independent**
(K=10752 verified OK at N=512/2048/8192, the full N-slice range) — purely a contraction-length cap,
**not** a 256-K-tile count and **not** denser for int8. (Near but under `cbuf_elems/3` = 32768/3 ≈ 10923; 3×10752 =
32256. Not an exact 3K≤cbuf rule — 3×10784 = 32352 also fits cbuf yet wedges. Exact mechanism
unconfirmed; the decisive test is whether the ceiling moves on **RK3576** with its different
`cbuf_elems`.) **This refuted the earlier "256 tiles → int8 reaches K=16384" hypothesis** — int8
K=11008 (172 tiles, well under 256) wedges, so it was the raw length, not tiles. Running the probe
instead of trusting the hypothesis is what caught it.

**Answer to "does rkllm do K>8192 in one submit?":** yes, up to **~10752 (both dtypes)** — a single
op handles K in (8192, ~10752]; beyond ~10880 even the closed runtime must K-split or PC-chain. For
decode, **K≤8192 is the conservatively-safe validated range** and covers every Qwen3-1.7B K-dim
(max 6144); models with K>~10752 (very large FFNs) fall back to K-split in ork-driver (correct, more
submits).

**2. Keeping both layouts resident doubles NPU memory and exhausts the IOMMU IOVA range.** The
experiment kept the K-split weights (for prefill, M>1) *and* a full-K layout (for decode), ~2× the
NPU-mapped weight bytes. The RK3588 `rknpu` IOMMU **IOVA address space is far smaller than host
RAM**: int8 28-layer barely fit, but fp16 28-layer overflowed mid-pack —
`RKNPU: failed to allocate IOVA: -12 … rknpu_gem_get_pages: dma map 25165824 fail` (24 MB = Wd's
full-K fp16 buffer). **So decode-single-submit is only viable with a *single* weight layout.** Two
candidate single-layout routes were considered: (a) a full-K layout that prefill slices *in place*
via a weight **stride register**, or (b) drop K-split entirely (full-K layout, prefill M-tiled into
M≤R chunks, each a full-K single submit). The dual-layout version was reverted; the K-split-only
library scales to any model size.

**3. The stride-register route (a) is closed — there is no per-N-tile weight stride register.**
Probed with `tools/slice_probe` (packs B[Kfull,N] full-K, runs a Kp-slice, classifies each N-tile
output as PARTIAL = correct slice / FULL / WRONG). Baseline: **N-tile 0 PARTIAL, N-tiles 1+ WRONG** —
the engine reads N-tile 0 contiguously from the base but the next N-tile lands KT_op tiles on, inside
N-tile 0's full-K data. Register hunt to fix the stride:
- `0x1030`, `0x1034` (weight fetch-size regs) set to their full-K values **wedge the submit** (the
  engine tries to fetch Kfull·N and hangs/over-reads).
- `0x1088`, `0x107c`, `0x1044` to full-K: **no effect** on the stride (and `0x1044`=full didn't make
  the op sum more K either — it's not a clean pass-count knob).
- `0x1024` (`(K-1)<<16 | K`) *is* live but its two K-fields are **coupled** to both the data length
  and the addressing — every combination either left N-tiles 1+ wrong or broke N-tile 0; no setting
  gave all-PARTIAL.

**Conclusion: the NPU consumes weights as a contiguous `KT_op × N-tiles` stream — the buffer must be
laid out exactly as the op reads it.** (Consistent with the K-split path working: its slice tiles
*are* contiguous.) Decode (N-tile-major full-K order) and prefill K-split (slice-major order) are
incompatible orderings for one buffer, so in-place slicing is impossible. **The remaining
single-layout route is (b): full-K-only with M≤R-chunk prefill** (no K-split for K≤10752). Cost:
prefill re-reads each matmul's weights ⌈M/R⌉× — a bandwidth hit on the compute-bound prefill that
must be measured against the K-split baseline. Probes: `tools/slice_probe`, `tools/ksubmit_probe`.

## Open levers (priority order)

The decode gap is **software overhead** (ork-driver is at ~40% of the bandwidth ceiling), but the
decode single-submit experiment showed *submit count* is a smaller piece than first thought (a
2.5× submit cut bought only 1.23×). The recoverable overhead is mostly the fp32 quant round-trip
and per-submit DMA syncs. Prefill's gap is multi-core.

1. **Cut decode software overhead** (closes most of the 2.4× decode gap):
   - **Real int8 quant, no fp32 round-trip** — keep activations int8/on-device instead of
     quantize→run→dequant→ops→re-quantize on the bus-idle path (the ~21% bench-wrapper cost; also
     makes int8 output usable, not just timed — the bench uses a dummy per-tensor scale). **Top lever.**
   - **Fewer per-submit DMA syncs / activations on-device** — the `bsync` cache flush per submit.
   - **CPU/NPU overlap** — run the next step's CPU ops while the NPU runs the current matmul.
   - **Decode single-submit, single-layout only** — 1.23× and validated, but must avoid the IOVA
     doubling (see "Decode single-submit experiment"): needs a full-K layout the prefill K-split
     slices in place (stride register), not a second resident copy. Single submit covers K≤~10752.
   - **On-NPU ops** — move RMSNorm/softmax/etc off the CPU eventually.
2. **3-core for prefill** — split a matmul's output columns (N) across cores 0/1/2; ~3× on the
   compute-bound prefill (the 4× gap). **Not a simple `core_mask` flip:** submitting with
   `core_mask=0x2`/`0x7` while leaving `subcore_task[0]={0,1}` (the single-core setup) **crashes the
   kernel** — NULL deref in `rknpu_job_subcore_commit` (job-timeout → Oops → board down; reproduced
   twice). The kernel's multi-core path needs `subcore_task[]` populated **per core** (librknnrt's
   capture sets `subcore_task[0..2]`) and the regcmd M/N tiling split to match — feasible (librknnrt
   does it) but risky RE. Does **not** help decode (shared memory controller).

> Method: `make bench` (`sudo ./bench [layers] [decode_tok] [prefill_tok] [f16|i8]`). Always
> confirm the DDR governor is at `performance` first — a parked DDR clock ~halves decode.
