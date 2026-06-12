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

## Decode single-submit experiment — the K-tile ceiling and the IOVA blocker

**Idea:** decode (M=1) K-splits each matmul into 2–6 submits that accumulate in software, even
though the NPU does any in-range K in one submit for M=1. Doing each matmul as **one full-K submit
per N-slice** cuts the token's submit count ~2.5× (540→215).

**Result (Qwen3-1.7B int8, RK3588):** decode 2.34 → **2.87 tok/s** (432 → 348 ms/tok, **1.23×**,
~50% of librkllmrt). Correct (validated vs CPU). But two findings made it not shippable as built:

**1. The single-submit K ceiling is a hardware limit at 256 K-tiles, not a bug.** The M=1 full-K
submit works up to **K=8192 (fp16)** and wedges at K=11008. The boundary is exactly **256 K-tiles**
(`0x1044 = K/32`: 8192→256 works, 11008→344 wedges) — a clean hardware number, i.e. the CNA's
per-op K-pass / weight-CBUF depth. Because the limit tracks *tiles*, the int8 path (`0x1044 =
ceil(K/64)`, 2× denser) is predicted to single-submit up to **K=16384**, and int8 K=11008 (172
tiles) should work where fp16 K=11008 (344) fails — the decisive test that it's a hardware tile cap
both stacks obey, *not* an ork-driver encoding bug. **Implication for "does rkllm do K>8192 in one
submit?":** for **fp16, no** — even the closed runtime must K-split (or chain) past 8192. For
**int8/w8a8 (the LLM quant), yes up to ~16384**, which covers essentially all LLM matmul K-dims
(Qwen3-1.7B max 6144; only very large FFNs exceed it). K beyond the tile cap falls back to K-split
in ork-driver (correct, just more submits). *(int8 ceiling confirmation pending: int8 single-submit
at K=11008/16384 vs 16448, or a librknnrt large-K capture.)*

**2. Keeping both layouts resident doubles NPU memory and exhausts the IOMMU IOVA range.** The
experiment kept the K-split weights (for prefill, M>1) *and* a full-K layout (for decode), ~2× the
NPU-mapped weight bytes. The RK3588 `rknpu` IOMMU **IOVA address space is far smaller than host
RAM**: int8 28-layer barely fit, but fp16 28-layer overflowed mid-pack —
`RKNPU: failed to allocate IOVA: -12 … rknpu_gem_get_pages: dma map 25165824 fail` (24 MB = Wd's
full-K fp16 buffer). **So decode-single-submit is only viable with a *single* weight layout**, via
one of: (a) a single full-K layout that the prefill K-split slices in place using a weight
**stride register** (no extra memory — needs RE of the per-N-tile stride), or (b) extending
single-submit to cover prefill's M>R too so K-split is dropped entirely. The dual-layout version was
reverted; the K-split-only library scales to any model size.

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
     slices in place (stride register), not a second resident copy. int8 covers K≤16384 in one submit.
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
