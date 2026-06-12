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

**Decode: the *hardware* ceiling is bandwidth, but ork-driver is software-overhead-bound — well
below it.** A decode step (M=1) reads every weight once and does little arithmetic per byte, so the
ceiling is memory bandwidth. librkllmrt hits it: 5.70 tok/s × ~1.7 GB ≈ **~9.7 GB/s** (near the
practical LPDDR limit). **ork-driver int8 is only 2.34 tok/s ≈ ~4.0 GB/s — ~40% of that ceiling**,
on the *identical* w8a8 bytes. If decode were bandwidth-bound for ork-driver, the two would match;
the 2.4× gap on the same bytes means ork-driver leaves ~60% of bandwidth idle, stalled in
**software overhead** around the NPU submits. So the open-stack decode lever is *reducing overhead*,
not fewer bytes:

- **Kill the fp32 quant↔int8 round-trips and CPU op time.** The bench quantizes activations to
  int8, runs, dequantizes int32→fp32, runs CPU RMSNorm/RoPE/softmax/SwiGLU, re-quantizes — all on
  the bus-idle critical path. Keeping activations int8/on-device and doing ops on the NPU (or
  overlapping them) is the **primary** decode win.
- **CPU/NPU overlap** — run the next step's CPU ops while the NPU runs the current matmul. High
  value here precisely *because* decode is overhead-bound (not, as earlier stated, marginal).
- **Fewer submits / less per-submit + N-tile overhead** — the decode single-submit fast path and a
  resident full-K/full-N weight layout *do* matter (earlier called "low value" under the wrong
  bandwidth-bound assumption; corrected). The 151936-vocab LM head alone is 19 N-slice submits.
- **int8 weights → 1.58× decode** (4.52 → 7.12 tok/s, ork-driver internal): real but partial —
  it cut the weight-read fraction; the remaining gap to librkllmrt is the overhead above.
- **3-core does NOT help decode** (the 3 NPU cores share one memory controller); it's a prefill lever.

**Prefill is compute-bound** (each weight reused M times). The 4× gap to librkllmrt is mostly
**multi-core** — librkllmrt uses all 3 NPU cores, ork-driver core 0 (≈3×) — plus CPU-op overlap.

## Open levers (priority order)

The decode gap is **software overhead** (ork-driver is at ~40% of the bandwidth ceiling), so the
top decode levers are overhead reduction — and most of the 2.4× is recoverable without new RE or
new hardware. Prefill's gap is multi-core.

1. **Cut decode software overhead** (closes most of the 2.4× decode gap):
   - **Real int8 quant, no fp32 round-trip** — keep activations int8/on-device instead of
     quantize→run→dequant→ops→re-quantize on the bus-idle path (also makes int8 output usable, not
     just timed; the bench uses a dummy per-tensor scale).
   - **CPU/NPU overlap** — run the next step's CPU ops while the NPU runs the current matmul.
   - **Fewer submits** — decode single-submit fast path + resident full-K/full-N weight layout
     (the 151936-vocab LM head is 19 N-slice submits today).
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
