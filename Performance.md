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

**Decode is memory-bandwidth-bound.** A decode step (M=1) reads *every weight once* — ~2.2 GB
(fp16) per token — and does little arithmetic per byte. At 4.52 tok/s fp16 that's ~10 GB/s of
effective weight bandwidth. So the lever is **bytes read, not flops or submit count**:

- **int8 weights → 1.58× decode** (4.52 → 7.12 tok/s), measured. Half the weight bytes. This is
  the single biggest decode win and it's implemented (`ork_mm_pack_i8` / `ork_mm_run_i8`). (Not a
  full 2× because activations are still read and the bench quantizes/dequantizes on the CPU.)
- **Decode single-submit fast path** (avoiding the K-split for K=4096/8192): **low value.** The
  K-split adds a few *submits*, not *bytes* — each slice still reads its share of the weights.
  Fixed per-submit overhead is ~sub-ms out of 140–220 ms/token. Not worth the full-K resident
  layout complexity; decode is bound by the weight read, not submit count.
- **3-core scheduling: does NOT help decode.** The RK3588's 3 NPU cores share one memory
  controller, so they contend for the same bandwidth — three cores reading weights in parallel
  saturate the same bus. 3-core only helps **compute-bound** work (prefill).

**Prefill is compute-bound** (each weight is reused M times, so arithmetic dominates). int8
barely moves it (82 vs 78) because the quant/dequant CPU cost offsets the bandwidth saving. The
real prefill lever is **parallel compute** — 3-core, and overlapping CPU ops with NPU submits.

## Open levers (priority order)

1. **int8 everywhere** — done for the matmul; next is wiring real per-channel quant scales (the
   bench uses a dummy scale) so int8 is usable for actual model output, not just timing.
2. **3-core for prefill** — split a matmul's output columns (N) across cores 0/1/2. Helps
   prefill/TTFT; **not decode** (shared memory controller). **Not a simple `core_mask` flip:**
   submitting with `core_mask=0x2`/`0x7` while leaving `subcore_task[0]={0,1}` (the single-core
   setup) **crashes the kernel** — a NULL/bad-pointer deref in `rknpu_job_subcore_commit`
   (job-timeout → `Internal error: Oops` → board down; reproduced twice). The kernel's multi-core
   path requires the `subcore_task[]` array populated **per core** (librknnrt's capture sets
   `subcore_task[0..2]` each `{start,count}`), and the regcmd's M/N tiling has to be split to
   match. So 3-core is feasible (librknnrt does it) but is a real, *risky* RE task — get the
   subcore descriptors wrong and you take down the box. Deprioritized: it's the lowest-value
   lever (prefill-only) and the highest-risk.
3. **CPU/NPU overlap** — run the CPU ops (RMSNorm/attention/SwiGLU) for the next step while the
   NPU runs the current matmul. Helps prefill (where CPU ops are larger); marginal at decode.
4. **Decode single-submit** — deprioritized (bandwidth-bound, see above).

> Method: `make bench` (`sudo ./bench [layers] [decode_tok] [prefill_tok] [f16|i8]`). Always
> confirm the DDR governor is at `performance` first — a parked DDR clock ~halves decode.
