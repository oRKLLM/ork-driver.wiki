# Performance

Throughput of the ork-driver NPU stack, measured by `examples/bench.c` (`make bench`) — an
end-to-end GQA transformer, matmul on NPU, ops on CPU. **RK3588**, governors at `performance`
(CPU + DDR 2112 MHz — decode is bandwidth-bound, so the DDR governor matters; see
[NPU Inference Optimization](https://github.com/oRKLLM/oRKLLM/wiki/NPU-Inference-Optimization)).

> ⚠️ **What these numbers are — and aren't.** This is ork-driver's *own* baseline: the
> **relative** fp16-vs-int8 result (1.58× decode) and the bandwidth-bound-decode conclusion are
> sound and engine-level. They are **NOT a head-to-head vs Rockchip's closed `librkllmrt`** — the
> bench uses *synthetic* weights, a *dummy* int8 quant scale (timing only, not validated output),
> CPU-side ops, and no tokenizer; it is "matmul-engine throughput at model scale," not full-runtime
> tok/s. A meaningful cross-runtime number requires **the same model + same quant on both**: run a
> real `.rkllm` (e.g. Qwen2.5-1.5B **w8a8**) through `librkllmrt` for its decode/prefill tok/s, and
> ork-driver int8 at that model's exact config — ideally the same *real* quantized weights, which
> lands with the llama.cpp-rockchip integration (then `llama-bench` vs `rkllm` on one model). Until
> then, read the table as ork-driver-internal, not a comparison. **TODO: add the `librkllmrt` w8a8
> baseline for the same model.**

## Baseline — ~1.5B config (H=2048, 24 layers, GQA 16/2, HD=128, FFN=5632, vocab 32k)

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
