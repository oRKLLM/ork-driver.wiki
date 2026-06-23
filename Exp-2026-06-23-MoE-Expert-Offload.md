# MoE Expert Offload to NPU (GGML_OP_MUL_MAT_ID) — Qwen3-35B-A3B

**Date:** 2026-06-23
**Status:** 🚧 In progress — decode handler built; blocked on the CPU-repack buffer; surgical fix underway.
**Model:** `Qwen3.6-35B-A3B` (Q4_K_XL GGUF, ~21GB) on RK3588. Baseline MoE decode ~**6.3 t/s**.

## Problem
ggml-ork had **no `GGML_OP_MUL_MAT_ID` handler** — `supports_op` only handled `MUL_MAT`. So **all MoE
expert matmuls run on CPU** (dense attn goes to NPU; experts don't). Trace: decode shows only
`mul_mat_i8` (attn), zero `mul_mat_id`.

## Decode handler (built, in `ggml-ork.cpp`)
`ggml_backend_ork_mul_mat_id_i8` (decode, `src1->ne[2]==1`): quantize the shared token activation
once; gather the `n_used` selected experts (dequant Q4_K→int8, per-expert cached in `wcache`); batch
them with `ork_mm_run_chain_i8` (S=n_used, **different weights, same activation** — the validated
chain primitive); scatter+dequant to `dst[N,n_used]`. Plus `supports_op` + `offload_op`
`MUL_MAT_ID` cases. Compiles; `supports_op` accepts the decode expert ops.

## Blocker (root-caused)
The experts never route to ork. Instrumenting `ggml_backend_sched_backend_id_from_cur` showed:
`ffn_*_exps.weight usage=WEIGHTS host=0 → from_buffer=CPU`. **The expert weights live in a non-host
buffer** — llama.cpp's **CPU weight-repack buffer type** (`GGML_USE_CPU_REPACK`) claims+repacks the
Q4_K experts. ork's `supports_buft` only accepts host buffers (and the scheduler's offload fallback
also requires `is_host`), so ork can't claim them. (Dense attn weights stay host/non-repacked → attn
offloads fine.) The handler also needs the *standard* Q4_K layout for its `to_float` dequant.

Disabling repack globally (`GGML_NO_REPACK=1`) **backfired**: broke the working attn offload (680
ioctl failures, decode → 0.77 t/s), experts still didn't route. Repack is load-bearing; the fix must
be **surgical** (exclude only the expert weights from repack).

## Surgical fix (current work)
Make the repack buffer type **not claim the MoE expert (3D / `MUL_MAT_ID`) weights**, so only those
fall back to the standard host buffer (attn repack untouched) → ork claims experts via
`supports_buft(host) && supports_op(MUL_MAT_ID)`.

## TODO — Prefill MoE offload (the bigger win)
The decode handler is `n_tokens==1` only; **prefill (`MUL_MAT_ID` with `n_tokens>1`) still falls to CPU.**
Prefill is where NPU offload actually pays off (compute-bound, weights reused across the batch — NOT
bandwidth-capped like decode). The efficient prefill path is **group-the-batch's-tokens-by-expert**:
for each expert, gather the tokens routed to it and run ONE `M=n_tok_for_expert` matmul (not per-token
chaining). This is a separate, larger implementation than the decode handler. **Priority: high — this
is the real MoE speedup; dense MoE *decode* is bandwidth-bound (~10–15% ceiling).**

## ROI note
Decode (dense or MoE) on RK3588 is **DDR-bandwidth-bound** — the NPU shares the same DDR, so offloading
matmuls doesn't break the wall (~10–15% decode ceiling). The NPU's real value is **prefill**. See
[[Exp 2026-06-23 Decode Profiling|Exp-2026-06-23-Decode-Profiling]] and
[[Exp 2026-06-23 Chaining Resolution|Exp-2026-06-23-Chaining-Resolution]] (the `run_chain` primitive).
