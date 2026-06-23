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

## Surgical fix — DONE; experts now run on NPU, but hit the IOMMU wall
The full routing chain was solved:
1. **Repack exclusion** (the fix): gate the `MUL_MAT_ID` branch of repack.cpp's buft `supports_op`
   behind `!getenv("ORK_NO_EXPERT_REPACK")`. With `ORK_NO_EXPERT_REPACK=1` experts land in the
   standard host buffer → ork claims them. (Global `GGML_NO_REPACK` was wrong — broke attn.)
2. `supports_op` must accept `MUL_MAT_ID` for **all n_tokens** — the graph split is planned with a
   worst-case multi-token batch; the decode-only gate left experts on CPU. Handler loops over tokens.
3. Handler uses **per-expert `ork_mm_run_i8`** (not `run_chain_i8`): `pack_i8` splits K at 1024, so
   K=2048 gate/up experts are 2-slice (`Sk=2`), which the chain path rejects; `run_i8` handles K-split.

**Result:** `mul_mat_id_i8` fires (345×) — experts genuinely run on the NPU. **But decode fails on NPU
IOMMU exhaustion:** the handler keeps every touched expert packed NPU-resident in `wcache`; at
**~2067 resident packed weights** `bcreate` returns `CREATE: Bad address` → decode `res=-3` + soft-resets.
~18k expert weights, no eviction → all-resident doesn't scale.

## ✅ Pool fix works (IOMMU solved) — but ❌ decode offload is a net LOSS
Added `ork_mm_repack_i8` (ork-driver `main`, commit `ork_mm_repack_i8 …`) — re-tiles int8 into an
existing `ork_w`'s DMA (no alloc/free). The handler now uses a **fixed per-shape pool** (`ORK_MOE_CACHE`
slots/shape, default 384) reused round-robin via repack-in-place. Result: `mul_mat_id_i8` fires 1936×,
**PACK FAIL 0, decode-fail 0** — the IOMMU exhaustion is GONE; MoE experts run on the NPU correctly.

**BUT decode speed = `tg4 = 0.11 t/s`** vs the **6.3 t/s CPU baseline** — ~60× slower. Cause: per-expert
`run_i8` is ~1152 submits/token (8 experts × 3 projs × 48 layers; the submit floor dominates) + repack
churn for cold experts. **Conclusion: MoE expert offload to the NPU is a net LOSS for DECODE** (which is
bandwidth-bound regardless) — confirming the design intent that decode belongs on CPU. The infra
(routing, repack, pool) is built and correct; it just shouldn't drive decode.

## Where the value actually is: PREFILL (group-by-expert) — see TODO above
Per-expert decode offload can't win (submit overhead). The win needs **prefill** (M>1 amortizes the
submit floor across the batch) with the **group-tokens-by-expert** path (one `M=n_tok` matmul per
expert, not per-token chaining). The `mul_mat_id_i8` handler + pool + `ork_mm_repack_i8` are the
groundwork; the prefill grouping is the next real task. For now experts default to CPU
(`ORK_NO_EXPERT_REPACK` off), which is correct and faster for decode.

## Original blocker (now resolved by the pool): NPU IOMMU memory management for experts
Keeping all touched experts resident exhausts the IOMMU (~2067 packed weights → `CREATE: Bad address`).
**LRU eviction (free + re-pack) was tried and made it WORSE** — cap=1024 PACK-failed at wcache=1064
(vs 2067 with no eviction): `ork_w_free`+re-pack **fragments the IOMMU** (freed slots aren't reused),
so it exhausts sooner; smaller caps churn more = worse.

**Proper fix:** a **fixed, pre-allocated pool of reusable expert-weight DMA buffers** — allocate a
budgeted count once and **repack in place** round-robin (zero free/realloc → no fragmentation). Needs a
new ork-driver API (e.g. `ork_mm_repack_i8(ork_w*, K, N, B)` that overwrites an existing packed weight's
buffer instead of `bcreate`-ing a new one). Substantial ork-driver work — the next task.

**Status:** experts genuinely run on NPU (`mul_mat_id_i8` 339×); blocked on the IOMMU buffer pool. All
changes env-gated/inert by default (board default = ~6.3 t/s baseline). WIP at `~/ggml-ork.moe-wip.cpp`.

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
