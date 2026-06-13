# Experiment — Per-matmul apples-to-apples: ork-driver vs closed RKNN

**Date:** 2026-06-13 · **Status:** 🎯 PINS THE OPEN-vs-CLOSED GAP · **Path:** `ork-driver` vs `librknnrt` (RKNN matmul API)

## Hypothesis / motivation

The full-model comparison (ggml-ork vs librkllmrt) is apples-to-apples at the *model* level, but librkllmrt is a whole LLM runtime with no matmul API — so for kernel-level questions (submit cost, tiling) it's one fixed point, not a controllable comparison. **The closed `librknnrt` (RKNN) *does* expose a matmul API** (`rknn_matmul_*`). So we can run the **same int8 (M,K,N) matmul** through the open path (`ork_mm_run_i8`) and the closed path (`rknn_matmul_run`) — both submitting to the same NPU via the same DRM driver — and measure per-matmul cost directly.

## Implementation

- **Tool:** `tools/rknn_vs_ork.c` (ork-driver) — packs B once, then times N warm iterations of the same int8→int32 matmul on each runtime.
- **Build:** `make rknn_vs_ork` (needs `librknnrt.so` + `rknn_matmul_api.h` present, e.g. `/tmp/rknn`).
- **Run:** `sudo env LD_LIBRARY_PATH=/tmp/rknn ./rknn_vs_ork [iters]`

```c
// closed path — RKNN matmul API (librknnrt), int8 x int8 -> int32
rknn_matmul_info info = { .M=M, .K=K, .N=N, .type=RKNN_INT8_MM_INT8_TO_INT32 };
rknn_matmul_io_attr io; rknn_matmul_create(&ctx, &info, &io);
rknn_tensor_mem *Am=rknn_create_mem(ctx,io.A.size), *Bm=rknn_create_mem(ctx,io.B.size), *Cm=rknn_create_mem(ctx,io.C.size);
rknn_matmul_set_io_mem(ctx,Am,&io.A); rknn_matmul_set_io_mem(ctx,Bm,&io.B); rknn_matmul_set_io_mem(ctx,Cm,&io.C);
for (int i=0;i<iters;i++) rknn_matmul_run(ctx);            // timed

// open path — ork-driver (raw regcmd), same shape/dtype
ork_w *w = ork_mm_pack_i8(c, K, N, B);                      // pack once (resident)
for (int i=0;i<iters;i++) ork_mm_run_i8(c, w, M, A, C);    // timed
```

> **Note (a finding in itself):** the RKNN matmul API **rejects the 3-core mask** (`Not support core mask: 7, fallback to single core auto mode`) — it is **single-core only**. So the clean apples-to-apples pins ork to 1 core too (`ork_npu_set_core_budget(c,1)`); ork's 3-core result is shown alongside since that's what oRKLLM actually uses.

## Benchmark (standardized — 2026-06-13)

RK3588, int8→int32, 200 warm iterations, DDR 2112 / CPU 2.4 GHz. µs per matmul (lower = faster). Shapes are Qwen3-1.7B projections (M=1 decode; M=512 prefill).

| M × K × N | ork 1-core | ork 3-core | **rknn 1-core** | ork-1c / rknn |
|---|---|---|---|---|
| 1×2048×2048 (decode) | 495.9 | 280.7 | 398.8 | **1.24×** |
| 1×2048×6144 (decode) | 1195.4 | 551.4 | 1180.8 | 1.01× |
| 1×6144×2048 (decode) | 1515.0 | 559.0 | 1178.7 | 1.29× |
| 1×2048×1536 (decode) | 413.8 | 219.1 | 338.0 | 1.22× |
| 512×2048×2048 (prefill) | 8171.9 | 7685.2 | **2563.7** | 3.19× |

## Findings

1. **Decode, same single core: closed RKNN is ~1.24× faster per matmul.** This is the pure per-submit/kernel-efficiency gap — and it **matches the ~1.2× end-to-end decode gap** to librkllmrt (11.71 vs our hybrid 9.5 / all-NPU ~5). The decode gap is *kernel efficiency*, not framework overhead (which we already showed is 3% — see [Submit-floor profiling](Exp-2026-06-12-Submit-Floor-Profiling)).
2. **ork 3-core beats RKNN 1-core on decode** (280 vs 399 µs at 2048²) — the RKNN matmul API can't use 3 cores, so oRKLLM's multi-core decode per-matmul is already ahead of the *RKNN matmul API* (though librkllmrt, the LLM runtime, uses multi-core via its own path).
3. **Prefill (M=512): RKNN is 3.2× faster, and ork multi-core barely helps large-M** (8172 → 7685 µs, only 6% from 3 cores). ork's large-M tiling does **not** parallelize the M dimension well and its per-element throughput is far below RKNN's. **This is the concrete prefill lever** — fix large-M tiling / multi-core M-parallelism in ork-driver to close the prefill gap.

## Verdict

🎯 This is the apples-to-apples that the full-model tables can't give. It splits the open-vs-closed gap cleanly: **decode ≈ 1.24× (per-matmul kernel efficiency)** and **prefill ≈ 3× (large-M tiling)**. Both are ork-driver kernel problems, not ggml-integration or framework-overhead problems — pointing optimization straight at the regcmd matmul kernel (per-submit cost for decode; M-tiling for prefill). See [Open vs Closed](Exp-2026-06-13-Open-vs-Closed) for the model-level view and [Benchmark Standards](Benchmark-Standards-and-Methodology) for the method.
