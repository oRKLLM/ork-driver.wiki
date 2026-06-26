# MoE Decode Partition (M1b) + the "21 ms submit floor" that wasn't

**Date:** 2026-06-26 · **SoC:** RK3588 (`10.3.0.236`), governors pinned (DDR 2112 MHz / A76 2.4 GHz), `-t 4`, orkllm up (idle, non-contending)
**Commits:** ggml-ork `edf5e855b` (M1b hot-expert partition) · ggml-ork `a72692188` (cold-path `vec_dot` reuse) · ork-driver `dd6e7e6` (v0.3.5; chain/stream/load primitives) · probe `tools/moe_m1_probe.c`
**Knobs:** `ORK_MOE_NPU=1`, `ORK_MOE_HOT=<K>` (hot experts/tensor), `ORK_MOE_HOT_GIB` (byte budget), `ORK_MOE_COLD_THREADS`, `ORK_PROFILE=1`, `ORK_OFF=1` (force all-CPU ref)

> Continues [M1a persist/load + the 4 GiB IOVA wall](Exp-2026-06-26-MoE-Expert-Persist-and-IOVA-Wall) and [M3 routing-skew sizing](Exp-2026-06-26-MoE-Routing-Skew). This is the **decode partition (M1b)** wired into ggml-ork, plus an adversarial verification that **overturns a wrong "MoE-on-NPU decode is dead" reading**.

---

## 1. M1b — the decode partition, and fixing the broken live MoE path

The live `ggml_backend_ork_mul_mat_id_i8` path (default round-robin pool `ORK_MOE_CACHE=384`) **wedged LFM2.5-8B-A1B before generating**: `CREATE: Bad address` (EFAULT on `DRM_IOCTL_RKNPU_MEM_CREATE`) → `graph_compute -1` → `llama_decode -3`.

**Diagnosis — over-residency at the 4 GiB IOVA cap, NOT a bad regcmd.** The pool is keyed per-*shape*; all 22 MoE layers × 32 experts churn one 384-slot pool × 3 shapes → far more than 4 GiB of fresh DMA buffers → the IOMMU rejects `MEM_CREATE`. Proof: `ORK_MOE_CACHE=8` generates coherent text, **0** CREATE failures, exit 0. The expert shapes themselves run fine.

**Fix (`edf5e855b`) — a static hot-expert partition** in the `MUL_MAT_ID` int8 handler:
- **Backbone** (attn/router/norms/dense FFN) stays resident in the wcache.
- **Hot cache**: top-K experts per layer-tensor pinned NPU-resident (LRU within the cap, IOVA freed on evict), run via `ork_mm_run_chain_i8` with a per-task `run_i8` fallback.
- **Cold experts** → CPU.
- **Global byte budget** (`ORK_MOE_HOT_GIB`, default 2.5 GiB) gates admission so backbone + hot experts never exceed the 4 GiB IOVA window; over-budget experts degrade to CPU instead of EFAULTing.

**Gate (LFM2.5-8B-A1B, deterministic):** output matches the `ORK_OFF=1` CPU reference for ~15 tokens then diverges by one token = expected int8-activation drift ✅. Peak resident **1.805 GiB (K=8) / 2.000 GiB (K=12)**, both < 4 GiB ✅. Zero CREATE failures, exit 0, NPU idle/responsive after every run ✅.

## 2. Cold-path optimization (`a72692188`) — reuse ggml's kernel, don't hand-roll

ork is a buffer-less BLAS-style backend: when `offload_op` returns true the scheduler routes the *entire* `MUL_MAT_ID` op to ork, so cold experts can't simply "stay on the CPU backend" without touching scheduler internals. Instead the handler reuses ggml's own `ggml_get_type_traits_cpu(type)->vec_dot` (the `asimddp`/SDOT kernel) against the **raw quantized** weight rows + the activation pre-quantized to `vec_dot_type` — eliminating the old path's full Q4_K→f32 plane dequant and scalar triple-loop, fanned across a threadpool. Cold expert **~590 µs → effectively free relative to the rest** (≈1/35th of the apparent NPU hot cost). Symbol resolves at runtime against `libggml-cpu.so`; no CMake change.

---

## 3. ★ The "21 ms/expert submit floor" — VERIFIED AS AN ARTIFACT, not hardware

A profiling pass reported the partition was bottlenecked by a **~21 ms/expert "NPU chain-submit floor"** at M=1 decode (NPU ~35× *slower* than CPU) and concluded MoE-on-NPU decode can't win. That **contradicted M0** ([NPU expert 3–10× faster](Exp-2026-06-26-MoE-Expert-NPU-Viability)) and contradicted itself (a "submit floor" with "repack ~0%" while the same run reported the hot pool *thrashing and repacking every rep*). It was adversarially verified.

### Test 1 — isolated resident submit, M=1 (`tools/moe_m1_probe.c`, warm median ×40)

Real Qwen3.6-35B-A3B expert dims are **gate/up 2048×512, down 512×2048** (smaller than assumed); both measured, weights packed once and resident:

| dims | run_i8 | chain (S=8) | **run_stream** | CPU (NEON) | best NPU vs CPU |
|---|---|---|---|---|---|
| Qwen gate/up 2048×512 | 281 µs | 165 µs | **67 µs** | 73 µs | NPU 1.10× |
| Qwen down 512×2048 | 212 µs | 172 µs | **54 µs** | 76 µs | NPU 1.41× |
| LFM gate/up 2048×1792 | 554 µs | 404 µs | **152 µs** | 263 µs | NPU 1.73× |
| LFM down 1792×2048 | 555 µs | rc=-3 | rc=-3 | 263 µs | CPU 0.47× |

The resident submit is **54–281 µs — 80–400× faster than the claimed 21 ms**, and `run_stream` (cross-core) **beats CPU even at M=1 decode**. (LFM down-proj K=1792 is not `%512` → chain/stream reject it `rc=-3` → `run_i8`-only, the one shape CPU wins; the real Qwen down-proj K=512 **is** chainable, so this doesn't bite the target.)

### Test 2 — pack-vs-submit split inside the partition (instrumented, M=1 decode, real model)

The existing `moe_pack`/`moe_deq` profile accumulators were **dead code** (never written in the hot handler) — which is why a prior read concluded "repack ~0%". With live-pack timing wired in:

| hot_K | EFAULT | resident | hit-rate | ms / "chain-submit" | fallback calls |
|---|---|---|---|---|---|
| 8 | 0 | 0.94 GiB | 8.9% | 13.3 ms | 0 |
| 16 | 0 | 1.88 GiB | 29.9% | 26.2 ms | 0 |
| 24–128 | 31k–43k | 1.98 GiB | ~32% | ~28 ms | ~0 |

Pack is **3.7–4.7 ms/pack** (separately timed); the per-task fallback fires **0 times** (the chain path succeeds). So the 13–28 ms is **not** pack and **not** fallback. It rises with resident footprint/hit-rate **independent of EFAULT** (the EFAULT-free `hot_K=16` is still 26 ms), so the IOVA overcommit at `hot_K≥24` roughly doubles it but is not the root cause.

### What the 21 ms actually is

A free+repack-each-rep microbench isolates the churn the partition suffers (8-slot pool over 128 experts → ~75–90% cold, constant LRU evict + live re-pack): **repack alone = 3.1 ms (Qwen) / 11 ms (LFM)**, and `run_i8` itself only moves 281 → 418 µs under fresh IOVA (cold IOVA is cheap). The inflation to 13–28 ms is the **eviction churn** (`MEM_CREATE`/`MEM_DESTROY` ioctls at ~25–30 % hit-rate) **serializing on the single-stream NPU against the chain submit** — residency thrash, not a per-submit hardware cost.

---

## Verdict

✅ **MoE-on-NPU decode is back in play.** The resident per-expert GEMM (54–67 µs via `run_stream`) **beats CPU even at M=1** — the long "dead end" history was always **repack churn + residency thrash + single-core chain**, never the GEMM. The committed cold-path `vec_dot` reuse stands regardless.

**Path (micro-validated; end-to-end re-bench is the open M2 step):**
1. **Persist experts to `.orkpack`** (M2) → kills the 3–5 ms live-pack.
2. **Switch the partition `run_chain_i8` → `run_stream_i8`** → 2.5× even resident (165 → 67 µs).
3. **Size the no-EFAULT cache to the IOVA budget** (`hot_K=16` already holds 1.88 GiB EFAULT-free) → kills the thrash; the cap is per-tensor *count*, not bytes.
4. **Re-benchmark decode only after experts are resident** — today's 0.15–0.70 t/s is thrash, not the mechanism, so it is not a valid measurement.

### Honesty / caveats
- CPU reference: my NEON probe 73–76 µs; the integration's threaded ggml `vec_dot` 194–214 µs; an earlier note quoted 590 µs. The verdict (resident NPU 54–67 µs) holds against **all three**.
- The probe was built against submodule `15cb782` (v0.3.4+15); the integration pins `dd6e7e6` (v0.3.5) — adjacent versions, identical chain/stream/envelope semantics.
- Verification instrumentation in the board `ggml-ork.cpp` was left **uncommitted** (measurement only; backup at `/tmp/ggml-ork.cpp.bak`); orkllm never stopped; board left as found.
