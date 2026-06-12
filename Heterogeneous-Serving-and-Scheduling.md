# Heterogeneous Serving & Scheduling (design)

A captured design for serving LLM inference across the **NPU, GPU (Mali) and CPU** of a Rockchip
SoC, and for multiplexing multiple workloads. This is a *roadmap/architecture* note, grounded in the
measured findings on [Performance](Performance) — not yet implemented. It defines **what belongs in
ork-driver vs the inference engine**, and why.

## The layering: mechanism vs policy

The single most important decision is **where the smarts live**:

- **ork-driver (and the other per-device backends) = mechanism.** "Run this matmul / this prefill
  chunk on ≤N cores, hardware-optimally." Each backend owns the device-specific knowledge — for
  ork-driver that's `soc->cores`, the CBUF size, the **K≤10752 single-submit ceiling**, the
  per-submit-overhead crossover, K-split-vs-full-K, N-tile distribution. The caller never embeds
  these constants; it gets portability across RK3576/RK3588/future parts for free.
- **Inference engine = policy.** *What* to run *when* and *where*: priority queue, chunked prefill,
  decode/prefill interleave, **core budget** per request, and **device routing** (NPU vs GPU vs
  CPU). The engine knows the runtime context (in-flight requests, latency targets, power mode) the
  backends can't.

Concretely: `ork_mm_run(...)` auto-selects core count + slice strategy from `(M, K, N, soc,
budget)`; the engine sets the *budget/intent* (e.g. `ork_npu_set_core_budget`, a latency/throughput
mode) but never computes slice counts. Mirrors BLAS — you set the thread budget, the library picks
the blocking.

## The core principle: pair opposite bottlenecks

Prefill and decode have **opposite bottlenecks**, which is what makes heterogeneous splitting work
(see [Performance](Performance) for the measurements):

| phase | bottleneck | best engine |
| :--- | :--- | :--- |
| **prefill** | compute-bound (each weight reused across M positions); *low* bandwidth | NPU (INT8 MACs) |
| **decode** | memory-bound (every weight read once per token); little compute | NPU multi-core; GPU as overlap fallback |

Running a **compute-bound** task and a **memory-bound** task concurrently makes them contend for
*different* resources → real overlap. NPU-prefill + GPU-decode is exactly that good pairing.

### The hard constraint: one memory controller

The NPU, Mali GPU and CPU **share a single LPDDR controller** (~20–30 GB/s aggregate on RK3588).
So heterogeneous compute does **not** multiply bandwidth:

- ✅ **compute-bound + memory-bound** (NPU prefill + GPU decode): hit different limits → genuine
  overlap, using the spare bandwidth prefill leaves idle (telemetry: even librkllmrt leaves RAM BW
  ~48% avg / ~80% peak — there is headroom).
- ❌ **two memory-bound tasks** (two decodes on NPU + GPU): just split the same bus and contend —
  little gain.

Per-engine decode speed also differs sharply (NPU INT8 decode ≫ Mali decode), so **GPU-decode is a
"don't block the NPU" fallback** — it accepts lower tok/s for that request to keep the NPU free for
prefill, it is *not* a faster decode path.

## Building blocks already proven

- **NPU decode ≈ closed runtime:** 3-core + per-core full-K single-submit = **11.0 tok/s, ~96% of
  librkllmrt** (Qwen3-1.7B int8). See [Performance](Performance).
- **NPU multi-core + dynamic core count**, clamped to `soc->cores` — the per-request **core budget**
  primitive a scheduler needs (`ORK_NPU_MC`).
- **M-chunked prefill is free:** prefill is just `ork_mm_run` with `M = chunk_size`; the driver
  M-tiles internally, giving a natural yield point between chunks.
- **A Mali GPU compute beachhead exists:** oRKLLM already runs the Eagle-3 draft head on Mali via
  hand-written SPIR-V shaders — a starting point for a GPU matmul backend (not yet a full int8 gemm).
- **CPU:** the existing NEON/fp32 ops backend for light/overflow work.

## Chunked prefill + priority multiplexing (engine)

The vLLM-style technique: split a long prefill into fixed M-row chunks and interleave decode steps
of other requests between them, so a long prompt doesn't starve interactive requests. Pure
cross-request orchestration → **engine scheduler**, not the driver. On these SoCs the NPU's three
*independent* cores also allow **spatial** partitioning (not just time-slicing): e.g. 2 cores on a
prefill chunk + 1 core on a decode stream concurrently — something a single GPU can't do cleanly.

Caveats: the budget is small (3 NPU cores total), and oRKLLM today **serializes** inference (single
active model, one request through the pool). Realizing this is a real change in *oRKLLM's*
pool/scheduler (priority queue, chunk-boundary preemption, per-request core/device allocation). The
payoff is largest for **multi-model / latency-fairness** serving, less so for single-stream throughput.

## Roadmap (each stage independently useful)

1. **NPU decode ≈ librkllmrt** — ✅ done (11.0 tok/s).
2. **NPU multi-core + core-budget primitive** — ✅ done (`ORK_NPU_MC`, clamped to `soc->cores`).
3. **Auto-tuner in ork-driver** — fold today's `ORK_NPU_MC`/`ORK_FULLK_DEC` env knobs into an
   internal selector: core count by N-tile count, full-K single-submit when `M small & K≤10752 &
   int8 & fits-IOVA`, else K-split. Engine can only *cap* it via the budget.
4. **Engine scheduler** — priority queue, chunked prefill, decode/prefill interleave, per-request
   core budget. (oRKLLM pool work.)
5. **GPU + CPU backends** — add the Mali GPU as a second *decode* backend for overlap while the NPU
   runs prefill; CPU for overflow/ops. Device routing by bottleneck-complementarity + availability.

## Costs / open questions

- **Weight formats per device:** NPU wants int8 tiled (`[Ntile][Ktile][32][32]`), Mali wants its own
  layout → either duplicate weights in RAM (bandwidth/footprint cost) or convert. Duplication
  competes with the NPU dual-layout's IOVA budget.
- **GPU int8 gemm** is real work beyond the Eagle-3 shaders.
- **Scheduling overhead** must stay below the per-chunk/per-token budget to be worth it.
- **Measure, don't assume:** verify GPU-decode-while-NPU-prefills actually overlaps (shared-bus
  contention) before committing — sample RAM BW + per-engine load (`tools/telemetry_sample.sh`
  pattern) under the combined workload.
