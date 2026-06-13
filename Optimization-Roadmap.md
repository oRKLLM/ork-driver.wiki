# Performance Optimization Roadmap

Next-steps for closing the open-vs-closed gap, derived from the [per-matmul apples-to-apples vs RKNN](Exp-2026-06-13-Matmul-Apples-to-Apples-RKNN). The gap splits cleanly into **two ork-driver kernel problems** (not integration / framework):

| Phase | Gap vs closed | Root cause | Tier |
|---|---|---|---|
| **Prefill** (M≫1) | **~3.2×** | large-M multi-core barely parallelizes (6% from 3 cores) | [Tier 1](#tier-1) |
| **Decode** (M=1) | **~1.24×** | per-matmul submit kernel efficiency (~100 µs/matmul) | [Tier 2](#tier-2) |

Every step is validated with the standard ([Benchmark Standards](Benchmark-Standards-and-Methodology)): `rknn_vs_ork` for matmul-level, `llama-bench` vs `rkllm_bench` for end-to-end. Status: ⬜ not started · 🔬 in progress · ✅ done · ❌ ruled out.

---

## <a name="tier-1"></a>Tier 1 — Prefill: fix large-M multi-core (biggest, clearest)

The anomaly: 3-core scaling is **backwards** — decode 2048² (M=1) scales 1.76× across 3 cores, but prefill 2048² (M=512) scales only **1.06×**. Large M should parallelize *better*. So ork isn't actually splitting the work across cores at large M.

- ✅ **1a. Diagnose.** Done — root cause was **CPU affinity**: the multi-core workers ran on the A55 little cores (~2× slower on every phase), not a tiling/barrier issue. Fixed by [pinning NPU-driver threads to big cores](Exp-2026-06-13-CPU-Affinity-Pinning) (ork-driver `34b539e`). `mc_prof` 3-core prefill scaling 1.11× → 1.92×; int4 prefill +57%.
- 🔬 **1b. Why does int8 prefill stay flat end-to-end?** Pinning fixed the workers but `llama-bench` pp512 is unchanged (135→136). The integration packs at **budget=3**, which builds the full-K `Bf` layout and sits in a poorly-scaling regime (`mc_prof` packs at budget=1 → 1.92×; budget=3-pack → ~1.1× even pinned). **Find why the `Bf`/budget-3 pack defeats multi-core prefill scaling.** ← current focus.
- ⬜ **1c. Larger M-tile per submit / split M across cores.** Amortize the submit floor over more rows; data-parallel rows across cores.
- **Validate:** `rknn_vs_ork` M=512 (target: close the gap to ~2.5 ms), then `llama-bench` pp512 vs `rkllm_bench` (target: 135 → toward 184).

## <a name="tier-2"></a>Tier 2 — Decode: trim the per-matmul submit (~100 µs/matmul)

Single-core ork is 496 µs vs RKNN 399 µs on 2048² M=1. Decode is already one full-K submit/matmul, so the ~100 µs lives *inside* the submit.

- ⬜ **2a. Teardown the 496 µs submit.** Extend `run_multicore` timing to split *regcmd prep+sync / ioctl / completion-wait*. Whichever dominates picks the fix. **Measurement-first — do before changing anything.**
- ⬜ **2b. Resident regcmd.** If ork rebuilds + `bsync`-flushes the regcmd every call, make it resident and patch only the activation DMA address + M.
- ⬜ **2c. Poll instead of IRQ-wait.** For M=1 the compute is tiny; IRQ wakeup latency may dominate — busy-poll the completion register.
- ⬜ **2d. Minimize cache-sync regions.** `bsync` only the K-byte activation in / N×4-byte output, not whole buffers.
- **Validate:** `rknn_vs_ork` M=1 (target: 496 → ≤ 399 µs), then `llama-bench` tg + hybrid impact.

## <a name="tier-3"></a>Tier 3 — Architectural (bigger bets, after Tier 1/2)

- ⬜ **3a. Persistent per-layer program.** Chain QKV→O→gate→up→down as one regcmd sequence with intermediates kept on-NPU, submitted once/layer — amortizes the submit floor across 7 matmuls. The only path that lets decode *beat* rkllm, not just match it. (Distinct from the neutral [QKV fusion](Exp-2026-06-13-QKV-GateUp-Fusion): that *widened* a matmul; this *removes round-trips*.)
- ⬜ **3b. Async submit + CPU/NPU overlap.** Issue matmul N+1 while the CPU runs attention for N. Hides the submit floor; needs a custom path (ggml's per-node scheduler is synchronous).

---

## Progress log

_(entries added as steps complete, newest first; each links to its experiment writeup)_

- 2026-06-13 — **Tier 1a done:** [CPU-affinity pinning](Exp-2026-06-13-CPU-Affinity-Pinning) (ork-driver `34b539e`). Root cause = workers on little cores; `mc_prof` 3-core prefill scaling 1.11×→1.92×, int4 prefill 3.66→5.73. int8 end-to-end unchanged → opened 1b (budget-3/`Bf` regime).
- 2026-06-13 — roadmap created from the [RKNN apples-to-apples](Exp-2026-06-13-Matmul-Apples-to-Apples-RKNN) findings.
