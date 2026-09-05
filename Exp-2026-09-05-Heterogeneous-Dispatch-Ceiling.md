# Exp-2026-09-05 — Heterogeneous dispatch: the bus ceiling is ~30 GB/s, and two engines already reach it

**Question:** decode is weight-streaming work. If CPU + NPU together beat either alone, does adding the
Mali GPU as a third engine beat *that*? **Answer: no.** The DDR controller saturates at ~30 GB/s / ~88–90%
load, CPU+NPU already reach 29.3 GB/s of it, and a third engine only redistributes the same total.

**Kernel** `6.1.115-vendor-rk35xx-fence`, board `10.3.0.236`, DMC 2112 MHz.
**Probes:** `tools/engine_mix_probe.c`, `tools/vk_bw_probe.c` (+ `tools/vkbw.comp`).

---

## First, a retraction

An earlier probe reported **"37.4 GB/s aggregate, ~1.5× over the best single engine."** That number was
wrong. It **added two different currencies** — the NPU's *useful weight bytes* and the CPU's memcpy
*read+write* traffic — and the sum exceeded the board's theoretical LPDDR peak
(2112 MHz × 2 × 8 B = **33.8 GB/s**), which is by itself proof that it over-counted. It was never a
bus-utilisation measurement and should not have been quoted as one.

Two fixes make the replacement trustworthy:

1. **One currency.** Every engine's work is a pure weight-**read** stream (decode writes almost nothing), so
   "bytes consumed" is unambiguous — no read+write doubling, no write-allocate guesswork.
2. **Ground truth.** `/sys/class/devfreq/dmc/load` — the DDR controller's own utilisation counter — is
   sampled during every measurement, so the summed GB/s is *checked* rather than trusted.

The check passes, repeatedly and independently: `27.40/0.81 = 33.8`, `30.17/0.90 = 33.5`,
`20.88/0.63 = 33.1`, `22.66/0.70 = 32.4` — every configuration implies the same ~33-34 GB/s at 100%, which
is the theoretical peak. The accounting and the hardware counter agree within ~2%.

## What each engine pulls alone

| engine | GB/s | DMC |
|---|---|---|
| 1 A76 core, pure stream | 18.58 | 53% |
| 3 A76 cores, pure stream | 27.41 | 81% |
| 1 A76 core, **decode-shaped GEMV** | 6.91 | 21% |
| 3 A76 cores, **decode-shaped GEMV** | 20.78 | 61% |
| NPU (chained int8 matmul) | 20.73 | 63% |
| **Mali-G610** (Vulkan compute, coalesced) | **22.66** | 70% |

The GEMV arm is calibrated: 6.91 GB/s on one A76 matches the independently known ~8 GB/s for a real M=1
decode loop (`test_nf4_decode`), against the ~21.9 GB/s that core can stream. **Decode is latency-bound,
not bandwidth-bound, at the single-engine level** — which is precisely why adding an engine can help at all.

## Two engines

| CPU arm | CPU alone | +NPU (CPU / NPU / sum) | DMC | gain vs best single |
|---|---|---|---|---|
| stream | 27.41 | 14.43 / 15.69 / **30.12** | 90% | **1.10×** |
| GEMV (decode-shaped) | 20.78 | 12.25 / 17.05 / **29.30** | 88% | **1.41×** |

**The dual-engine gain depends entirely on how badly the engines saturate the bus on their own.** A
perfectly streaming CPU already holds 81% of the bus, so the NPU can only add 10%. A decode-shaped CPU
holds 61%, and the NPU fills most of the rest — 1.41×.

The ceiling shows itself directly: `CPU2+NPU` = 30.08 and `CPU3+NPU` = 30.12. Adding a whole extra core of
demand raised the total by 0.04 GB/s and merely shifted the split. That is a saturated resource.

## Three engines — the decisive test

Mali was run concurrently (Vulkan compute streaming) while the CPU+NPU sweep was repeated:

| GEMV, CPU3+NPU | CPU | NPU | CPU+NPU | DMC |
|---|---|---|---|---|
| without Mali | 12.25 | 17.05 | **29.30** | **88%** |
| with Mali | 7.38 | 9.54 | **16.92** | **85%** |

**Total bus traffic did not increase — it fell slightly (88% → 85%).** Mali took ~12 GB/s directly out of
CPU and NPU. Every configuration in the sweep was depressed proportionally (a single CPU core dropped
6.91 → 4.33 GB/s) while DMC stayed pinned near saturation regardless of how many engines were demanding.

**So a third engine does not beat two. It cannot: the bus is the binding constraint, and two engines
already reach ~98% of what it will deliver.**

## What this means for heterogeneous decode dispatch

- **The hard ceiling is ~30 GB/s of weight streaming**, so max decode ≈ 30 GB/s ÷ (weight bytes per token).
  A 1.7B Q8_0 (~1.7 GB/token) tops out near ~17 tok/s; the measured 12.8 is already **~73% of the wall**.
  A 7B Q8_0 (~7 GB/token) tops out near ~4.3 tok/s, and the recorded 0.89 is **~20%** — so the headroom is
  model-dependent, and largest exactly where decode is slowest.
- **The lever is memory-level parallelism, not engine count.** Single-engine decode leaves the bus 40–80%
  idle because it is latency-bound. CPU+NPU together already close that to ~98%. Adding Mali adds demand to
  an already-saturated bus.
- **Where a third engine could still earn its place** is not bandwidth but *work placement*: an op Mali can
  do with fewer DRAM bytes, or one that keeps data on-chip. That is a scheduling question — which engine
  does a given op for the fewest bytes — not an aggregate-bandwidth question. Nothing here argues Mali is
  useless; it argues Mali cannot add *bandwidth*.
- Pair this with [[Exp-2026-09-05 Fixed Per-Task Cost|Exp-2026-09-05-Fixed-Per-Task-Cost]]: getting to the
  ceiling also requires the NPU's host-side per-task cost not to inflate under CPU load, which is what the
  precompiled regcmd cache fixes.

## Caveats

- Mali's arm is a synthetic coalesced stream, not real model work. It establishes Mali as a first-class
  memory client (22.66 GB/s solo) and settles the bandwidth question; it does not evaluate Mali for any
  particular op.
- `engine_mix_probe`'s CPU GEMV arm is a dequant-and-MAC emulation of decode, calibrated against
  `test_nf4_decode`'s known per-core rate, not the production kernel.
- DMC `load` occasionally reports >100% on a first sample (a 122% peak was observed once); the averages are
  consistent and are what the conclusions rest on.
- These are throughput probes and do not check correctness.
