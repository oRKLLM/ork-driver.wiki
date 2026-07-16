# Hybrid CPU/NPU Precision Architecture (int5 storage, sensitivity-routed)

*Design captured 2026-07-15. Status: format primitive built + measured. Supersedes the "stream the
model through the NPU / JIT-int8-at-swap" framing.*

> **Update (2026-07-15, measured — `tools/int5_probe.c`):** the free-inflate format is **NF4**, not
> int5. int5's 5th-bit merge is **ALU-bound at M=1** (11.8 GB/s — *slower than int8*), so it's dropped
> for decode. **NF4** (int4-index → int8 via a single `vqtbl` LUT) inflates at **full memory-bound
> speed (22.7 GB/s = int4)** with better accuracy than uniform int4 (0.109 vs 0.156). The **CPU bulk
> stays Q4_K** (already memory-bound + accurate, 0.071 — no refactor); **NF4 is the NPU offload tier's
> format** (free inflate → int8 → W8A8, repack-free); **int8-storage** for any full-accuracy NPU tier.
> The body below is the original int5 framing — read "int5" as "NF4 (free `vqtbl` inflate)".

The goal is to run a **>IOVA sparse-MoE model (the 35B-A3B)** faster by using **each engine at its
precision optimum, concurrently**, on one shared weight format. It is a *hybrid*: the CPU and NPU
each do what their hardware is good at, on the same stored bytes, overlapped within a token window.

## TL;DR

- **NPU offload format: NF4** (int4-index nibble plane + per-channel codebook LUT), inflated to int8
  by a single `vqtbl` — **measured memory-bound-free** (22.7 GB/s). CPU bulk **stays Q4_K**. *(Original
  design proposed int5 nibble+MSB-plane for Q4_K-grade accuracy; measured ALU-bound at M=1 → dropped.)*
- **CPU / NEON = the flexible engine.** It inflates the stored int5 to a working container *for
  free in-register* (the ALU work hides behind DRAM latency) and runs **any WxAy** the tier needs
  (W4A5, W5A8, …). It owns the **precision-sensitive** bulk of decode.
- **NPU = the fixed-function engine.** Its datapath is **W4A4 or W8A8 only**. It absorbs the
  **least-sensitive tail** of the current token's active experts, concurrently, via a non-blocking
  submit, on weights swapped into IOVA — with the swap hidden behind CPU work.
- **Route by sensitivity, not by a fixed resident set.** The CPU keeps sensitive weights; the NPU
  gets the least-sensitive slice (where its rigid/lossy modes don't hurt). Per-token dynamic
  residence, not a static hot set (which would leave the NPU idle).

## Why this shape — the measurements that forced it

All on RK3588, board `10.3.0.236`, this session (2026-07-15). Full data: `TIERED_I4_WIP.md`,
[Experiment Log](Experiment-Log), and the `moe-expert-offload` findings.

1. **The concurrent MoE split (PATH-B) *loses* on the 35B as-is** — 20.50/3.71 tok/s vs a
   22.77/6.14 baseline (0.90× prefill, 0.60× decode). Not because the split is wrong, but because
   the run is **streaming-bound**: 78 s wallsum is dominated by **weight re-resolution** (dequant
   Q4_K→f32→int8→tile, 24 s) + activation quant (25 s). The NPU MoE compute was 367 ms — noise.
2. **The resolve tax is fundamental to putting Q4_K on an int8 NPU.** Q4_K's block layout ≠ the NPU
   tile layout, so every streamed expert must dequant + repack. The CPU pays *no* such tax — it
   computes Q4_K natively. So for *streamed* weights, CPU is structurally cheaper than the NPU.
3. **No int4 format is both accurate *and* free-to-upconvert.** Weight-reconstruction rel-RMSE
   (Gaussian weights, `tools/cpu_i4_vs_q4k.cpp`):

   | scheme | rel-RMSE | free inflate? |
   |---|---|---|
   | int4 per-channel uniform | 0.1559 | ✅ nibble |
   | NF4 per-channel codebook (LUT) | 0.1093 | ✅ LUT |
   | int4 per-64-block | 0.1076 | ❌ block scale |
   | **int5 per-channel uniform** | **0.0728** | ✅ 5-bit expand |
   | Q4_K per-32-block (ggml) | 0.0713 | ❌ block scale |

   **int5 per-channel ≈ Q4_K accuracy while keeping a per-channel scale** (so it inflates without a
   block-scale multiply). This is the key unlock. (Caveat: Gaussian synthetic; real weights have
   outliers where Q4_K's per-block pulls slightly ahead — validate int5 on a real tensor.)
4. **int5→int8 is a *lossless* widen** (a 5-bit signed value fits an int8 byte exactly), so
   **int5-storage → int8-expand → W8A8** gives Q4_K-grade *weights* with **int8 activations
   (coherent)** — sidestepping the W4A4 **PPL-104** problem, which was the int4 *activations*, not
   the weights. So the design ships on W8A8; W4A4 is a later zero-copy optimization.
5. **The inflate is free on a memory-bound path.** The int4 unpack measured **24.2 GB/s — identical
   to int8** (`cpu_i4_vs_i8.c`): the mask/shift/sign-extend ALU ops hide behind DRAM latency.

## Storage format: int5 = nibble plane + MSB bit-plane

```
per output channel n, K weights:
  nibble[n][K/2]   low 4 bits of each 5-bit signed code   (int4-clean, existing Bi4 path)
  msb[n][K/8]      the 5th bit, packed 8/byte
  bscale[n]        per-channel dequant scale = absmax/15   (fp32)
```
- Total 5K/8 B/channel = **1.25× int4** — exactly the 4→5-bit ratio; nothing redundant.
- Nibble plane reuses the existing `Bi4` layout and NEON nibble-expand (`expand_chan_i4_i8`).
- The 5th bit is merged **in-register** during inflate (`vtst`/`vsli` spread + `vorr`), then the
  5-bit value is sign-extended (`vshl #3`→`vshr #3` arithmetic). The extra bit costs only the K/8
  read; the base nibbles are read once, never re-read.

## Inflate cost by consumer

| consumer | path | extra DRAM |
|---|---|---|
| **CPU compute** | int5 → int8/int16 in-register → `sdot`/matmul, consumed immediately | **zero** beyond the K/8 plane read (never written) |
| **NPU W8A8 feed** | int5 → int8 written to the DMA tile the NPU reads | K-byte int8 write (the price of an int8-reading engine; hidden behind the swap) |
| **NPU W4A4** (future) | int4 nibbles used natively, zero-copy | none — but needs the W4A4 activation-coherence research |

## Engine roles

| Engine | Precision | Rationale |
|---|---|---|
| **CPU / NEON** | flexible **W4A5 / W5A8** | Free in-register inflate → afford the sensitive weights + higher-precision activations at no memory cost. The general-purpose, most-of-decode engine. |
| **NPU — least-sensitive tail** | **W4A4** (zero-copy int4) | Fixed + fast; lossy int4 activations tolerable *because* the slice is least-sensitive (placement, not a W4A4 fix). Future / needs W4A4 research. |
| **NPU — accurate offload** | **W8A8** (int5→int8 expand) | Ships now; coherent int8 activations; Q4_K-grade weights; pays the int8 write. |

## The swap-hidden decode pipeline

Per token of the sparse MoE (illustrative "1000 layer calculations"):

1. **CPU starts immediately** on the token's work in its flexible format (int5 weights, straight
   from DRAM), and works through the sensitive bulk.
2. **Little cores drive the domain swap** — the current token's *active* experts' weights DMA into
   IOVA (in their stored quant) — concurrently with the big cores computing. Per-token dynamic
   residence (not a fixed hot set → the NPU is never idle on stale weights).
3. By the time the swap lands (~CPU's 600/1000), the **NPU fires a non-blocking submit**
   ([doorbell](Experiment-Log)) on the **least-sensitive slice** of the remaining work (~100 of
   ~300), in W8A8 (or W4A4 later). No JIT precision conversion — W8A8 reads the losslessly-expanded
   int5; W4A4 reads int4 natively.
4. CPU finishes the rest concurrently. Aggregate work-per-token-window ↑; the swap latency is
   masked by the CPU window.

The win is **aggregate throughput** (more work done in the same window), not per-op speed — a
"0.8× per-op" NPU still subtracts its slice from the CPU's critical path if it lands in the window.

## Enabler status

| Piece | Status |
|---|---|
| Non-blocking submit (doorbell) | ✅ built + measured (130µs→5µs dispatch) |
| Multi-domain residence / swap into IOVA | ✅ built (wedge-prone; validated fit) |
| int4 nibble store + free NEON inflate (`Bi4`, `ORK_DIRECT_I4`) | ✅ exists |
| **NF4 pack + free `vqtbl` inflate** (int4-index + codebook) | ✅ measured memory-bound-free (`tools/int5_probe.c`); int5 tested + dropped (ALU-bound M=1) |
| CPU computes the stored format natively (vs ggml Q4_K) | 🔨 buildable (ggml-ork CPU-path wiring) |
| Sensitivity ranking (imatrix) for the tier split | 🔨 buildable (imatrix already in the pack path) |
| NPU W4A4 native (zero-copy least-sensitive) | ⚠️ deferred research (int4-activation coherence) |

## Non-goals / deferred

- **W4A4 is not required to ship** — W8A8 covers accuracy; W4A4 is the zero-copy optimization for
  the least-sensitive slice, gated on the int4-activation coherence research
  ([Hadamard-Int4-Accuracy](Exp-2026-06-13-Hadamard-Int4-Accuracy): per-channel W4A4 = PPL 104).
- **Do not convert the CPU off Q4_K for a speed win** — ork-int4 CPU is only ~1.06–1.12× (parity);
  the reason to move to int5 is the **shared inflate-friendly format** (kill the repack), not CPU
  speed. Parity with ggml is fine.
