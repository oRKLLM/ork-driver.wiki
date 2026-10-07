# Exp-2026-10-07 — W4A4 vs GGUF 4-bit: establishing the target line

**Board** `10.3.0.236` · **Kernel** `6.1.115-vendor-rk35xx-fence` (NOT the `-sram` build; results are not
comparable across kernels) · **ork-driver** 1.0.154 (`eb3e66f`) · **fork** `diverged-history` @ `9e3001b16`,
clean clone `~/llama-pinned` built at that pin · governors verified before every arm (DDR `performance`
@ 2112 MHz, A76 `cpu4..7` `performance`).

**Harness** `ork_ppl <model> <text> <window> <ubatch> <maxwin>` ·
**Corpus** first 131072 bytes of `wikitext-2-raw/wiki.test.raw` (`/home/michael/ppl_screen.txt`) ·
256-token windows, KV cleared between chunks, `ubatch=256`.

---

## 1. Why this exists

The goal for 4-bit on this stack is **parity with GGUF 4-bit**, not with int8, and it is to be reached by
**stacking** techniques — GPTQ, rotation, activation clipping, mixed-precision promotion — none of which
is expected to close the gap alone. That target had never been measured on the same harness as the W4A4
numbers, so "how far from parity" had no value. Every previous W4A4 figure was quoted against int8 or
against RTN.

This entry measures the target line and the current default stack against it, on one harness, one model,
one corpus.

---

## 2. Results — all three arms, identical screen

**2 × 256-token windows (510 scored tokens).** This is the comparable set; everything below shares corpus,
window count, window size, ubatch and binary.

| arm | PPL | NPU | bits | note |
|---|---|---|---|---|
| **int8 W8A8 (NPU)** | **22.92** | commit 675, irq/done 708 | 8 | the shipped coherent path |
| **Q4_K_M (CPU)** — *the target* | **24.66** | — | 5.50 bpw | weight-only quant, fp activations |
| **W4A4 default (NPU)** | **83.96** | commit 870 | ~4 | rotation + activation clipping, no GPTQ |

Longer run, **64 × 256-token windows (16320 scored tokens)**, for the target only:

| arm | PPL | wall |
|---|---|---|
| Q4_K_M (CPU) | **27.4762** | 246.6 s |

W4A4 at 4 windows measured **91.07**; its running PPL climbs steeply with window count
(56.0 → 62.0 → 77.3 → 91.1 across windows 1-4), so **window counts must match** before any two numbers are
compared. An earlier draft of this experiment compared a 4-window W4A4 figure against a 64-window Q4_K_M
figure; that comparison was meaningless and is retracted.

### Reading

- **int8 already beats the GGUF 4-bit target** on this model (22.92 vs 24.66), at 8 bits against 5.5.
- **W4A4 is 3.7× the target**. For scale, GPTQ's recorded 34%-over-RTN improvement, if it transferred
  unchanged, would move 83.96 to roughly 55 — a large step and a real contribution to a budget several
  techniques must close together, but not parity on its own. **That 55 is an extrapolation across a
  different corpus and configuration and has NOT been measured here.**
- The GGUF 4-bit variants are nearly the same size on this model — Q4_0 489 MiB, Q4_K_S 492 MiB,
  Q4_K_M 516 MiB — because at 0.8B the embedding and output head dominate the file and are kept at higher
  precision in all of them. So "Q4_K_M is a generous 5.50-bpw yardstick" is **weaker than it sounds**:
  there is no much-cheaper GGUF 4-bit to compare against here.

### The structural asymmetry, restated

Q4_K is **weight-only**: it dequantises to fp16/fp32 and runs against full-precision activations,
effectively W4A16, carrying no activation-error term. W4A4 pays both halves, which
[Exp-2026-08-23](Exp-2026-08-23-W4A4-PPL-Journey) measured at parity (A/W = 0.97) and adding in quadrature.
Parity with GGUF 4-bit therefore means matching a format that pays one of the two costs we pay.

---

## 3. The number that does not fit

| source | model | W4A4 | int8 | ratio |
|---|---|---|---|---|
| [Exp-2026-08-23](Exp-2026-08-23-W4A4-PPL-Journey) | (that page's model) | 17.332 (clipped) | 12.350 | **1.40×** |
| **here** | qwen3.5-0.8b-bf16 | 83.96 | 22.92 | **3.66×** |

The W4A4 penalty on this model is **2.6× larger** than previously recorded. Candidate explanations, none
tested:

1. **The model is a Gated DeltaNet, not a plain transformer.** `ORK_OP_STATS` shows `GATED_DELTA_NET` ×108
   and `SSM_CONV` ×342 in the graph. Linear-attention state may be far more quantisation-sensitive than
   softmax attention, and none of the W4A4 quality work was developed or validated on a GDN model.
2. **Per-channel vs grouped scales.** `ORK_I4_GROUP` defaults to 0 (per-row). An older note records
   per-channel int4 at PPL ~104, close to what is seen here — but Exp-2026-08-23 *rejected* per-group
   scales as a poor trade (−1.26% PPL for +5.7% size), which argues the grouping axis is not worth 60
   points of PPL. These two records disagree and a probe re-run should settle it.
3. **Short windows with KV cleared** inflate all arms, but that cannot explain a *ratio* difference.

Until this is resolved, **do not generalise 83.96 to W4A4 as a technique** — it may be a property of this
model family.

---

## 4. Method errors made here (recorded, because they each looked like a result)

Two confident conclusions were stated during this session and both were artifacts of the instrument, not
findings. Both are the same failure the wiki already records for `dmesg "soft reset"`: trusting a readout
without checking what it measures.

1. **"The NPU executed zero jobs."** `/sys/kernel/debug/rknpu/counters` reported `commit 0 / irq 0 /
   done 0` through a whole run. The counters are **gated and default to OFF after a reboot** — the file
   says so in its own body (`gated counters: off`, `(write "on" to start counting these)`). They had read
   228007 earlier only because a previous session had enabled them. **Write `on` to the counters file
   after every reboot before trusting a zero.**
2. **"supports_op claims 1358 matmuls but zero handlers run."** The `[ORK ROUTE-STATS]` table looked empty.
   The grep pattern matched the table's *header* line but not its data rows, which were present the whole
   time (`chain_i4` ×96, `mul_mat_i8` ×204). There was no routing bug.

A third, procedural: the first W4A4 arm coupled the pack build to the measurement under one `timeout`, so
a slow build consumed the window and the run produced no number at all in 45 minutes. **Build the pack as
its own step, then measure against the finished pack.** The W4A4 pack for this model is 102 weights /
1027.4 MiB and takes ~5 minutes of pure CPU (pack building is CPU-only by design — `ork_i4_w_dump_cpu`;
0% NPU during a build is expected and is not evidence of a CPU fallback).

---

## 5. GPTQ does not engage on this model — it registers ZERO weights

Attempted, not measured. `ORK_GPTQ=1 ORK_QUANT=4 ork_bench …`:

```
[ork_bench] ORK_GPTQ two-phase: calibration batches of M=512, count derived from the largest weight K
[ork_bench] ORK_GPTQ: largest K=0 -> 0.00 GiB/layer of Hessian; 12 GiB budget -> window = 24 layer(s)
[ORK GPTQ] calibration window = layers [0,24)
[ork_bench] ORK_GPTQ: window 0 registered no weights — skipping
```

Phase 1 registers only **native-W4A4** weights (the branch that calls `ork_i4_mm_pack` /
`ork_i4_mm_pack_grouped` and defers persistence to `gptq_finalize`). After the discovery decode
`ggml_backend_ork_gptq_max_k()` returns **0**, so the window registers nothing, finalize has nothing to
quantise, and the run completes having written a **plain RTN int4 pack**.

**This is the dangerous part: it exits 0 and writes a valid pack.** A GPTQ run on this model is
byte-indistinguishable from a non-GPTQ run, so any PPL attributed to "GPTQ" here would actually be RTN.
The only signal is that one skipped line in the log.

### It is NOT model-specific — tested, and the first hypothesis was wrong

The obvious suspect was the model family (Gated DeltaNet, fingerprint `n_ff=0`, `GATED_DELTA_NET` and
`SSM_CONV` in the graph instead of a conventional FFN). **That was tested and refuted.** The same probe on
`qwen3-0.6b-f16`, a plain dense Qwen3 transformer:

```
[ork_bench] ORK_GPTQ: largest K=0 -> 0.00 GiB/layer of Hessian; 12 GiB budget -> window = 28 layer(s)
[ork_bench] ORK_GPTQ: window 0 registered no weights — skipping
[ORK RECIPE] model fingerprint: n_layer=28 n_embd=1024 n_ff=0 attn_kv=1024 soc=rk3588
```

Identical: zero weights registered, and `n_ff=0` reported for a model that certainly has an FFN. So
**GPTQ registration is broken generally in this build**, not on one architecture.

Nor is it that packing fails — packing works and takes the int4 tier:

```
[ORK PERSIST] SUCCESS: orkpack written (102 weights, 1027.4 MiB)
[ORK PERSIST] ... is an int4 pack — selecting the int4 tier (no ORK_QUANT needed)
```

So weights pack as int4 through a path that is **not** the native-W4A4 branch carrying the phase-1
registration hook (the branch that calls `ork_i4_mm_pack` / `ork_i4_mm_pack_grouped` and defers
persistence to `gptq_finalize`). The likely split is the **i4a8 tier** — int4 storage inflated to int8 —
versus **native W4A4** (`DT_I4`), with only the latter hooked. Unconfirmed.

**Consequence for the stacking plan:** the GPTQ rung is blocked on *every* model until registration is
understood; moving to a plain transformer does not route around it. The non-GPTQ rungs (rotation,
activation clipping, grouping, mixed-precision promotion) are unaffected and can be laddered now.

---

## 6. Open / next

- **Grouped int4** (`ORK_I4_GROUP=G`) against the 24.66 target — settles the contradiction in §3(2).
- **GPTQ arm** (`ORK_GPTQ=1` + calibration + `gptq_finalize`) against the same target. Worth running as a
  *stacking* contribution; the ~55 figure above is extrapolated and must be replaced with a measurement.
- **bf16 floor on this screen.** Not yet measured, and without it none of the above can be expressed as a
  ratio to full precision. Published Q4_K_M behaviour is ~+0.18 PPL over f16 (Llama-3-8B), so the floor
  should sit just under 24.66 if the harness is sound — a cheap validity check that has not been run.
- **Is the GDN model representative?** Repeat the int8/W4A4 ratio on a plain transformer of similar size.

**Code:** `tools/re/ork_ppl.cpp` (harness) · `ggml-ork.cpp` `ork_supports_op_inner` / `ork_route_stat`
(`ORK_OP_STATS=1`) · `ORK_QUANT=4`, `ORK_I4_GROUP`, `ORK_I4_NOCLIP`, `ORK_I4_NOROT`, `ORK_OFF=1`
(CPU baseline — `supports_op` returns false unconditionally).
