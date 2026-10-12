# Exp-2026-10-12 — the 4-bit tier trade, and why mixed-precision packs cost 18×

**Board:** RK3588 `10.3.0.236`, kernel `6.1.115-vendor-rk35xx-fence`, governors verified inside every
run (DDR 2112 MHz / A76 2400 MHz, both `performance`), NPU guard held, 0 faults.
**Stack:** `llama.cpp-rockchip` `diverged-history` @ `35e76dbd0` + local P0.1/P0.2, ork-driver 1.0.168.
**Model:** `Qwen3-1.7B-BF16.gguf` for every arm. `ork_bench … 128 8 128`, 2 reps, arms interleaved.
**Quality:** `ork_ppl`, 8 × 512-token windows, 4088 scored tokens, `ubatch=512`, real wikitext.
**Calibration is DISJOINT from evaluation:** GPTQ calibrated on `wiki_sub.txt` bytes 20000-60000,
evaluated on bytes 0-20000. Every arm uses the same split.

## Result — four packs, one model, one baseline

| pack | entry dtypes (census, not inferred) | resident | prefill tok/s | **PPL** | ACT_RESETs |
|---|---|---|---|---|---|
| **i4a8** `DT_I4` — today's 27B tier | `I4 × 196` | 2.24 GiB | **169.46** | 34.2987 | **1** |
| native, rotation only | `I4_NATIVE × 196` | 1.28 GiB | 46.84 | 50.7311 | **1** |
| arm **T** (+SmoothQuant +GPTQ +promotion) | `I4_NATIVE × 140` + `I8_ROT × 56` | 1.76 GiB | **9.08** | 26.3637 | **221** |
| arm T, `PROMOTE=i8` | `I4_NATIVE × 140` + `I8 × 56` | 1.82 GiB | **9.10** | **25.7810** | — |

Two findings, and they are independent.

## 1. The quality ladder works

Arm T is **1.30× better PPL than i4a8** (26.36 vs 34.30) and **1.92× better than rotation-only native**
(50.73). Plain-`DT_I8` promotion is marginally better again at **25.78** — a 2.3% edge over `I8_ROT`,
which is right at this project's ~2% screen, so call it a tie that leans the way
[AGENTS.md predicts](Benchmark-Standards-and-Methodology) ("rotation may help int4 and HURT int8").

The promotions genuinely ran, verified by census rather than by size: **56 `I8_ROT`/`I8` entries =
`attn_v` + `ffn_down` × 28 layers**, with weight blobs 0.657 → 0.848 GiB ≈ **5.16 bpw**.

So native 4-bit, built with the landed ladder, is not merely "acceptable" — it **beats** the i4a8
storage tier the 27B currently ships.

## 2. Mixed-precision packs pay ~105 ms per weight in mode resets

**And this is the finding that matters, because it was initially mis-attributed.**

The first reading of arm T's profile — `run 25033 ms, 64852 µs/matmul` — was divided by the invocation
count and read as *"the `DT_I8_ROT` tier is ~11× slower per matmul"*. **That was an inference from an
average and it was wrong.** Two experiments killed it:

- **`ORK_I4_PROMOTE=i8`** changes the 56 promoted entries from `DT_I8_ROT` to plain `DT_I8`, leaving the
  rotated path entirely. Prefill: **9.10 / 9.11** against arm T's **9.08 / 9.08**. No change. If the
  rotated int8 tier were the cost, this would have fixed it.
- **`ORK_DEBUG_RESET=1`** names the caller, and settles it outright:

| pack | ACT_RESETs | transitions |
|---|---|---|
| i4a8 (homogeneous) | **1** | `profile=2 from=-1 to=3` (cold entry only) |
| native (homogeneous) | **1** | `profile=8 from=-1 to=4` (cold entry only) |
| **arm T (mixed)** | **221** | **110 × `profile=8 from=3 to=4`** + **110 × `profile=2 from=4 to=3`** |

110 is the promoted-weight invocation count. Every promoted weight drags the datapath
`I8_CHAIN → I4_CHAIN` and back, once each way.

The arithmetic closes against a price this repo already measured. `src/npu/core/mode.c:148` records
*"MEASURED 2026-08-24 on the 27B mixed-tier run: mean 105 ms per ACT_RESET, 160 of them = 16.8 s of a
161.6 s scored run"*. Here: **220 × 105 ms = 23.1 s**, against a measured run time of **25.0 s** — within
8%, with the residual being the induced cold re-warms the comment says land later in the run path.

**So the cost is the transition, not the tier.** A homogeneous pack of *either* precision pays one
reset for the whole forward; a mixed pack pays two per promoted weight.

### Why `ORK_MIXED_NOTHRASH=1` did not help

It was delivered correctly (`sudo env ORK_MIXED_NOTHRASH=1 …`, not a bare prefix — `sudo` strips
`ORK_*`) and measured 9.07 tok/s, unchanged. The reason is now visible in the caller field: that knob's
keep-warm predicate governs `XP_MC_MM`, and the rows actually firing here are **profiles 8 and 2** on
the `I8_CHAIN ↔ I4_CHAIN` transition. Different rows, untouched by the knob.

That makes this a **`XSPEC[]` Phase-2 question** of the kind
[AGENTS.md](https://github.com/oRKLLM/ork-driver/blob/main/AGENTS.md) describes — one row per direction,
each a literal `RC_*` reset condition — rather than an intrinsic property of mixed precision.

## 2b. ✅ REVALIDATED ON TODAY'S KERNEL — the reset is **no longer** load-bearing

**This supersedes §3's retraction as a statement about the present.** §3 remains correct about what
`fc06bc6` measured in August and about why my 1.7B probe proved nothing. The question *"is the reset
needed on the kernel we run today?"* is separate, and is answerable without reference to August.

Built a **hazard-fidelity pack** rather than reusing the August artifact (which is pre-v7 and would be
regenerated — see the locking note below): Qwen3.6-27B Q8 source, native W4A4, `ORK_I4_PROMOTE=i4a8`,
scattered `attn_output,ffn_down`, **no GPTQ / no SmoothQuant** (a coherence test, not a ladder arm —
its PPL is not a quality number). Census: **`DT_I4 × 80` + `DT_I4_NATIVE × 320`**, i.e. the 80 promoted
ride the int8 datapath while the rest are int4 — exactly what `42cc655` describes.

**All three controls hold**, which is what distinguishes this from the §3 attempt:

| control | result | |
|---|---|---|
| 1. baseline coherent | **PPL 10.6407** (NLL 2.364690) | vs August's 10.4421 — 1.9% apart on a *freshly built* pack |
| 2. **hazard exercised** | **320 resets = 160 each way over 2 windows → 80 each way per forward** | matches `42cc655`'s `80 × XP_CHAIN_NT` + `80 × XP_I4CHAIN` exactly |
| 3. `NOCLEAR` coherent | **10.6407**, identical, same 320 resets | the knobs still behave |

**The answer:**

| | August (`fc06bc6`) | today (`6.1.115-vendor-rk35xx-fence`) |
|---|---|---|
| baseline | 10.4421 | **10.6407** |
| `ORK_XSPEC_NORESET=1` | **3,442,988.92** (garbage) | **10.6407** (bit-identical, NLL to six digits) |

**On the current kernel the `I4_CHAIN↔I8_CHAIN` ACT_RESET is pure overhead.** The suppressed arm also ran
faster (190.1 s vs 227.9 s wall).

**Two findings, kept apart.** *Is it needed now?* — answered, fully, by the table above. *Did the kernel
rework cause the change?* — **not establishable**: neither `fc06bc6` nor `42cc655` records a `uname -r`
(grepped both), and that window sits inside active kernel work and an unresolved wedge investigation. We
do not know what we are comparing against, so no causal claim is made.

Scope: 2 windows (enough to separate 10.64 from 3.4M by ~300,000×, but a small sample for subtle
corruption — the bit-identical NLL across all three arms is the stronger evidence); one fresh pack, not
the August artifact.

⚠ **The August artifacts are pre-v7 and were unprotected.** `q27_ra8` and `q27_g512` carry 32-byte
footers that this build reads as `version=2` with a garbage `n_entries`, so it would declare them stale
and **regenerate over them**. Both are now `.lock`ed (the lock is checked *before* the footer is parsed,
which is exactly the population that needs it) and `q27_ra8` is copied to `~/ork-archive/`.

**Incidental, and it dissolves the 1.4% budget gap:** this correctly-built pack is **14.22 GiB resident**
(14.69 with Bf) against the old pack's 22.656 — because 320 of 400 weights stay int4 nibbles instead of
inflating to int8. Comfortably inside the 22.35 GiB budget. The convert itself logged
`tracked wcache: 22.66 GiB over 400 weights vs budget 22.35 GiB`, reproducing the original figure exactly.

## 3. ⚠ RETRACTED — the reset IS load-bearing. This probe did not exercise the hazard.

**Read this correction before the numbers below.** The suppressed-reset run was clean, and that is the
*expected non-result* at this configuration — not evidence the reset is removable.

`ORK_XSPEC_NORESET` was added by **`fc06bc6`** (2026-08-24), which had already run this experiment on
the **real 27B mixed-tier workload**:

```
baseline               PPL      10.4421      160 resets
ORK_XSPEC_NORESET=1    PPL 3442988.92          0 resets   <- garbage
ORK_XSPEC_NOCLEAR=1    PPL      10.4421      160 resets   <- fine
```

> *"So the ACT_RESET is required across I4_CHAIN<->I8_CHAIN; the clears are not."*

**`42cc655`** measured the complement the same morning — widening `ORK_INT_DT` to keep warm across 4→3
took PPL 10.4421 → **5,029,965.1161** — concluding *"The I4_CHAIN->I8_CHAIN ACT_RESET is load-bearing;
the datapath cannot cross that boundary warm."*

**Why the run below came out clean.** `fc06bc6` states its own positive control *"stays COHERENT at
K=512/1024, M=1, plain packs, single domain, so the probe is not exercising the hazard"*, and that
closing the gap *"needs closer fidelity to the 27B config (large K, M=64, **DT_I4_ROT_A8** packs,
multi-domain)."* Arm T on the 1.7B is K=2048, single domain, `DT_I8_ROT` — it misses the known-hazard
configuration in several dimensions at once, so a coherent result there says nothing.

**The lesson that commit exists to teach:** `ORK_XSPEC_NORESET` must never be trusted without a
**positive control that demonstrably corrupts in the same configuration**. A clean NORESET run at small
K / single domain is the expected non-result; reading it as "the reset is removable" is precisely the
misreading `fc06bc6` added its control to prevent. This page made that mistake and is correcting it.

**What the numbers below DO establish: a ceiling.** They price what mixed-tier prefill would cost if
the transition were *avoided* — which is the real lever, and the direction `42cc655` names: *"The way to
cut this churn is to avoid the transition (the uniform G=512 pack takes the same model from 160 resets
to 2), not to widen the macro."* Promoting **contiguous whole layers** instead of a tensor type
scattered across every layer would cross the boundary twice per forward instead of ~110 times, with
every reset intact.

### The measurement — valid as a ceiling, NOT as a correctness result

`ORK_XSPEC_NORESET=1` suppresses **only** the `ACT_RESET`, leaving the warm/size clears and `last_dt`
intact (`mode.c:146`). That separation matters: `mode.c:54-57` records that an earlier 27B corruption
came from a `kw=1` which turned off reset **and** clears together, so which half was load-bearing had
never been established. This probe establishes it.

| arm T, mixed pack | prefill | NPU run | PPL | NLL |
|---|---|---|---|---|
| resets ON (default) | 9.01 / 9.03 → **9.02** | 25033 ms | 26.3637 | 3.271989 |
| **resets suppressed** | 56.86 / 54.41 → **55.64** | **1810 ms** | **26.3637** | **3.271989** |

- **6.17× faster**, interleaved arms, 2 reps each.
- **Output is bit-identical** — same PPL to four decimals, same mean NLL to six, and every intermediate
  window matched (2: 25.2915, 3: 25.7440, 5: 23.3881, 6: 24.2838). The generated text matched too.
- Run-time delta **25033 − 1810 = 23223 ms** against the 220 × 105 ms = **23100 ms** predicted from
  `mode.c:148`'s measured price. **Within 0.5%.**
- With resets gone the profile inverts to the normal shape: quant dominates (2249 ms, 54%), run 44%.
- The transitions are still *logged* 221 times in the suppressed arm — the log line precedes the
  suppression — so the mode changes still happen; only the device reset is skipped.

**55.64 tok/s also exceeds the 46.84 homogeneous-native ceiling**, which makes sense: the 56 promoted
weights run on the faster int8 kernel once they stop paying 105 ms each to get there.

## 4. ✅ The fix is ARRANGEMENT, not policy — 221 → 4 resets, 5.57×, nothing changed

`42cc655` prescribed it: *"The way to cut this churn is to avoid the transition … not to widen the
macro."* Measured here at **matched budget** — arm T promotes 56 of 196 weights, and 56 is exactly
8 whole layers × 7 matmuls, so the two arms promote the same count, the same bytes and the same bpw,
differing **only in where the promoted weights sit**:

| arrangement (56 promoted both) | ACT_RESETs | prefill | resident |
|---|---|---|---|
| **scatter** — `attn_v`,`ffn_down` across all 28 layers (arm T's set) | **221** | 9.14 / 9.10 → **9.12** | 1.230 GiB |
| **contiguous** — every matmul in layers 20-27 | **4** | 51.17 / 50.48 → **50.83** | 1.219 GiB |

**5.57×, with every reset intact and no `XSPEC` row touched.** The reset breakdown shows exactly why:
scatter pays `110 × profile=2 (4→3)` + `110 × profile=8 (3→4)`; contiguous pays `2 ×` and `1 ×` plus
the one cold entry. The forward crosses the precision boundary twice instead of 110 times.

This reaches ~91% of the 55.64 tok/s ceiling that the (invalid) suppressed-reset run priced, which is
the expected result once the transition count is the only thing left to pay for.

⚠ **These are SPEED arms only** — built without GPTQ or SmoothQuant, so their perplexity is not
comparable to arm T's and is not quoted. **The open question is quality:** contiguous whole-layer
promotion is a *different selection* from the Q4_K_M structural prior (`attn_v` + `ffn_down`), which
this project measured to beat qerr ranking by 3.8% at matched bits. Spending the same bits on whole
layers may cost accuracy. That needs a GPTQ arm and a PPL run to answer.

## 5. Scatter vs contiguous with the reset toll removed — scatter wins 1.92×, and the ordering FLIPS

§4 measured arrangement with the reset toll in place. With `ORK_XSPEC_NORESET=1` applied to **both**
arms (interleaved, order swapped, 2 reps, governors verified in-run):

| arm, `NORESET` | prefill | PPL | NLL | resident (census) |
|---|---|---|---|---|
| **scatter** (`attn_v`,`ffn_down`) | 56.71 / 55.45 → **56.08** | 26.3637 | 3.271989 | 1.230 GiB |
| **contiguous** (layers 20-27) | 29.35 / 29.05 → **29.20** | 26.1432 | 3.263590 | 1.219 GiB |

Quality is a tie (0.84%, inside the 2% screen) and resident is a tie (0.9%). **Scatter wins 1.92×.**
Both arms reproduced their resets-on baselines **bit-identically** (PPL to four decimals, NLL to six),
which is what makes the timings trustworthy — contiguous had never been run under `NORESET` before.

**So the ordering depends entirely on whether the reset is paid:**

| | scatter | contiguous | winner |
|---|---|---|---|
| resets **ON** | 9.00 | 26.60 | **contiguous, 2.96×** |
| resets **OFF** | **56.08** | 29.20 | **scatter, 1.92×** |

Opposite recommendations. **The arrangement question cannot be answered before the reset question.**

### Why contiguous is still slower — it is WHICH weights, not how many transitions

With the toll removed from both, transition count cannot explain a 1.92×. The cause is the measured
`orki_i4_hcap` table (`src/npu/i4/chain.c:94`):

```
K=2048 -> H = 8          K=6144 -> H = 3
```

`H` is rows-per-batched-int4-submit, and per the weight-DMA amortization principle the per-submit cost
is dominated by re-streaming the weight and is **independent of row count** — so `H` *is* the
amortization, and K=6144 is **2.67× worse**.

`ffn_down` is K=6144, the **largest-K tensor in the model**. Scatter promotes all 28 of them off the
int4 path; contiguous (layers 20-27) leaves 20 of them on it. That is the 1.92×.

(First guess was `Wb = (131072/K) & ~63`. **Wrong** — it clamps to 64 at both K values. Recorded so the
discarded hypothesis does not get re-derived.)

### This retires arrangement, and makes the structural prior non-arbitrary

**Contiguous promotion is strictly dominated**: tied quality, tied resident, 1.92× slower, and
**2.3× the build time** (GPTQ 54.4 vs 23.7 min — the K³ term on those same K=6144 weights).

And one fact now explains three observations that had been treated as unrelated:

| axis | effect | cause |
|---|---|---|
| runtime | 1.92× | K=6144 weights on the int4 path at H=3 |
| GPTQ build | 2.3× | K³ term on the same weights |
| quality | structural prior beats qerr ranking by 3.8% | the same weights are the sensitive ones |

**`attn_v`+`ffn_down` is not a heuristic.** `ffn_down` is the largest-K tensor, and promoting it off
the int4 tier is right on all three axes simultaneously.

### A counter-reading worth keeping

The `XSPEC-reset` counts under `NORESET` are still **221** (scatter) and **4** (contiguous), not ~0.
That is expected and not a knob failure: `mode.c:143` logs the transition, `:146` suppresses the reset
*after*. The counter measures transitions-that-would-reset. Evidence the knob worked is the timing and
the unchanged output.

## 6. What the ladder actually costs: GPTQ is free, **SmoothQuant is strictly dominated** (on this model)

2-factor isolation, all **scatter** (`attn_v`,`ffn_down`), all under `ORK_XSPEC_NORESET=1` so nothing
hides behind the reset toll. All three packs have **identical census and resident** (`I4_NATIVE × 140`
+ `I8_ROT × 56`, 1.230 GiB), so any difference is purely runtime. Interleaved, order swapped, 2 reps.

| arm | prefill | **PPL** | NLL |
|---|---|---|---|
| **C** — neither | 59.32 / 59.55 → **59.44** | 28.4573 | 3.348405 |
| **B** — GPTQ only | 58.52 / 59.69 → **59.11** | **25.4084** | 3.235081 |
| **A** — GPTQ + SmoothQuant | 54.96 / 54.94 → **54.95** | 26.3637 | 3.271989 |

**GPTQ is free and worth 12.0%.** C→B is 28.4573 → 25.4084 in PPL for **0.6% prefill — a tie**. This also
settles the alternative that could not be excluded from arithmetic: a GPTQ-altered weight does **not**
measurably change the doorbell-miss rate. GPTQ has no runtime footprint, as its pack-time-only nature
predicts.

**SmoothQuant costs 7.0% prefill AND 3.8% PPL.** B→A is 59.11 → 54.95 and 25.4084 → 26.3637. Both
deltas are outside the 2% screen. On this model it is **worse on both axes at once** — strictly
dominated, and it should not be an unconditional default.

⚠ **Model-dependent, not a refutation of the recorded result.** AGENTS.md records SmoothQuant as the
first technique that *stacks* with GPTQ (57.49 → 52.65) — measured on **qwen3.5-0.8B**. This is
Qwen3-1.7B with a different promoted set. Both can be true; what it rules out is shipping SmoothQuant
on by default without a per-model check.

**Best configuration measured: B — scatter + GPTQ, no SmoothQuant, resets off: 59.11 tok/s at PPL
25.4084.** Better quality *and* faster than the full ladder.

### Correction to an earlier inference on this page

§4 reported the ladder costing ~1.9× prefill, inferred from the **contiguous** pair (no-ladder 50.83 vs
full-ladder 26.60). **That does not transfer to scatter**, where the measured cost is **7%**. The
earlier figure came from two contiguous packs and was read as a property of the ladder rather than of
that arrangement. A plausible reason — unverified — is the same `H` story as §5: contiguous keeps 20
K=6144 weights on the int4 path, where SmoothQuant's per-element divide is 3× the work it is at K=2048.
Stated as a hypothesis, not a result.

### Do NOT edit the `XSPEC` row
An earlier revision of this page proposed giving `XP_I4CHAIN` (profile 8, `{ KWP_NONE, RC_ALWAYS }`) a
keep-warm predicate, on the strength of the clean run above. **That proposal is withdrawn.** `42cc655`
already tried the equivalent — widening `ORK_INT_DT` so `KWP_MC` keeps warm across 4→3 — and measured
PPL **5,029,965**. `RC_ALWAYS` on that row is not unexamined conservatism; it is the conclusion of a
measurement, and the absence of a keep-warm predicate is deliberate.

**The lever is transition COUNT, not the reset.** Same ceiling, every reset intact, correctness
untouched.

## Why this is bigger than one arm

- **Every promotion scheme is mixed by construction.** The ladder's promoted arms are all affected
  together. Their *quality* numbers stand; their *shippability* is what is in question.
- **MoE packs are mixed by design** (int4 experts, int8 attn/dense) and may have been paying this
  silently.

## Corrections this experiment forced

- **The "~54×" native-W4A4 prefill claim in the source was stale by ~15×.** Measured 3.62× (169.46 →
  46.84), and its stated cause — "single-row / no-M-amortization" — was also wrong: the path batches and
  chains (281.7 programs/ioctl, 1157 of 1158 submits chained). `ORK_I4_BCHAIN` is no longer a knob; it is
  the default for M≥2. Corrected in `ggml-ork.cpp`.
- **Native W4A4 buys nothing at decode.** All arms measured 1.02 tok/s, because dense `M==1` is declined
  by `supports_op` and decode never reaches the NPU. The doc's "decode/streaming regimes where int4's
  bandwidth wins" do not exist on this stack.
- **`ORK_GPTQ_CLIP_MIN=0.531` should not be set.** The live default is `0.10` with a self-tuning grid
  (`src/ork_gptq.c:127`); passing 0.531 would *raise* the floor and regress the result.
- **GPTQ already skips the int8 tier.** Both builds logged `finalize: 140 weights` against 196 entries
  with 56 promoted — 140 = 196 − 56 exactly. There is no wasted GPTQ on promoted weights to reclaim.

## Build cost, measured

GPTQ finalize **23.7 min** of a **28.5 min** total build on the 1.7B (140 weights, chunked 8-wide over 8
cores, 172 MiB Hessian/weight at K=2048). Extrapolating to a 27B by the dominant O(K³) term (K 2048 →
5120) and weight count (140 → 400) gives **~18 hours** and ~1 GiB Hessian per weight — **an
extrapolation, not a measurement**, and the largest open risk to making GPTQ a default.

## ⚠ Latent surprise: stub vs full GGUF changes which engine runs decode

`ggml-ork.cpp:11393` returns `true` early — ahead of the N-cap, the `sbits < 5.0` gate **and** the
`M >= min_m` decode decline — whenever the source is a **stub** and the tensor is in the pack index:

```c
if ((g_ork_ctx->source_is_stub || cpudec) && g_ork_ctx->persist_idx.count(op->src[0]->name))
    return true;
```

So the *same pack* benchmarked against a stub and against a full GGUF routes decode to different
engines. Anyone comparing those two configurations will get different answers for reasons that have
nothing to do with what they were measuring. (It is also what makes packing the LM head work: under a
stub it runs on the NPU at decode, and it cannot fall back to a file hole, because the early-accept
fires precisely when the source is a stub.)

## 7. The 3.50× native-W4A4 run gap is PROGRAM COUNT, not submit count — and `Wb` dominates `H`

Section 6 left the native-vs-i4a8 run gap attributed to "the int4 datapath" without decomposing it.
The working hypothesis going in was that native int4 issues ~16× more **weight streams**, because
`orki_i4_hcap(K)` caps rows-per-batched-submit at H=8 (K=2048) and H=3 (K=6144) where int8 amortizes
far more rows per weight load. That hypothesis is **half right, and the missing half carries the
larger coefficient.**

**Board** 10.3.0.236 · kernel `6.1.115-vendor-rk35xx-fencefix` · governors verified · re-baselined

| | prefill t/s | µs/matmul | ioctls | programs | programs/matmul |
|---|---|---|---|---|---|
| i4a8 (`DT_I4`, int8 datapath) | 171.92 / 171.78 | 1653 | **1155** | 1,946 | 5.04 |
| native W4A4 (`DT_I4_NATIVE`) | 47.89 | 5790 | **1155** | **325,696** | 844 |

**Submit counts are identical.** Native int4 does not issue more ioctls — it packs **167× more
chained programs into the same ones**. The run gap on this kernel is **3.50×** (§6's 3.62× was a
different kernel; they are not comparable).

### The geometry model

```
programs = Σ over weights of  ceil(M/H(K)) × ceil(N/Wb(K))
```

Computed over the model's per-shape census this predicts **329,910** against the measured
**325,696** — agreement to **1.3%**, so the program count is fully explained by tiling geometry with
nothing left for a hidden per-call effect.

Decomposing the ~855× per-weight inflation:

| factor | contribution |
|---|---|
| **`Wb` — N-tiling at 64 columns** | **×43.1** |
| `H` — M-grouping (`orki_i4_hcap`) | ×18.7 |

So `H` is a real mechanism — a fixed-N control measured 512 vs 1376 programs, **2.69×**, against the
predicted H ratio 8/3 = 2.67× — but it is the **smaller** term. The original hypothesis omitted the
N-tiling dimension entirely, which is exactly why its arithmetic would not close (~8× predicted
against 3.16× observed).

**Why 855× more programs costs only 3.50× of wall:** per-program cost is **48× lower** on int4 —
**6.9 µs against int8's 328 µs**. Chaining absorbs most of the inflation. This is consistent with
the regime-dependent per-task cost recorded in [[NPU-Quirks]]: a task's DMA hides under a
neighbour's compute.

### `Wb` is pinned at 64 for every production K

```
K=1024 → 131072/1024 = 128, &~63 = 128
K=2048 → 64,  &~63 = 64
K=4096 → 32,  &~63 = 0 → clamped to 64
K=6144 → 21,  &~63 = 0 → clamped to 64
```

For every **K ≥ 2048** `Wb` is 64 and cannot widen. That constant is the ×43 term and the better
optimization target.

Note that at K=6144 a 64-column tile is `64 × 6144 × 0.5 B = 192 KB` — **3× the 64 KB the formula is
documented to contain.** The clamp already violates its own stated bank-containment invariant at
large K and works anyway, which matches `OPS_REGISTRY`'s standing note that `Wb` is a modelling gap
(`Wb=256` fails at M=8 and works at M=64, yet the documented law has no M term).

### Rotation does not change geometry — closed by measurement

`ORK_I4_NOROT=1` on the native pack gives **325,696 programs, 1157 chained, 1155 ioctls — identical**
to the rotated run. The Hadamard rotation was previously excluded from the run gap by a structural
argument; it is now excluded by measurement.

Worth recording: NOROT was **slower** (28.48 vs 47.89 tok/s) at *identical* geometry. That is
value-driven, not geometric — garbage values hit the in-band int16 doorbell sentinel `0x7fff` and
cost misses and retries (see [[NPU-Quirks]], the int4 doorbell seed being in-band for int16 output).
Its output is garbage by construction and its correctness is not reported.

### Derivations this opens — NOT yet measured

Flagged explicitly as arithmetic over the measured `hcap` table and the `Wb` expression, pending a
board run:

**(a) `H` and `Wb` compete for one 12-bank budget.** `0x1040 = ((12-n)<<4)|n` splits CBUF into `n`
DATA banks and `12-n` WEIGHT banks. `H` scales with the DATA side (`H_max = n×16384/K`, and the
`hcap` table matches `n = 1` exactly at K=1024/2048/4096); `Wb`'s `131072` constant is 65536 B =
**2 banks**, i.e. the weight side. Since `programs ∝ 1/(H·Wb) ∝ 1/(n(12-n))`, and `n(12-n)` is **11
at the current n=1 but 36 at n=6**, the shipped split sits near the *worst* point of that curve — a
balanced split would be up to **3.27×** better with no new capacity.

The obstacle: `chain.c` says **"DO NOT RAISE IT"**, citing a 2026-08-21 sweep where raising `Wb`
gave 1–2 **second** submits (the driver self-healing a straddled batch). The open question is
whether that sweep moved the **bank split** alongside `Wb`; if it raised `Wb` alone, its failure is
explained without refuting the capacity reading. Any retest needs **both** validity criteria —
bit-exactness *and* uninflated submit time — because a self-heal returns a *correct checksum* at
1–2 s, so checksum-only probing cannot distinguish valid from healed.

**(b) Transposing the matmul cannot help program count.** Computing `Cᵀ = Bᵀ·Aᵀ` swaps which
dimension is divided by `H` and which by `Wb`, and the product is invariant:

```
untransposed:  (M/H) × (N/Wb)  = M·N / (H·Wb)
transposed:    (N/H) × (M/Wb)  = M·N / (H·Wb)
```

At M=128, H=3, N=2048 the ceiling effects are 43×32 = 1376 vs 683×2 = 1366 — **0.7%**. The open part
is not the count but the **DMA asymmetry**: per program one operand streams as the "weight", and in
prefill that is the large `K×N` matrix while the activation is small. Whether a transposed
formulation could make the *small* matrix the streamed operand is unresolved.

**(c) K-slicing, not padding, is the lever on tile shape.** `N` is already forced to a multiple of 64,
so there is no `Wb` remainder to recover; `M`-padding to a multiple of `H` recovers ~0.8%. But both
`H` and `Wb` scale as `1/K`, so per-slice programs scale as `K²` while slice count scales as `1/K`,
making the total **linear in slice width**:

| slice `Ks` | H | Wb | slices | programs (M=128, N=2048, K=2048) |
|---|---|---|---|---|
| 2048 | 8 | 64 | 1 | 512 |
| 1024 | 16 | 128 | 2 | 256 |
| 512 | 32 | 256 | 4 | 128 |
| 256 | 64 | 512 | 8 | **64** |

8× fewer and *fatter* programs — a short-K tile fits more rows **and** more columns in the same bank.
The slicing machinery already exists (`pack.c` slices at 8192), so this may be a threshold change
rather than new code. The cost is host-side partial-sum accumulation, since CACC partial-sum
accumulation is architecturally absent on this part; the crossover is unestimated.

### Verdict

The gap is **not** "int4 issues more submits" and **not** `H` alone. The int4 datapath decomposes
each matmul into ~855× more chained programs — `Wb`=64 N-tiling at ×43 and `H` at ×19 — against a
48× lower per-program cost, netting 3.50×. **`Wb` is where the remaining headroom is**, and the
12-bank split is the mechanism that would move it.
