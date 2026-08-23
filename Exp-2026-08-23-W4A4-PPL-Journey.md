# Exp-2026-08-23 — W4A4 perplexity journey (LIVE DRAFT)

**Status: IN PROGRESS.** Kept as a running log because this investigation produced more retracted numbers
than final ones, and the retractions are the useful part — each one came from a measurement-harness defect
that looked exactly like a real result.

---

## 1. What actually shipped (measured, board, full 6132-token runs)

| lever | PPL | cost |
|---|---|---|
| W4A4 baseline (no clipping) | 22.817 | — |
| + activation MSE clipping | 18.053 | **-20.9%**, zero bytes |
| + weight MSE clipping | **17.332** | -3.3% more, zero bytes |
| int8 reference (same text) | 12.350 | 2x memory |

The two clips recover **45% of the int8->W4A4 NLL gap** and cost nothing in storage or compute.
Independently reproduced later by bisect on a 255-token screen: 37.04 (pre-clip) -> 24.53 (post-clip),
-33.8%. Direction and rough magnitude agree across two different samples and two binaries.

**Rejected with numbers:**
- fp32 GPTQ factorisations: +7.2% PPL for 1.5x pack speed. Gated OFF, measurement recorded in the gate.
- per-group int4 scales: -1.26% PPL for +5.7% pack size. Poor trade for a memory-motivated format.

---

## 2. The W/A decomposition (the finding that directed everything else)

`ORK_W4A4_DIAG` splits a weight's matmul error into its weight and activation halves. Measured on 14
weights: **mean A/W = 0.97** (range 0.75-1.19) — parity, not the activation dominance predicted. The two
are INDEPENDENT: they add in quadrature (predicted 0.2074 from the halves, measured 0.2066).

Consequence: neither half alone gets near int8, and improving one by X% moves the total by ~half that.
This is what killed per-group scales before they were built (weight-side only, capped at ~35%) and what
promoted activation clipping to first place.

**Later refinement:** the ranking that motivated "selective per-layer precision" came from this diagnostic
measured against RTN weights. The pack's own `qerr` metric (diag(H)-weighted, against FINAL GPTQ weights)
disagrees and shows the distribution is nearly FLAT — ranks 3-16 span 0.1980..0.1882, under 5%. Only two
`attn_output` weights stand out. **Selective per-layer precision has a weak premise on this model.**

---

## 3. Rotation is not optional, and the tier set is incoherent

Measured on the 255-token screen (all offline, same binary, paired):

| config | PPL | note |
|---|---|---|
| pure W4A4 (all rotated) | 15.901 | |
| mix a ROTATED higher-precision layer | 15.967 | **+0.41%** |
| mix an UNROTATED int8 layer | 16.348 | **+2.8%** |
| all int8 (all unrotated, consistent) | 12.029 | |

All-rotated is fine. All-unrotated is fine. **Mixing is worse than either.** The unrotated variant added
MORE precision and was 7x worse, so rotation — not precision — dominates. **Rotation accounts for ~85% of
the mixing penalty.**

Corroborated by the QuaRot literature, which inserts rotations in matched pairs across the residual stream
— though NOTE the mechanism does not transfer directly: ork-driver's rotation was verified **local** (every
activation site rotates a private copy, `memcpy` then FWHT; `src1` is never mutated), so there is no
unmatched rotation to explain it. **The mixing regression is still unexplained.**

Also measured: **rotated i4a8** (rotated int4 weights, int8 activations) has error equal to the WEIGHT-ONLY
error — 0.1578 vs W-only 0.1576, three decimals, every weight. int8 activations remove the activation half
entirely. Mean -28.6% vs W4A4 at zero storage cost.

**i4a8 caveat (why it is not a free win):** it inflates int4->int8 into IOVA, and under multi-domain
streaming that repeats per domain swap. Measured inflate throughput: **1.44 GB/s scalar, 21.8 GB/s NEON
(15.2x, bit-exact)** — a 0.4 GiB int4 model inflates in **59 ms** with NEON vs 898 ms scalar. Against a
512-token prefill (int8 2.84 s vs W4A4 4.79 s), int8+inflate = 2.90 s, still **1.65x faster than W4A4**
even re-inflating the whole model every forward. Affordable IF the inflate loop is NEON.

---

## 4. Infrastructure built along the way

- **orkpack v6**: the PACK decides each weight's route (DT_I4_NATIVE / DT_I4 / DT_I8), not a global env
  knob. Entry gains `qerr` — the diag(H)-weighted relative error measured at GPTQ finalize — so re-tiering
  is a pure function of the file (`ORK_PACK_RANK` prints it worst-first with the MiB each promotion costs).
- **v7 (IN PROGRESS)**: `DT_I8_ROT`, a rotated int8 tier, so promotion no longer leaves the rotated regime.
  **NOT WORKING YET** — GPTQ finalize re-packs unconditionally at int4 and ignores the width, so the pack
  comes out byte-identical to pure int4 and any PPL from it is meaningless.
- **Off-board pack builds**: 12.9 min -> 1.2 min (10.8x) on an M5 Max VM, validated equivalent (VM-built
  pack 17.021 vs board-built 17.332, full run). Enabled by an offline no-device context in ork-driver.
- **`ppl_screen.sh`**: two-tier PPL. ~40 s screen for iteration (tracked the full run to 0.16%), `--full`
  as the release gate. Now prints binary build time + backend hash on every run.
- **`ORK_MM_CHECK`** (one matmul vs an exact reference) and **`ORK_ACT_TRACE`** (residual-stream
  fingerprint per matmul, to localise divergence).

---

## 5. Retracted numbers, and what caused each

Recording these because every one looked like a real result at the time.

| retracted | cause |
|---|---|
| "per-group costs 1.18x runtime" | measured a hand-built proxy chain, not the shipped grouped path (real: 13.2x, later fixed to 26.6x) |
| "W4A4 regression 17.23 -> 24.53" | **`rsync -a` preserves mtimes** -> cmake skipped the rebuild -> measured a stale binary while believing the code had changed. Silent; the build prints success. |
| "offline path diverges from NPU by 8%" | same stale binary |
| "selective per-layer -0.86%" | same stale binary |
| "int8 pack path is broken (26.28)" | **VM disk 99% full** -> truncated pack (612.9 MiB claimed, 295 MiB written). The build reported `rc=3` and I scored it anyway. |
| "17.2268 is unattributable" | it was a v5 pack under v6 code: rejected as stale-format, repacked inline at M=1 |
| "rotated w8a8 = 18.04" | finalize ignores the new width; the pack was all-int4 |

**The pattern:** every wrong conclusion came from the measurement apparatus, not the model. Three fixes now
in place — `--no-t` on sync, provenance printed per run, and a disk check before trusting a pack.

---

## 5b. DT_I8_ROT: BUILT, NOT MEASURED (2026-08-23 late)

The rotated int8 tier is implemented end to end — dtype, v7 bump, width plumbing through weight quant,
activation quant, MAC selection, persist and load, and finalize taught to skip 8-bit weights (it was
re-packing them at int4 unconditionally, which is why the first "rotated w8a8" number was meaningless).

**Correctness of the WRITE is confirmed by arithmetic**: a 2-layer promoted pack is 163,446,928 bytes vs
the pure 161,349,776 = **+2,097,152 = exactly 2 x (2 MiB int8 - 1 MiB int4)**, with 2 DT_I8_ROT entries and
finalize reporting 100 quantized rather than 102.

**But it has no trustworthy PPL**, for two separate reasons found while trying to measure it:

1. `ork_i8_mm_load` has NO offline branch (only `ork_i4_mm_load` got one), so offline a DT_I8_ROT entry
   cannot be read; the run silently falls back to cold-quantising from source, and at scoring time the
   build-time promotion check does not apply — so it comes back as rotated INT4. The offline 18.0397 is
   therefore not measuring this tier.
2. **The board and the offline path disagree by 54% on the SAME pack** (v7 pure: 15.9011 offline vs
   24.5288 board, same tokens, pack confirmed read with "loaded 102 from disk"). Until that is resolved no
   cross-machine number means anything, and the offline path cannot be used to evaluate quality.

Note this divergence was seen much earlier, attributed to a stale binary, and dismissed. It is real.

**Also unresolved and now suspicious**: v7 pure scores 24.5288 on the board where the v6-era pure pack
scored 17.2268. Same tier, same text. Either the pack build changed under the recent edits or the board
path did.

## 5c. RESOLVED: the board was running RTN weights, not the pack's GPTQ weights

Byte-level dump of one matmul (`ORK_MM_DUMP`), same pack, same tokens, board vs offline:

| stage | board | offline | |
|---|---|---|---|
| ai row0 | 88eac885.. | 88eac885.. | IDENTICAL |
| as[0] | 0.363879263 | 0.363879263 | IDENTICAL |
| weight | 4009b73c.. | 6424d7ad.. | **DIFFER** |
| bscale | b5a77326.. | 6845bde2.. | **DIFFER** |

Activations, their scale, rotation and clipping all agree exactly. The WEIGHTS differ — and the scales
differ by a CONSTANT 1.28000 across every channel. **1.28 = 1/0.78125**, and 0.78125 is exactly the last
value of the GPTQ weight-clip grid (1.0 - 0.03125*7).

So the board's weights lack the GPTQ clip: it is silently re-quantising from SOURCE via the cold RTN path
while reporting `loaded 102 from disk`. Higher error (0.168 vs 0.111) and far worse PPL (24.53 vs 15.90)
follow directly.

**Consequences.** Board-measured W4A4 numbers in this configuration were RTN, not GPTQ. The offline path
was correct all along — the "offline diverges from the NPU" conclusion was backwards, and the VM screen is
the one that was telling the truth. Any board W4A4 figure taken while this was live needs re-checking
against whether its pack actually reached the matmul.

**Method note.** Five hypotheses (MAC precision, tiler, un-tiler, zero-copy import, activation cache) were
each eliminated by inference over several hours. One byte-level dump of the intermediates localised it in a
single run. Hash the stages first next time; a constant ratio in a scale array names the culprit
immediately, where a perplexity delta never can.

## 5d. CORRECTION to 5c, and the real resolution

**5c was wrong.** The board was NOT running RTN weights. The pack file on the board differed from the one
on the VM — same size, different sha256 — because a transfer reported success and was never verified. The
constant 1.28 scale ratio that looked like a smoking gun (1/0.78125 = the GPTQ clip grid) came from a
corrupted file, not from a missing clip.

After re-transferring WITH hash verification, every stage matches bit-for-bit:

| stage | board | VM |
|---|---|---|
| weight | 6424d7ad.. | 6424d7ad.. |
| ai row0 | 88eac885.. | 88eac885.. |
| as[0] | 0.363879263 | 0.363879263 |
| bscale | 6845bde2.. | 6845bde2.. |
| **ci (MAC out)** | **96051058..** | **96051058..** |
| d | f7832d8a.. | f7832d8a.. |
| rel err | 0.11117 | 0.11117 |

**The NPU int4 MAC and the offline CPU GEMM are BIT-EXACT with each other.** The offline path is a faithful
emulation — the original claim was right; the retraction was caused by the corrupted file. And the board's
recurring 17.2268 was always the correct number; 24.5288 was the bad pack.

`ORK_ACT_TRACE` on both, same pack: all 102 matmuls agree, first divergence 2e-7 (fp noise between
different CPU builds). model / pack / text sha256 all verified identical.

**Residual: 17.2268 (board) vs 15.9011 (offline), NLL 2.846 vs 2.766.** With every matmul bit-identical,
this must come from ops the trace does not cover — the board's backend can claim NON-matmul ops (norms,
SDP, softmax) and run them on the NPU at reduced precision, where the offline context has no device and
they fall back to fp32 CPU. Testable by comparing which ops each backend claims. NOT yet confirmed.

**Process failure worth naming.** Four separate conclusions in this session came from unverified inputs:
a stale binary (mtime), a truncated pack (full disk), and a corrupted pack (unverified transfer). Every one
looked like a real result and consumed hours. Inputs are now hashed before use; that check costs one
command and would have prevented all of them.

## 5f. RESOLVED — there is no bug: W4A4 is CHAOTICALLY SENSITIVE across machines

Final answer to the board-vs-offline 8.3% (17.2268 vs 15.9011), reached by dumping every stage of one
matmul on both machines, per ROW.

**The decisive observation was that row 0 is not enough.** Both the dense and the chain matmul are
bit-identical at row 0 — which is what made them look exonerated. Dumping later rows:

| row | dense (blk.0.attn_qkv) | chain (blk.3.attn_output) |
|---|---|---|
| 0 | identical | identical |
| 1 | **identical** | **DIFFER** |
| 7, 200 | - | DIFFER |

And at chain row 1 the difference is in the INPUTS, not the arithmetic:

    ai        board 56ce0b32..   VM 921e87c4..
    as[row]   board 0.0231712889 VM 0.0231734682     <- differ by ~1e-5

**The mechanism, end to end:**

1. ggml's CPU kernels differ slightly between an A76 build and an M5 build (feature-gated vec_dot
   selection). Measured with ORK_OFF=1, pure fp32, no ork at all: board 11.7845 vs VM 11.7783 — **0.05%**.
2. blk.0-2 are SSM layers; **blk.3 is the first full-attention block**, which is exactly where the first
   divergence appears (op #21, blk.3.attn_output). That is where the CPU-side attention difference enters
   the ork path.
3. **4-bit quantisation amplifies it.** A 1e-5 shift in a row's `mx` flips values sitting near a
   quantisation boundary, and with only 16 levels a flipped decision is a large relative change in that
   element. The activation hash changes wholesale.
4. It compounds with depth: 0.0086% at op #21 -> 7.0% at op #77 -> 8.3% in final PPL.

Pure CPU shows only 0.05% because there is no quantiser to amplify anything.

**NOTHING IS BROKEN.** Not the NPU MAC, the chain path, the loaders, the offline emulation, or the pack.
Two correct implementations disagree because the format is chaotically sensitive to its inputs.

### The rule this establishes

- **Cross-machine ABSOLUTE PPL is meaningless for a 4-bit model** — not merely unreliable. Two correct
  implementations will differ by several percent.
- **Same-machine A/B is exactly valid**, and is what every quality conclusion in this log rests on.
- **int8 is far less sensitive** (127 levels, boundary flips rare) — hence the 0.05% pure-CPU agreement.
- Corollary: a W4A4 perplexity number is only meaningful with its machine, binary and pack stated. Two
  W4A4 numbers from different hosts cannot be compared even when both are correct.

### Superseded

5c ("board runs RTN weights") — wrong, it was a corrupted pack transfer.
5e ("isolated to the NPU chain path") — the chain path is where it SURFACES, but the chain arithmetic is
correct; the inputs differ. Kept below for the elimination table, which is still accurate.

## 5e. The elimination table (how 5f was reached)

Board 17.2268 vs offline 15.9011 on a hash-verified identical pack, model and text. Elimination:

| candidate | result |
|---|---|
| dense mul_mat_i4_hadamard (102 ops) | **bit-identical** — weight/ai/as/bscale/ci/d all hash-equal |
| op ROUTING | **identical** — both claim MUL_MAT 1058/2161, both execute 102 hadamard + 48 chain |
| non-matmul ops on NPU (SDP/RMSNorm/softmax) | **refuted** — both DECLINE all of them (0 claimed), they run on CPU either way |
| ggml CPU kernels / microarchitecture | **refuted** — ORK_OFF=1 pure-CPU: board 11.7845 vs VM 11.7783, agree to 0.05% |
| ork_ppl thread count | **refuted** — VM identical at 4 and 16 threads |

What remains is the **48 CHAINED matmuls**, the only ork-executed path that was never instrumented (the
150-op trace that finally covered them shows the first real divergence at op #21, blk.3.attn_output — the
output projection of the first full-attention block — growing to 7.0% by op #77).

On the board those run the NPU hardware chain; offline they run orki_cpu_chain_i4's exact int32 GEMM. So
**the offline path's fidelity is PATH-DEPENDENT**: bit-exact for the dense MAC, optimistic for chained
matmuls. That is the correct summary of what the offline screen can and cannot be trusted for.

**Consequence for methodology:** offline A/B comparisons remain valid (both arms run the same paths on the
same machine); offline-vs-board ABSOLUTE comparison is not, until the chain path is either emulated
faithfully or excluded.

Useful by-product: **pure-CPU fp32 reference is 11.78** on this text/window — the true ceiling. int8 11.95,
W4A4 15.90 (offline) / 17.23 (board).

## 5g. DT_I8_ROT finished and measured — and the measurement cannot resolve it

The rotated int8 tier is complete: dtype (v7), width through weight quant / activation quant / MAC
selection / persist / load, and GPTQ finalize taught to skip 8-bit weights (it had been re-packing them at
int4, which made the first attempt meaningless). Write correctness confirmed by arithmetic: a 2-layer
promoted pack is +2,097,152 bytes = exactly 2 x (2 MiB int8 - 1 MiB int4), and the run reports
`W4A4=98 i4a8=0 W8A8=2`.

Board, same machine, hash-verified packs, 255-token screen:

| | PPL |
|---|---|
| pure W4A4 | 17.2268 |
| 2 layers ROTATED int8 | 17.9471 (+4.2%) |

**Higher precision, worse perplexity — and per 5f that is expected noise, not a result.** Promoting two
layers perturbs downstream activations, which flips quantisation decisions in the other 98 W4A4 layers.
The three mixing experiments run so far land at +0.41% (rotated per-group), +2.8% (unrotated int8) and
+4.2% (rotated int8): all "worse", scattered, with **no ordering by precision**. That is a noise band.

Same-config runs are exactly reproducible (v6pure and v7pure both 15.9011), so this is not run-to-run
variance — it is a genuine chaotic response to ANY perturbation, and 255 tokens cannot resolve an effect
smaller than it.

**Methodological consequence:** selective per-layer precision cannot be evaluated by single-config
perplexity at screen sample size. Either use the full text (24x the tokens) or, better, evaluate many
promotion sets and compare distributions — a single A/B of one promotion set is measuring chaos.

This also retro-explains every confusing mixing result in sections 5b-5e: they were all sampling the same
noise band, which is why more precision kept coming out "worse" in no consistent order.

## 6. Open

1. **Why does mixing degrade below both pure tiers?** Not disk, not truncation, not the offline path, not
   the activation cache (type-guarded), not weight corruption (non-promoted weights bit-identical across
   packs; promoted ones measurably better), not error bias (+0.095 vs -0.064), not rotation escaping the
   matmul (verified local). `ORK_ACT_TRACE` localises the first divergence to the op immediately after the
   first promoted weight, growing to 5.4% two layers later — but divergence from the pure run is NOT error,
   since the promoted layer is genuinely more accurate.
   **Next instrument:** an fp32 reference forward via `ggml_backend_sched_eval_callback` (fires for every
   node regardless of backend), so activations can be compared against truth rather than against each other.
2. **`DT_I8_ROT` is built but unmeasurable** — needs an offline branch in `ork_i8_mm_load`, and needs the
   board/offline divergence resolved first (see 5b).
2b. **BOARD vs OFFLINE differ by 54% on one pack.** This is now the top blocker: it invalidates the fast
   offline screen for quality work, which was the whole point of building it.
3. **int8 via pack (13.23) vs int8 from source (12.03)** — a ~10% same-tier round-trip gap, unexplained.
4. **`ork_i4_mm_run_grouped` is ~13x off its own achievable dispatch cost**, and ~2.9 ms per int4 submit at
   M=128 is ~17x the documented 167 us floor — a tax on EVERY int4 matmul, unrelated to any of the above.
