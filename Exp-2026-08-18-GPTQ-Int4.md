# Exp-2026-08 — GPTQ int4 weight quantization, in-tree (ORK_GPTQ): UNVALIDATED

**Repo:** ork-driver (`src/ork_gptq.c`, `examples/test_gptq.c`). **Status:** WIP — implemented, gated off,
NOT cross-checked (task #56). **Preserved:** branch `wip/moe-saga-2026-08-18` (ork-driver snapshot). Knob: `ORK_GPTQ` (pack-time).

> **Patch (in this zip):** `orkdriver-wip-stashed.patch (src/ork_gptq.c + examples/test_gptq.c) + parent-experiments-stashed.patch (the ORK_GPTQ sig bit)` — `git apply` onto the banked tree to restore this experiment; the git-native copy is the snapshot branch above.


## Hypothesis
Error-compensated column-sequential int4 rounding (GPTQ; Frantar et al. 2022) produces better W4A4 codes
than ork's crude symmetric absmax/7 rounding, at a heavy one-time pack cost — improving PPL for the native
int4 doorbell (composes with Hadamard = QuaRot: rotate then GPTQ).

## Method
Hand-rolled, dependency-free CPU implementation (Cholesky-based Hessian inverse + error-feedback sweep,
`O(N·K²/2)` per weight), mirroring AutoGPTQ's `GPTQ.quantize` to fp tolerance. Emits UNIFORM symmetric
int4 [-8,7] + per-(row,group) scale = the native-W4A4 form (dequant `w = code·scale`), feeding ork's int4
doorbell. Gated at the orkpack build via `ORK_GPTQ`; nothing routes through it by default.

## Result
Code complete and self-contained; **not yet validated**. No PPL/golden comparison run.

## Conclusion
WIP, off by default. Correct-by-construction but unproven until a golden cross-check confirms it matches
AutoGPTQ.

## Follow-up (needed to promote)
**Task #56**: compare `ork_gptq` against AutoGPTQ on a fixed `(W, H)` golden (bit/fp tolerance); then a
model-level PPL A/B (GPTQ int4 vs absmax int4 vs NF4). Note the current prefill win is **NF4-on-CPU** (no
Hadamard, no GPTQ) — GPTQ matters only for the native-int4/NPU or QuaRot line, so prioritize accordingly.
Resume from `wip/moe-saga-2026-08-18` (ork-driver).
