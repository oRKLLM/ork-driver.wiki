# Exp-2026-08-22 — a native-W4A4 reference model that actually runs

**Outcome:** native W4A4 (per-channel int4 + Hadamard) now builds, persists, reloads and produces
**coherent output** end-to-end on a real model. It is still **0.59x int8 prefill**, so it is not yet a
win — but it went from "hangs and kills the board" to a measurable reference in one session.

## Reference model

| | |
|---|---|
| model | `qwen3.5-0.8b-bf16.gguf` (unquantized BF16 source) |
| pack | `qwen35-08b-w4a4.orkpack`, **161 MB**, 102 weights, `ORKPACK_DT_I4_NATIVE` |
| build | `ORK_QUANT=4 ORK_MIXED_W4A4=1 ORK_ORKPACK_PATH=<pack>` (one-time; then it self-selects) |
| quantizer | per-channel int4 + block-Hadamard (rotation is unconditional since 2026-08-22) |

Reloads cleanly: `[ORK PERSIST] this run: loaded 102 from disk, packed 0`.

## Numbers (same model, same prompt, warm, P=128 G=64, -t4, governors pinned, 2 reps)

| config | prefill | decode |
|---|---|---|
| int8 (W8A8), derived pack | **180.5 / 179.5 t/s** | 2.47 |
| **native W4A4 + Hadamard** | **105.8 / 107.5 t/s** | 2.48 / 2.49 |

W4A4 is **0.59x** int8 on prefill. Decode is identical because this model's decode is CPU-bound
(GDN), so W4A4 buys nothing there.

Canonical int8 cross-check the same day, Qwen3-1.7B-Q8_0 warm: **211.2 / 206.4 t/s prefill**,
11.9 decode — i.e. the int8 path is healthy and unregressed by the session's driver changes.

## Quality — MEASURED (ork_ppl, written 2026-08-22)

`ork_ppl` now exists (it was prescribed by AGENTS for months but had never been committed).
qwen3.5-0.8B, 6 x 512-token windows, 3066 scored tokens, ubatch pinned at 512:

| config | PPL |
|---|---|
| int8 (W8A8) | **19.4345** |
| native W4A4 + Hadamard | **49.1659** |

**2.53x worse than int8.** So Hadamard has NOT made per-channel W4A4 coherent — but it is also
nowhere near the **~104** on record for per-channel W4A4, so that figure needed re-deriving and now
has been. Combined with prefill (below), native W4A4 currently loses on **both** axes.

A cautionary note on the earlier eyeball check: 40 generated tokens looked entirely coherent (see
below) at PPL 49. Greedy continuation of a familiar README is simply not a sensitive quality probe —
that is the gap `ork_ppl` closes, and the reason AGENTS insists on it.

### The 40-token eyeball check that was NOT sensitive enough

- int8: `…/blob/main/LICENSE) [![GitHub issues](https://img.shields.io/badge/…`
- W4A4: `…/llama.cpp) > Production-grade KV-cache and weight quantization for llama.cpp, with
  cross-backend kernel support for Apple Silicon, NVIDIA CUDA, AMD`

Both plausibly continue the README — at PPL 49.17. Read that as a warning about smoke tests, not as
evidence of quality.

## NF4 (LUT) + Hadamard is NOT a combination this hardware supports

Worth stating because it is an obvious thing to want. They are alternatives, not a stack:

| | quantizer | compute | rotation |
|---|---|---|---|
| NF4 / LUT ("route B") | codebook, **inflated to int8** before the MAC | W8A8 | n/a |
| native W4A4 | raw per-channel int4 | the 4-bit MAC | **Hadamard, required** |

`src/npu/i4/pack.c:36` sets `w->dtype = DT_I8` for the NF4 pack, and line 89 is explicit —
*"int4-stored: fill = inflate nibbles -> int8 + tile"* (`orki_nf4_inflate_chan_f32`). NF4's 4-bit
value is an **index**, and the NPU's 4-bit MAC multiplies values, not codebook indices, so NF4 can
only ever feed W8A8. There is then no 4-bit MAC for a rotation to protect. Conversely native W4A4
needs raw symmetric int4, which is incoherent unrotated — hence Hadamard. Pack formats differ too:
`ORKPACK_DT_I4` (4) vs `ORKPACK_DT_I4_NATIVE` (5).

## GPTQ wired (2026-08-22) — and why there is no PPL verdict yet

`ork_i4_gptq` is implemented and validated (H=I reproduces RTN byte-for-byte; structured H gives
0.60x RTN error), and `ORK_GPTQ` now gates a drop-in code/scale swap in the native-W4A4 pack. The
path is confirmed live:

```
[ORK GPTQ] blk.0.ssm_out.weight K=2048 N=1024 M=4 damp=0.01 -> GPTQ codes (91.9 s)
```

**A PPL comparison was NOT run, because it would be misleading.** Two blockers, both measured:

1. **The calibration Hessian is rank-starved.** `rank(H) <= M`, and `build_orkpack()` runs the
   convert pass at **M=4** — deliberately, justified in-comment by "the pack is pure-CPU weight
   tiling (M-independent)", which GPTQ invalidates. Rank-4 against K=1024..3584 means damping
   swamps the null space and GPTQ **degenerates to RTN**. Comparing that to RTN would show no
   difference and read as "GPTQ doesn't help" — a wrong conclusion from a broken setup.
   `ORK_GPTQ_CALIB` (default 512 under ORK_GPTQ) raises it, but **one batch can never exceed rank
   M**, so K=3584 stays deficient at any batch size the submit path tolerates.
2. **Cost.** ~92 s per K=2048 weight, scaling as K^3 (~500 s at K=3584) — three O(K^3)
   factorisations each. A full-model pack is multi-hour before measurement even starts.

### The remaining architectural gap

Real GPTQ accumulates H over **many** calibration batches, then quantizes. ork-driver quantizes
**on first use**, which structurally cannot express that: by the time the weight is needed, only
one batch has been seen. Closing it means a two-phase pack — a calibration sweep that accumulates
H per weight, then a quantize pass — which is a genuine change to the pack path, not a knob.

Until then `ORK_GPTQ` is honest infrastructure: correct, tested, off by default, and documented as
not-yet-useful rather than quietly shipped as a win.

## Doc drift found

- ~~**`ork_ppl` does not exist**~~ **WRITTEN 2026-08-22** (`tools/re/ork_ppl.cpp`; the fork's
  CMakeLists already listed it). AGENTS' usage line corrected — it is a cmake target next to
  `ork_bench`, not `make ork_ppl`.
- `mode_probe`'s int8 SDP rows scored the `c->task` poisoning as `ok(0,2500)` = "safe" for six weeks;
  see [Exp-2026-08-22 mode_probe Kernel Oops](Exp-2026-08-22-mode_probe-Kernel-Oops).

## Where W4A4 stands

Runs, persists, reloads — but **0.59x int8 prefill AND 2.53x int8 PPL**. It loses on both axes, so
per-channel native W4A4 is still not viable; what changed today is that it is now *measurable*
instead of hanging the board.

The promising direction is the one the hardware actually supports: **per-group scaling + Hadamard
(= QuaRot)**. `ork_i4_mm_run_grouped` already takes per-(row,group) `aScale`/`bScale` with an fp32
drain, and `weights.h` records that the per-(row,group) form "composes with Hadamard = QuaRot".
Two things block it:
1. the quantizer is a **stub** — `ork_i4_gptq` returns `-ENOSYS` (task #56, parked pending an
   AutoGPTQ cross-check), so there is nothing producing good grouped int4 weights;
2. cost is **K/G submits/core**, the 16x submit penalty on record.

Note also why a per-group *scale* works on the 4-bit MAC while an NF4 *codebook* cannot: a scale is
linear, so it factors out of the sum and is applied in the fp32 drain; a codebook is a non-linear
lookup that must be resolved before the multiply, and once resolved the value is no longer 4-bit.
The SDP LUT sits downstream of the MAC, so it cannot help — and a dummy pass-through matmul to reach
it earlier does not either (the output is int8 in activation layout, needing a host repack, and is
no longer 4 bits).
