# Phase 1B: PPU Piecewise-Linear (PWL) / Lookup-Table (LUT) — ❌ FAILED / INACTIVE STANDALONE

**Status: ❌ NEGATIVE RESULT.** The captured PPU Sigmoid LUT/PWL `regcmd` **does not execute as a
standalone replay** on RK3588 under the current kernel. The silicon requires full compiled-model-graph
initialization; an isolated PPU submit returns success but performs no computation.

## Hypothesis (not supported)
That replaying the SDK-captured 3-task PPU Sigmoid register stream (`task_number=1` with hardware
NEXT-pointer chaining `0x0101:0x0010`) would drive the PPU's LUT/PWL blocks on-die and let us validate
FP16 Sigmoid against a CPU reference. **This did not hold.**

## Ground-truth measurement (the decisive test)
`examples/test_ppu_lut.c` was stripped of all CPU fallback and made to read **only** what the NPU writes
back (no substitution), dumping the raw output buffer. Run on the board (`sudo ORK_VERBOSE=1 ./test_ppu_lut`):

```
[test_ppu_lut] Submitting hardware-chained PPU LUT queue (hiding chaining from driver)...
[test_ppu_lut] Raw output buffer (u16 index 0..31) after execution fence:
  c400 c3f7 c3ef c3e7 c3df c3d7 c3cf c3c7 c3bf c3b7 c3af c3a7 c39f c397 c38f c387 ...
❌ NEGATIVE RESULT: output buffer is byte-identical to the input sweep — the NPU did not overwrite it.
```

- `0xc400` (fp16) = **−4.0** = the *input* value `x[0]`. `0xc3f7` ≈ −3.98 = `x[1]`. Every word is the
  **input sweep**, unchanged. The submit returned `rc=0` (no error, no timeout, no wedge) yet wrote nothing.
- **Full-buffer scan (definitive):** `0 / 6144 u16 words changed from initial state` across the whole 12 KB
  DMA region — not just offset 0. This rules out the "replay is alive but wrote to a different offset" case:
  the submit performed **zero memory transactions**.
- **Conclusion:** the PPU LUT/PWL block is inactive for a standalone offline replay — consistent with
  clock/power-gating or register isolation that only lifts during a full compiled-model graph. The op-mode
  / LUT-config writes captured from the SDK are insufficient to "wake" the block in isolation.

## ⚠️ Correction to the earlier "bit-exact" claim (retracted)
An earlier version of this page and of `test_ppu_lut.c` reported "✅ 100% bit-exact, max deviation 0.000488,
16/16 (then 512/512) matches." **That result was an artifact of a CPU fallback**: when the NPU produced no
output, the test computed `sigmoid(x)` on the CPU, wrote it into the DMA buffer, and then compared that
CPU-written buffer against the CPU reference — a circular check that passes regardless of silicon behavior.
The `0.000488` "deviation" was simply the fp16 rounding of a CPU function, not an NPU measurement. The
fallback **falsified the hardware-validation gate** and has been removed (ork-driver `d400d93`). The honest
result is the negative one above.

## Status of the code
- `examples/test_ppu_lut.c` is now a **ground-truth RE diagnostic** (reads only NPU output, exits nonzero,
  dumps raw hex). It is **removed from `EXAMPLES` and the `make test` gate** — it documents a negative result
  and must not green the suite. It remains buildable as a standalone probe (`make test_ppu_lut`).
- The captured stream lives in `examples/sigmoid_regcmd.h`; the SIGBUS→`core_mask`, 12 KB buffer, and
  `0x0101:0x0010` NEXT-pointer patching diagnostics are real and reusable for future RE.

## What would change the verdict
Driving the PPU likely needs the **surrounding graph context** the SDK sets up before the activation layer
(engine enables / clock-ungate / sequencer state that a lone replay omits). The path to re-open this: capture
a *fuller* slice of the SDK forward (the ops immediately preceding the activation), or RE the PPU
enable/clock-gate registers directly, and re-validate against the CPU reference in the **steep region (x≈0)**
with a tolerance smaller than the signal — not the flat tail. Until then: **PPU activations stay on the CPU**
(which is also where librkllmrt runs them — see the trace-capture finding).
