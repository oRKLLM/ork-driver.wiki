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
- **Conclusion:** the PPU LUT/PWL block is inactive for a standalone offline replay — the captured/patched
  regcmd is not a runnable standalone op on this kernel.

### Follow-up matrix (2026-06-24): rules out the obvious causes
Ran the probe across **warm-context × task_number** (the test now warms the SAME context with a real int8
matmul first — `ORK_WARM`, matmul `rc=0` so the NPU demonstrably executes here — and submits the sigmoid
with `ORK_TASKNUM` = 1 or 3):

| warm matmul first | task_number | buffer words changed |
|---|---|---|
| no  | 1 | **0 / 6144** |
| no  | 3 | **0 / 6144** |
| yes (clocks pinned open) | 1 | **0 / 6144** |
| yes (clocks pinned open) | 3 | **0 / 6144** |

**So it is NOT simple clock/power-gating** (a warm context whose matmul just executed still yields nothing),
and **NOT merely the PC-chain failing to advance** (telling the kernel about all 3 tasks doesn't help either).
The remaining explanation is that the **standalone sigmoid regcmd is semantically insufficient** — it needs
full-graph preceding state/config that a generic matmul does not set up, and/or the capture+base-pointer
patching is missing essential pieces (PWL table contents, engine enables, correct in/out addressing).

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

## What would change the verdict — and what won't
The warm-context matrix above **rules out the "inject into a clocks-pinned-open context" approach** (the
proposed "graph-swallowing interceptor"): a context with open clocks and a just-executed matmul still
produced zero PPU writes. So the barrier is the **op semantics / missing setup**, not power state.

The path to re-open this is therefore deeper RE, not injection:
- Capture a *fuller* contiguous slice of the SDK forward (the ops immediately **preceding** the activation),
  to recover whatever state/config the activation depends on, and replay the *whole* slice — not the
  activation alone.
- Or directly RE the PPU enable / PWL-table-load / addressing registers and build the op from first
  principles, validating against the CPU reference in the **steep region (x≈0)** with tolerance < signal.

Until one of those produces a verified standalone (or full-slice) PPU activation: **activations stay on the
CPU** — which is exactly where librkllmrt runs them too (RMSNorm/RoPE/softmax on NEON; see the trace-capture
finding). There is no evidence the RK3588 PPU activation path is usable from our open stack today.
