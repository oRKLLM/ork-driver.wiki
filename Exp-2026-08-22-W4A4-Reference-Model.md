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

## Coherence

Qualitatively **coherent**, which is the surprise. Same prompt, 40 tokens:

- int8: `…/blob/main/LICENSE) [![GitHub issues](https://img.shields.io/badge/…`
- W4A4: `…/llama.cpp) > Production-grade KV-cache and weight quantization for llama.cpp, with
  cross-backend kernel support for Apple Silicon, NVIDIA CUDA, AMD`

Both plausibly continue the README. This sits against the earlier record of per-channel W4A4 at
**PPL ~104 (incoherent)** — worth re-deriving properly. **Not yet a PPL measurement:** AGENTS
prescribes `ork_ppl` for quality, but that tool does not exist in either tree (see below), so this
is an eyeball check on 40 tokens, not a number.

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

## Doc drift found

- **`ork_ppl` does not exist** in ork-driver or the fork, though AGENTS §6 prescribes it as *the*
  perplexity tool ("use `ork_ppl`, NOT `llama-perplexity`"). Quality claims currently have no
  instrument. Worth writing, especially to settle the W4A4 coherence question above.
- `mode_probe`'s int8 SDP rows scored the `c->task` poisoning as `ok(0,2500)` = "safe" for six weeks;
  see [Exp-2026-08-22 mode_probe Kernel Oops](Exp-2026-08-22-mode_probe-Kernel-Oops).

## Where W4A4 stands

Runs, persists, reloads, coherent, 0.59x int8 prefill. The gap is not correctness any more — it is
throughput. Next levers, in order of expected value: measure PPL for real (needs `ork_ppl`); profile
where the 1.21 s of W4A4 prefill goes versus int8's 0.71 s; and check whether the per-row/rescue
decomposition is dominating, since native W4A4 has no M-amortization by design.
