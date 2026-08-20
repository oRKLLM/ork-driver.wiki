# Precision Capability Matrix

What each precision datapath implements, and — the part that matters — **which blanks are real**.

Generated from the source tree by `tools/precision_matrix.sh` (`make matrix`); the same table is in
README.md. Function counts: `i8=167  f16=57  i4=63  i16=18`.

| capability | i8 | f16 | i4 | i16 |
|---|:--:|:--:|:--:|:--:|
| regcmd synth | ✅ | ✅ | ✅ | ✅ |
| output stage (requant) | ✅ | ✅ | — | ✅ |
| fused-act output stage | ✅ | — | — | — |
| pack weights | ✅ | ✅ | ✅ | — |
| load / .orkpack persist | ✅ | — | ✅ | — |
| zero-copy import / adopt | ✅ | — | ✅ | — |
| quantise from f32 | ✅ | — | ✅ | — |
| run — single core | ✅ | ✅† | ✅ | — |
| run — multicore | ✅ | ✅† | ✅ | ✅† |
| run — HW chain | ✅ | — | ✅ | ✅† |
| run — async stream | ✅ | ✅ | ✅ | — |
| run — NONBLOCK doorbell | ✅ | ✅† | ✅ | — |
| batched GEMM (bmm) | ✅ | ✅ | ✅ | — |
| fused matmul+activation | ✅ | ✅ | — | — |
| SDP activations | ✅ | — | — | ✅ |
| elementwise mul | ✅ | ✅ | — | ✅ |
| elementwise add | ✅ | ✅ | — | ✅ |
| per-channel multiply | ✅ | ✅ | — | ✅ |
| slice-and-dice tiles | ✅ | — | ✅ | — |
| M-fold chain | ✅ | — | — | — |
| MoE expert coalescing | — | — | ✅ | — |
| resident KV | ✅ | — | — | — |
| probes / RE replay | ✅ | ✅ | ✅ | ✅ |
| regcmd fuzz hooks | ✅ | ✅ | ✅ | — |

† **f16 / run — single core** — ork_mm_run / orki_run in npu.c dispatch fp16 (no dtype token in the name)
† **f16 / run — multicore** — ork_dyn_begin_colsplit (i8/colsplit.c) is the ONLY fp16 multicore path (#45)
† **f16 / run — NONBLOCK doorbell** — same colsplit path — fp16 wide-K rides the doorbell
† **i16 / run — multicore** — routed through the int8 chain
† **i16 / run — HW chain** — ork_npu_chain_mm_*_i16 ride the int8 PC-chain

## Reading the blanks

The 167-vs-18 function gap between int8 and int16 reads like a huge hole. It is mostly not. Sorting the
blanks by *why*:

### By design — the dtype is not that kind of thing (no work to do)

| blank | why |
|---|---|
| **int4 — every SDP/activation row** (fused-act stage, fused matmul+activation, SDP activations, elementwise mul/add, per-channel multiply, requant output stage) | RK3588 is **W8A8 or W4A4 symmetric**; W4A8 is not a hardware mode. int4 activations are int4, and the SDP LUT op consumes int8/int16 — so there is no int4 activation path to write. See `npu-int4-datapath-symmetric` and the Exp log. |
| **int16 — pack / load / import / quantise from f32 / slice / fold / KV** | int16 is the **activation** precision, the accuracy tier between int8 and fp16 for SDP ops. It is not a weight-storage tier: nothing packs int16 weights, so none of the weight-side machinery applies. |
| **fp16 — .orkpack persist, zero-copy import, quantise from f32** | the on-disk pack format is int8/int4. fp16 weights are transient (attention operands, dynamic GEMM), not resident, so there is nothing to persist or import. |
| **int8 — MoE expert coalescing** | experts are packed NF4/int4 by the auto-profile, so the coalesced-expert path is int4's by construction. |

### Genuinely open — someone could implement these

| blank | note |
|---|---|
| **fp16 — HW chain** | fp16 rides the doorbell colsplit (†) but has no PC-chained multi-task graph like `run_chain_i8`. Whether it would pay is unmeasured. |
| **fp16 — slice-and-dice tiles** | the c_base tile decomposition is int8/int4 only; fp16 wide shapes go through colsplit instead. |
| **int4 — resident KV, M-fold** | both are int8-only optimisations for the production path. Neither has been tried at int4. |
| **int16 — async stream, bmm** | plausible but unmotivated: int16 exists for SDP accuracy, and no caller wants a streamed int16 matmul today. |

### Not a gap: shared implementations (†)

A dagger means the capability exists for that precision but is provided by another module's code — fp16's
multicore/doorbell path *is* `ork_dyn_begin_colsplit` in `i8/colsplit.c`, and int16's chained matmuls ride
the int8 PC-chain. Counting those as int8 lines is what makes int8 look disproportionately large.

## Keeping it honest

The table is generated, so it tracks the code. What it *cannot* see is a shared implementation serving a
precision under another dtype's name — those are the `OVERRIDES` rows in `tools/precision_matrix.sh`, and
they must be added by hand when one precision starts reusing another's code. If a dagger is missing, the
matrix will under-report support.
