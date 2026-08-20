# The fp16 M envelope, and why `0x1040` was never a "K-reduction schedule"

Board work on RK3588 (`10.3.0.236`), 2026-08-20. Started as a small correctness chore — Tier 14 A's
"`ork_f16_mm_run_stream{,_chain}` must REFUSE out-of-envelope `M`, not miscompute" — and ended up
overturning the framing of `0x1040` for fp16, fixing **two live silent miscomputes**, and widening the
fp16 M-tile by up to **5.5×**.

**Landed:** ork-driver `main` `6584e2a`. **Probes:** `tools/re/f16_mcap_probe.c` (envelope per K per
entrypoint), `tools/re/f16_k128_probe.c` (non-monotonicity + bank columns), `tools/re/i8_mcap_probe.c`
(int8 control).

## TL;DR

- **`0x1040` (`RK_CNA_CBUF_CON0`) is a CBUF BANK SPLIT, not a schedule code.** `v = (WEIGHT_BANK<<4) |
  DATA_BANK` with **`DBNK + WBNK == 12`** at every step, walked one bank data-ward per 64-row group.
  This confirms and extends [the M-fold entry](Exp-2026-07-28-M-Fold-Schedule-and-CBUF-Bank-Capacity)
  and the [ISA reference](regcmd-ISA-Reference) naming, now measured on the *standard* (non-mfold) path.
- **The fp16 envelope is therefore just `banks × 32 KB / row-bytes`:**
  `sched=0` → 1 data bank → **`M ≤ 16384/K`**;  `sched=1` → 11 data banks → **`M ≤ 180224/K`**.
- The `mg_max*64` formula fp16 had inherited from int8 is an artifact of a *linear fit to the bank
  encoding*. Symbolically it reduces to exactly the bank bound — `165/15 = 11` — so the "11" is not an
  empirical constant.
- **fp16 attains the bound; int8 floors to a whole 64-row group.** Same register, same algebra,
  measured on both sides at identical `base`/`slope`. **Unexplained — the open question here.**
- **K=128 is broken by encoding** and its envelope is **non-monotonic**; only the contiguous prefix
  (256) is usable.

## The measurement

Reference = per-row `M=1` submits of the same weight (in-envelope at every K, so it cannot inherit a
formula error), cross-checked against a CPU `double` accumulation (`cpu-rel` 0–2.7e-08). Deterministic
row-**varying** `A` — constant rows would hide exactly the cross-row error being hunted. Every ceiling
found by an **upward scan** with `ceiling+1` confirmed wrong.

| K | sched | old `mg_max*64` | old `R` cap | **measured** | = |
|---|---|---|---|---|---|
| 256 | 1 | 704 | 128 | **704** | 11 banks |
| 512 | 1 | 320 | 64 | **352** | 11 banks |
| 1024 | 1 | 128 | 32 | **176** | 11 banks |
| 128 | 1 | 1472 | 256 | **256** | broken encoding |
| 64 | 0 | 3456 | 512 | **256** | 1 bank |
| 384 | 0 | 448 | 64 | **42** | 1 bank |
| 640 | 0 | 256 | 32 | **25** | 1 bank |
| 768 | 0 | 192 | 32 | **21** | 1 bank |
| 1536 | 0 | 64 | 16 | **10** | 1 bank |
| 2048 | chain 0 | 64 | 16 | **8** | 1 bank |

`360448 B / 11 = 32768 B` per bank, matching NVDLA's CBUF (512-bit entries, 32 KB banks → 512
entries/bank). The `sched=0` value falls straight out of the template default `0x1040 = 0xb1` =
`DATA_BANK=1`.

## The mechanism, seen directly

`f16_k128_probe` prints the bank fields per `mg`. At K=256 the progression is unmistakable:

    mg   v      DBNK  WBNK        mg   v      DBNK  WBNK
    1    0xb1   1     11          7    0x57   7     5
    2    0xa2   2     10          8    0x48   8     4
    3    0x93   3     9           9    0x39   9     3
    4    0x84   4     8           10   0x2a   10    2
    5    0x75   5     7           11   0x1b   11    1   <- ceiling 704, all OK
    6    0x66   6     6           12   0x1b   11    1   SAT -> breaks at row 704

`DBNK + WBNK == 12` throughout. The `v ≥ 0x1b` floor is **physical**, not arbitrary: it is `DBNK ≤ 11`
⟺ `WBNK ≥ 1`. Forcing `v = 12` (`WBNK = 0`) via `ORK_R1040` **hung the submit** — see the board-ops
note below. Independent corroboration: `i8/regcmd.c`'s own `ORK_R1040` comment already called it a
"bank alloc" and cites rknn's *captured* `0x75` → DBNK=5, WBNK=7, **sum 12**.

## K=128: the encoding cannot express half-bank steps

`slope = (int)(15·K/256) = (int)7.5 = **7**` and `base = (int)184.5 = **184**`, so the very first split
is `DBNK=8, WBNK=11` — sum **19**, already invalid — and subtracting 7 per step wraps `DBNK` mod 16
instead of moving one bank. The envelope is consequently **non-monotonic**:

    M=256 OK · 320 BAD · 384 OK · 448 ALL-ZERO · 512 OK · 576 ALL-ZERO · 640 OK · 704 BAD
    768 OK · 832-960 BAD · 1024 OK · 1088-1152 BAD · 1216 OK        (20 ok / 28 bad, 6 recoveries)

A row cap or an area cap can only be monotonic, so both are ruled out. Only the contiguous prefix (256)
is usable. mg ≤ 4 works by luck.

## Two live miscomputes this found

1. **`ork_f16_mm_run_stream` miscomputed at non-pow2 K.** Its doorbell guard was `M*K > 32768` — the
   **int8 byte budget** applied at 2 B/elem, so **2× too loose**. K=384 real ceiling 42, guard permitted
   85; K=640 → 25 vs 51; K=768 → 21 vs 42.
2. **`ork_f16_mm_run` — the main public fp16 matmul — miscomputed at K=128 for any `M ∈ [257,1472]`.**
   The multicore/colsplit path's `4*R` gave a 1024-row tile against a real ceiling of 256.

## Why the wrong number survived so long

`tools/silu_f16_check` validated fp16 at **320 and 384 only — never 352**. The true boundary sat between
the two probe points, so the int8 formula appeared to carry over. The lesson is in the methodology, not
the arithmetic.

## Methodology warnings (both cost real time here)

- **Never bisect this predicate.** It is non-monotonic, so bisection lands on an arbitrary valid point.
  `f16_k128_probe` PASS 2 bisected K=128/N=64 to "768" when the contiguous ceiling is 256. Scan upward.
- **Never derive an fp16 tile from an int8 constant.** Every wrong cap here came from reusing an int8
  element/byte budget at 2 B/elem.

## int8: measured, unchanged, and NOT to be unified

Predicted (wrongly) that int8 would gain the same way. It does not — `tools/re/i8_mcap_probe.c`,
bit-exact vs a CPU int32 reference:

| K | `mg_max*64` | bank model predicted | **measured** |
|---|---|---|---|
| 512 | 704 | 704 | **704** (705 hangs) |
| 1024 | 320 | 352 | **320** (321 mismatches) |
| 2048 | 128 | 176 | **128** (129 hangs) |
| 4096 | 64 | 88 | **64** (65 hangs) |

int8 is already correct at its truncated `mg_max*64`, reproducing
[Weight-DMA Amortization](Exp-2026-06-30-Weight-DMA-Amortization) exactly. **Do not move int8 onto the
fp16 rule.**

### THE OPEN QUESTION

Symbolically both dtypes carry the *same* 11-bank bound (`mg_max_real = 11/x`, `x = K/256` fp16 or
`K/512` int8 — the scale factor is exactly the byte-size compensation). In whole 64-row groups:

    fp16:  11.0,  5.5,  2.75       <- exact
    int8:  11.0,  5.0,  2.0,  1.0  <- floored

**Why does fp16 attain the fractional bound and int8 floor to a whole group?** Established so far:

- Not a clamp artifact: int8 K=1024 M=256 with `v` **forced** to `0x1b` is bit-exact, so a clamped `v`
  is not inherently fatal.
- Not capacity: with `v` **pinned** to `0x1b` (DBNK=11), int8 K=1024 still fails at M=336 **and** M=352.
- Not a register-programming difference: `orki_i8_synth` and `orki_f16_synth` write the **same eight**
  `mc`-dependent registers. The int8-only ones (`DATA_SIZE_BATCH`, `CBUF_CON1=(K/64)·mc`, …) belong to
  `orki_i8_synth_mfold`, not the main path.
- **New clue:** those two pinned failures each leave **exactly 160 correct rows** (= 5 banks) with
  `firstbad_row=0` — the correct rows are **scattered, not a prefix**. That is a *layout/interleave*
  signature, not a truncation.

**Hypothesis (UNPROVEN):** the host-side activation staging layout is a function of `DATA_BANK`, and
ork's stager assumes a fixed one, so it only agrees with the hardware at certain bank counts. Settling
it needs a regcmd/memory dump diff. Two candidate leads: `PROC_PRECISION` in `0x4010`
(`OUT[31:29]/IN[28:26]/PROC[2:0]`, int8=0/fp16=2) is a pipeline-wide mode set by the **template**, not by
`synth`; and NVDLA notes a precision asymmetry ("int16/fp16 small cube 128 B, int8 64 B").

## Board-ops: how this wedged the board

Forcing `ORK_R1040=12` (`WEIGHT_BANK=0`) hung the submit, and the external `timeout 45` wrapped around
the probe then **killed it mid-submit** — the IOMMU-wedging path AGENTS.md warns about. NPU stuck at 99%
with no owning process; the box went unresponsive to ping and SSH. A **"Rock 5B Plug" power cycle
recovered it** (back in 18 s, 0 faults, no SPI corruption). Repin the DDR governor afterwards — it
returns as `dmc_ondemand`.

**Rule:** when probing deliberately-invalid register space, rely on `ORK_MM_TIMEOUT` so the driver reaps
its own job. Never wrap a live submit in an external `timeout`/kill.

## Validation

`make test` **ALL TESTS PASSED** (37 tests) with goldens unchanged ⇒ NPU output **byte-identical**;
`check-registry` and `check-attest` clean; `tests/sbc_attest.txt` refreshed in the same commit.
