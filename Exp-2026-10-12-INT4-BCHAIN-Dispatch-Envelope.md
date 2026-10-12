# Exp-2026-10-12 — INT4 BCHAIN dispatch envelope: it is `Wb`, not `H`

**Board** `10.3.0.235` (ROCK 5B+, LPDDR5). **Kernel** `6.1.115-vendor-rk35xx-fix`.
**DMC** `performance`, `cur_freq` read back as `2400000000` at every arm. **CPU** `performance`.
**Tool** `tools/re/i4_storm_probe.c`, full-random data (`dm=1`), `ORK_I4_NOLADDER=1`, every arm graded
by CHECKSUM against the `H=2` anchor for its `(K,N,M)` — `rc` and timing are both non-tests.
Every arm ran in its own process behind `tools/util/npu_guard.sh`.

Supersedes the framing of *Exp-2026-10-10* ("the envelope has a DRAM-clock term", "lower H is safer").
Both of those observations stand as measurements; the model built on them did not.

---

## 1. There are TWO walls, and they had been conflated into one `H` ceiling

| wall | violated by | signature |
|---|---|---|
| **activation / `H`** | `H > DBNK·16384/K` | **silent miscompute** — normal wall time, wrong checksum |
| **weight tile / `Wb`** | see §3 | **doorbell miss** — `submit_rc=0` on every core, output cells never written, ~16 s of recover |

They are independent, and only the first is about `H`. Conflating them is what produced the
non-monotone "H envelope": at `K=512` the shipped `Wb=256` fails at `H=2` and `H=8` but passes at
`H=16/32`, which is impossible for any ceiling and perfectly ordinary once you notice that the
failing arms are the `Wb` wall and the passing ones are not.

### The activation wall is exactly `H ≤ DBNK · 16384 / K`

Confirmed in both directions (`ORK_I4_DBNK` moves the CBUF `DATA_BANK`/`WEIGHT_BANK` split in
`0x1040` and the ceiling with it):

| K | DBNK=1 | DBNK=2 | first bad H miscomputes? |
|---|---|---|---|
| 512 | H=32 ok | H=64 ok | yes |
| 1024 | H=16 ok, **32 miscomputes** | **H=32 ok**, 64 miscomputes | yes |
| 4096 | H=4 ok | — | — |
| 8192 | H=2 ok, **4 miscomputes** | — | yes |

`DBNK=2` is therefore a real, bit-exact doubling of the batching factor at `K ≤ 1024`. It is **not
shipped**: see §5.

---

## 2. The 60-point `(K, Wb, H)` map

`N=2048`, `M=128`, DMC 2400. `PASS` = checksum identical to the shape's anchor. `miss` = doorbell
miss (~3.8 s with `ORK_MISS_TO_US=20000`; ~16 s with production timeouts). `calc` = silent
miscompute at normal speed.

| K | Wb | H=2 | H=4 | H=8 | H=16 | H=32 |
|---|---|---|---|---|---|---|
| 2048 | **64** | PASS 4188 | PASS 3588 | miss | miss | miss |
| 2048 | 128 | miss | miss | miss | miss | miss |
| 2048 | 256 | miss | miss | miss | miss | miss |
| 1024 | **64** | PASS 3281 | PASS 2620 | PASS 2368 | PASS 2235 | calc |
| 1024 | 128 | miss | miss | miss | miss | calc |
| 1024 | 256 | miss | miss | miss | miss | calc |
| 512 | **64** | PASS 2691 | PASS 2106 | PASS 1903 | PASS 1785 | PASS 1720 |
| 512 | 128 | PASS 1976 | PASS 1645 | PASS 1499 | PASS 1453 | PASS 1448 |
| 512 | 256 | miss | miss | miss | PASS 1257 | PASS 1300 |

`DBNK=2` column at `Wb=64`: `K=2048` H=4 PASS / H≥8 miss (unchanged); `K=1024` H=4..32 PASS, H=64
calc; `K=512` H=4..64 all PASS.

Extension past the shipped `Wb` floor (`Wb = (131072/K)&~63` clamps at 64 for `K ≥ 2048`):

| K | Wb | K·Wb | H=2 | H=4 |
|---|---|---|---|---|
| 4096 | 64 | 262144 | PASS 6291 | PASS 5301 |
| 8192 | 64 | 524288 | PASS 10282 | calc |
| 256 | 256 | 65536 | — | PASS (H=32) 1308 |

---

## 3. The dispatch law

```
Wb == 64                        -> ALWAYS dispatches   (26/26 points, K = 512 … 8192)
Wb >  64 and K·Wb <=  65536     -> ALWAYS dispatches    (K=512/Wb=128, K=256/Wb=256)
Wb >  64 and K·Wb == 131072     -> ERRATIC, K-dependent (K=2048 only H<=4; K=1024 none; K=512 only H>=16)
Wb >  64 and K·Wb >= 262144     -> ALWAYS misses        (10/10 points)
```

`65536` int4 elements is `32768` bytes — **one CBUF bank** (12 banks × 32 KB). So:

* **the shipped `Wb = 131072/K` aims at TWO banks.** The comment in `i4/chain.c` calling 131072
  elements "one CBUF weight bank" is off by a factor of two, and the value it picks is precisely the
  erratic regime.
* `Wb = 64` means `NBc = Wc/64 = 1`, i.e. a **single 64-column output block per program**. That case
  never misses at any `K` tried, including `K·Wb = 524288`. So the wall is not weight capacity —
  it is specific to **multi-N-block programs**, whose output surface is 2-D (block stride
  `4·Hg·64` int16). `K·Wb` only looks like the law because `Wb>64` and large `K·Wb` coincide here.

---

## 4. It is a race, not a capacity law

Three independent pieces of evidence, all at `K=2048 N=2048 M=128 H=8 Wb=64`:

1. **The job is not "never started".** `ORK_MC_DIAG`'s census reports ~36% of the *written* cells
   still at the seed, scattered over 483 runs spanning the whole surface (`first=1024`,
   `last=317471`), with `submit_rc=0` on every core. Most programs in the accepted chain ran;
   individual ones dropped. A capacity violation cannot drop program #200 and run #201.
2. **Fewer cores makes it WORSE**: dropped fraction nc=3 36% → nc=2 43% → nc=1 49%. So it is not
   inter-core contention for DRAM or for the IOMMU; it tracks chain length within one core.
3. **A lower DRAM clock closes it** (1320 MHz passes 10/10 bit-identical) and a reset makes the
   identical job return bit-exact. Capacity laws are indifferent to DRAM clock.

### Nothing we can set moves it

Each measured at `K=2048 N=2048 M=128 H=8`, each left the miss unchanged:

| knob | result |
|---|---|
| `ORK_I4_WREUSE=0` (drop CBUF weight-reuse, `0x1040[13]`) | miss |
| `ORK_NPU_MC=1` / `=2` (serialize the cores) | miss, and WORSE drop fraction |
| `ORK_MOE_SRAM_SCRATCH=1` (regcmd/activation/task/output into the 956 KB on-chip NPU SRAM) | miss |
| `ORK_I4_DBNK=2` (double the CBUF data banks) | miss |
| `ORK_I4_BURST` sweep (`RK_CNA_DMA_CON0`) | miss — and *reducing* burst breaks the H=4 that works |
| NPU devfreq 1000 → 400 MHz (earlier) | miss at every step |
| `ORK_NO_PINGPONG=1` (submit flags `0x1` instead of `0x5`) | miss (H=4 stays correct, so the knob reached the hardware) |
| `ORK_I4_1010` (CNA `CONV_CON2`) | miss — **and it corrupts H=4 too**, so unlike int8 this register is NOT an inert perf hint on the int4 path; do not use it as a timing nudge |

**On the SRAM lead specifically:** the prior "separate port, NULL for NPU weight reads" finding was a
bandwidth measurement and did not rule this out, which is why it was retested. It is now ruled out
*for this failure*: staging the whole per-program working set (regcmd, activation, tasks, output)
on the second port changes nothing about whether the chain's programs land.

### The residual hole is one `K`

At `Wb=64`, every `K` reaches its full activation budget `H·K = 16384` — `K=512` at H=32, `K=1024`
at H=16, `K=4096` at H=4, `K=8192` at H=2 — **except `K=2048`, which stops at H=4 (`H·K = 8192`).**
That is one isolated `K`, not a monotone law, and it is the `K` production uses most.

It is a property of the whole `K=2048` row, not of one shape: `H=8` miscompares against the `H=4`
anchor at `N = 512 / 1024 / 2048 / 4096` (M=128) and at `M = 64 / 128 / 256` (N=2048) — eight
shapes, zero exceptions.

---

## 5. What this cost, and the fix

The geometry ladder (added 2026-10-10) recovers from these misses bit-exactly. But nothing recorded
that the part had already refused a geometry, so **the refused attempt was re-paid on every call**:

| shape (`N=2048 M=128`) | before | after | warm speedup |
|---|---|---|---|
| K=2048 | **15 860 µs** | **3 435 µs** | 4.6× |
| K=1024 | **15 857 µs** | **2 141 µs** | 7.4× |
| K=512 (never missed) | 1 301 µs | 1 249 µs | — |

Fix (`i4: remember the BCHAIN rung this part accepts, and probe for it cheaply`):

* `orki_i4_run_bchain_db` moved to `src/npu/i4/run.c` and given a per-part `(K,N) → rung` memo that
  only ever **tightens** — a lower rung is bit-exact, and the de-escalation path goes to `Wb=64`
  first, the one N-tile width every measured `K` accepts. A part that refuses nothing (`.236`, where
  the `orki_i4_hcap` table was measured) never writes an entry and pays nothing.
* `ladder_probe` on `ork_dyn_chain`: an attempt the caller can fall back from skips the six recover
  rounds (resetting and resubmitting a geometry this part will not take cannot make it accept) and
  caps its completion wait at 1 s. Learning a shape costs ~1.33 s instead of 15.9 s.

Two traps found while fixing it, both worth remembering:

* the reset before a retry must be conditioned on **having missed**, not on "we are past rung 0".
  Resetting on a memoized start costs a full `ACT_RESET` + cold re-warm — measured **216 ms per
  call**, which ate 98% of the win and looked exactly like the memo not working.
* a rung that is not a *different* geometry from the one above it must be skipped, or a shape
  records a rung it can never reach and every later call skips the attempt that works.

`make test` ALL PASS on `.235`, `tests/sbc_attest.txt` refreshed.

---

## 6. Geometry tuning beyond the ladder's answer: ≤5%, not shipped

| shape | ladder lands on | best measured | gain |
|---|---|---|---|
| K=2048 N=2048 M=128 | Wb=64 H=4 — 3435 µs | same | 0 |
| K=1024 | Wb=64 H=16 — 2141 µs | Wb=64 H=32 DBNK=2 — 2122 µs | 1% |
| K=512 | Wb=256 H=32 — 1249 µs | Wb=256 H=16 — 1257 µs | 0 |

Wall time here is `floor(M,N) + NT × ~2 µs`, with `NT = (N/Wb)·ceil(M/H)/nc` and a host-side floor of
roughly 2 ms at `M=128 N=2048` (seed + DMA sync + verify + de-tile of a ~700 KB tiled surface). So
`H` and `Wb` are the *same* lever — only their product matters — and at these shapes the floor, not
the batching factor, is what dominates. **Raising `H` further is not where the remaining time is.**

Making `DBNK=2` the default would require re-measuring all 25 `orki_i4_hcap` entries, since the
activation ceiling moves with it, for ~1%. Changing the default `Wb` to the one-bank value would
help `.235` and probably hurt `.236` (fewer, wider tiles = fewer programs there), and `.236` was not
available to check. Both are left alone; the memo makes the right choice per part at run time.

## 7. What would be worth trying next

* **Make `Wb` express 32 columns.** The de-tile is hard-wired to 64-column blocks
  (`NBc = Wc/64`, `Wmax = Wb/64`), and `Wb` clamps at 64 for that reason. If the DPU can write a
  32-column block, `K=2048`+ gets a sub-one-bank weight tile and plausibly its full `H=8`. This is
  the only untried structural lever that targets the residual hole.
* **Find out why a single 64-column block is immune.** The failure is specific to multi-block
  programs, which is a statement about the 2-D output surface, not about weight capacity. The
  `0x40xx` DPU `DST_N_DIMS`/`DATA_CUBE_NOTCH` programming for `Wc>64` is the place to look, with
  `drivers/accel/rocket`'s `rocket_registers.h` as the cross-reference.
* **Attack the ~2 ms host floor**, which is now the dominant term at every shape measured here.

## 8. Not worth pursuing

* NPU clock, DMA burst length, SRAM staging, weight-reuse, core count — all measured, all null for
  this failure (§4).
* Underclocking DRAM as a remedy: 1320 MHz + H=8 is 4183 µs against 2400 MHz + H=4 at 3503 µs.
* A per-die calibration table or a clock-aware geometry formula. There is no monotone ceiling to
  fit; the memo gets the same answer at run time with no table to maintain.
