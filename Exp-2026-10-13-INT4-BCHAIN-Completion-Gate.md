# Exp-2026-10-13 — the INT4 BCHAIN completion gate

Board 10.3.0.236 · kernel `6.1.115-vendor-rk35xx-fencefix` · DMC + A76 `performance`, verified before
and after · zero faults, zero wedges. Shipped as `911203b` (rebased `aeb50f7`), `make test` ALL PASS.

The motivating bound came from an `ORK_I4_BLOCKING` A/B in *Exp-2026-10-12 INT4-BCHAIN Dispatch
Envelope* §21: removing the seed and drain-verify made the call ~40% faster while miscomputing. This
page measures where that time actually is, attacks it, and records what is irreducible.

## 1. The phase breakdown — measured, not apportioned

`ORK_BCH_PROF=1`, cell **M=160 H=32, K=512 N=2048 Wb=320**, 6 iters × both orders, baseline ≈1470 µs:

| phase | µs/call | note |
|---|---|---|
| seed (mode 0, 3 cores parallel) | ~50 | |
| seed flush (kernel TO_DEVICE, **whole 4×-padded slot**) | ~37 | |
| submit ioctl | ~11 | |
| **mode-1 gate spin** | **~430** | ~1000 passes at 0.4 µs — it early-exits at the first sentinel, so this is *waiting*, not scanning |
| **gate sync** (kernel FROM_DEVICE, whole 4× slot, 6×/call) | **~145** | |
| **mode-3 full verify** (serial, ~2× per core) | **~365** | the first attempt fails on essentially every call |
| end sync | ~70 | a **duplicate** of the gate sync |
| de-tile (parallel pool) | ~128 | re-reads the cells the verify just read |

Ablation, medians over both orders: ship **1470** → verify removed **1082** (−26%) → no gate at all
(`ORK_I4_BLOCKING`, miscomputes) **1027** (−30%).

★ **Seed + flush + spin together are worth ~4%. The drain-verify is ~26% — essentially all of it.**
The per-poll `r·NBc·64` scan is cheap *because it early-exits*; the expense is the post-completion
full-surface verify, serialised across cores behind a kernel sync covering 4× the written cells, then
a second pass that re-reads the same cells to de-tile.

⚠ **Correction to §21's framing.** Its 1400 µs for `M=128 H=32` is the **pre-tail-heuristic**
geometry; `c2eb677` already re-tiles that cell to H=31, so the shipped baseline is ~1150–1250 and the
attainable-if-incorrect bound is **−27% to −33%, not −40%.**

## 2. ★★ A kernel fence IS available — and it is SLOWER. Do not build on it.

- `CONFIG_ROCKCHIP_RKNPU_FENCE=y` in the running kernel.
- `RKNPU_JOB_FENCE_OUT = 1<<4 = 0x10` (`drivers/rknpu/include/rknpu_ioctl.h:103`).
  `rknpu_submit_ioctl` calls `rknpu_fence_alloc` + `rknpu_fence_get_fd` and writes the fd back
  through the DRM_IOWR copy-out.
- **Worked first try, no reflash**: `fence_fd=4`, `poll() rc=1 revents=POLLIN`, waited 605–632 µs.
- ★ **This is what "fencefix" in `uname -r` means**: the running kernel carries a fix in
  `rknpu_job_free` that signals the fence with `-ETIMEDOUT` on the `rknpu_job_abort` /
  `timeout_clean` paths, so a waiter can distinguish a stall from a completion via
  `dma_fence_get_status()`.
- **But it measured 1613/1536 µs against ship 1430/1405 — 13% SLOWER.**

**Why, and this is the part to remember: the fence signals at `job_done`, and int4's DPU writeback
LAGS `job_done`.** So the entire drain-verify still runs afterwards, cold, with nothing overlapped,
while the `poll()` wake-up costs more than the 430 µs spin it replaced.

★ **The fence is a correct *completion* signal, not a *data-visible* signal. It cannot remove the
poll.** Recorded so nobody re-derives it.

## 3. What shipped

Three changes, none of which touch **what** the gate checks — only how it executes:

1. The mode-3 verify is **fanned out over the existing pool** (cores own disjoint scratch and disjoint
   column ranges of C). One fan-out per round, not one per core.
2. Modes 3/6 **invalidate exactly the lines a program wrote** (`dc civac` ×2 per 64-cell block, one
   `dsb ish`, then read) instead of a kernel FROM_DEVICE sync over the whole slot — 4× fewer lines and
   no ioctl. ★ **Fail-safe by construction:** a line that is somehow still stale reads back the *seed*,
   i.e. not-done. It can delay completion; it cannot declare it early.
3. A new **mode 6 fuses verify + de-tile into one pass**, making the separate de-tile and the
   duplicate whole-slot end-sync dead on the success path.

`ORK_BCH_SLOWGATE=1` restores the old path exactly, for A/B and bisect.

**Rejected after measurement:** a targeted `dc cvac` for the seed (`SELFCLEAN`) was a **loss** — the
kernel's range sync is cheaper because most of the 4× slot is clean. A verified-prefix **resume** was
neutral, because a failing verify already early-exits.

| cell (K=512 N=2048 Wb=320) | SLOWGATE (= old) | shipped | gain |
|---|---|---|---|
| M=128 H=32 | 1146 µs | **975** | **1.18×** |
| M=129 H=32 | 1210 | **973** | **1.24×** |
| M=160 H=32 | 1417 | **1231** | **1.15×** |
| M=160 H=31 | 1465 | **1225** | **1.20×** |

### Correctness, graded at a CALIBRATED sensitivity

A gate that returns early is silent, data-dependent corruption, so "it passed" means nothing without
knowing the detector's power. All of this is `i4_e2_probe` against an **absolute CPU int4×int4
reference**, full-random (`dm=1`), both orders, multiple seeds.

- **Negative control — no gate at all (`ORK_I4_BLOCKING`): caught in 5 of 12 runs / 5 of 240 graded
  iterations** (and 10/12 runs in a second 240-iteration sweep). So the detector catches a *missing*
  gate at ~2–4% per iteration.
- **Second negative control (`ORK_BCH_NOVERIFY`, mode-1 gate only): 240/240 bit-exact.** ⚠ **Honest
  limitation: this harness cannot demonstrate the drain-verify is load-bearing on these shapes.** It
  is kept because the shipped predicate is unchanged, not because this test proves it is needed.
- **Shipped build: 328 graded iterations bit-exact**, zero failures, plus `make test` ALL PASS on the
  exact committed tree.

## 4. How much of the bound is reachable — about half

Honest bound **−27% to −33%**; shipped takes **−13% to −19%**, i.e. **~50–55% of it**. What remains,
and why it is irreducible *while the gate stays sound*:

- **~160 µs — the drain-verify itself.** One full parallel pass over every written cell, plus ~3
  early-exiting retries while the DPU writeback catches up. **Mode-1 passing does not imply earlier
  programs are visible** — measured, not assumed: the first verify fails on essentially every call.
- **~90 µs — the seed and its flush.** Both already efficient; the targeted-clean alternative was worse.
- The spin is real hardware wait, and §2 shows a fence does not shorten it.

★ **The remaining ~13% is the cost of not trusting `job_done`.** The only lever that would *delete* it
rather than shrink it is an **out-of-band completion signal** — a cell the datapath provably cannot
produce, so one witness per program suffices. That is now the only item with meaningful headroom left
on this path, and it also removes the in-band `0x7fff` sentinel collision
(`ORK_DYN_SENT16` is a legitimate saturated output).

## 5. The `hcap−1` tail gate at `Wb=128` — both boards agree, lower it

`c2eb677` gated the tail-group heuristic on `Wb >= 256`. Production geometry, K=1024 → Wb=128,
N=2048, 6 iters both orders, pre-change gate so it is directly comparable with `.235`:

| M | H chosen (ON vs OFF) | tail-ON | tail-OFF | ON vs OFF |
|---|---|---|---|---|
| 64 | 15 vs 16 | 917 µs | 937 | **−2.1%** |
| 96 | 15 vs 16 | 1278 | 1339 | **−4.5%** |
| 128 | 16 vs 16 (A/A) | 1698 | 1678 | — |
| 160 | 16 vs 16 (A/A) | 2097 | 2206 | — |
| 192 | 16 vs 16 (A/A) | 2589 | 2519 | +2.8% (noise) |
| 256 | 16 vs 16 (A/A) | 3384 | 3409 | −0.7% (noise) |

At `Wb=128` the heuristic only *fires* at M=64 and M=96; the other rows are A/A controls and pin the
order-averaged noise band at roughly ±3%. Where it fires it is **−2.1% and −4.5%, the same sign as
`.235`'s 2.1–5.3%, and never a loss.** The earlier "`.236` null-not-loss" reading is consistent — it
was taken at M where the heuristic does not fire.

★ **Both boards agree in sign, so the gate should drop to `Wb >= 128`.** Not yet changed: it should
land as one coordinated edit carrying both boards' measurements.

★ **And a bigger adjacent finding:** the cost model's `gam = Wmax + Wmax/4` is **2** at `Wmax=2` and
**under-weights the measured tail there** — it declines H=15 at M=128 by a margin of 2 while the M=96
gain is 4.5%. **Recalibrating `gam` at narrow `Wb` is probably worth more than the gate change itself.**
