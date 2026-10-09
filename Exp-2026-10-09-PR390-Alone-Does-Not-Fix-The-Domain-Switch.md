# Exp-2026-10-09 — PR #390 alone does not fix the domain switch (DRAFT — bisect in progress)

> **STATUS: DRAFT.** The finding below is measured and stands. What is *not* yet known is **which**
> of `.236`'s ~49 extra working-tree hunks closes the gap. That bisect is running; this page will be
> completed when it resolves. Do not cite the "remaining suspects" section as settled.

## What was tested

A **second** RK3588 board, `10.3.0.235` (ROCK 5B+), was brought up specifically as a clean test bed
for the upstreamable series — see [Board Provisioning — ROCK 5B+](Board-Provisioning-Rock-5B-Plus).
It runs a kernel built from the **armbian** `rk-6.1-rkr5.1` tree at its last pure-armbian commit
(`1cd878b3ac49`) plus **exactly** the ten commits of
[PR #390](https://github.com/rockchip-linux/kernel/pull/390) (`rknpu-iommu-rework`), applied with
`git am --3way` with no conflicts and zero warnings in `rknpu`/`rockchip-iommu`:

```
3af228c8d rknpu: do not access NPU registers in the IRQ handler after power-off
aedcff95c rknpu: signal a job's fence when it is torn down without completing
f9d560fe4 rknpu: clamp the IOMMU domain reference count at zero
b3c37c1ab rknpu: release the IOMMU domain reference exactly once per job
ccee54256 rknpu: release the domain reference held by a job reaped on timeout
4aa7c465d iommu/rockchip: add an in-place domain switch and an MMU reprogram helper
1a253e696 rknpu: resolve the live IOMMU domain from the driver's own state
fe4671d77 rknpu: switch IOMMU domains without going through the IOMMU core
51c2f16b0 rknpu: reprogram the live IOMMU domain after a soft reset
23a11aeef rknpu: map dma-buf imports into the domain they will be used in
```

Stock armbian config otherwise — **no** SRAM enabler, **no** `FENCE`, and **none** of `.236`'s
diagnostic hunks. `uname -r` = `6.1.115-vendor-rk35xx-npu`. This is the first time the clean series
has been **booted and exercised**; the PR's own build status notes it had only ever been compiled
against `develop-6.1`, with runtime testing done on the armbian tree *carrying the full board state*.

## Result — the series boots and mostly works, but the domain switch still times out

ork-driver 1.0.165, `make test` under the guard, governors verified (DDR 2400 / A76 2400):

**Passing:** `TEST_BMM`, `test_offline_load`, `TEST_F16_LOAD`, `test_grouped_i8`, `SN3 GATE`,
`TEST_SSD_CHUNK`, `TEST_SSD_CHUNK_NPU`, `TEST_MODE_TRANSITION`, `TEST_BMM_FUSED`,
`STREAM INTERLEAVE`, `AFFINITY`.

**Failing — both the same root cause:**

```
ORKD_DOM_API: FAIL        domain=1 / domain=2 : run/pack FAIL
TEST_SLICE_RESCUE: FAIL   int4 rescue rc=-1
```

Kernel side, captured over netconsole (6 occurrences across the run):

```
RKNPU fdab0000.npu: RKNPU: switch iommu domain time out, failed to switch iommu domain, id: 1
RKNPU fdab0000.npu: RKNPU: rknpu_gem_object_create error
RKNPU: soft reset, num: 6
```

and userspace-side, `ork_dyn_end incomplete (doorbell miss)` with
`last-submit HW-busy(hw_elapse)=0 (0=>no work)` — the hardware never started the job.

`orkd_dom_api` is the catalogued minimal reproducer for this failure, so it reproduces exactly as
recorded. **The conclusion is therefore about the PR, not about new silicon behaviour: the ten
upstreamable commits are not sufficient on their own.** `.236` does not show this because it runs
`#59`, which carries ~49 further numbered hunks that exist in no branch.

**The board survived the run** — no panic, no reboot, NPU free afterwards, 0 faults in the guard's
window. So this is a correctness gap, not a stability one.

## A hypothesis this disproves

It was proposed earlier the same day that the failures were `#patch73` (an async job must own its own
power reference — a NONBLOCK submit whose completion IRQ is dropped because the NPU powered down
under it). **That looks wrong**, or at least not the whole story: the captured signature is the
IOMMU *domain switch* timing out and `rknpu_gem_object_create` failing, not a dropped completion on a
powered-down NPU. Recorded because the wrong hypothesis was stated before the capture existed.

## One thing the same run fixed

`TEST_F16COLSPLIT` **failed** on an earlier run of this same kernel at ork-driver 1.0.164, with three
shapes hitting `doorbell sentinel never landed`. At 1.0.165 it **passes**. Same board, same kernel;
the only variable is the library, so the
[fp16 K-slice fix](Exp-2026-10-09-fp16-K-Slice-and-the-Training-Step) resolves the fp16 doorbell
misses too, not just training throughput.

## Remaining suspects — NOT YET CONFIRMED

The wiki's [Kernel Modifications](Kernel-Modifications) numbers the board changes. Mapping them onto
the ten commits above, **Change 19** ("reclaim-and-retry on a domain-switch timeout — a stall stops
being fatal") and **Change 21** ("audit: every remaining `iommu_get_domain_for_dev()` caller — 4 more
stale-domain bugs") have no obvious counterpart in the series. Change 19 is *by its title* about
exactly the failure observed. That is a reading of titles, not of code, and it is what the bisect is
checking.

## Method notes

- `.235` is now a usable bisect bed: `panic=10` so a panic warm-reboots itself and the board returns
  unattended, `panic_on_oops=1`, and netconsole streaming to `10.3.0.239` so kernel output survives a
  crash without writing anything to the micro SD card. See the provisioning page.
- Raising the console loglevel to 7 (needed for netconsole to mirror ordinary messages) also floods
  the HDMI console, most visibly with `RKNPU: Get total_rw_amount is not supported on this device!`
  — a `LOG_WARN` in `rknpu_job.c` that fires when `config->amount_top == NULL` and then **returns 0**.
  It is benign and reads like a crash. Unbind the framebuffer console
  (`echo 0 > /sys/class/vtconsole/vtcon1/bind`) rather than lowering the loglevel, so netconsole
  keeps the diagnostics.
