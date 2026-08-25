# RK3588 board kernel patches (10.3.0.236)

Working-tree diffs recovered 2026-08-24 from `kbuild:/root/linux-rockchip` — a **stopped docker container**
on the .239 Colima VM, where they existed as uncommitted edits and nowhere else. Exported here so a
`docker rm` cannot destroy them.

- `00-BASE-COMMIT.txt` — the armbian/linux-rockchip commit they apply on top of
- `01-rknpu-sram-enable.patch` — give the NPU the video decoders' 956 KB SRAM (pairs with
  `CONFIG_ROCKCHIP_RKNPU_SRAM=y`, the only config line differing from stock)
- `02-rknpu-timeout-domain-put.patch` — add the IOMMU domain `put` that `rknpu_job_timeout_clean` omits.
  **Suspect in the Tier 17 leak**: it is an *added* put, so a path that already released the reference makes
  it a double-put -> refcount underflow -> domain freed early -> `WARN_ON(unmapped != size)`.

Apply:

```sh
cd /root/linux-rockchip && git checkout 1cd878b3ac49
git apply 01-rknpu-sram-enable.patch 02-rknpu-timeout-domain-put.patch
```

Full context, rationale and revert procedure: [Kernel-Modifications](../Kernel-Modifications).

## 2026-08-25 additions (fence + progress watchdog)

Built and running on `10.3.0.236` as **`6.1.115-vendor-rk35xx-fence`** (installed ALONGSIDE the -sram
kernel: its own `/lib/modules` tree, selected by the `/boot/Image` + `/boot/dtb` symlinks; revert = point
them back at `*-vendor-rk35xx-sram`). Config delta vs the -sram kernel: **`CONFIG_ROCKCHIP_RKNPU_FENCE=y`**
(the fence path is fully implemented upstream but was compiled out) and
`CONFIG_LOCALVERSION="-vendor-rk35xx-fence"` — a distinct version deliberately, because the running kernel
was built with gcc 13.3.0, the board has 14.2, and `CONFIG_MODVERSIONS=y`.

- `04-rknpu-fence-signal-on-abort.patch` — a job torn down without completing (`rknpu_job_timeout_clean` /
  `rknpu_job_abort`) never reaches the `RKNPU_JOB_DONE` path, so its fence is never signalled and a waiter
  blocks for its own full timeout. Signal with `-ETIMEDOUT` in `rknpu_job_free` so the waiter wakes and can
  tell a stall from a completion. Also arms the watchdog on submit.
- `05-rknpu-progress-watchdog.patch` — 1 kHz per-core sampling of the PC completed-task counter, reporting
  "no task progress in N samples". **This is what root-caused the doorbell miss**: on every stall the
  counter reads `0x0` with the job >100 ms old, i.e. the job is accepted and NEVER DISPATCHES.
  Params: `wd_period_us` (0 disables), `wd_samples`; counters `wd_ticks/wd_seen_job/wd_pm_skip/wd_stalls`
  under `/sys/module/rknpu/parameters/`.

**POWER-SAFETY WARNING — read before touching the watchdog.** Two earlier versions were wrong:
reading NPU MMIO from the hrtimer hard-hung the board (external abort on a powered-down block, needs a
power cycle), and `pm_runtime_get_if_in_use()` on the parent device is NOT sufficient because this driver
keeps its own `power_refcount`/`power_lock` and puts the three per-core genpds (`genpd_dev_npu0/1/2`)
directly. The shipped version samples in PROCESS context holding `power_lock` (which `rknpu_power_off()`
must also take) and never calls `rknpu_power_get()` (that would power the NPU on just to read a counter).

Apply on top of 01+02+03. **Patch 03 will not apply with `git apply`/`patch`** — its hunk header is a bare
`@@` with no line numbers; apply it manually (see `~/kbuild/p03.py` on the board).
