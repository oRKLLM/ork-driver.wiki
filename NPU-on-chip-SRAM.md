# NPU on-chip SRAM (the "second memory interface")

The RK3588 SoC has a small on-chip **system SRAM** (`sram@ff001000`, **956 KB** = `0xef000`) that the
NPU can use as a DMA-able buffer alongside DRAM. This page records how to enable it, that it is usable,
and the (negative) result of the first lever we tried against it.

## Enabling it

Stock DietPi/Armbian vendor kernels ship it **disabled for the NPU** two ways at once:
1. `# CONFIG_ROCKCHIP_RKNPU_SRAM is not set` — the driver's SRAM support is compiled out.
2. The device tree hands the system SRAM to the **video decoder** (`rkvdec`), not the NPU.

So out of the box the driver reports **0 bytes** of NPU SRAM. Enabling it requires **rebuilding the
board's kernel** with two changes:
- Kernel config: `CONFIG_ROCKCHIP_RKNPU_SRAM=y` (the gate also needs `CONFIG_NO_GKI=y`, which vendor
  kernels set, and the NPU in IOMMU mode — the default).
- Device tree: give an SRAM region under the `mmio-sram` controller to the `rknpu` node via a
  `rockchip,sram = <&…>` phandle, and drop the conflicting `rkvdec` claim. Simplest (if you don't need
  hardware video decode): expand `rkvdec0_sram` to the whole `0xef000` region, remove `rkvdec1_sram` and
  both rkvdec `rockchip,sram` refs, and point `rknpu` at it.

Step-by-step (source pin: `armbian/linux-rockchip` branch `rk-6.1-rkr5.1` = 6.1.115; DietPi ships this
exact vendor kernel) is in the repo README, section **"Enabling the NPU on-chip SRAM"**. Verify with
`tools/sram_probe.c` (queries `RKNPU_GET_TOTAL_SRAM_SIZE`): `0` before, **978944 bytes (956 KB)** after.

## It is allocatable / usable

`tools/sram_alloc_probe.c` proves a real allocation lands on-chip: a 256 KB `MEM_CREATE` with
`RKNPU_MEM_TRY_ALLOC_SRAM` (flags `0x503` = `NON_CONTIGUOUS|CACHEABLE|IOMMU_LIMIT|TRY_ALLOC_SRAM`) reports
`sram_size = 256 KB`, the free pool drops by exactly 256 KB, a real IOVA (`0xfff80000`-range) is assigned,
and destroy restores the pool.

**Gotcha:** `iommu_domain_id` must be a real domain (e.g. `0`); the driver rejects `-1` from a fresh
context (`invalid iommu domain id: -1 … failed to switch iommu domain, ret: -22`). ork-driver's own packs
work because they resolve `-1 → ork_dom_default() = 0`. The driver maps cache(SRAM)+DDR into one IOVA
range (SRAM low, DDR high) via `rknpu_gem_alloc_buf_with_cache(RKNPU_CACHE_SRAM)`; a SRAM alloc is visible
in dmesg as `RKNPU: allocate iova start: 0xffc4xxxx` (the high SRAM IOVA range).

## Lever tried: stage int8 matmul weights in SRAM → NO speedup

Hypothesis: the single-core int8 matmul is weight-DMA-bound (each M-tile submit re-streams the whole
`K×N` weight from DRAM ~11 GB/s), so a weight tile resident in SRAM should cut the per-submit weight read.

Measured (governors pinned perf@2112 MHz, `mc_prof` A/B, `ORK_WEIGHT_SRAM` OR-ing `TRY_ALLOC_SRAM` into
the weight buffer alloc):

| shape | note | DRAM 1-core | SRAM 1-core |
|---|---|---|---|
| M=256, K=512, N=1024 | single M-tile (no re-stream) | 1100 µs | 1099 µs |
| M=4096, K=512, N=1024 | ~6 M-tiles, weight re-streamed 6× | 17373 µs | 17411 µs |

**Identical.** Why: submit ≈ 1783 µs for a 512 KB weight, but a DRAM read of 512 KB @ 11 GB/s is only
~47 µs — **<3 % of the submit**. The submit is bounded by fixed per-submit cost (ioctl/regcmd/bsync) and
the NPU's **on-chip CDMA→CBUF weight-load path**, whose rate is the same regardless of source memory —
**not DRAM bandwidth**. Fundamental tension: weights big enough to be genuinely DRAM-bandwidth-bound (real
LLM layers, MBs) **don't fit** in 956 KB; weights that fit are submit-overhead-bound. (Also plausible:
RK3588 `syssram` is not higher-bandwidth than LPDDR5.) The code hook was reverted; the enablement + probes
stayed (real capability).

## Where SRAM may still earn its keep

- **SDP/PPU LUTs + coefficient tables** — the SDP (regcmd domain `1001`) does LUT-based nonlinear
  activation; a custom LUT implements an arbitrary elementwise `f(x)` the NPU has no native op for. That is
  a small, hot, *resident* buffer — exactly SRAM's shape (residency/capability, not bandwidth). Blocked on
  the PPU compute-replay RE (see the PPU activation notes) — SRAM gives that effort an on-chip home.
- **Chained-pass scratch** — intermediates between composed regcmd passes.
- **RK3576** has a real 1 MB `nbuf` (RK3588's `nbuf_size = 0`); `RKNPU_MEM_TRY_ALLOC_NBUF` may behave
  differently there.

Not a lever for the int8 weight-DMA path.
