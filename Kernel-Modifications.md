# Kernel Modifications (RK3588 board, 10.3.0.236)

**The board does NOT run a stock kernel.** Two changes are ours. Both were undocumented until 2026-08-24,
which made them a hidden variable in every board measurement taken before that date — including a
multi-day IOVA-leak investigation that concluded "kernel-side, not ours" while running a patched driver.

```
uname -r                     6.1.115-vendor-rk35xx-sram
built by                     root@7235a93dce00   <- docker container "kbuild" on the .239 colima VM
source tree                  kbuild:/root/linux-rockchip   (changes are UNCOMMITTED working-tree edits)
revert                       /boot/RESTORE_STOCK_KERNEL.sh  (two symlink flips, idempotent)
```

## Where the source lives

The build ran inside a stopped-but-intact docker container on the Colima VM at 10.3.0.239:

```sh
ssh 10.3.0.239 'export PATH=$PATH:/opt/homebrew/bin
  docker start kbuild
  docker exec kbuild sh -c "cd /root/linux-rockchip && git status --short && git diff"'
```

Both modifications are **uncommitted working-tree edits** — there is no commit to point at, which is why
they were invisible. `/root/kernel` is a second, unmodified tree.

## Change 1 — NPU SRAM enabler (`arch/arm64/boot/dts/rockchip/rk3588s.dtsi`)

Gives the NPU the on-chip SRAM that the video decoders normally own, and merges the two decoder regions
into one 956 KB block (`0xef000`).

```diff
 	rknpu: npu@fdab0000 {
 		compatible = "rockchip,rk3588-rknpu";
+		rockchip,sram = <&rkvdec0_sram>;

 	rkvdec0: rkvdec-core@fdc38000 {
-		rockchip,sram = <&rkvdec0_sram>;
 	rkvdec1: rkvdec-core@fdc48000 {
-		rockchip,sram = <&rkvdec1_sram>;

 		rkvdec0_sram: rkvdec-sram@0 {
-			reg = <0x0 0x78000>;
-		};
-		rkvdec1_sram: rkvdec-sram@78000 {
-			reg = <0x78000 0x77000>;
+			reg = <0x0 0xef000>;
 		};
```

Paired with `CONFIG_ROCKCHIP_RKNPU_SRAM=y` — the **only** config line differing from stock
(`# CONFIG_ROCKCHIP_RKNPU_SRAM is not set`).

**Why:** the NPU's on-chip SRAM reported 0 available; this hands it the decoders' 956 KB. **Cost:** rkvdec0
and rkvdec1 lose their SRAM — video decode is degraded/untested on this board.
**Verify live:** `/proc/device-tree/npu@fdab0000/rockchip,sram` exists.

## Change 2 — RKNPU domain-refcount leak on job timeout (`drivers/rknpu/rknpu_job.c`)

```diff
 static void rknpu_job_timeout_clean(struct rknpu_device *rknpu_dev, ...)
 			spin_unlock_irqrestore(&rknpu_dev->irq_lock, flags);
 
+			rknpu_iommu_domain_put(rknpu_dev); /* #patch: reap the domain ref this timed-out job
+			                                      leaked (job_done/job_abort put; timeout_clean
+			                                      forgot) -> fixes multi-domain switch wedge */
 			do {
 				schedule_work(&job->cleanup_work);
```

**Why:** `rknpu_job_done` and `rknpu_job_abort` release the IOMMU domain reference; `rknpu_job_timeout_clean`
did not, so every timed-out job leaked one — and a held reference blocks the next domain switch, which is
the multi-domain wedge.

**⚠ THIS PATCH IS A SUSPECT IN THE CURRENT LEAK (Tier 17).** It is an *added* `put`. If a path reaches
`timeout_clean` after the reference was already released, this is a **double-put** — the refcount underflows,
the domain is freed early, and a later unmap hits a stale domain, producing exactly the observed
`WARN_ON(unmapped != size)` in `__iommu_dma_unmap` and the never-reclaimed IOVA. The symptom it was written
to fix (`switch iommu domain time out`) is also the symptom still being observed, so it is either
incomplete or overcorrecting.

## Change 3 — RKNPU records no IOMMU domain for dma-buf imports (`drivers/rknpu/rknpu_gem.c`)

**This is the multi-domain IOVA leak.** Diff:
[`03-rknpu-import-domain-id.patch`](attachments/kernel-patches/03-rknpu-import-domain-id.patch).
Deployed 2026-08-24; backup of the pre-patch image is `/boot/vmlinuz-6.1.115-vendor-rk35xx-sram.pre03-bak`.

```c
 	rknpu_obj->dma_addr = sg_dma_address(sgt->sgl);
+	/* #patch: the sg above was mapped against the CURRENTLY attached domain.
+	 * Record it, or destroy unmaps from domain 0 and strands this IOVA. */
+	rknpu_obj->iommu_domain_id = rknpu_dev->iommu_domain_id;
```

Three driver facts combine into the bug:

1. `rknpu_gem_prime_import_sg_table()` never sets `iommu_domain_id`, and `rknpu_gem_init()` uses
   `kzalloc` — so every imported object is filed under **domain 0**.
2. Its sg table was mapped by `dma_buf_map_attachment()` during `PRIME_FD_TO_HANDLE`, against whichever
   domain happened to be **attached at that moment**.
3. `rknpu_gem_create_ioctl()` does `rknpu_gem_object_find(args->handle)` and **returns early on a hit**.
   `args->iommu_domain_id` is therefore **silently ignored for imports** — userspace passes the domain and
   the kernel drops it. There is no uABI way to make it stick.

`rknpu_gem_object_destroy()` then faithfully switches to the *recorded* id (0) and unmaps from the wrong
page table:

```
drm_release -> drm_gem_release -> idr_for_each -> rknpu_gem_object_destroy
  -> drm_prime_gem_destroy -> dma_buf_unmap_attachment -> __iommu_dma_unmap
WARNING: drivers/iommu/dma-iommu.c:691 __iommu_dma_unmap+0xb8/0x13c
```

The unmap silently does nothing and the IOVA in the real domain is stranded for the life of the boot.
Compare the freshly-allocated path, `rknpu_gem_object_create()`: it switches to the domain **first** and
*then* stamps `iommu_domain_id`. Correct. Only the import path has the gap.

**Why it looked like a multi-domain-only bug:** a single-domain process has the attached domain at 0,
matching the recorded 0, so the unmap hits the right table. The handles leak identically — they just
cost nothing.

### Measured, 0.8B, `ORK_DOMAINS_FORCE`, same binary either side

| | before (patch 01+02) | after (patch 03) |
|---|---|---|
| `WARN_ON` per multi-domain run | **30**, invariant across dtype / domain count / weight count | **0** |
| consecutive multi-domain runs before failure | **2** (3rd: `MEM_CREATE EFAULT` at 176 MB of 3900) | **5+**, no degradation |
| int8, 250 imports under non-zero domains | 30 | **0** |
| PPL | 36.3973 int4 / 17.5502 int8 | identical |

Userspace prediction check before patching: 26 imports performed under a non-zero domain vs 30 observed
WARNs — "requested domain" is only a proxy for "domain attached at PRIME_FD time", which is what actually
decides where the mapping lands.

Worth reporting upstream against both the vendor driver and `drivers/accel/rocket`.

## The three kernels on the board — a ready-made bisect

| image | SRAM | job.c patch | date |
|---|---|---|---|
| `vmlinuz-6.1.115-vendor-rk35xx` | ✗ | ✗ | stock |
| `vmlinuz-6.1.115-vendor-rk35xx-sram.prepatch-bak` | ✓ | ✗ | Jul 8 |
| `vmlinuz-6.1.115-vendor-rk35xx-sram.pre03-bak` | ✓ | ✓ | Aug 11 |
| `vmlinuz-6.1.115-vendor-rk35xx-sram` (**running**, +change 3) | ✓ | ✓ | Aug 24 |

`cmp` confirms the Aug 11 image differs from the Jul 8 backup, so `.prepatch-bak` is a genuine
**SRAM-without-the-patch** kernel. Booting all three against the same 27B run isolates which change (if
either) causes the leak — see [Tier 17](Optimization-Roadmap#tier-17).

## Reverting

`sudo sh /boot/RESTORE_STOCK_KERNEL.sh` repoints `/boot/Image` and `/boot/dtb` at the stock names. Nothing
was overwritten; stock kernel, initrd, dtb dir and modules are untouched. Idempotent. If an `-sram` kernel
fails to boot, the script documents a microSD rescue path (mount `/dev/nvme0n1p1`, chroot, run).

## Rules going forward

1. **Every kernel change gets an entry here, with its diff, before it is deployed.** Both of these ran for
   weeks as invisible variables.
2. **Commit them in the build tree.** They are uncommitted working-tree edits in a stopped container — one
   `docker rm` from being lost permanently, with no diff recoverable anywhere else.
3. **A board measurement is only comparable to another on the same kernel.** Record `uname -r` alongside any
   result that matters.
