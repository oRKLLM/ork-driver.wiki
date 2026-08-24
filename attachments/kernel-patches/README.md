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
