# Exp-2026-10-09 — the fp16 colsplit's fixed per-call cost was whole-buffer cache maintenance

Board `10.3.0.236`, kernel **`6.1.115-vendor-rk35xx-fence`**. Governors verified before every timing:
DDR `performance` @2112 MHz, `cpu4..7` `performance` @2.4 GHz. Workload: `tools/train_tiny_e2e.c`,
one full forward+backward+AdamW step of a full-size Qwen3.5-0.8B hybrid, B=1 T=1024, `--gdn cpu`,
`taskset -c 4-7`, `OMP_NUM_THREADS=4`. Follows *Exp-2026-10-09 fp16 K-Slice and the Training Step* §6,
which found the cost and left it unattributed.

---

## 1. What the open item was

r105 measured a **fixed ~24 ms per `ork_f16_mm_run` call** that the 3-core colsplit path pays and the
single-core path does not, independent of shape — enough that one NPU core beat three by 1.49x end to
end (30.1 vs 44.9 s/step) and by 7.8x on attention. Three suspects were named and none confirmed: the
A gather, three `pthread_create`/join per call, and the single-threaded `Sk==1` copy-back.

## 2. The attribution

PLACEHOLDER-ATTRIBUTION

## 3. The mechanism

`orki_bsync()` syncs `b->size` — the **whole buffer**. The per-core colsplit scratch
(`c->maf[i]`, `c->mrc[i]`, `c->mtk[i]`, `c->mcc[i]`) is **high-water marked**: it only ever grows.
So every call is charged DMA cache maintenance over the widest shape the process has ever run, not
over the bytes in flight. `c->mrc[i]` is additionally pre-grown to a fixed 512-program chain (458 KB)
whatever the 2-6 programs a call actually emits.

What drove the high-water mark that high is its own bug. The fp16 arm resizes `maf[i]` and `mcc[i]`
to the requested shape and only THEN discovers the shape needs more than the 512-program chain cap,
at which point it bails and the matmul runs single-core anyway. The tall-M head gradient
(`M=248320 K=1024 N=1024`, 1411 programs) therefore left ~1.5 GB of `maf` and ~1 GB of `mcc`
allocated, in a 4 GiB domain, for a matmul that never used a byte of either — and every later
call's scratch sync was billed against it.

PLACEHOLDER-RESULTS

## 4. Reproducing

PLACEHOLDER-REPRO
