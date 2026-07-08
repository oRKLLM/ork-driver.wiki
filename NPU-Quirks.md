# NPU Quirks & Gotchas

Hardware and `rknpu`-driver behaviours that are **silent, order-dependent, or counter-intuitive** — the kind that corrupt output or wedge the NPU without an obvious error, and that a fresh reader would otherwise re-derive the hard way. Each entry: the symptom, the root cause, and the guard ork-driver applies.

> Scope note: perf-tuning levers live in the [Optimization Roadmap](Optimization-Roadmap); register/encoding detail lives in the [regcmd ISA Reference](regcmd-ISA-Reference); userspace safety layers in [Robustness & Defensive Guards](Robustness-and-Defensive-Guards). This page is for *"you must do X first or it breaks, and nothing tells you"* traps.

---

## Multi-domain (>4 GiB) dma-buf import — three independent traps

The >4 GiB sliding window keeps weights resident across several 32-bit IOMMU domains (`n_domains`, `dom_activate` per submit — see [NPU IOVA 4 GiB cap](npu-iova-4gb-cap)). Weights beyond domain 0 are **imported** zero-copy (dma-heap `ALLOC` → `PRIME_FD_TO_HANDLE` → `MEM_CREATE`) rather than native `bcreate`. Three *separate* constraints bite on this path — all root-caused 2026-07-06. Reproducer: `tools/mc_import_probe.c`.

> ⚠️ **Validation trap first:** verify **both `C[0]` and `C[last]`** (and ideally a full CPU-ref compare). The corruption here frequently leaves `C[0]` (first output column) **correct** while wrecking `C[last]`. A probe that checks only `C[0]` gives a **false pass** — this misled the original diagnosis (`tools/chain_import_probe.c` checked only `C[0]` and "passed" while output was actually corrupt).

### Quirk 1 — imported weight into a *fresh* non-0 IOMMU domain corrupts (the subtle one)

- **Symptom:** an imported (dma-buf) weight in a non-0 domain produces **non-deterministic** wrong results — dropped K-partials, e.g. `C[last]=14336` then `16896` then `13312` across runs, expected `18944`. `rc=0`, no error, no wedge. Bad enough occasionally to wild-address → a 60 s NPU job timeout (`job abort, ret: -22`).
- **NOT a multi-core bug** (the tempting conclusion): forcing single-core still corrupts (core 0 alone: `C[0]=18432` wrong). The per-core `C[0]`-ok / `C[last]`-wrong pattern is just non-deterministic noise. **Native** weights on the same non-0 domain are always correct.
- **Root cause:** the `rknpu` driver lazily initialises a domain's IOVA allocator / page table on its **first buffer**. If that first buffer is an **imported dma-buf** (SG-list), the import's pages land on wrong/aliased IOVAs → the NPU reads garbage for some weight tiles. A **native** allocation exercises the domain-setup path correctly; imports after that are bit-exact.
- **Guard:** `ork_dom_prime(c, dom)` — one tiny (64 KB) **native `bcreate` per non-0 domain, before any import maps into it** (no submit needed; alloc alone establishes the domain). `dom_anchor[ORK_MAXDOM]`, once per domain (guarded), freed at teardown. Cost: 4 tiny allocs for a 7B, independent of chunking. Called at the top of `ork_mm_load_i8_import`.
- **Upstream:** looks like a genuine kernel first-buffer-domain-setup ordering bug (native-first works, import-first corrupts) — worth reporting / fixing in `rknpu_iommu_dma_map_sg` / the domain lazy-init; until then the anchor stays. Tracked as [Optimization Roadmap Tier 10c](Optimization-Roadmap#tier-10).

### Quirk 2 — too many imported mappings in one PC-chained submit → `errno=110`

- **Symptom:** a K-split submit that PC-chains many programs (e.g. `ffn_down` K=18944 → `task_number=19`), each referencing a **separately-imported** dma-buf mapping, is rejected: `RKNPU_SUBMIT` `errno=110` (`rc=-1`, `C=0`). The CDMA chain-walker can't traverse that many foreign SG-list mappings. Native `bcreate` chains of the same length are fine; ~6 imported mappings works, ~19 faults.
- **Guard:** **size-bounded chunked consolidation** — pack a weight's tiles into a handful of imported **chunks** (tiles are `chunk.dma+off` views), so a chain walks few mappings. `ork_mm_load_i8_import` `own_bufs[]`, `ORK_IMPORT_CHUNK_MB` (default 16 → down-proj ≈ 5 chunks).

### Quirk 3 — a single large import fails at IOMMU-map

- **Symptom:** importing a single dma-buf ≳ 16–64 MB fails at **`PRIME_FD_TO_HANDLE: Cannot allocate memory`** (16 MB OK, 64 MB ENOMEM; full 68 MB → `WEIGHT NULL`, an earlier variant hung the load R-state 571 s). The 32-bit domain's IOVA allocator can't find a contiguous range that large (fragmentation) — so it likely *shrinks as a domain fills*.
- **Guard:** the same chunking (Quirk 2) caps chunk size from *above*. **16 MB is a genuine sweet spot** bounded on both sides — per-tile (many mappings) trips Quirk 2; 64 MB trips Quirk 3. Cannot consolidate a weight into one buffer.

**Net:** with the anchor (Q1) + 16 MB chunks (Q2+Q3), the zero-copy multi-domain import path is correct at full multi-core speed — validated `mc_import_probe` 5/5 bit-exact and 7B forced-import multi-core `pp128 = 58.73 t/s`, no wedge.

---

## Other established quirks (cross-references)

- **int8 mode entry needs an NPU reset.** The first int8 submit wedges unless the NPU is reset when switching *into* int8 (fp16 cold-starts stale and the warmup handles it; int8 does not). `run()` issues `RKNPU_ACT_RESET` on the fp16→int8 transition, then re-warms. Mixing dtypes on one context works but each mode switch triggers a one-time re-warm. See `src/npu.c` `run()` and AGENTS.md §5.
- **Never `kill -9` an in-flight submit.** `SIGKILL` mid-`RKNPU_SUBMIT` wedges the NPU/IOMMU (and can corrupt SPI on a hard power-cut), forcing a reset/power-cycle. Use `SIGTERM` + drain, and `timeout` on board NPU commands. See AGENTS.md §3.
- **Weight-DMA amortization / M-tile ceiling.** Single-core int8 is weight-DMA-bound; the M-tile cap is the `0x1040` schedule limit `mg_max*64` (bit-exact), **not** an `R-1`/CBUF-resident-rows bound. See AGENTS.md "Weight-DMA amortization" and [regcmd ISA Reference](regcmd-ISA-Reference).
- **Output zero-copy (`ORK_ZC_OUT`) is unsafe under concurrent multi-core.** The per-core coherency `bsync`s aren't serialized across cores. Off by default. See AGENTS.md and [Optimization Roadmap Tier 7](Optimization-Roadmap#tier-7).
- **32-bit IOMMU = ~4 GiB per domain.** `rk_iommu` v2 "40-bit" is physical PTE reach, not IOVA width. See [NPU IOVA 4 GiB cap](npu-iova-4gb-cap).
- **Some int4-regcmd registers HARD-wedge the bus (kernel job-timeout can't recover; needs a power-cycle).** Found while fuzzing the int4 multi-M scheduler (Exp-2026-07-07). Distinct from a soft/compute hang — a bad value mis-programs a DMA/partition so the bus locks and even `sub.timeout` won't return; only a power cycle recovers. Confirmed hazards: `0x1001/0x4010` and `0x1001/0x4100` (PPU/DMA output config — arbitrary overrides slip the DMA), and the `0x201/0x11xx` CNA scratch region (e.g. `0x1104`, though that one proved *state-dependent* — inert in isolation, wedged only cumulatively). **These need follow-up RE** (why do they bus-lock? are they the IOMMU/output-stride/CBUF-partition controls?). The fuzzer (`tools/i4_multim_fuzz.c`) blacklists them (`i4_fuzz_blacklist.txt`) and skips the `0x11xx` range by default. See [Exp-2026-07-07-INT4-Multi-M-Schedule-RE](Exp-2026-07-07-INT4-Multi-M-Schedule-RE).
- **int4 native multi-M is CBUF-limited batch mode.** Reg `0x201/0x107c = K/16` enables a resident-activation batch: `rows/submit = min(M/2, 16384/K)` (activation budget) AND the per-core N-slice weight must fit `Ncore*K <= 131072` int4 (weight budget) — exceed either and far rows/blocks silently don't compute. int8 avoids this by *streaming* activations (its `0x1040` schedule, which corrupts int4). int4 streaming is unconfirmed (open RE). See the [RE Roadmap](Reverse-Engineering-Roadmap) "int4 STREAMING mode".
