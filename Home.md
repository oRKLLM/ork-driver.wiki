# ork-driver Wiki

Reverse-engineering record and research notes for **[ork-driver](https://github.com/oRKLLM/ork-driver)**
— the clean-room userspace `regcmd` matmul library for the Rockchip NPU. The main repository documents *how the code works* (README, `docs/`); this wiki documents *what we discovered about the hardware and why the driver is shaped this way*.

## Project Summary

The **ork-driver** project is an open-source, clean-room userspace implementation of a `regcmd` (register-command) matrix multiplication engine for the Rockchip NPU. By bypassing the proprietary, closed-source Rockchip runtime stack (`librknnrt` and `librkllmrt`), **ork-driver** provides deep hardware-level control, enabling highly-optimized execution directly on the NPU's custom compute cores.

### Technical Architecture & Achievements
* **Direct Userspace Control**: Avoids runtime overhead by compiling, preparing, and submitting raw register-command (`regcmd`) packets to the NPU's kernel driver.
* **Accuracy Alignment**: Verified end-to-end on real transformer architectures (e.g., Llama-2 `stories15M` loaded from FP16 weights), achieving near-perfect agreement with a worst-case logits discrepancy of $|Δ| \le 0.01$ compared to a pure CPU FP16 reference.
* **Quantization & Scheduling**: Features native multi-core execution scheduling, unified rolling ccache support for builds, and highly optimized weight-packing algorithms for `INT4` and `INT8` quantization.
* **Heterogeneous Hybrid Execution**: Prefills large batch matrices on NPU cores and dynamically delegates single-token decodes to CPU NEON cores, maximizing performance across distinct computation phases.

### Landmark Insights & Key Fixes
* **Weight-Residency Decode Bypass Bug**: Resolved a critical performance bottleneck where Turn 2+ cached resident weights bypassed the $M \ge \text{min\_m}$ gate, routing single-token decode ($M=1$) to the NPU. This triggered severe submission overhead (~$365\,\mu\text{s}$ floor per submit) and plummeted speeds to $0.5\text{--}1$ tok/s. Restoring strict $M \ge \text{min\_m}$ CPU NEON routing keeps decodes on CPU (fast, $15+$ tok/s).
  > [!TIP]
  > You can read the detailed milestone-by-milestone analysis of this fix in the [Reverse-Engineering Roadmap (Bug #4)](Reverse-Engineering-Roadmap#weight-residency-bug).

---

## Pages

- **[regcmd ISA Reference](regcmd-ISA-Reference)** — the consolidated reference: submission model,
  regcmd encoding, register meanings, the M-tiling scheduler, operand tile layouts, limits, state
  gotchas, methodology, and the documented dead-ends. **Start here.**
- **[Reverse-Engineering Roadmap](Reverse-Engineering-Roadmap)** — the milestone-by-milestone RE
  log: ISA decode → fp16/int8 GEMM → tiling/perf → transformer ops → a real model end-to-end.
- **[Feasibility Log](Feasibility-Log)** — the original engineering log (why raw regcmd instead of
  the closed `librknnrt`; the DRAM-throttle correction; the two compute routes).
- **[Performance](Performance)** — same-state tok/s vs `librkllmrt` (decode now ~96% via multi-core
  + full-K single-submit), the NPU/RAM-BW telemetry showing decode is idle/parallelism-bound (not
  memory-bound), and the optimization levers.
- **[Experiment Log](Experiment-Log)** — a running blog of NPU experiments across the open stack
  (ork-driver → ggml-ork → llama.cpp), most recent on top. Each entry has a benchmark table and links
  to a full writeup with the actual code (commit + symbol + env-knob), method, and verdict.
- **[Optimization Roadmap](Optimization-Roadmap)** — the prioritized next-steps for closing the
  open-vs-closed gap (prefill large-M multi-core; decode per-matmul submit; architectural), with
  status checkboxes and a progress log.
- **[Benchmark Standards & Methodology](Benchmark-Standards-and-Methodology)** — the canonical
  procedure every perf number must follow (same model, `llama-bench` warm, governors verified,
  prefill + decode, ≥2 runs, librkllmrt on the same `.rkllm`) and the env knobs for A/B arms.
- **[Heterogeneous Serving & Scheduling](Heterogeneous-Serving-and-Scheduling)** — design for
  splitting prefill/decode across NPU/GPU/CPU and multiplexing workloads (mechanism vs policy).
- **[Recording Investigation Notes](Recording-Investigation-Notes)** — how to add findings here.
- **[Robustness & Defensive Guards](Robustness-and-Defensive-Guards)** — userspace protection layers (memory overlap, register sanitization) to prevent IOMMU page faults and hardware wedges.

## Status

The driver runs a real model (`stories15M`) end-to-end (NPU matmul + CPU ops), NPU logits matching
a CPU-fp16 reference to ~0.01. **RK3588 validated**; RK3576 shares the ISA with inherited params
(needs on-device validation — see [Adding an SoC](https://github.com/oRKLLM/ork-driver/blob/main/docs/ADDING_AN_SOC.md)).

## Related (oRKLLM)

ork-driver spun out of [oRKLLM](https://github.com/oRKLLM/oRKLLM) (the LLM server that currently
ships on Rockchip's closed `librkllmrt`). The oRKLLM wiki keeps the `librkllmrt`/Eagle-3
investigations; the open-driver RE moved here.
