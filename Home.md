# ork-driver Wiki

Reverse-engineering record and research notes for **[ork-driver](https://github.com/oRKLLM/ork-driver)**
— the clean-room userspace regcmd matmul library for the Rockchip NPU. The repo documents *how
the code works* (README, `docs/`); this wiki documents *what we discovered about the hardware
and why the driver is shaped this way*.

## Pages

- **[regcmd ISA Reference](regcmd-ISA-Reference)** — the consolidated reference: submission model,
  regcmd encoding, register meanings, the M-tiling scheduler, operand tile layouts, limits, state
  gotchas, methodology, and the documented dead-ends. **Start here.**
- **[Reverse-Engineering Roadmap](Reverse-Engineering-Roadmap)** — the milestone-by-milestone RE
  log: ISA decode → fp16/int8 GEMM → tiling/perf → transformer ops → a real model end-to-end.
- **[Feasibility Log](Feasibility-Log)** — the original engineering log (why raw regcmd instead of
  the closed `librknnrt`; the DRAM-throttle correction; the two compute routes).
- **[Performance](Performance)** — decode/prefill tok/s baselines (fp16 + int8), the
  bandwidth-bound-decode analysis, and the priority order of optimization levers.
- **[Recording Investigation Notes](Recording-Investigation-Notes)** — how to add findings here.

## Status

The driver runs a real model (`stories15M`) end-to-end (NPU matmul + CPU ops), NPU logits matching
a CPU-fp16 reference to ~0.01. **RK3588 validated**; RK3576 shares the ISA with inherited params
(needs on-device validation — see [Adding an SoC](https://github.com/oRKLLM/ork-driver/blob/main/docs/ADDING_AN_SOC.md)).

## Related (oRKLLM)

ork-driver spun out of [oRKLLM](https://github.com/oRKLLM/oRKLLM) (the LLM server that currently
ships on Rockchip's closed `librkllmrt`). The oRKLLM wiki keeps the `librkllmrt`/Eagle-3
investigations; the open-driver RE moved here.
