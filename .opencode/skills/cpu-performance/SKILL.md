---
name: cpu-performance
description: Host CPU path bench for x86 vs ARM (preprocess first; H2D/D2H/launch/dataloader reserved). Use when comparing CPU capability for NPU host work, IPC plus wall time, or adding a new host-path scene.
---

# Host CPU path bench

Run `host_cpu_bench/` on the target Linux host. Score = `rate_mbs` / `seconds`. IPC, miss_rate, mhz, cpu_util explain only.

```bash
cd host_cpu_bench
./run.sh --scene preprocess --cpu 0 --iters 20
```

Same shape/iters on every machine. Bind one physical core. Do not rank with IPC×frequency.

Scenes: `preprocess` (implemented), `h2d` `d2h` `launch` `dataloader` `pipeline` (stubs in `scenes/stubs.c` + `src/registry.c`).
