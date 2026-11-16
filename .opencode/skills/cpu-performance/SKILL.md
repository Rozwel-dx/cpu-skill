---
name: cpu-performance
description: Host CPU path bench for x86 vs ARM. Single entry ./run.sh with subcommands run, report, compare, glossary, list.
---

# Host CPU path bench

```bash
cd host_cpu_bench
./run.sh run --scene preprocess --cpu 0 --iters 20 --label w24 --out w24.json
./run.sh report w24.json
./run.sh compare w24.json other.json
./run.sh glossary
```

Score = `rate_mbs`. IPC/miss/mhz/cpu_util explain only.
