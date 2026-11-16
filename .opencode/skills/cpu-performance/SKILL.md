---
name: cpu-performance
description: Host CPU/device path bench for x86 vs ARM. ./run.sh run|report|compare|glossary|list. CPU scenes plus h2d/d2h/launch/pipeline on an idle CUDA/Ascend card (exit 4 if none).
---

# Host CPU path bench

```bash
cd host_cpu_bench
./run.sh run --scene preprocess --cpu 0 --iters 20 --label w24 --out w24.json
./run.sh run --scene h2d --backend auto --cpu 0 --iters 20 --label w24 --out h2d.json
./run.sh report w24.json
./run.sh compare w24.json other.json
./run.sh glossary
```

Score = `rate_mbs`. IPC/miss/mhz/cpu_util explain only.
`tokenizer_init` is startup (not in overall).
Device scenes need an idle card (util<5%, 0 compute procs, used mem<1024MB); otherwise exit 4.
Full text: `host_cpu_bench/README.md`.
