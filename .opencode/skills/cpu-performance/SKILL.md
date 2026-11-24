---
name: cpu-performance
description: Host CPU/device path bench for x86 vs ARM. ./run.sh run|torch|report|compare|glossary|list. CPU scenes (dataloader/preprocess/tokenize) scored single-core and agent serving micro-model scored multi-core (kind=mt); plus h2d/d2h/launch/operator on an idle CUDA/Ascend/XPU card (exit 4 if none). SPEC CPU 2017 step: source shrc + runcpu on an already-installed SPEC tree (ask user for the workdir; skip if absent).
---

# Host CPU path bench

```bash
cd host_cpu_bench
./run.sh run --scene all --backend auto --cpu 0 --iters 20 --label w24 --out w24-all.json
./run.sh run --scene agent --cpu 0 --n 32 --iters 20 --label w24 --out w24-agent.json
./run.sh torch --label w24 --out w24-torch.json      # real torch eager overhead (optional)

# STEP 1 (SPEC CPU 2017): only if the host already has it. Ask the user for the
# SPEC workdir (contains bin/runcpu + shrc), then run. Skip when absent.
./run.sh run --scene speccpu --spec-root /path/to/cpu2017 --size test --label w24 --out w24-spec.json

./run.sh report w24.json
./run.sh compare w24.json other.json
./run.sh glossary
```

Scenes: speccpu (step1) · dataloader (2) · h2d/d2h (3) · preprocess/launch/operator (4) · tokenize/agent (5).
Score = `rate_mbs`. IPC/miss/mhz/cpu_util explain only.
Two totals: single-core CPU (`kind=cpu`), multi-core serving (`kind=mt`, the `agent` scene).
`agent` = concurrent serving micro-model: `--n` sessions pin to `--cpu..--cpu+n-1`, per turn encode + memory-bound decode + shared weights; sweep `--n` for scaling.
Device scenes need an idle card (util<5%, 0 compute procs, used mem<10% capacity); otherwise exit 4.
Full text: `host_cpu_bench/README.md`.