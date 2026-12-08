---
name: cpu-performance
description: Host CPU/device path bench for x86 vs ARM. Use ./run.sh all-v2 for the new scene set; legacy launch/graph/operator/dispatch are removed. New scenes: dataloader/preprocess/tokenize/agent, numpy-compute/codec, h2d/d2h multi-size, pinned, pipeline, torch-ops, graph-layers. SPEC CPU 2017 remains separate.
---

# Host CPU path bench

```bash
cd host_cpu_bench
./run.sh all-v2 --backend npu --cpu-range 64-95 --agent-range 64-95 --link-range 64-67 --outdir bench-v2
./run.sh run --scene agent --cpu 0 --n 32 --iters 20 --label w24 --out w24-agent.json

# v2 CPU scenes (dependency check first):
./run.sh deps
./run.sh run --scene numpy-compute --cpu-range 64-95 --ops matmul,add,sum --out np.json
./run.sh run --scene codec --codec base64 --size 64M --cpu-range 64-67 --out c.json
./run.sh run --scene torch-ops --cpu-range 64-95 --out ops.json
./run.sh run --scene graph-layers --backend npu --graph-block transformer --cpu-range 64-95 --out g.json
./run.sh run --scene pinned --backend npu --sizes 1K,32K,512K,32M,512M --out p.json
./run.sh run --scene pipeline --backend npu --op add --size 32M --out pipe.json
./run.sh run --scene h2d --sizes 1K,32K,512K,32M,512M --out link.json
./run.sh run --scene agent --cpu-range 64-95 --out agent.json
./run.sh all-v2 --backend npu --cpu-range 64-95 --agent-range 64-95 --link-range 64-67 --outdir bench-v2

# STEP 1 (SPEC CPU 2017): only if the host already has it. Ask the user for the
# SPEC workdir (contains bin/runcpu + shrc), then run. Skip when absent.
./run.sh run --scene speccpu --spec-root /path/to/cpu2017 --label w24 --out w24-spec.json
# train uses reportable=0 (no auto test/ref); ref is the official reportable run.
# --spec-no-build only works reliably for train/test, not reportable ref.

./run.sh report w24.json
./run.sh compare w24.json other.json
./run.sh glossary
```

Scenes: speccpu (separate) · dataloader/preprocess/tokenize/agent · numpy-compute/codec · h2d/d2h multi-size · pinned/pipeline · torch-ops/graph-layers. Legacy launch/graph/operator/dispatch removed.
Score = `rate_mbs`. IPC/miss/mhz/cpu_util explain only.
Two totals: single-core CPU (`kind=cpu`), multi-core serving (`kind=mt`, the `agent` scene).
`agent` = concurrent serving micro-model: `--n` sessions pin to `--cpu..--cpu+n-1`, per turn encode + memory-bound decode + shared weights; sweep `--n` for scaling.
Device scenes need an idle card (util<5%, 0 compute procs, used mem<10% capacity); otherwise exit 4.
Cross-backend device comparison: `h2d`/`d2h` compare only when `host_mem` matches; `pipeline` compares by stage; `torch-ops` compares by op/shape; `graph-layers` compares graph vs graph. XPU is temporarily disabled; set `HOST_CPU_BENCH_ENABLE_XPU=1` to re-enable.
Reports also carry `host_info` (CPU model/sockets/cores, DIMM size/speed, NUMA, governor) and `report`/`compare` print hardware differences before scores.
Full text: `host_cpu_bench/README.md`.