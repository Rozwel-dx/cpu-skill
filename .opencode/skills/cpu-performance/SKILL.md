---
name: cpu-performance
description: Host CPU/device path bench for x86 vs ARM. ./run.sh run|torch|report|compare|glossary|list. CPU scenes (dataloader/preprocess/tokenize) scored single-core and agent serving micro-model scored multi-core (kind=mt); plus h2d/d2h/launch/graph/operator/dispatch on an idle CUDA/Ascend/PPU card (exit 4 if none; XPU temporarily disabled). launch/operator require the same method (real Add) on both sides; graph is 64-node Add graph replay (graph vs graph only); dispatch is the aligned async-copy dispatch floor for CUDA/Ascend/PPU. SPEC CPU 2017 step: source shrc + runcpu on an already-installed SPEC tree (ask user for the workdir; skip if absent).
---

# Host CPU path bench

```bash
cd host_cpu_bench
./run.sh run --scene all --backend auto --cpu 0 --iters 20 --label w24 --out w24-all.json
./run.sh run --scene agent --cpu 0 --n 32 --iters 20 --label w24 --out w24-agent.json
./run.sh torch --label w24 --out w24-torch.json      # real torch eager overhead (optional)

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

Scenes: speccpu (step1) · dataloader (2) · h2d/d2h (3) · preprocess/launch/graph/operator/dispatch (4) · tokenize/agent (5).
Score = `rate_mbs`. IPC/miss/mhz/cpu_util explain only.
Two totals: single-core CPU (`kind=cpu`), multi-core serving (`kind=mt`, the `agent` scene).
`agent` = concurrent serving micro-model: `--n` sessions pin to `--cpu..--cpu+n-1`, per turn encode + memory-bound decode + shared weights; sweep `--n` for scaling.
Device scenes need an idle card (util<5%, 0 compute procs, used mem<10% capacity); otherwise exit 4.
Cross-backend device comparison: `dispatch` is identical on CUDA/Ascend/PPU (async D2D x64 + sync); `h2d`/`d2h` compare only when `host_mem` matches; `launch`/`operator` compare only when `method=add` on both sides (PPU skips by default unless `HOST_CPU_BENCH_ADD_LIB` provider or explicit `--allow-copy-fallback`); `graph` is 64-node Add graph replay and compares only with another `graph`. XPU is temporarily disabled; set `HOST_CPU_BENCH_ENABLE_XPU=1` to re-enable.
PPU real Add: `providers/ppu_hb_add.cu`; `run.sh` auto-builds the provider for `launch`/`operator`/`graph` (manual: `bash providers/build_ppu.sh`, then set `HOST_CPU_BENCH_ADD_LIB`).
Reports also carry `host_info` (CPU model/sockets/cores, DIMM size/speed, NUMA, governor) and `report`/`compare` print hardware differences before scores.
Full text: `host_cpu_bench/README.md`.