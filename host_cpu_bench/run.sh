#!/usr/bin/env bash
# Single entry: run | report | compare | glossary | list
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

py() {
  if command -v python3 >/dev/null 2>&1; then
    python3 "$@"
  else
    python "$@"
  fi
}

color_err() {
  if [[ "${HOST_CPU_BENCH_COLOR:-}" =~ ^(1|true|yes|on)$ ]] || [[ -t 2 && -z "${NO_COLOR:-}" && "${TERM:-}" != "dumb" ]]; then
    printf '\033[1;31m%s\033[0m\n' "$*" >&2
  else
    printf '%s\n' "$*" >&2
  fi
}

source_cann() {
  local f
  for f in \
    "${ASCEND_HOME_PATH:-}/set_env.sh" \
    /usr/local/Ascend/cann/set_env.sh \
    /usr/local/Ascend/cann-8.5.1/set_env.sh \
    /usr/local/Ascend/cann-8.5.0/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
    /usr/local/Ascend/cann-*/set_env.sh \
    /usr/local/Ascend/cann-*/aarch64-linux/bin/setenv.bash \
    /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/bin/setenv.bash \
    /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/bin/setenv.bash \
    /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash
  do
    if [[ -n "$f" && -f "$f" ]]; then
      set +u
      # shellcheck disable=SC1090
      . "$f" >/dev/null 2>&1 || true
      set -u
      return 0
    fi
  done
}

# Build the PPU Add provider on demand for launch/operator/graph. This keeps
# the common case zero-setup: `bash "$ROOT/run.sh" run --scene graph --backend ppu` just
# works when hgcc + the PPU SDK are present. Set HOST_CPU_BENCH_ADD_LIB to use
# a prebuilt provider, or HOST_CPU_BENCH_NO_AUTO_PROVIDER=1 to opt out.
ensure_ppu_provider() {
  [[ "${HOST_CPU_BENCH_NO_AUTO_PROVIDER:-0}" == "1" ]] && return 0
  [[ -n "${HOST_CPU_BENCH_ADD_LIB:-}" ]] && return 0
  [[ "${BACKEND:-}" == "ppu" || "${BACKEND:-}" == "auto" ]] || return 0
  case "${SCENE:-}" in
    launch|operator|graph|all) ;;
    *) return 0 ;;
  esac
  local a
  for a in "${EXTRA[@]:-}"; do
    [[ "$a" == "--allow-copy-fallback" ]] && return 0
  done
  if [[ "${BACKEND:-}" != "ppu" ]] && ! command -v ppu-smi >/dev/null 2>&1; then
    return 0
  fi
  local so="$ROOT/providers/libhbadd_ppu.so"
  if [[ -f "$so" ]]; then
    export HOST_CPU_BENCH_ADD_LIB="$so"
    return 0
  fi
  local cc="${PPU_CC:-hgcc}"
  if ! command -v "$cc" >/dev/null 2>&1; then
    return 0
  fi
  local log="$ROOT/providers/build_ppu.log"
  echo "PPU Add provider not found; building $so once..." >&2
  if bash "$ROOT/providers/build_ppu.sh" >"$log" 2>&1; then
    export HOST_CPU_BENCH_ADD_LIB="$so"
    echo "PPU Add provider: $so" >&2
  else
    echo "[warn] PPU provider build failed; see $log" >&2
    tail -n 20 "$log" >&2 || true
  fi
}

# Attach CPU/DIMM/NUMA/OS facts to a report so cross-machine comparisons can
# explain differences without rerunning the benchmark.
augment_hostinfo() {
  local f="${1:-}"
  [[ -n "$f" && -f "$f" ]] || return 0
  py "$ROOT/hostinfo.py" --augment "$f" >/dev/null 2>&1 \
    || echo "[warn] host_info augmentation failed for $f" >&2
}

usage() {
  cat <<'EOF'
host_cpu_bench v2 — Host/设备路径对比

Commands:
  run        跑单个场景，可落盘 JSON
  all-v2     一键跑新场景集（不含 SPEC；旧 launch/graph/operator/dispatch 已移除）
  deps       检查 numpy/torch/ffmpeg/zstd/gzip/tar
  report     解读一份 JSON，不打相对分
  compare    对比两份及以上 JSON
  glossary   指标和字段含义
  list       列出当前 C 场景
  help       本帮助

Scenes (--scene):
  speccpu | dataloader | preprocess | tokenize | agent
  numpy-compute | codec | torch-ops | small-ops | graph-layers | pinned | pipeline
  h2d/d2h 只通过 --sizes 使用（多 size 包装器）

常用参数及影响:
  --scene NAME     选择场景；all-v2 用独立命令，不再用 --scene all
  --backend NAME   cpu | auto | cuda | gpu | ascend | npu | ppu
                   C 设备场景用 ascend/ppu/cuda；torch 场景 ARM 用 npu，PPU 用 ppu（自动映射 cuda）
  --device N       使用哪张逻辑设备；-1=第一张空闲卡。PPU 用 CUDA_VISIBLE_DEVICES 映射时这里写 0
  --cpu N          单线程 C 场景绑定的逻辑核；-1 不绑；agent 里是 worker 起始核
  --cpu-range A-B  新 CPU/codec/numpy/torch 场景显式使用的 CPU 闭区间；agent 的 worker 数=区间大小
  --iters N        计时内循环轮数，不是重复实验次数；越大越稳、越久
  --repeats N      torch-ops/small-ops 独立测量轮数；结果取中位数，并记录 min/max
  --warmup N       计时前预热轮数，不计入 seconds
  --n --c --h --w  C 场景形状；dataloader/tokenize 里 n=文档数、h*w=每文档字节，preprocess 是 NCHW
  --native         用 -march=native 编译 C 场景；CPU 对比两边必须同开同关
  --sizes LIST     h2d/d2h/pinned 的数据量列表，如 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M
  --codec NAME     codec：base64 | gzip | zstd | tar.gz | tar.zst | video
  --size SIZE      codec 数据量，如 128M；影响耗时和带宽，不同 size 不能混比
  --ops LIST       numpy-compute / torch-ops 的算子，如 matmul,add,softmax
  --matrix N       numpy matmul 方阵大小
  --elements N     numpy elementwise/reduction 元素数
  --op NAME        pipeline 的算子：add | mul | relu
  --mode M         pinned：alloc | free | copy | both
  --host-mem M     pinned：pinned | pageable
  --graph-block B  graph-layers：transformer | cnn | mlp | attention
  --batch-size N   graph-layers batch
  --seq-len N      graph-layers 序列长度
  --dim N          graph-layers 隐藏维
  --heads N        graph-layers attention 头数
  --dtype D        float32 | float64
  --busy-pct N     压测前该核占用超过 N% 只告警（默认 5）
  --fail-if-busy   告警时退出码 3，不压测
  --out FILE       JSON 输出路径
  --label NAME     JSON 显示名

all-v2 参数:
  --backend NAME   同上；ARM 用 ascend，PPU 用 ppu
  --device N       C 设备场景用；PPU 建议 CUDA_VISIBLE_DEVICES=物理号 + --device 0
  --cpu-range A-B  CPU/agent/numpy/codec 使用的范围
  --agent-range A-B agent worker 范围；通常和 cpu-range 相同
  --link-range A-B h2d/d2h 包装器绑定的 CPU 范围；通常 2-4 个核
  --iters N        C 场景 iters（默认 20）
  --outdir DIR     结果目录；每个场景一个 JSON
  --quick          缩小参数做冒烟：C iters=2、codec 16M、link 到 32M、graph 只跑 mlp

SPEC CPU 2017 (仅 --scene speccpu):
  --spec-root DIR  SPEC 安装目录（含 bin/runcpu + shrc）
  --spec-size S    test | train | ref；test 只验证，train 无 scored ratio，ref 才是可比分
  --spec-suite S   intspeed(整数速度) | fpspeed(浮点速度) | intrate(整数吞吐) | fprate(浮点吞吐)
  --spec-iters N   runcpu 迭代次数（SPEC 需 >=3）
  --spec-threads N OpenMP 线程数；speed 用，rate 是每 copy 线程数（通常 1）
  --spec-copies N  仅 *rate；并发 copy 数，默认 1，多核吞吐需 >1
  --spec-timeout N 整次 runcpu 超时
  --spec-no-build  复用已编译 binary；train/test 可用，ref reportable 不适用

Examples（每个参数的影响见上方）:
  # ARM 全场景：16-30 共 15 个逻辑核、NPU7、20 iters
  ./run.sh all-v2 --backend ascend --device 7 \
    --cpu-range 16-30 --agent-range 16-30 --link-range 0-3 \
    --iters 20 --outdir bench-arm

  # PPU 全场景：物理 PPU2 映射为逻辑 0，CPU 64-79，20 iters
  CUDA_VISIBLE_DEVICES=2 ./run.sh all-v2 --backend ppu --device 0 \
    --cpu-range 64-79 --agent-range 64-79 --link-range 64-67 \
    --iters 20 --outdir bench-ppu

  # torch 单场景：只跑 add/matmul，3 iters，带 dispatch/device/sync 分步
  ./run.sh run --scene torch-ops --backend npu --device 7 \
    --ops add,matmul --iters 3 --cpu-range 16 --out torch-steps.json

  # 完整往返：top20 每个算子的 H2D/kernel/D2H 分阶段
  ./run.sh run --scene pipeline --backend npu --device 7 \
    --ops add,matmul,softmax --cpu-range 16-30 --out pipeline.json

  # 多 size 拷贝：必须给 --sizes；不同 size 分开记，不能平均
  ./run.sh run --scene h2d --backend ascend --device 7 \
    --sizes 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M --cpu-range 0-3 --out h2d-sizes.json

  # SPEC：test 只验证；train 的 ratio 为 --；ref 才是可比分
  ./run.sh run --scene speccpu --spec-root /path/cpu2017 \
    --spec-size test --label w24 --out w24-spec-test.json

  ./run.sh report bench-arm --pack bench-arm-report.tar.gz
  ./run.sh report ../../w24-spec.json --pack w24-spec-pack.tar.gz
  ./run.sh compare bench-arm bench-ppu
  ./run.sh compare bench-arm/torch-ops.json bench-ppu/torch-ops.json
EOF
}

cmd_run() {
  local SCENE="dataloader" BACKEND="cpu" CPU="0" ITERS="20" WARMUP="1" DEVICE="-1"
  local N=8 C=64 H=128 W=128 MARCH=""
  local CPU_RANGE="" CODEC="base64" CSIZE="64M" COPS="" GRAPH_BLOCK="transformer" DTYPE="float32"
  local VIDEO_SIZE="1280x720" VIDEO_SECONDS="2"
  local BATCH_SIZE="1" SEQ_LEN="512" DIM="1024" HEADS="8" MODE="both" OP="" HOST_MEM="pinned" TORCH_REPEATS="3"
  local SIZES="" DEVICE="-1" ITERS_EXPLICIT=0
  local OUT="" LABEL=""
  local BUSY_PCT="" FAIL_IF_BUSY=0
  local SPEC_SIZE="train" SPEC_SUITE="intspeed" SPEC_ROOT=""
  local SPEC_ITERS="3" SPEC_COPIES="1" SPEC_THREADS="" SPEC_NO_BUILD=0 SPEC_TIMEOUT_ARG="" SPEC_FROM_RESULT=""
  local EXTRA=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --scene) SCENE="$2"; shift 2;;
      --backend) BACKEND="$2"; shift 2;;
      --cpu) CPU="$2"; shift 2;;
      --cpu-range) CPU_RANGE="$2"; shift 2;;
      --codec) CODEC="$2"; shift 2;;
      --size) CSIZE="$2"; shift 2;;
      --ops) COPS="$2"; shift 2;;
      --op) OP="$2"; shift 2;;
      --graph-block) GRAPH_BLOCK="$2"; shift 2;;
      --video-size) VIDEO_SIZE="$2"; shift 2;;
      --video-seconds) VIDEO_SECONDS="$2"; shift 2;;
      --batch-size) BATCH_SIZE="$2"; shift 2;;
      --seq-len) SEQ_LEN="$2"; shift 2;;
      --dim) DIM="$2"; shift 2;;
      --heads) HEADS="$2"; shift 2;;
      --dtype) DTYPE="$2"; shift 2;;
      --iters) ITERS="$2"; ITERS_EXPLICIT=1; shift 2;;
      --repeats) TORCH_REPEATS="$2"; shift 2;;
      --warmup) WARMUP="$2"; shift 2;;
      --n) N="$2"; shift 2;;
      --c) C="$2"; shift 2;;
      --h) H="$2"; shift 2;;
      --w) W="$2"; shift 2;;
      --native) MARCH=native; EXTRA+=(--native); shift;;
      --allow-copy-fallback) EXTRA+=(--allow-copy-fallback); shift;;
      --out) OUT="$2"; EXTRA+=(--out "$2"); shift 2;;
      --outdir|--out-dir)
        echo "error: 'run' uses --out FILE; 'all-v2' uses --outdir DIR" >&2
        exit 2;;
      --label) LABEL="$2"; EXTRA+=(--label "$2"); shift 2;;
      --busy-pct) BUSY_PCT="$2"; EXTRA+=(--busy-pct "$2"); shift 2;;
      --fail-if-busy) FAIL_IF_BUSY=1; EXTRA+=(--fail-if-busy); shift;;
      --device) DEVICE="$2"; EXTRA+=(--device "$2"); shift 2;;
      --sizes) SIZES="$2"; shift 2;;
      --mode) MODE="$2"; shift 2;;
      --host-mem) HOST_MEM="$2"; shift 2;;
      --spec-size) SPEC_SIZE="$2"; shift 2;;
      --spec-suite) SPEC_SUITE="$2"; shift 2;;
      --spec-root) SPEC_ROOT="$2"; shift 2;;
      --spec-iters) SPEC_ITERS="$2"; shift 2;;
      --spec-threads) SPEC_THREADS="$2"; shift 2;;
      --spec-copies) SPEC_COPIES="$2"; shift 2;;
      --spec-timeout) SPEC_TIMEOUT_ARG="$2"; shift 2;;
      --spec-no-build) SPEC_NO_BUILD=1; shift;;
      --spec-from-result) SPEC_FROM_RESULT="$2"; shift 2;;
      --list) EXTRA+=(--list); shift;;
      -h|--help)
        usage
        exit 0;;
      --) shift; EXTRA+=("$@"); break;;
      *) EXTRA+=("$1"); shift;;
    esac
  done

  case "$SCENE" in
    launch|graph|operator|dispatch|all)
      echo "error: --scene $SCENE 已移除；请用 all-v2 / torch-ops / graph-layers / pipeline" >&2
      exit 2;;
  esac

  # h2d/d2h 只保留多 size 包装器；单 size 入口已移除
  if [[ "$SCENE" == "h2d" || "$SCENE" == "d2h" ]]; then
    if [[ -z "$SIZES" ]]; then
      echo "error: --scene $SCENE 需要 --sizes（例如 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M）" >&2
      exit 2
    fi
  fi

  # agent uses the explicit range as its worker set; other C scenes keep the
  # legacy single --cpu. New Python scenes consume --cpu-range directly.
  if [[ -n "$CPU_RANGE" && "$SCENE" == "agent" ]]; then
    if [[ "$CPU_RANGE" == *","* || "$CPU_RANGE" != *-* ]]; then
      echo "error: --scene agent needs a contiguous --cpu-range START-END" >&2
      exit 2
    fi
    local R_LO="${CPU_RANGE%-*}" R_HI="${CPU_RANGE#*-}"
    CPU="$R_LO"
    N=$((R_HI - R_LO + 1))
  fi

  if [[ -n "$SIZES" && ( "$SCENE" == "h2d" || "$SCENE" == "d2h" ) ]]; then
    source_cann
    ensure_ppu_provider
    if [[ -z "$OUT" ]]; then
      echo "error: --scene $SCENE --sizes needs --out FILE" >&2
      exit 2
    fi
    local LINK_ITERS=0
    [[ "$ITERS_EXPLICIT" == 1 ]] && LINK_ITERS="$ITERS"
    local L_ARGS=(--scene "$SCENE" --sizes "$SIZES" --iters "$LINK_ITERS"
                  --backend "$BACKEND" --device "$DEVICE" --cpu "$CPU" --label "$LABEL" --out "$OUT")
    [[ -n "$CPU_RANGE" ]] && L_ARGS+=(--cpu-range "$CPU_RANGE")
    echo "cmd: python link_sizes.py ${L_ARGS[*]}"
    py link_sizes.py "${L_ARGS[@]}"
    exit $?
  fi

  case "$SCENE" in
    numpy-compute|codec|torch-ops|small-ops|graph-layers|pinned|pipeline)
      source_cann
      if [[ -z "$CPU_RANGE" ]]; then
        if [[ "$CPU" != -1 ]]; then
          CPU_RANGE="$CPU-$CPU"
        else
          echo "error: --scene $SCENE needs --cpu-range START-END" >&2
          exit 2
        fi
      fi
      local P_ARGS=(--scene "$SCENE" --iters "$ITERS" --cpu-range "$CPU_RANGE"
                    --label "$LABEL" --backend "$BACKEND" --dtype "$DTYPE")
      [[ "$DEVICE" != "-1" ]] && P_ARGS+=(--device "$DEVICE")
      [[ -n "$OUT" ]] && P_ARGS+=(--out "$OUT")
      [[ -n "$CODEC" ]] && P_ARGS+=(--codec "$CODEC")
      [[ -n "$CSIZE" ]] && P_ARGS+=(--size "$CSIZE")
      [[ -n "$COPS" ]] && P_ARGS+=(--ops "$COPS")
      [[ -n "$GRAPH_BLOCK" ]] && P_ARGS+=(--graph-block "$GRAPH_BLOCK")
      [[ -z "$SIZES" ]] && SIZES="1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M"
      P_ARGS+=(--sizes "$SIZES" --mode "$MODE" --repeats "$TORCH_REPEATS")
      P_ARGS+=(--op "$OP" --host-mem "$HOST_MEM")
      P_ARGS+=(--video-size "$VIDEO_SIZE" --video-seconds "$VIDEO_SECONDS"
                --batch-size "$BATCH_SIZE" --seq-len "$SEQ_LEN" --dim "$DIM" --heads "$HEADS")
      echo "cmd: python compute_bench.py ${P_ARGS[*]}"
      py compute_bench.py "${P_ARGS[@]}"
      exit $?
      ;;
  esac

  local want_spec=0 want_c=0
  case "$SCENE" in
    speccpu) want_spec=1;;
    all) want_c=1;;
    *) want_c=1;;
  esac

  local SPEC_RC=0 C_RC=0
  local SPEC_JSON="" C_JSON=""

  if [[ "$want_spec" == 1 ]]; then
    if [[ -n "$OUT" ]]; then
      if [[ "$want_c" == 1 ]]; then
        SPEC_JSON="${OUT}.spec.json"
      else
        SPEC_JSON="$OUT"
      fi
    else
      SPEC_JSON=$(mktemp /tmp/host-cpu-bench-spec.XXXXXX.json)
    fi
    local SPEC_ARGS=(--suite "$SPEC_SUITE" --size "$SPEC_SIZE" --iters "$SPEC_ITERS" --copies "$SPEC_COPIES" --out "$SPEC_JSON")
    [[ -n "$SPEC_THREADS" ]] && SPEC_ARGS+=(--threads "$SPEC_THREADS")
    [[ -n "$SPEC_TIMEOUT_ARG" ]] && SPEC_ARGS+=(--timeout "$SPEC_TIMEOUT_ARG")
    [[ -n "$LABEL" ]] && SPEC_ARGS+=(--label "$LABEL")
    [[ -n "$SPEC_ROOT" ]] && SPEC_ARGS+=(--root "$SPEC_ROOT")
    [[ -n "$BUSY_PCT" ]] && SPEC_ARGS+=(--busy-pct "$BUSY_PCT")
    [[ "$FAIL_IF_BUSY" == 1 ]] && SPEC_ARGS+=(--fail-if-busy)
    [[ "$SPEC_NO_BUILD" == 1 ]] && SPEC_ARGS+=(--no-build)
    [[ -n "$SPEC_FROM_RESULT" ]] && SPEC_ARGS+=(--from-result "$SPEC_FROM_RESULT")
    [[ "$SCENE" == all ]] && SPEC_ARGS+=(--allow-skip)
    echo "cmd: python speccpu.py ${SPEC_ARGS[*]}"
    set +e
    py speccpu.py "${SPEC_ARGS[@]}"
    SPEC_RC=$?
    set -e
    if [[ "$want_c" != 1 ]]; then
      augment_hostinfo "$OUT"
      exit "$SPEC_RC"
    fi
  fi

  if [[ "$want_c" == 1 ]]; then
    source_cann
    ensure_ppu_provider

    # Rebuild if the toolchain/environment changed (e.g. compiled on the host,
    # then run inside a container with a different glibc). `make` alone only
    # looks at file timestamps, so it would silently reuse a stale binary.
    # NOTE: avoid `... | head -n1` here — with `set -euo pipefail` the writer
    # gets SIGPIPE and the script would exit 141.
    local GCCV=""
    GCCV="$(gcc -dumpfullversion 2>/dev/null || gcc -dumpversion 2>/dev/null || echo unknown)"
    local LDD_FULL=""
    LDD_FULL="$(ldd --version 2>/dev/null || true)"
    local LIBCV="${LDD_FULL%%$'\n'*}"
    LIBCV="${LIBCV:-unknown}"
    local STAMP="gcc=${GCCV}|libc=${LIBCV}|MARCH=${MARCH}"
    if [[ -f .build-stamp ]] && [[ "$(cat .build-stamp 2>/dev/null)" != "$STAMP" ]]; then
      echo "build env changed; clean rebuild"
      make -s clean
    fi
    make -s MARCH="$MARCH"
    printf '%s\n' "$STAMP" > .build-stamp

    local BIND=(env)
    local BIND_SPEC="$CPU"
    if [[ "$SCENE" == "agent" && "$CPU" != -1 && "$N" -gt 1 ]]; then
      BIND_SPEC="$CPU-$((CPU + N - 1))"
    fi
    if [[ "$CPU" != -1 ]] && command -v numactl >/dev/null 2>&1 && numactl --show >/dev/null 2>&1; then
      BIND=(numactl --physcpubind="$BIND_SPEC" --localalloc)
    elif [[ "$CPU" != -1 ]] && command -v taskset >/dev/null 2>&1; then
      BIND=(taskset -c "$BIND_SPEC")
    fi

    local C_SCENE="$SCENE"
    local C_EXTRA=("${EXTRA[@]}")
    if [[ "$want_spec" == 1 && "$SCENE" == all && -n "$OUT" ]]; then
      C_JSON="${OUT}.c.json"
      C_EXTRA=()
      local skip_next=0
      local a
      for a in "${EXTRA[@]}"; do
        if [[ "$skip_next" == 1 ]]; then
          skip_next=0
          continue
        fi
        if [[ "$a" == --out ]]; then
          skip_next=1
          continue
        fi
        C_EXTRA+=("$a")
      done
      C_EXTRA+=(--out "$C_JSON")
    fi

    echo "cmd: ${BIND[*]} ./host-cpu-bench --scene $C_SCENE --backend $BACKEND --cpu $CPU --iters $ITERS ${C_EXTRA[*]}"
    set +e
    "${BIND[@]}" ./host-cpu-bench \
      --scene "$C_SCENE" \
      --backend "$BACKEND" \
      --cpu "$CPU" \
      --iters "$ITERS" \
      --warmup "$WARMUP" \
      --n "$N" --c "$C" --h "$H" --w "$W" \
      "${C_EXTRA[@]}"
    C_RC=$?
    set -e
  fi

  if [[ "$want_spec" != 1 ]]; then
    augment_hostinfo "$OUT"
  fi

  if [[ "$want_spec" == 1 && "$want_c" == 1 && -n "$OUT" && -n "$SPEC_JSON" && -n "$C_JSON" ]]; then
    py speccpu.py --merge "$SPEC_JSON" "$C_JSON" --merge-out "$OUT"
    rm -f "$SPEC_JSON" "$C_JSON"
    echo "wrote $OUT"
  fi
  if [[ "$want_spec" == 1 && "$want_c" == 1 ]]; then
    augment_hostinfo "$OUT"
  fi

  if [[ "$C_RC" != 0 ]]; then
    exit "$C_RC"
  fi
  exit "$SPEC_RC"
}

cmd_all_v2() {
  local BACKEND="auto" CPU_RANGE="0-31" AGENT_RANGE="" LINK_RANGE="0-3"
  local ITERS="20" TORCH_REPEATS="3" OUTDIR="" DEVICE="-1" QUICK=0 SKIP_PP=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --backend) BACKEND="$2"; shift 2;;
      --cpu-range) CPU_RANGE="$2"; shift 2;;
      --agent-range) AGENT_RANGE="$2"; shift 2;;
      --link-range) LINK_RANGE="$2"; shift 2;;
      --iters) ITERS="$2"; shift 2;;
      --repeats) TORCH_REPEATS="$2"; shift 2;;
      --outdir) OUTDIR="$2"; shift 2;;
      --device) DEVICE="$2"; shift 2;;
      --quick) QUICK=1; shift;;
      --skip-pinned-pipeline) SKIP_PP=1; shift;;
      -h|--help)
        cat <<'EOF'
all-v2: run the new scene set (no SPEC, no replaced legacy launch/dispatch/operator/graph-add/single-size h2d/d2h)

  ./run.sh all-v2 --backend ascend --cpu-range 0-31 --agent-range 0-95 \
      --link-range 0-3 --iters 20 --outdir bench-arm
  ./run.sh all-v2 --backend ppu   --cpu-range 64-95 --agent-range 64-95 \
      --link-range 64-67 --outdir bench-ppu

Options: --backend auto|ascend|npu|ppu  --cpu-range  --agent-range  --link-range
         --iters N  --repeats N  --outdir DIR  --device N  --quick  --skip-pinned-pipeline
EOF
        exit 0;;
      *) echo "unknown all-v2 option: $1" >&2; exit 2;;
    esac
  done
  [[ -n "$AGENT_RANGE" ]] || AGENT_RANGE="$CPU_RANGE"
  [[ -n "$OUTDIR" ]] || OUTDIR="bench-v2-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$OUTDIR"

  local C_BACKEND="$BACKEND" PY_BACKEND="cpu"
  if [[ "$BACKEND" == "auto" ]]; then
    if command -v ppu-smi >/dev/null 2>&1; then
      C_BACKEND="ppu"; PY_BACKEND="ppu"
    elif command -v npu-smi >/dev/null 2>&1; then
      C_BACKEND="ascend"; PY_BACKEND="npu"
    else
      C_BACKEND="auto"; PY_BACKEND="cpu"
    fi
  elif [[ "$BACKEND" == "ascend" || "$BACKEND" == "npu" ]]; then
    C_BACKEND="ascend"; PY_BACKEND="npu"
  elif [[ "$BACKEND" == "ppu" ]]; then
    C_BACKEND="ppu"; PY_BACKEND="ppu"
  else
    C_BACKEND="$BACKEND"; PY_BACKEND="cpu"
  fi

  local SIZES="1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M" CODEC_SIZE="128M"
  local TORCH_ITERS="3" NUMPY_ITERS="3" NUMPY_MATRIX="2048" NUMPY_ELEMS="16777216"
  local GRAPH_BLOCKS="transformer cnn mlp attention"
  if [[ "$QUICK" == 1 ]]; then
    SIZES="1K,32K,512K,32M"; CODEC_SIZE="16M"
    TORCH_ITERS="1"; NUMPY_ITERS="1"; NUMPY_MATRIX="512"; NUMPY_ELEMS="1000000"
    GRAPH_BLOCKS="mlp"
  fi

  local CPU_START="${CPU_RANGE%%-*}"
  local FAIL=0 N=0
  run_one() {
    local name="$1"; shift
    N=$((N + 1))
    echo "=== [$N] $name"
    if "$@"; then
      echo "=== [$N] $name OK"
    else
      echo "=== [$N] $name FAILED" >&2
      FAIL=$((FAIL + 1))
    fi
  }

  source_cann
  echo "=== dependency preflight"
  if ! py compute_bench.py --check-deps; then
    color_err "ERROR: required dependencies missing; aborting all-v2"
    exit 2
  fi

  echo "all-v2 backend=$BACKEND C=$C_BACKEND py=$PY_BACKEND out=$OUTDIR"
  echo "cpu_range=$CPU_RANGE agent_range=$AGENT_RANGE link_range=$LINK_RANGE iters=$ITERS quick=$QUICK"

  # CPU scenes with no replaced equivalent
  run_one dataloader bash "$ROOT/run.sh" run --scene dataloader --backend cpu --cpu "$CPU_START" --iters "$ITERS" --device "$DEVICE" --out "$OUTDIR/dataloader.json"
  run_one preprocess bash "$ROOT/run.sh" run --scene preprocess --backend cpu --cpu "$CPU_START" --iters "$ITERS" --device "$DEVICE" --out "$OUTDIR/preprocess.json"
  run_one tokenize bash "$ROOT/run.sh" run --scene tokenize --backend cpu --cpu "$CPU_START" --iters "$ITERS" --device "$DEVICE" --out "$OUTDIR/tokenize.json"
  run_one agent bash "$ROOT/run.sh" run --scene agent --backend cpu --cpu-range "$AGENT_RANGE" --iters "$ITERS" --device "$DEVICE" --out "$OUTDIR/agent.json"

  # multi-size link (replaces single-size h2d/d2h)
  local LINK_EXTRA=()
  [[ "$DEVICE" != "-1" ]] && LINK_EXTRA+=(--device "$DEVICE")
  run_one h2d-sizes bash "$ROOT/run.sh" run --scene h2d --backend "$C_BACKEND" --sizes "$SIZES" \
    --cpu-range "$LINK_RANGE" "${LINK_EXTRA[@]}" --out "$OUTDIR/h2d-sizes.json"
  run_one d2h-sizes bash "$ROOT/run.sh" run --scene d2h --backend "$C_BACKEND" --sizes "$SIZES" \
    --cpu-range "$LINK_RANGE" "${LINK_EXTRA[@]}" --out "$OUTDIR/d2h-sizes.json"

  # new CPU compute / codec
  run_one numpy bash "$ROOT/run.sh" run --scene numpy-compute --cpu-range "$CPU_RANGE" \
    --ops matmul,add,mul,exp,tanh,sum --matrix "$NUMPY_MATRIX" --elements "$NUMPY_ELEMS" \
    --iters "$NUMPY_ITERS" --device "$DEVICE" --out "$OUTDIR/numpy.json"

  # Small-shape CPU-only scene: Python/torch dispatch + small tensor latency.
  local SMALL_ITERS=50
  [[ "$QUICK" == 1 ]] && SMALL_ITERS=10
  run_one small-ops bash "$ROOT/run.sh" run --scene small-ops --backend cpu \
    --cpu-range "$CPU_START" --iters "$SMALL_ITERS" --repeats "$TORCH_REPEATS" \
    --out "$OUTDIR/small-ops.json"

  run_one codec-base64 bash "$ROOT/run.sh" run --scene codec --codec base64 --size "$CODEC_SIZE" \
    --cpu-range "$CPU_RANGE" --iters 1 --device "$DEVICE" --out "$OUTDIR/codec-base64.json"
  run_one codec-gzip bash "$ROOT/run.sh" run --scene codec --codec gzip --size "$CODEC_SIZE" \
    --cpu-range "$CPU_RANGE" --iters 1 --device "$DEVICE" --out "$OUTDIR/codec-gzip.json"
  run_one codec-zstd bash "$ROOT/run.sh" run --scene codec --codec zstd --size "$CODEC_SIZE" \
    --cpu-range "$CPU_RANGE" --iters 1 --device "$DEVICE" --out "$OUTDIR/codec-zstd.json"
  run_one codec-targz bash "$ROOT/run.sh" run --scene codec --codec tar.gz --size "$CODEC_SIZE" \
    --cpu-range "$CPU_RANGE" --iters 1 --device "$DEVICE" --out "$OUTDIR/codec-targz.json"
  run_one codec-video bash "$ROOT/run.sh" run --scene codec --codec video --video-seconds 2 \
    --cpu-range "$CPU_RANGE" --iters 1 --device "$DEVICE" --out "$OUTDIR/codec-video.json"

  # real top-20 ops and graph blocks
  run_one torch-ops bash "$ROOT/run.sh" run --scene torch-ops --backend "$PY_BACKEND" \
    --cpu-range "$CPU_START" --iters "$TORCH_ITERS" --repeats "$TORCH_REPEATS" --device "$DEVICE" --out "$OUTDIR/torch-ops.json"
  local blk
  for blk in $GRAPH_BLOCKS; do
    run_one "graph-$blk" bash "$ROOT/run.sh" run --scene graph-layers --backend "$PY_BACKEND" \
      --graph-block "$blk" --batch-size 1 --seq-len 512 --dim 1024 --heads 8 \
      --iters "$TORCH_ITERS" --cpu-range "$CPU_START" --device "$DEVICE" --out "$OUTDIR/graph-$blk.json"
  done

  # pinned and full pipeline (optional; UNTRUSTED on ARM NPU sync)
  if [[ "$SKIP_PP" != 1 ]]; then
    run_one pinned bash "$ROOT/run.sh" run --scene pinned --backend "$PY_BACKEND" --host-mem pinned \
      --cpu-range "$CPU_RANGE" --sizes "$SIZES" --device "$DEVICE" --out "$OUTDIR/pinned.json"
    run_one pinned-pageable bash "$ROOT/run.sh" run --scene pinned --backend "$PY_BACKEND" --host-mem pageable \
      --cpu-range "$CPU_RANGE" --sizes "$SIZES" --device "$DEVICE" --out "$OUTDIR/pinned-pageable.json"
    run_one pipeline bash "$ROOT/run.sh" run --scene pipeline --backend "$PY_BACKEND" \
      --cpu-range "$CPU_RANGE" --device "$DEVICE" --out "$OUTDIR/pipeline.json"
  fi

  local SKIPPED=0
  if command -v python3 >/dev/null 2>&1; then
    SKIPPED=$(python3 - "$OUTDIR" <<'PY'
import glob, json, os, sys
n = 0
for f in glob.glob(os.path.join(sys.argv[1], "*.json")):
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    n += sum(1 for r in d.get("runs", []) if r.get("skipped"))
print(n)
PY
)
  fi
  echo "=== all-v2 done: $((N - FAIL)) scene commands OK, $FAIL FAILED, $SKIPPED skipped runs; output=$OUTDIR"
  [[ "$FAIL" == 0 ]]
}

SUB="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$SUB" in
  run) cmd_run "$@";;
  all-v2) cmd_all_v2 "$@";;
  deps) source_cann; py compute_bench.py --check-deps;;
  report) py compare.py report "$@";;
  compare) py compare.py compare "$@";;
  glossary) py compare.py glossary "$@";;
  list) make -s; ./host-cpu-bench --list;;
  help|-h|--help) usage;;
  *)
    echo "unknown command: $SUB" >&2
    echo "hint: 压测请用  bash "$ROOT/run.sh" run --scene preprocess ..." >&2
    usage >&2
    exit 2;;
esac
