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
usage: ./run.sh <command> [args]

Commands:
  run            编译 + 绑核 + 压测，可选落盘 JSON (--out)
  all-v2         新场景一键全跑（不含 SPEC，不含被平替的旧 launch/dispatch/operator/graph-add）
  torch          真实 torch eager 小算子/拷贝开销（CPU + 设备若在）
  deps           检查 numpy/torch/ffmpeg/zstd/gzip/tar 依赖
  report FILE    解读一份 JSON（不打相对分）
  compare A B..  两份及以上 JSON 对比打分 + 点评
  glossary       指标含义（初次使用）
  list           列出压测场景
  help           本帮助

Scenes (--scene):
  speccpu | dataloader | h2d | d2h | preprocess | launch | graph | operator | dispatch | tokenize | agent
  numpy-compute | codec | torch-ops | graph-layers | pinned | pipeline | all
  （all = 步骤 2-5 的 10 个 C 场景；新 CPU 场景单独指定 --scene）

run 通用参数:
  --scene NAME     场景名或 all
  --backend NAME   cpu | auto | cuda | gpu | ascend | npu | ppu   (设备场景把 cpu 当 auto)
                   xpu 暂时停用；HOST_CPU_BENCH_ENABLE_XPU=1 可恢复
  --device N       只用这张卡 (默认 -1 = 第一张空闲卡)
  --cpu N          绑这个逻辑核 (默认 0；-1 不绑；agent 里是 worker 起始核)
  --iters N        计时内迭代次数 (默认 20)
  --warmup N       计时前预热轮数 (默认 1)
  --cpu-range A-B  新 CPU 场景显式使用的 CPU 区间（闭区间，例如 64-95）
  --codec NAME     codec 场景：base64 | gzip | zstd | tar.gz | tar.zst | video
  --size SIZE      codec 数据量（默认 64M；支持 K/M/G）
  --ops LIST       numpy-compute / torch-ops 的算子列表
  --sizes LIST     h2d/d2h/pinned 的数据量列表（默认 1K,32K,512K,32M,512M）
  --mode M         pinned：alloc | free | copy | both
  --op NAME        pipeline：add | mul | relu
  --graph-block B  graph-layers：transformer | cnn | mlp | attention
  --dtype D        float32 | float64
  --n --c --h --w  形状 (默认 8 64 128 128；各场景含义见 README)
  --native         用 -march=native 编译，并把该事实写进 JSON (对比双方要同开同关)
  --allow-copy-fallback  没有真 Add kernel 时允许 launch/operator 用 D2D 拷贝代替
                   (JSON 记 method=copy，compare 不会把它和 method=add 混着打分)
  --busy-pct N     开跑前该核占用超过 N% 就告警 (默认 5)
  --fail-if-busy   告警时退出码 3，不压测
  --out FILE       落盘 JSON（report/compare 的输入）
  --label NAME     JSON 里的显示名 (默认主机名)

SPEC CPU 2017 (步骤 1，仅 --scene speccpu 用):
  --spec-root DIR  已安装的 SPEC 目录（含 bin/runcpu + shrc），或用环境变量 SPEC_CPU2017_ROOT
  --spec-size S    test | train | ref   (默认 train 能出分；test 只验证、不给分；ref 正式分耗时数小时)
  --spec-suite S   intspeed | fpspeed | intrate | fprate   (默认 intspeed 单核)
  --spec-iters N   runcpu 迭代次数 (默认 3，SPEC 需 ≥3 才计算比值)
  --spec-copies N  多拷贝数，仅 *rate 套件用 (默认 1)
  --spec-timeout N runcpu 超时秒数 (默认 test 1800 / train 7200 / ref 21600，或 SPEC_TIMEOUT)
  --spec-no-build  runcpu 加 --nobuild：复用已编译的 binary，跳过编译阶段
                   (train/test 可用；ref 是 reportable run，nobuild 会被记 build error)

torch 参数:  --label NAME  --out FILE  --iters N

Examples:
  bash "$ROOT/run.sh" run --scene all --backend auto --cpu 0 --iters 20 --label w24 --out w24-all.json
  bash "$ROOT/run.sh" run --scene dispatch --backend auto --cpu 0 --label w24 --out w24-dispatch.json
  bash "$ROOT/run.sh" run --scene speccpu --spec-root /path/to/cpu2017 --spec-size test --label w24 --out w24-spec.json
  ./run.sh torch --label w24 --out w24-torch.json
  ./run.sh report w24.json
  ./run.sh compare w24.json xeon.json
EOF
}

cmd_run() {
  local SCENE="dataloader" BACKEND="cpu" CPU="0" ITERS="20" WARMUP="1" DEVICE="-1"
  local N=8 C=64 H=128 W=128 MARCH=""
  local CPU_RANGE="" CODEC="base64" CSIZE="64M" COPS="" GRAPH_BLOCK="transformer" DTYPE="float32"
  local VIDEO_SIZE="1280x720" VIDEO_SECONDS="2"
  local BATCH_SIZE="1" SEQ_LEN="512" DIM="1024" HEADS="8" MODE="both" OP="add" HOST_MEM="pinned"
  local SIZES="" DEVICE="-1" ITERS_EXPLICIT=0
  local OUT="" LABEL=""
  local BUSY_PCT="" FAIL_IF_BUSY=0
  local SPEC_SIZE="train" SPEC_SUITE="intspeed" SPEC_ROOT=""
  local SPEC_ITERS="3" SPEC_COPIES="1" SPEC_NO_BUILD=0 SPEC_TIMEOUT_ARG=""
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
      --warmup) WARMUP="$2"; shift 2;;
      --n) N="$2"; shift 2;;
      --c) C="$2"; shift 2;;
      --h) H="$2"; shift 2;;
      --w) W="$2"; shift 2;;
      --native) MARCH=native; EXTRA+=(--native); shift;;
      --allow-copy-fallback) EXTRA+=(--allow-copy-fallback); shift;;
      --out) OUT="$2"; EXTRA+=(--out "$2"); shift 2;;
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
      --spec-copies) SPEC_COPIES="$2"; shift 2;;
      --spec-timeout) SPEC_TIMEOUT_ARG="$2"; shift 2;;
      --spec-no-build) SPEC_NO_BUILD=1; shift;;
      --list) EXTRA+=(--list); shift;;
      -h|--help)
        usage
        exit 0;;
      --) shift; EXTRA+=("$@"); break;;
      *) EXTRA+=("$1"); shift;;
    esac
  done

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
    numpy-compute|codec|torch-ops|graph-layers|pinned|pipeline)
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
      [[ -z "$SIZES" ]] && SIZES="1K,32K,512K,32M,512M"
      P_ARGS+=(--sizes "$SIZES" --mode "$MODE")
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
    [[ -n "$SPEC_TIMEOUT_ARG" ]] && SPEC_ARGS+=(--timeout "$SPEC_TIMEOUT_ARG")
    [[ -n "$LABEL" ]] && SPEC_ARGS+=(--label "$LABEL")
    [[ -n "$SPEC_ROOT" ]] && SPEC_ARGS+=(--root "$SPEC_ROOT")
    [[ -n "$BUSY_PCT" ]] && SPEC_ARGS+=(--busy-pct "$BUSY_PCT")
    [[ "$FAIL_IF_BUSY" == 1 ]] && SPEC_ARGS+=(--fail-if-busy)
    [[ "$SPEC_NO_BUILD" == 1 ]] && SPEC_ARGS+=(--no-build)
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
  local ITERS="20" OUTDIR="" DEVICE="-1" QUICK=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --backend) BACKEND="$2"; shift 2;;
      --cpu-range) CPU_RANGE="$2"; shift 2;;
      --agent-range) AGENT_RANGE="$2"; shift 2;;
      --link-range) LINK_RANGE="$2"; shift 2;;
      --iters) ITERS="$2"; shift 2;;
      --outdir) OUTDIR="$2"; shift 2;;
      --device) DEVICE="$2"; shift 2;;
      --quick) QUICK=1; shift;;
      -h|--help)
        cat <<'EOF'
all-v2: run the new scene set (no SPEC, no replaced legacy launch/dispatch/operator/graph-add/single-size h2d/d2h)

  ./run.sh all-v2 --backend ascend --cpu-range 0-31 --agent-range 0-95 \
      --link-range 0-3 --iters 20 --outdir bench-arm
  ./run.sh all-v2 --backend ppu   --cpu-range 64-95 --agent-range 64-95 \
      --link-range 64-67 --outdir bench-ppu

Options: --backend auto|ascend|npu|ppu  --cpu-range  --agent-range  --link-range
         --iters N  --outdir DIR  --device N  --quick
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

  local SIZES="1K,32K,512K,32M,512M" CODEC_SIZE="128M"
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
    --cpu-range "$CPU_RANGE" --iters "$TORCH_ITERS" --device "$DEVICE" --out "$OUTDIR/torch-ops.json"
  local blk
  for blk in $GRAPH_BLOCKS; do
    run_one "graph-$blk" bash "$ROOT/run.sh" run --scene graph-layers --backend "$PY_BACKEND" \
      --graph-block "$blk" --batch-size 1 --seq-len 512 --dim 1024 --heads 8 \
      --iters "$TORCH_ITERS" --cpu-range "$CPU_RANGE" --device "$DEVICE" --out "$OUTDIR/graph-$blk.json"
  done

  # pinned and full pipeline
  run_one pinned bash "$ROOT/run.sh" run --scene pinned --backend "$PY_BACKEND" --host-mem pinned \
    --cpu-range "$CPU_RANGE" --sizes "$SIZES" --device "$DEVICE" --out "$OUTDIR/pinned.json"
  run_one pinned-pageable bash "$ROOT/run.sh" run --scene pinned --backend "$PY_BACKEND" --host-mem pageable \
    --cpu-range "$CPU_RANGE" --sizes "$SIZES" --device "$DEVICE" --out "$OUTDIR/pinned-pageable.json"
  run_one pipeline bash "$ROOT/run.sh" run --scene pipeline --backend "$PY_BACKEND" \
    --cpu-range "$CPU_RANGE" --op add --size 32M --device "$DEVICE" --out "$OUTDIR/pipeline-add.json"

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
  torch) py torch_ops.py "$@";;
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
