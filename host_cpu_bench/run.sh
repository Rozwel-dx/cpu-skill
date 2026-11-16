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

usage() {
  cat <<'EOF'
usage: ./run.sh <command> [args]

  run       绑核压测并可选落盘 JSON
  report    解读一份 JSON（不打相对分）
  compare   两份及以上 JSON 对比打分 + 点评
  glossary  指标含义（初次使用）
  list      列出压测场景
  help      本帮助

examples:
  ./run.sh run --scene preprocess --cpu 0 --iters 20 --label w24 --out w24.json
  ./run.sh run --scene tokenize --cpu 0 --iters 20 --label w24 --out tok.json
  ./run.sh run --scene dataloader --cpu 0 --iters 20 --label w24 --out dl.json
  ./run.sh run --scene h2d --backend auto --cpu 0 --iters 20 --label w24 --out h2d.json
  ./run.sh report w24.json
  ./run.sh compare w24.json xeon.json
  ./run.sh glossary
EOF
}

cmd_run() {
  local SCENE="preprocess" BACKEND="cpu" CPU="0" ITERS="20" WARMUP="1"
  local N=8 C=64 H=128 W=128 MARCH=""
  local EXTRA=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --scene) SCENE="$2"; shift 2;;
      --backend) BACKEND="$2"; shift 2;;
      --cpu) CPU="$2"; shift 2;;
      --iters) ITERS="$2"; shift 2;;
      --warmup) WARMUP="$2"; shift 2;;
      --n) N="$2"; shift 2;;
      --c) C="$2"; shift 2;;
      --h) H="$2"; shift 2;;
      --w) W="$2"; shift 2;;
      --native) MARCH=native; shift;;
      --out) EXTRA+=(--out "$2"); shift 2;;
      --label) EXTRA+=(--label "$2"); shift 2;;
      --busy-pct) EXTRA+=(--busy-pct "$2"); shift 2;;
      --fail-if-busy) EXTRA+=(--fail-if-busy); shift;;
      --device) EXTRA+=(--device "$2"); shift 2;;
      --list) EXTRA+=(--list); shift;;
      -h|--help)
        echo "usage: ./run.sh run [--scene NAME] [--backend auto|cuda|xpu|ascend|cpu] [--device N] [--cpu N] [--iters N] [--out FILE] [--label NAME] [--native] [--busy-pct N] [--fail-if-busy]"
        exit 0;;
      --) shift; EXTRA+=("$@"); break;;
      *) EXTRA+=("$1"); shift;;
    esac
  done

  make -s MARCH="$MARCH"

  local BIND=(env)
  if [[ "$CPU" != -1 ]] && command -v numactl >/dev/null 2>&1 && numactl --show >/dev/null 2>&1; then
    BIND=(numactl --physcpubind="$CPU" --localalloc)
  elif [[ "$CPU" != -1 ]] && command -v taskset >/dev/null 2>&1; then
    BIND=(taskset -c "$CPU")
  fi

  echo "cmd: ${BIND[*]} ./host-cpu-bench --scene $SCENE --backend $BACKEND --cpu $CPU --iters $ITERS ${EXTRA[*]}"
  "${BIND[@]}" ./host-cpu-bench \
    --scene "$SCENE" \
    --backend "$BACKEND" \
    --cpu "$CPU" \
    --iters "$ITERS" \
    --warmup "$WARMUP" \
    --n "$N" --c "$C" --h "$H" --w "$W" \
    "${EXTRA[@]}"
}

SUB="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$SUB" in
  run) cmd_run "$@";;
  report) py compare.py report "$@";;
  compare) py compare.py compare "$@";;
  glossary) py compare.py glossary "$@";;
  list) make -s; ./host-cpu-bench --list;;
  help|-h|--help) usage;;
  *)
    echo "unknown command: $SUB" >&2
    echo "hint: 压测请用  ./run.sh run --scene preprocess ..." >&2
    usage >&2
    exit 2;;
esac
