#!/usr/bin/env bash
# Bind one CPU, build, run a scene. Score = rate_mbs / seconds on the result line.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

SCENE="preprocess"
BACKEND="cpu"
CPU="0"
ITERS="20"
WARMUP="1"
N=8
C=64
H=128
W=128
MARCH=""
EXTRA=()

usage() {
  cat <<'EOF'
usage: ./run.sh [--scene preprocess|h2d|d2h|launch|dataloader|pipeline|all]
                [--backend cpu|ascend|cuda] [--cpu N] [--iters N]
                [--n N --c C --h H --w W] [--native] [--] extra bench args

x86 and ARM: copy this directory, run the same command, compare rate_mbs.
EOF
}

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
    --list) EXTRA+=(--list); shift;;
    -h|--help) usage; exit 0;;
    --) shift; EXTRA+=("$@"); break;;
    *) EXTRA+=("$1"); shift;;
  esac
done

make -s MARCH="$MARCH"

BIND=(env)
if command -v numactl >/dev/null 2>&1 && [[ "$CPU" != -1 ]]; then
  BIND=(numactl --physcpubind="$CPU" --localalloc)
elif command -v taskset >/dev/null 2>&1 && [[ "$CPU" != -1 ]]; then
  BIND=(taskset -c "$CPU")
fi

echo "cmd: ${BIND[*]} ./host-cpu-bench --scene $SCENE --backend $BACKEND --cpu $CPU --iters $ITERS"
"${BIND[@]}" ./host-cpu-bench \
  --scene "$SCENE" \
  --backend "$BACKEND" \
  --cpu "$CPU" \
  --iters "$ITERS" \
  --warmup "$WARMUP" \
  --n "$N" --c "$C" --h "$H" --w "$W" \
  "${EXTRA[@]}"
