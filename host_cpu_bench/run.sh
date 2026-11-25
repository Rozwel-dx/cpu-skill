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
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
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

usage() {
  cat <<'EOF'
usage: ./run.sh <command> [args]

  run           绑核压测并可选落盘 JSON
  torch         真实 torch eager 小算子/拷贝（框架开销，CPU + 设备可选）
  report        解读一份 JSON（不打相对分）
  compare       两份及以上 JSON 对比打分 + 点评
  glossary      指标含义（初次使用）
  list          列出压测场景
  help          本帮助

examples:
  ./run.sh run --scene all --backend auto --cpu 0 --iters 20 --label w24 --out w24-all.json
  ./run.sh run --scene dataloader --cpu 0 --iters 20 --label w24 --out w24-dl.json
  ./run.sh run --scene h2d --backend auto --cpu 0 --iters 20 --label w24 --out w24-h2d.json
  ./run.sh run --scene operator --backend auto --cpu 0 --iters 20 --label w24 --out w24-op.json
  ./run.sh run --scene tokenize --cpu 0 --iters 20 --label w24 --out w24-tok.json
  ./run.sh report w24.json
  ./run.sh compare w24.json xeon.json
  ./run.sh glossary
EOF
}

cmd_run() {
  local SCENE="dataloader" BACKEND="cpu" CPU="0" ITERS="20" WARMUP="1"
  local N=8 C=64 H=128 W=128 MARCH=""
  local OUT="" LABEL=""
  local SPEC_SIZE="test" SPEC_SUITE="intspeed" SPEC_ROOT=""
  local SPEC_ITERS="1" SPEC_COPIES="1"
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
      --out) OUT="$2"; EXTRA+=(--out "$2"); shift 2;;
      --label) LABEL="$2"; EXTRA+=(--label "$2"); shift 2;;
      --busy-pct) EXTRA+=(--busy-pct "$2"); shift 2;;
      --fail-if-busy) EXTRA+=(--fail-if-busy); shift;;
      --device) EXTRA+=(--device "$2"); shift 2;;
      --spec-size) SPEC_SIZE="$2"; shift 2;;
      --spec-suite) SPEC_SUITE="$2"; shift 2;;
      --spec-root) SPEC_ROOT="$2"; shift 2;;
      --spec-iters) SPEC_ITERS="$2"; shift 2;;
      --spec-copies) SPEC_COPIES="$2"; shift 2;;
      --list) EXTRA+=(--list); shift;;
      -h|--help)
        echo "usage: ./run.sh run [--scene NAME] [--backend auto|cuda|xpu|ascend|cpu] [--device N] [--cpu N] [--iters N] [--out FILE] [--label NAME] [--native] [--busy-pct N] [--fail-if-busy] [--spec-size test|train|ref] [--spec-suite intspeed|fpspeed|intrate|fprate]"
        exit 0;;
      --) shift; EXTRA+=("$@"); break;;
      *) EXTRA+=("$1"); shift;;
    esac
  done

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
    [[ -n "$LABEL" ]] && SPEC_ARGS+=(--label "$LABEL")
    [[ -n "$SPEC_ROOT" ]] && SPEC_ARGS+=(--root "$SPEC_ROOT")
    [[ "$SCENE" == all ]] && SPEC_ARGS+=(--allow-skip)
    echo "cmd: python speccpu.py ${SPEC_ARGS[*]}"
    set +e
    py speccpu.py "${SPEC_ARGS[@]}"
    SPEC_RC=$?
    set -e
    if [[ "$want_c" != 1 ]]; then
      exit "$SPEC_RC"
    fi
  fi

  if [[ "$want_c" == 1 ]]; then
    source_cann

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
    if [[ "$CPU" != -1 ]] && command -v numactl >/dev/null 2>&1 && numactl --show >/dev/null 2>&1; then
      BIND=(numactl --physcpubind="$CPU" --localalloc)
    elif [[ "$CPU" != -1 ]] && command -v taskset >/dev/null 2>&1; then
      BIND=(taskset -c "$CPU")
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

  if [[ "$want_spec" == 1 && "$want_c" == 1 && -n "$OUT" && -n "$SPEC_JSON" && -n "$C_JSON" ]]; then
    py speccpu.py --merge "$SPEC_JSON" "$C_JSON" --merge-out "$OUT"
    rm -f "$SPEC_JSON" "$C_JSON"
    echo "wrote $OUT"
  fi

  if [[ "$C_RC" != 0 ]]; then
    exit "$C_RC"
  fi
  exit "$SPEC_RC"
}

SUB="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$SUB" in
  run) cmd_run "$@";;
  torch) py torch_ops.py "$@";;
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
