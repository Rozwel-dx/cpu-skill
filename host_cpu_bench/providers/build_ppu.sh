#!/usr/bin/env bash
# Build the PPU (HGGC) Add provider for host_cpu_bench.
#
#   ./build_ppu.sh [output.so]
#
# Environment overrides:
#   PPU_SDK_ROOT  default /usr/local/PPU_SDK
#   PPU_CC        default hgcc
#   PPU_ARCH      default native (same as `hgcc -arch=native add.cu`)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PPU_SDK=${PPU_SDK_ROOT:-/usr/local/PPU_SDK}
CC=${PPU_CC:-hgcc}
ARCH=${PPU_ARCH:-native}
OUT=${1:-"$ROOT/providers/libhbadd_ppu.so"}

if ! command -v "$CC" >/dev/null 2>&1; then
    echo "error: $CC not found in PATH (set PPU_CC=/path/to/hgcc)" >&2
    exit 1
fi

INC_SDK="$PPU_SDK/targets/x86_64-linux/include"
LIB_SDK="$PPU_SDK/lib"
LIB_RT="$LIB_SDK/libhggcrt.13.0.so"
LIB_DRV="$LIB_SDK/libhggc.so"
if [[ ! -d "$INC_SDK" ]]; then
    echo "error: PPU headers not found at $INC_SDK (set PPU_SDK_ROOT)" >&2
    exit 1
fi
if [[ ! -f "$LIB_RT" ]]; then
    echo "error: $LIB_RT not found (the SDK has no libhggcrt.so symlink; use the real file)" >&2
    exit 1
fi
if [[ ! -f "$LIB_DRV" ]]; then
    echo "error: $LIB_DRV not found" >&2
    exit 1
fi

echo "building $OUT with $CC -arch=$ARCH"
echo "  include: $ROOT/include $INC_SDK"
echo "  lib:     $LIB_RT $LIB_DRV"

COMMON=(-O2 -arch="$ARCH" -shared
    -I"$ROOT/include" -I"$INC_SDK"
    -o "$OUT" "$ROOT/providers/ppu_hb_add.cu"
    "$LIB_RT" "$LIB_DRV")

# hgcc is a CUDA-like wrapper: some versions accept host flags directly, some
# require -Xcompiler. Try the direct form first, then the wrapper form.
if ! "$CC" "${COMMON[@]}" -fPIC; then
    echo "retrying with -Xcompiler -fPIC"
    "$CC" "${COMMON[@]}" -Xcompiler -fPIC
fi

echo "wrote $OUT"
echo
echo "run:"
echo "  HOST_CPU_BENCH_ADD_LIB=$OUT \\"
echo "    $ROOT/run.sh run --scene launch --backend ppu --cpu 0 --iters 20 \\"
echo "    --label ppu --out ppu-launch.json"
