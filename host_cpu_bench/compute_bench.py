#!/usr/bin/env python3
"""CPU compute / codec companion for host_cpu_bench.

New v2 scenes:
  numpy-compute : NumPy matmul / elementwise / reduction (optional numpy)
  codec         : base64, gzip, zstd, tar.gz; video requires ffmpeg
  torch-ops     : top-20 torch ops (optional torch)
  small-ops     : top-20 tiny CPU shapes (forced CPU, single thread)
  graph-layers  : distinct model-block graph replay (optional torch)

Dependencies are checked, not installed. Missing deps produce a skipped JSON
record with an install hint so the caller can decide.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
try:
    import resource
except ImportError:  # Windows
    resource = None
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TOP20 = [
    "add", "mul", "matmul", "relu", "gelu", "sigmoid", "tanh",
    "softmax", "layer_norm", "batch_norm", "conv2d", "max_pool2d",
    "avg_pool2d", "embedding", "dropout", "cat", "transpose",
    "reshape", "index_select", "scaled_dot_product_attention",
]

# Realistic medium/large shapes for device dispatch measurement: five per op.
OP_SHAPES = {
    "matmul": [{"n": n, "label": str(n)} for n in (256, 512, 1024, 1536, 2048)],
    "add": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "mul": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "relu": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "gelu": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "sigmoid": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "tanh": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "dropout": [{"elems": n, "label": f"{n // 1048576}M"} for n in (1048576, 4194304, 8388608, 16777216, 33554432)],
    "softmax": [{"batch": b, "dim": d, "label": f"{b}x{d}"} for b, d in ((1, 512), (8, 1024), (32, 2048), (32, 4096), (8, 8192))],
    "layer_norm": [{"batch": b, "dim": d, "label": f"{b}x{d}"} for b, d in ((1, 512), (8, 1024), (32, 2048), (32, 4096), (8, 8192))],
    "batch_norm": [{"batch": b, "ch": c, "hw": h, "label": f"{b}x{c}x{h}x{h}"} for b, c, h in ((1, 3, 224), (1, 16, 112), (8, 32, 56), (8, 64, 32), (2, 128, 28))],
    "conv2d": [{"batch": 1, "in_ch": ic, "hw": h, "out_ch": oc, "label": f"1x{ic}x{h}x{h}->{oc}"} for ic, h, oc in ((3, 224, 64), (16, 224, 64), (64, 112, 64), (64, 56, 128), (256, 28, 256))],
    "max_pool2d": [{"batch": b, "ch": c, "hw": h, "label": f"{b}x{c}x{h}x{h}"} for b, c, h in ((1, 16, 224), (1, 64, 112), (1, 64, 56), (4, 64, 56), (8, 64, 32))],
    "avg_pool2d": [{"batch": b, "ch": c, "hw": h, "label": f"{b}x{c}x{h}x{h}"} for b, c, h in ((1, 16, 224), (1, 64, 112), (1, 64, 56), (4, 64, 56), (8, 64, 32))],
    "embedding": [{"seq": s, "dim": d, "label": f"{s}x{d}"} for s, d in ((1, 1024), (8, 1024), (32, 1024), (8, 2048), (32, 2048))],
    "cat": [{"dim": d, "label": str(d)} for d in (512, 1024, 1536, 2048, 4096)],
    "transpose": [{"dim": d, "label": str(d)} for d in (512, 1024, 1536, 2048, 4096)],
    "reshape": [{"dim": d, "label": str(d)} for d in (512, 1024, 1536, 2048, 4096)],
    "index_select": [{"rows": r, "cols": c, "label": f"{r // 1000}k x {c}"} for r, c in ((1000, 64), (10000, 64), (100000, 64), (100000, 128), (500000, 64))],
    "scaled_dot_product_attention": [{"batch": b, "heads": h, "seq": s, "dim": d, "label": f"{b}x{h}x{s}x{d}"} for b, h, s, d in ((1, 4, 64, 32), (1, 8, 128, 64), (1, 8, 256, 64), (1, 8, 512, 64), (4, 8, 512, 64))],
}

# Small tensor shapes: CPU latency / Python-dispatch regime. Also five per op.
SMALL_OP_SHAPES = {
    "matmul": [{"n": n, "label": str(n)} for n in (32, 64, 128, 256, 512)],
    "add": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "mul": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "relu": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "gelu": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "sigmoid": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "tanh": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "dropout": [{"elems": n, "label": lab} for n, lab in ((1024, "1K"), (4096, "4K"), (16384, "16K"), (65536, "64K"), (262144, "256K"))],
    "softmax": [{"batch": b, "dim": d, "label": f"{b}x{d}"} for b, d in ((1, 128), (4, 256), (8, 512), (16, 1024), (32, 2048))],
    "layer_norm": [{"batch": b, "dim": d, "label": f"{b}x{d}"} for b, d in ((1, 128), (4, 256), (8, 512), (16, 1024), (32, 2048))],
    "batch_norm": [{"batch": b, "ch": c, "hw": h, "label": f"{b}x{c}x{h}x{h}"} for b, c, h in ((1, 8, 8), (1, 16, 16), (2, 32, 16), (4, 64, 28), (8, 64, 32))],
    "conv2d": [{"batch": 1, "in_ch": ic, "hw": h, "out_ch": oc, "label": f"1x{ic}x{h}x{h}->{oc}"} for ic, h, oc in ((3, 32, 16), (3, 64, 32), (16, 56, 32), (32, 32, 64), (64, 28, 64))],
    "max_pool2d": [{"batch": b, "ch": c, "hw": h, "label": f"{b}x{c}x{h}x{h}"} for b, c, h in ((1, 8, 32), (1, 32, 32), (1, 64, 56), (4, 64, 56), (8, 64, 64))],
    "avg_pool2d": [{"batch": b, "ch": c, "hw": h, "label": f"{b}x{c}x{h}x{h}"} for b, c, h in ((1, 8, 32), (1, 32, 32), (1, 64, 56), (4, 64, 56), (8, 64, 64))],
    "embedding": [{"seq": s, "dim": d, "label": f"{s}x{d}"} for s, d in ((1, 256), (4, 512), (16, 512), (32, 1024), (64, 1024))],
    "cat": [{"dim": d, "label": str(d)} for d in (32, 64, 128, 256, 512)],
    "transpose": [{"dim": d, "label": str(d)} for d in (32, 64, 128, 256, 512)],
    "reshape": [{"dim": d, "label": str(d)} for d in (32, 64, 128, 256, 512)],
    "index_select": [{"rows": r, "cols": c, "label": f"{r}x{c}"} for r, c in ((128, 32), (1024, 64), (4096, 64), (16384, 128), (65536, 256))],
    "scaled_dot_product_attention": [{"batch": b, "heads": h, "seq": s, "dim": d, "label": f"{b}x{h}x{s}x{d}"} for b, h, s, d in ((1, 2, 8, 16), (1, 4, 16, 32), (1, 4, 32, 64), (1, 8, 64, 64), (2, 8, 128, 64))],
}


# Sixth shape per op: one extra realistic point while keeping runtime bounded.
for _op in ("add", "mul", "relu", "gelu", "sigmoid", "tanh", "dropout"):
    OP_SHAPES[_op].append({"elems": 2 * 1024 * 1024, "label": "2M"})
OP_SHAPES["matmul"].append({"n": 3072, "label": "3072"})
for _op in ("softmax", "layer_norm"):
    OP_SHAPES[_op].append({"batch": 16, "dim": 4096, "label": "16x4096"})
OP_SHAPES["batch_norm"].append({"batch": 4, "ch": 64, "hw": 56, "label": "4x64x56x56"})
OP_SHAPES["conv2d"].append({"batch": 1, "in_ch": 128, "hw": 56, "out_ch": 128, "label": "1x128x56x56->128"})
for _op in ("max_pool2d", "avg_pool2d"):
    OP_SHAPES[_op].append({"batch": 2, "ch": 64, "hw": 112, "label": "2x64x112x112"})
OP_SHAPES["embedding"].append({"seq": 16, "dim": 2048, "label": "16x2048"})
for _op in ("cat", "transpose", "reshape"):
    OP_SHAPES[_op].append({"dim": 3072, "label": "3072"})
OP_SHAPES["index_select"].append({"rows": 250000, "cols": 128, "label": "250k x 128"})
OP_SHAPES["scaled_dot_product_attention"].append({"batch": 2, "heads": 8, "seq": 256, "dim": 64, "label": "2x8x256x64"})

for _op in ("add", "mul", "relu", "gelu", "sigmoid", "tanh", "dropout"):
    SMALL_OP_SHAPES[_op].append({"elems": 524288, "label": "512K"})
SMALL_OP_SHAPES["matmul"].append({"n": 768, "label": "768"})
for _op in ("softmax", "layer_norm"):
    SMALL_OP_SHAPES[_op].append({"batch": 8, "dim": 4096, "label": "8x4096"})
SMALL_OP_SHAPES["batch_norm"].append({"batch": 8, "ch": 32, "hw": 56, "label": "8x32x56x56"})
SMALL_OP_SHAPES["conv2d"].append({"batch": 1, "in_ch": 32, "hw": 56, "out_ch": 64, "label": "1x32x56x56->64"})
for _op in ("max_pool2d", "avg_pool2d"):
    SMALL_OP_SHAPES[_op].append({"batch": 2, "ch": 64, "hw": 32, "label": "2x64x32x32"})
SMALL_OP_SHAPES["embedding"].append({"seq": 8, "dim": 1024, "label": "8x1024"})
for _op in ("cat", "transpose", "reshape"):
    SMALL_OP_SHAPES[_op].append({"dim": 768, "label": "768"})
SMALL_OP_SHAPES["index_select"].append({"rows": 32768, "cols": 128, "label": "32768x128"})
SMALL_OP_SHAPES["scaled_dot_product_attention"].append({"batch": 1, "heads": 8, "seq": 32, "dim": 64, "label": "1x8x32x64"})

# Keep the H2D/kernel/D2H pipeline at its original two shapes per op: the
# expanded five-shape matrix is for torch-ops / small-ops only.
PIPELINE_SHAPES = {
    "matmul": [{"n": 1024, "label": "1024"}, {"n": 2048, "label": "2048"}],
    "add": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "mul": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "relu": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "gelu": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "sigmoid": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "tanh": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "dropout": [{"elems": 4 * 1024 * 1024, "label": "4M"}, {"elems": 16 * 1024 * 1024, "label": "16M"}],
    "softmax": [{"batch": 32, "dim": 4096, "label": "32x4096"}, {"batch": 8, "dim": 8192, "label": "8x8192"}],
    "layer_norm": [{"batch": 32, "dim": 4096, "label": "32x4096"}, {"batch": 8, "dim": 8192, "label": "8x8192"}],
    "batch_norm": [{"batch": 8, "ch": 64, "hw": 32, "label": "8x64x32x32"}],
    "conv2d": [{"batch": 1, "in_ch": 3, "hw": 224, "out_ch": 64, "label": "1x3x224x224"}, {"batch": 1, "in_ch": 64, "hw": 56, "out_ch": 64, "label": "1x64x56x56"}],
    "max_pool2d": [{"batch": 1, "ch": 64, "hw": 112, "label": "1x64x112x112"}],
    "avg_pool2d": [{"batch": 1, "ch": 64, "hw": 112, "label": "1x64x112x112"}],
    "embedding": [{"seq": 32, "dim": 1024, "label": "32x1024"}, {"seq": 8, "dim": 1024, "label": "8x1024"}],
    "cat": [{"dim": 2048, "label": "2048"}],
    "transpose": [{"dim": 2048, "label": "2048"}, {"dim": 4096, "label": "4096"}],
    "reshape": [{"dim": 2048, "label": "2048"}, {"dim": 4096, "label": "4096"}],
    "index_select": [{"rows": 100000, "cols": 64, "label": "100k x 64"}],
    "scaled_dot_product_attention": [{"batch": 1, "heads": 8, "seq": 512, "dim": 64, "label": "1x8x512x64"}],
}


def _color_enabled(stream) -> bool:
    # Explicit override wins even when a parent harness exports NO_COLOR=1.
    if os.environ.get("HOST_CPU_BENCH_COLOR", "").lower() in ("1", "true", "yes", "on"):
        return True
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _paint(text: str, color: str, stream=None) -> str:
    if not _color_enabled(stream or sys.stdout):
        return text
    return f"\033[{color}m{text}\033[0m"


def log(msg: str) -> None:
    stream = sys.stderr if msg.startswith(("[WARN]", "[ERROR]")) else sys.stdout
    line = f"[compute] {msg}"
    if msg.startswith("[WARN]"):
        line = _paint(line, "1;33", stream)
    elif msg.startswith("[ERROR]"):
        line = _paint(line, "1;31", stream)
    print(line, file=stream, flush=True)


def parse_cpu_range(text: str) -> list[int]:
    if not text:
        return []
    cpus: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                lo, hi = hi, lo
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def bind_cpus(cpus: list[int]) -> None:
    if not cpus or not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, set(cpus))
    except OSError as e:
        log(f"cannot bind to {cpus[0]}-{cpus[-1]}: {e}")


def cpu_times() -> tuple[float, float]:
    self_s = time.process_time()
    child_s = 0.0
    if resource is not None:
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        child_s = child.ru_utime + child.ru_stime
    return self_s + child_s, time.perf_counter()


def cpu_util(before: tuple[float, float], after: tuple[float, float]) -> float:
    wall = after[1] - before[1]
    return (after[0] - before[0]) / wall if wall > 0 else 0.0


def parse_size(text: str) -> int:
    s = str(text).strip().upper()
    mult = 1
    if s.endswith("K"):
        mult, s = 1024, s[:-1]
    elif s.endswith("M"):
        mult, s = 1024**2, s[:-1]
    elif s.endswith("G"):
        mult, s = 1024**3, s[:-1]
    return int(float(s) * mult)


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0
    return f"{n}B"


def base() -> dict:
    return {
        "schema": "host_cpu_bench/v1",
        "schema_version": 2,
        "label": "",
        "host": socket.gethostname(),
        "machine": platform.machine(),
        "build": {"native": False, "cc": f"python {platform.python_version()}"},
        "runs": [],
    }


def make_run(
    scene: str,
    variant: str,
    seconds: float,
    bytes_in: int,
    units: float,
    unit_name: str,
    checksum: int,
    cpus: list[int],
    *,
    kind: str = "cpu",
    backend: str = "cpu",
    op_name: str | None = None,
    dtype: str | None = None,
    size_bytes: int | None = None,
    codec: str | None = None,
    extra: dict | None = None,
) -> dict:
    r = {
        "scene": scene,
        "kind": kind,
        "step": 6 if scene in ("numpy-compute", "codec") else 4,
        "backend": backend,
        "skipped": False,
        "skip_reason": None,
        "bind_cpu": cpus[0] if cpus else -1,
        "cpu_range": f"{cpus[0]}-{cpus[-1]}" if cpus else "",
        "cpu_count": len(cpus),
        "n": 1, "c": 0, "h": 0, "w": 0,
        "iters": 1,
        "seconds": seconds,
        "rate_mbs": (bytes_in / 1e6 / seconds) if seconds > 0 else 0.0,
        "units_s": (units / seconds) if seconds > 0 else 0.0,
        "unit_name": unit_name,
        "ipc": 0.0, "miss_rate": 0.0, "mhz": 0.0,
        "cpu_util": 0.0, "pmu": "unavailable",
        "cycles": 0, "instructions": 0, "misses": 0, "refs": 0,
        "bytes_in": int(bytes_in), "units_done": units,
        "checksum": checksum,
        "variant": variant,
        "op_name": op_name,
        "dtype": dtype,
        "size_bytes": size_bytes,
        "codec": codec,
    }
    if extra:
        r.update(extra)
    return r


def _kind(scene: str) -> str:
    return {
        "numpy-compute": "compute",
        "codec": "codec",
        "torch-ops": "torch",
        "small-ops": "torch",
        "graph-layers": "graph",
        "pinned": "copy",
        "pipeline": "operator",
    }.get(scene, "cpu")


def skip_run(scene: str, reason: str, cpus: list[int], variant: str = "") -> dict:
    return {
        "scene": scene,
        "kind": _kind(scene),
        "step": 6 if scene in ("numpy-compute", "codec") else 4,
        "backend": "cpu",
        "skipped": True,
        "skip_reason": reason,
        "bind_cpu": cpus[0] if cpus else -1,
        "cpu_range": f"{cpus[0]}-{cpus[-1]}" if cpus else "",
        "cpu_count": len(cpus),
        "n": 1, "c": 0, "h": 0, "w": 0, "iters": 1,
        "seconds": 0.0, "rate_mbs": 0.0, "units_s": 0.0,
        "unit_name": "none", "ipc": 0.0, "miss_rate": 0.0, "mhz": 0.0,
        "cpu_util": 0.0, "pmu": "unavailable", "cycles": 0,
        "instructions": 0, "misses": 0, "refs": 0,
        "bytes_in": 0, "units_done": 0, "checksum": 0,
        "variant": variant,
        "op_name": variant if scene in ("torch-ops", "small-ops") else None,
    }


def write_report(out: Path | None, data: dict) -> None:
    if "host_info" not in data:
        try:
            from hostinfo import collect as _collect_host_info

            data["host_info"] = _collect_host_info()
        except Exception:
            pass
    if not out:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"wrote {out}")


# ---------------------------------------------------------------------------
# numpy-compute
# ---------------------------------------------------------------------------
def numpy_scene(args, cpus: list[int]) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    try:
        import numpy as np
    except Exception as e:
        log(f"[ERROR] missing required dependency: numpy ({e})")
        data["runs"].append(skip_run("numpy-compute", f"numpy unavailable: {e}; pip install numpy", cpus))
        return data

    n = args.matrix
    elems = args.elements
    ops = [x.strip() for x in args.ops.split(",") if x.strip()] or ["matmul", "add", "mul", "exp", "sum"]
    iters = max(1, args.iters)
    dtype = np.float32 if args.dtype == "float32" else np.float64
    log(f"numpy {np.__version__} ops={ops} iters={iters} cpus={len(cpus)}")

    for op in ops:
        if op == "matmul":
            shape = (n, n)
            a = np.random.default_rng(1).random(shape, dtype=dtype)
            b = np.random.default_rng(2).random(shape, dtype=dtype)
            a @ b  # warmup
            before = cpu_times()
            t0 = time.perf_counter()
            c = None
            for _ in range(iters):
                c = a @ b
            seconds = time.perf_counter() - t0
            after = cpu_times()
            checksum = int(c[0, 0] * 1e6) if c is not None else 0
            bytes_in = 3 * n * n * dtype().itemsize
            flops = 2.0 * n**3
            r = make_run("numpy-compute", "matmul", seconds, bytes_in * iters,
                         flops * iters, "flops", checksum, cpus, kind="compute",
                         op_name="matmul", dtype=args.dtype,
                         extra={"gflops": (flops * iters / seconds / 1e9) if seconds else 0.0,
                                "shape": f"{n}x{n}x{n}"})
        elif op in ("add", "mul", "exp", "tanh"):
            a = np.random.default_rng(3).random(elems, dtype=dtype)
            b = np.random.default_rng(4).random(elems, dtype=dtype)
            f = {"add": np.add, "mul": np.multiply, "exp": np.exp, "tanh": np.tanh}[op]
            f(a, b) if op in ("add", "mul") else f(a)  # warmup
            before = cpu_times()
            t0 = time.perf_counter()
            out = None
            for _ in range(iters):
                out = f(a, b) if op in ("add", "mul") else f(a)
            seconds = time.perf_counter() - t0
            after = cpu_times()
            checksum = int(float(out[0]) * 1e6) if out is not None else 0
            bytes_in = elems * dtype().itemsize * (3 if op in ("add", "mul") else 2)
            r = make_run("numpy-compute", op, seconds, bytes_in * iters,
                         elems * iters, "elements", checksum, cpus,
                         kind="compute", op_name=op, dtype=args.dtype,
                         extra={"shape": f"{elems}"})
        elif op in ("sum", "mean", "max"):
            a = np.random.default_rng(5).random(elems, dtype=dtype)
            f = {"sum": np.sum, "mean": np.mean, "max": np.max}[op]
            f(a)  # warmup
            before = cpu_times()
            t0 = time.perf_counter()
            out = None
            for _ in range(iters):
                out = f(a)
            seconds = time.perf_counter() - t0
            after = cpu_times()
            r = make_run("numpy-compute", op, seconds,
                         elems * dtype().itemsize * iters, elems * iters,
                         "elements", int(float(out) * 1e6) if out is not None else 0,
                         cpus, kind="compute", op_name=op, dtype=args.dtype,
                         extra={"shape": f"{elems}"})
        else:
            continue
        r["iters"] = iters
        r["cpu_util"] = round(cpu_util(before, after), 3)
        data["runs"].append(r)
    return data


# ---------------------------------------------------------------------------
# codec
# ---------------------------------------------------------------------------
def _b64_chunk(chunk: bytes) -> bytes:
    return base64.b64encode(chunk)


def _b64d_chunk(chunk: bytes) -> bytes:
    return base64.b64decode(chunk)


def codec_base64(args, cpus: list[int], data: dict) -> None:
    size = parse_size(args.size)
    payload = os.urandom(size)
    workers = max(1, min(len(cpus) or 1, 32))
    # large chunks reduce process overhead; each chunk is valid base64 input
    chunk = max(3 * 1024 * 1024, (size + workers - 1) // workers)
    chunk -= chunk % 3
    chunks = [payload[i:i + chunk] for i in range(0, size, chunk)] or [b""]

    t0 = time.perf_counter()
    before = cpu_times()
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            encoded = list(ex.map(_b64_chunk, chunks))
    else:
        encoded = [_b64_chunk(c) for c in chunks]
    enc = b"".join(encoded)
    encode_s = time.perf_counter() - t0
    after = cpu_times()
    enc_util = cpu_util(before, after)

    t0 = time.perf_counter()
    before = cpu_times()
    if workers > 1 and len(encoded) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            decoded = list(ex.map(_b64d_chunk, encoded))
    else:
        decoded = [_b64d_chunk(c) for c in encoded]
    dec = b"".join(decoded)
    decode_s = time.perf_counter() - t0
    after = cpu_times()
    dec_util = cpu_util(before, after)
    if dec != payload:
        log("base64 roundtrip mismatch")
    data["runs"].append(make_run(
        "codec", "base64-encode", encode_s, size, size, "bytes/s",
        sum(payload[:64]), cpus, kind="codec", codec="base64",
        size_bytes=size, extra={"threads": workers, "encoded_bytes": len(enc),
                                "cpu_util": round(enc_util, 3)},
    ))
    data["runs"].append(make_run(
        "codec", "base64-decode", decode_s, len(enc), len(dec), "bytes/s",
        sum(dec[:64]), cpus, kind="codec", codec="base64",
        size_bytes=size, extra={"threads": workers, "decoded_bytes": len(dec),
                                "cpu_util": round(dec_util, 3)},
    ))


def codec_archive(args, cpus: list[int], data: dict) -> None:
    size = parse_size(args.size)
    codec = args.codec
    need = []
    if codec in ("gzip", "tar.gz"):
        need.append("gzip")
    if codec in ("zstd", "tar.zst"):
        need.append("zstd")
    if codec.startswith("tar."):
        need.append("tar")
    missing = [x for x in need if not shutil.which(x)]
    if missing:
        log(f"[WARN] missing optional dependency: {', '.join(missing)}; codec {codec} skipped")
        data["runs"].append(skip_run(
            "codec", f"{codec}: missing {', '.join(missing)}; install it or use another codec",
            cpus, codec,
        ))
        return
    with tempfile.TemporaryDirectory(prefix="hcb-codec-") as td:
        src = Path(td) / "input.bin"
        with open(src, "wb") as f:
            f.write(os.urandom(size))
        if codec == "gzip":
            arc = Path(td) / "input.gz"
            subprocess.run(["gzip", "-c", str(src)], stdout=open(arc, "wb"), check=True)
            cmd = ["gzip", "-dc", str(arc)]
        elif codec == "zstd":
            arc = Path(td) / "input.zst"
            threads = max(1, len(cpus))
            subprocess.run(["zstd", "-q", f"-T{threads}", "-o", str(arc), str(src)], check=True)
            cmd = ["zstd", "-q", "-dc", str(arc)]
        elif codec in ("tar.gz", "tar.zst"):
            arc = Path(td) / ("input.tar.gz" if codec == "tar.gz" else "input.tar.zst")
            tar = subprocess.Popen(["tar", "-cf", "-", "-C", td, "input.bin"], stdout=subprocess.PIPE)
            if codec == "tar.gz":
                subprocess.run(["gzip", "-c"], stdin=tar.stdout, stdout=open(arc, "wb"), check=True)
            else:
                subprocess.run(["zstd", "-q", f"-T{max(1, len(cpus))}", "-o", str(arc)],
                               stdin=tar.stdout, check=True)
            tar.wait()
            cmd = ["tar", "-xf", str(arc), "-O"]
        else:
            data["runs"].append(skip_run("codec", f"unsupported codec {codec}", cpus, codec))
            return

        # warmup
        subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
        before = cpu_times()
        t0 = time.perf_counter()
        p = subprocess.run(cmd, stdout=subprocess.DEVNULL)
        seconds = time.perf_counter() - t0
        after = cpu_times()
        if p.returncode != 0:
            data["runs"].append(skip_run("codec", f"{codec} decompression failed", cpus, codec))
            return
        with open(src, "rb") as fh:
            head = fh.read(64)
        data["runs"].append(make_run(
            "codec", f"{codec}-decode", seconds, arc.stat().st_size, size,
            "bytes/s", sum(head), cpus, kind="codec", codec=codec,
            size_bytes=size,
            extra={"threads": max(1, len(cpus)), "archive_bytes": arc.stat().st_size,
                   "cpu_util": round(cpu_util(before, after), 3)},
        ))


def codec_video(args, cpus: list[int], data: dict) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        log("[WARN] missing optional dependency: ffmpeg; codec video skipped")
        data["runs"].append(skip_run("codec", "ffmpeg not installed; install ffmpeg to run video codec", cpus, "video"))
        return
    seconds = max(1, int(args.video_seconds))
    frames = seconds * 30
    threads = max(1, len(cpus))
    with tempfile.TemporaryDirectory(prefix="hcb-video-") as td:
        src = Path(td) / "input.mp4"
        gen = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={args.video_size}:rate=30",
            "-t", str(seconds), "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", str(src),
        ]
        p = subprocess.run(gen)
        if p.returncode != 0:
            # Some builds lack libx264; mpeg4 is a portable fallback.
            gen[gen.index("libx264")] = "mpeg4"
            if subprocess.run(gen).returncode != 0:
                data["runs"].append(skip_run("codec", "ffmpeg cannot generate a test video", cpus, "video"))
                return
        size = src.stat().st_size
        for variant, extra in (
            ("video-decode", ["-f", "null", "-"]),
            ("video-encode", ["-c:v", "libx264", "-preset", "veryfast", "-f", "null", "-"]),
        ):
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", str(threads),
                   "-i", str(src)] + extra
            before = cpu_times()
            t0 = time.perf_counter()
            p = subprocess.run(cmd, stdout=subprocess.DEVNULL)
            elapsed = time.perf_counter() - t0
            after = cpu_times()
            if p.returncode != 0:
                data["runs"].append(skip_run("codec", f"{variant} failed", cpus, "video"))
                continue
            data["runs"].append(make_run(
                "codec", variant, elapsed, size, frames, "frames", size,
                cpus, kind="codec", codec="video", size_bytes=size,
                extra={"threads": threads, "frames": frames,
                       "resolution": args.video_size,
                       "cpu_util": round(cpu_util(before, after), 3)},
            ))


def codec_scene(args, cpus: list[int]) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    if args.codec == "base64":
        codec_base64(args, cpus, data)
    elif args.codec in ("gzip", "zstd", "tar.gz", "tar.zst"):
        codec_archive(args, cpus, data)
    elif args.codec == "video":
        codec_video(args, cpus, data)
    else:
        data["runs"].append(skip_run("codec", f"unsupported codec {args.codec}", cpus, args.codec))
    return data



def make_torch_device(torch, backend: str, index: int = -1):
    if backend == "privateuseone" and not hasattr(torch, "privateuseone"):
        raise RuntimeError(
            "PPU torch backend is not initialized: torch.privateuseone does not exist. "
            "Source the PPU/HGGC environment and set CUDA_VISIBLE_DEVICES to the "
            "physical card before importing torch; verify torch.cuda.is_available() is True."
        )
    if index >= 0 and backend != "cpu":
        return torch.device(f"{backend}:{index}")
    return torch.device(backend)


def resolve_torch_backend(torch, requested: str) -> str:
    """PPU's torch build exposes the device through the CUDA compatibility
    layer (torch.cuda.is_available() == True), not through torch.ppu.
    Map ppu/privateuseone to cuda when that is how the build is wired."""
    if requested in ("ppu", "privateuseone"):
        if hasattr(torch, "ppu"):
            return "ppu"
        try:
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                log(f"torch backend {requested} -> cuda (PPU CUDA-compatible build)")
                return "cuda"
        except Exception:
            pass
        try:
            name = torch._C._get_privateuse1_backend_name()
            if name and (name != "privateuseone" or hasattr(torch, name)):
                return name
        except Exception:
            pass
    return requested


# ---------------------------------------------------------------------------
# pinned host memory (torch allocator, NPU/CUDA/PPU backend)
# ---------------------------------------------------------------------------
def pinned_scene(args, cpus: list[int]) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    try:
        import torch
    except Exception as e:
        data["runs"].append(skip_run("pinned", f"torch unavailable: {e}; install torch first", cpus, "pinned"))
        return data
    backend = resolve_torch_backend(torch, args.backend or "npu")
    try:
        device = make_torch_device(torch, backend, args.device)
        if device.type == "cpu":
            raise RuntimeError("pinned copy needs a non-cpu device")
    except Exception as e:
        data["runs"].append(skip_run("pinned", f"cannot use torch device {backend}: {e}", cpus, "pinned"))
        return data

    mode = args.mode or "both"
    host_mem = args.host_mem or "pinned"
    pin_memory = host_mem == "pinned"
    for raw in args.sizes.split(","):
        raw = raw.strip()
        if not raw:
            continue
        nbytes = parse_size(raw)
        label = raw
        # first pin_memory allocation pays page-fault/driver setup; keep it out
        warm = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin_memory)
        del warm
        if mode in ("alloc", "both"):
            t0 = time.perf_counter()
            buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin_memory)
            alloc_s = time.perf_counter() - t0
            data["runs"].append(make_run(
                "pinned", f"alloc:{label}", alloc_s, nbytes, 1, "allocs",
                0, cpus, kind="copy",
                backend=backend, size_bytes=nbytes,
                extra={"mode": "alloc", "host_mem": host_mem,
                       "is_pinned": bool(buf.is_pinned())},
            ))
            del buf
        if mode in ("free", "both"):
            buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin_memory)
            t0 = time.perf_counter()
            del buf
            free_s = time.perf_counter() - t0
            data["runs"].append(make_run(
                "pinned", f"free:{label}", free_s, 0, 1, "frees", 0,
                cpus, kind="copy", backend=backend, size_bytes=nbytes,
                extra={"mode": "free", "host_mem": host_mem},
            ))
        if mode in ("copy", "both"):
            host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin_memory)
            dev = torch.empty(nbytes, dtype=torch.uint8, device=device)
            back = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin_memory)

            def sync():
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elif device.type == "npu":
                    torch.npu.synchronize()

            # Warm copy path once so allocator/page-fault costs are not in the
            # measured copy, but keep buffers for the timed copy.
            dev.copy_(host, non_blocking=True)
            back.copy_(dev, non_blocking=True)
            sync()

            t0 = time.perf_counter()
            dev.copy_(host, non_blocking=True)
            sync()
            h2d_s = time.perf_counter() - t0
            data["runs"].append(make_run(
                "pinned", f"h2d:{label}", h2d_s, nbytes, 1, "copies",
                int(back[0]) + int(back[-1]), cpus, kind="copy",
                backend=backend, size_bytes=nbytes,
                extra={"mode": "copy", "direction": "h2d", "host_mem": host_mem},
            ))

            t0 = time.perf_counter()
            back.copy_(dev, non_blocking=True)
            sync()
            d2h_s = time.perf_counter() - t0
            data["runs"].append(make_run(
                "pinned", f"d2h:{label}", d2h_s, nbytes, 1, "copies",
                int(back[0]) + int(back[-1]), cpus, kind="copy",
                backend=backend, size_bytes=nbytes,
                extra={"mode": "copy", "direction": "d2h", "host_mem": host_mem},
            ))
            del host, dev, back
    return data


# ---------------------------------------------------------------------------
# full operator pipeline (per-op H2D -> operator -> D2H)
# ---------------------------------------------------------------------------
def _pin_host(x):
    try:
        return x.pin_memory()
    except Exception:
        return x


def build_pipeline_case(torch, F, op, spec, device, dtype):
    """Return (host_inputs, run(dev_inputs), bytes_in).

    Weights/constants stay resident on device; only activations/indices are
    copied H2D each iteration. This mirrors a model layer whose weights are
    already loaded, while the op input/output crosses the host boundary.
    """
    def h(*shape):
        return _pin_host(torch.randn(*shape, dtype=dtype))

    def hi(*shape, high=30000):
        return _pin_host(torch.randint(0, high, shape, dtype=torch.int64))

    if op in ("add", "mul"):
        n = spec.get("elems", 4 * 1024 * 1024)
        a, b = h(n), h(n)
        return [a, b], (lambda d: d[0] + d[1] if op == "add" else d[0] * d[1]), a.numel() * 4 * 2
    if op == "matmul":
        n = spec.get("n", 1024)
        a = h(n, n)
        w = torch.randn(n, n, dtype=dtype, device=device)
        return [a], (lambda d: d[0] @ w), n * n * 4 * 2
    if op in ("relu", "gelu", "sigmoid", "tanh", "dropout"):
        n = spec.get("elems", 4 * 1024 * 1024)
        a = h(n)
        f = {"relu": F.relu, "gelu": F.gelu, "sigmoid": torch.sigmoid,
             "tanh": torch.tanh, "dropout": lambda x: F.dropout(x, 0.1, True)}[op]
        return [a], (lambda d: f(d[0])), a.numel() * 4
    if op == "softmax":
        b, d = spec.get("batch", 32), spec.get("dim", 4096)
        a = h(b, d)
        return [a], (lambda x: torch.softmax(x[0], dim=-1)), a.numel() * 4
    if op == "layer_norm":
        b, d = spec.get("batch", 32), spec.get("dim", 4096)
        a = h(b, d)
        g = torch.randn(d, dtype=dtype, device=device)
        be = torch.randn(d, dtype=dtype, device=device)
        return [a], (lambda x: F.layer_norm(x[0], (d,), g, be)), a.numel() * 4
    if op == "batch_norm":
        b, ch, hw = spec.get("batch", 8), spec.get("ch", 64), spec.get("hw", 32)
        a = h(b, ch, hw, hw)
        m = torch.zeros(ch, dtype=dtype, device=device)
        v = torch.ones(ch, dtype=dtype, device=device)
        g = torch.ones(ch, dtype=dtype, device=device)
        be = torch.zeros(ch, dtype=dtype, device=device)
        return [a], (lambda x: F.batch_norm(x[0], m, v, g, be, training=False)), a.numel() * 4
    if op == "conv2d":
        b, ic, hw, oc = spec.get("batch", 1), spec.get("in_ch", 3), spec.get("hw", 224), spec.get("out_ch", 64)
        a = h(b, ic, hw, hw)
        w = torch.randn(oc, ic, 3, 3, dtype=dtype, device=device)
        be = torch.randn(oc, dtype=dtype, device=device)
        return [a], (lambda x: F.conv2d(x[0], w, be)), a.numel() * 4
    if op in ("max_pool2d", "avg_pool2d"):
        b, ch, hw = spec.get("batch", 1), spec.get("ch", 64), spec.get("hw", 112)
        a = h(b, ch, hw, hw)
        f = F.max_pool2d if op == "max_pool2d" else F.avg_pool2d
        return [a], (lambda x: f(x[0], 2)), a.numel() * 4
    if op == "embedding":
        seq, dim = spec.get("seq", 32), spec.get("dim", 1024)
        idx = hi(seq, 512)
        w = torch.randn(30000, dim, dtype=dtype, device=device)
        return [idx], (lambda x: F.embedding(x[0], w)), idx.numel() * 8
    if op == "cat":
        d = spec.get("dim", 2048)
        a, b = h(1, d, d), h(1, d, d)
        return [a, b], (lambda x: torch.cat([x[0], x[1]], dim=0)), a.numel() * 4 * 2
    if op == "transpose":
        d = spec.get("dim", 2048)
        a = h(d, d)
        return [a], (lambda x: torch.transpose(x[0], 0, 1)), a.numel() * 4
    if op == "reshape":
        d = spec.get("dim", 2048)
        a = h(d, d)
        return [a], (lambda x: x[0].reshape(-1)), a.numel() * 4
    if op == "index_select":
        rows, cols = spec.get("rows", 100000), spec.get("cols", 64)
        a = h(rows, cols)
        idx = hi(rows, high=rows)
        return [a, idx], (lambda x: torch.index_select(x[0], 0, x[1])), a.numel() * 4 + idx.numel() * 8
    if op == "scaled_dot_product_attention":
        b, hh, sq, d = spec.get("batch", 1), spec.get("heads", 8), spec.get("seq", 512), spec.get("dim", 64)
        q, k, v = h(b, hh, sq, d), h(b, hh, sq, d), h(b, hh, sq, d)
        return [q, k, v], (lambda x: F.scaled_dot_product_attention(x[0], x[1], x[2])), q.numel() * 4 * 3
    raise ValueError(f"unsupported pipeline op {op}")


def pipeline_scene(args, cpus: list[int]) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        data["runs"].append(skip_run("pipeline", f"torch unavailable: {e}; install torch first", cpus, args.op))
        return data
    backend = resolve_torch_backend(torch, args.backend or "npu")
    try:
        device = make_torch_device(torch, backend, args.device)
        if device.type == "cpu":
            raise RuntimeError("pipeline needs a non-cpu device")
    except Exception as e:
        data["runs"].append(skip_run("pipeline", f"cannot use torch device {backend}: {e}", cpus, args.op))
        return data

    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    ops = [x.strip() for x in (args.ops or args.op or ",".join(TOP20)).split(",") if x.strip()]

    def sync():
        if device.type == "npu":
            torch.npu.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    for op in ops:
        for spec in PIPELINE_SHAPES.get(op, [{"label": "default"}]):
            label = spec.get("label", "default")
            try:
                hosts, fn, bytes_in = build_pipeline_case(torch, F, op, spec, device, dtype)
                # Preallocate: .to() would charge allocator/page-fault cost to
                # the timed H2D/D2H stages and make PPU look far slower.
                devs = [torch.empty_like(h, device=device) for h in hosts]
                for _ in range(2):
                    for dst, src in zip(devs, hosts):
                        dst.copy_(src, non_blocking=True)
                    warm_out = fn(devs)
                sync()
                host_out = _pin_host(torch.empty(warm_out.shape, dtype=warm_out.dtype))

                stages = []

                def timed(name, call):
                    sync()
                    t0 = time.perf_counter()
                    out = call()
                    sync()
                    us = (time.perf_counter() - t0) * 1e6
                    stages.append({"name": name, "us": round(us, 3)})
                    return out

                timed("h2d", lambda: [
                    dst.copy_(src, non_blocking=True)
                    for dst, src in zip(devs, hosts)
                ])
                out = timed("kernel", lambda: fn(devs))
                src = out
                if not out.is_contiguous():
                    src = timed("d2h_contiguous", lambda: out.contiguous())
                timed("d2h", lambda: host_out.copy_(src, non_blocking=True))
                total_us = sum(s["us"] for s in stages)
                checksum = int(float(host_out.reshape(-1)[0]) * 1e6)
                data["runs"].append(make_run(
                    "pipeline", f"{op}:{label}", total_us / 1e6, bytes_in, 1,
                    "ops", checksum, cpus, kind="operator", backend=backend,
                    op_name=op, dtype=args.dtype, size_bytes=bytes_in,
                    extra={"stages": stages, "stage_total_us": round(total_us, 3),
                           "pipeline_mode": "per-op", "host_mem": "pinned",
                           "device": backend, "shape": label},
                ))
            except Exception as e:
                data["runs"].append(skip_run("pipeline", f"{op}:{label} failed: {e}", cpus, f"{op}:{label}"))
    return data


# ---------------------------------------------------------------------------
# optional torch scenes
# ---------------------------------------------------------------------------
def graph_scene_impl(torch, F, args, cpus: list[int], device) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    if device.type not in ("npu", "cuda"):
        data["runs"].append(skip_run(
            "graph-layers",
            f"graph replay requires npu/cuda backend, got {device.type}",
            cpus, args.graph_block,
        ))
        return data

    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    bsz, seq, dim, heads = args.batch_size, args.seq_len, args.dim, args.heads
    head_dim = dim // heads

    def t(x):
        return x.to(device=device, dtype=dtype)

    def mlp(x):
        h = F.gelu(F.linear(x, w1, b1))
        return F.linear(h, w2, b2) + x

    def attention(x):
        qkv = F.linear(F.layer_norm(x, (dim,)), wqkv, bqkv)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq, heads, head_dim).transpose(1, 2)
        k = k.view(bsz, seq, heads, head_dim).transpose(1, 2)
        v = v.view(bsz, seq, heads, head_dim).transpose(1, 2)
        # Manual SDPA (matmul -> softmax -> matmul). torch's fused SDPA may
        # launch an internal stream that NPU graph capture cannot join.
        scores = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
        h = torch.softmax(scores, dim=-1) @ v
        h = h.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return F.linear(h, wo, bo) + x

    def transformer(x):
        x = attention(x)
        return mlp(x)

    def cnn(x):
        h = F.relu(F.batch_norm(F.conv2d(x, cw1, cb1), cm1, cv1, training=False))
        h = F.max_pool2d(h, 2)
        h = F.relu(F.batch_norm(F.conv2d(h, cw2, cb2), cm2, cv2, training=False))
        return h

    block = args.graph_block
    if block in ("transformer", "attention", "mlp"):
        x = t(torch.randn(bsz, seq, dim))
        w1 = t(torch.randn(dim * 4, dim))
        b1 = t(torch.randn(dim * 4))
        w2 = t(torch.randn(dim, dim * 4))
        b2 = t(torch.randn(dim))
        wqkv = t(torch.randn(dim * 3, dim))
        bqkv = t(torch.randn(dim * 3))
        wo = t(torch.randn(dim, dim))
        bo = t(torch.randn(dim))
        fn = {"transformer": transformer, "attention": attention, "mlp": mlp}[block]
    elif block == "cnn":
        x = t(torch.randn(1, 3, 224, 224))
        cw1 = t(torch.randn(16, 3, 3, 3))
        cb1 = t(torch.randn(16))
        cw2 = t(torch.randn(32, 16, 3, 3))
        cb2 = t(torch.randn(32))
        cm1 = t(torch.zeros(16))
        cv1 = t(torch.ones(16))
        cm2 = t(torch.zeros(32))
        cv2 = t(torch.ones(32))
        fn = cnn
    else:
        data["runs"].append(skip_run("graph-layers", f"unknown block {block}", cpus, block))
        return data

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        else:
            torch.npu.synchronize()

    graph_mode = "eager-fallback"
    g = None
    try:
        for _ in range(2):
            fn(x)
        sync()
        eager_out = fn(x).detach().clone()
        sync()
        if device.type == "cuda":
            # CUDA graph capture requires a non-default capture stream on
            # several vendor backends (including PPU's CUDA-compatible layer).
            cap_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    fn(x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream):
                out = fn(x)
        else:
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                out = fn(x)
        sync()
        graph_mode = "npu-graph" if device.type == "npu" else "cuda-graph"
    except Exception as e:
        log(f"graph capture failed ({e}); falling back to eager block")
        g = None
        out = fn(x)

    # Throughput: enqueue all replays, sync once. Per-iteration sync would
    # charge graph latency plus host/runtime synchronization to every replay.
    graph_valid = None
    graph_max_abs_diff = None
    for _ in range(2):
        if g is not None:
            g.replay()
        else:
            out = fn(x)
    sync()
    try:
        if g is not None:
            graph_max_abs_diff = float((out - eager_out).abs().max().item())
            graph_valid = bool(torch.allclose(out, eager_out, atol=1e-4, rtol=1e-4))
        else:
            graph_valid = True
            graph_max_abs_diff = 0.0
    except Exception as e:
        log(f"graph correctness check failed: {e}")
        graph_valid = False

    before = cpu_times()
    t0 = time.perf_counter()
    for _ in range(max(1, args.iters)):
        if g is not None:
            g.replay()
        else:
            out = fn(x)
    sync()
    seconds = time.perf_counter() - t0
    after = cpu_times()
    checksum = int(float(out.reshape(-1)[0].item()) * 1e6)
    data["runs"].append(make_run(
        "graph-layers", block, seconds, 0, max(1, args.iters), "graphs", checksum,
        cpus, kind="graph", backend=device.type, extra={
            "graph_block": block, "graph_mode": graph_mode,
            "graph_valid": graph_valid,
            "graph_max_abs_diff": graph_max_abs_diff,
            "batch_size": bsz, "seq_len": seq, "dim": dim, "heads": heads,
            "cpu_util": round(cpu_util(before, after), 3),
            "rate_mbs": (max(1, args.iters) / seconds) if seconds else 0.0,
            "per_graph_us": round(seconds * 1e6 / max(1, args.iters), 3),
        },
    ))
    return data


def torch_scene(args, cpus: list[int], graph: bool, small: bool = False) -> dict:
    scene_name = "graph-layers" if graph else ("small-ops" if small else "torch-ops")
    shapes = SMALL_OP_SHAPES if small else OP_SHAPES
    data = base()
    data["label"] = args.label or socket.gethostname()
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        log(f"[ERROR] missing required dependency: torch ({e})")
        data["runs"].append(skip_run(scene_name,
                                     f"torch unavailable: {e}; install torch first", cpus))
        return data

    backend = "cpu" if small else resolve_torch_backend(torch, args.backend or "cpu")
    try:
        device = make_torch_device(torch, backend, args.device if not small else -1)
        if small or not graph:
            # torch-ops/small-ops are host dispatch / latency measurements:
            # one CPU thread is intentional. Do not fan out just because the
            # affinity range covers multiple logical CPUs.
            torch.set_num_threads(1)
        elif device.type == "cpu":
            torch.set_num_threads(max(1, len(cpus)))
    except Exception as e:
        data["runs"].append(skip_run(scene_name,
                                     f"cannot use torch device {backend}: {e}", cpus))
        return data

    if graph:
        return graph_scene_impl(torch, F, args, cpus, device)

    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    ops = [x.strip() for x in (args.ops or ",".join(TOP20)).split(",") if x.strip()]
    iters = max(1, args.iters)

    def t(x):
        return x.to(device=device, dtype=dtype)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif hasattr(torch, device.type):
            mod = getattr(torch, device.type)
            if hasattr(mod, "synchronize"):
                mod.synchronize()

    def build(op, s):
        if op in ("add", "mul"):
            n = s.get("elems", 4 * 1024 * 1024)
            a = t(torch.randn(n))
            b = t(torch.randn(n))
            fn = (lambda: a + b) if op == "add" else (lambda: a * b)
            return fn, a.numel() * 4 * 3
        if op == "matmul":
            n = s.get("n", 1024)
            a = t(torch.randn(n, n))
            b = t(torch.randn(n, n))
            return (lambda: a @ b), n * n * 4 * 3
        if op in ("relu", "gelu", "sigmoid", "tanh"):
            n = s.get("elems", 4 * 1024 * 1024)
            a = t(torch.randn(n))
            f = {"relu": F.relu, "gelu": F.gelu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}[op]
            return (lambda: f(a)), a.numel() * 4 * 2
        if op == "softmax":
            batch, dim = s.get("batch", 32), s.get("dim", 4096)
            a = t(torch.randn(batch, dim))
            return (lambda: torch.softmax(a, dim=-1)), a.numel() * 4 * 2
        if op == "layer_norm":
            batch, dim = s.get("batch", 32), s.get("dim", 4096)
            a = t(torch.randn(batch, dim))
            return (lambda: F.layer_norm(a, (dim,))), a.numel() * 4 * 2
        if op == "batch_norm":
            batch, ch, hw = s.get("batch", 8), s.get("ch", 64), s.get("hw", 32)
            a = t(torch.randn(batch, ch, hw, hw))
            m = t(torch.zeros(ch))
            v = t(torch.ones(ch))
            return (lambda: F.batch_norm(a, m, v, training=False)), a.numel() * 4 * 2
        if op == "conv2d":
            batch, in_ch, hw, out_ch = s.get("batch", 1), s.get("in_ch", 3), s.get("hw", 224), s.get("out_ch", 64)
            a = t(torch.randn(batch, in_ch, hw, hw))
            w = t(torch.randn(out_ch, in_ch, 3, 3))
            return (lambda: F.conv2d(a, w)), a.numel() * 4 * 2
        if op in ("max_pool2d", "avg_pool2d"):
            batch, ch, hw = s.get("batch", 1), s.get("ch", 64), s.get("hw", 112)
            a = t(torch.randn(batch, ch, hw, hw))
            f = F.max_pool2d if op == "max_pool2d" else F.avg_pool2d
            return (lambda: f(a, 2)), a.numel() * 4 * 2
        if op == "embedding":
            seq, dim = s.get("seq", 32), s.get("dim", 1024)
            idx = torch.randint(0, 30000, (seq, 512), device=device)
            w = t(torch.randn(30000, dim))
            return (lambda: F.embedding(idx, w)), idx.numel() * 4 * 2
        if op == "dropout":
            n = s.get("elems", 4 * 1024 * 1024)
            a = t(torch.randn(n))
            return (lambda: F.dropout(a, p=0.1, training=True)), a.numel() * 4 * 2
        if op == "cat":
            d = s.get("dim", 2048)
            a = t(torch.randn(1, d, d))
            b = t(torch.randn(1, d, d))
            return (lambda: torch.cat([a, b], dim=0)), a.numel() * 4 * 3
        if op == "transpose":
            d = s.get("dim", 2048)
            a = t(torch.randn(d, d))
            return (lambda: torch.transpose(a, 0, 1)), a.numel() * 4 * 2
        if op == "reshape":
            d = s.get("dim", 2048)
            a = t(torch.randn(d, d))
            return (lambda: a.reshape(-1)), a.numel() * 4 * 2
        if op == "index_select":
            rows, cols = s.get("rows", 100000), s.get("cols", 64)
            a = t(torch.randn(rows, cols))
            idx = torch.randint(0, rows, (rows,), device=device)
            return (lambda: torch.index_select(a, 0, idx)), a.numel() * 4 * 2
        if op == "scaled_dot_product_attention":
            b, h, sq, d = s.get("batch", 1), s.get("heads", 8), s.get("seq", 512), s.get("dim", 64)
            q = t(torch.randn(b, h, sq, d))
            k = t(torch.randn(b, h, sq, d))
            v = t(torch.randn(b, h, sq, d))
            return (lambda: F.scaled_dot_product_attention(q, k, v)), q.numel() * 4 * 4
        raise ValueError(f"unsupported op {op}")

    # Global warmup: run the first two op/shape cases once without recording.
    # The first measured shape otherwise pays backend/allocator/event cold-start
    # cost, which made add:4M look slower than add:16M.
    warm_pairs = []
    for op in ops:
        for spec in shapes.get(op, [{"label": "default"}]):
            warm_pairs.append((op, spec))
            if len(warm_pairs) >= 2:
                break
        if len(warm_pairs) >= 2:
            break
    warm_names = []
    for wop, wspec in warm_pairs:
        try:
            wfn, _ = build(wop, wspec)
            for _ in range(3):
                wfn()
            sync()
            warm_names.append(f"{wop}:{wspec.get('label', 'default')}")
        except Exception as e:
            log(f"torch warmup {wop}:{wspec.get('label', 'default')} failed: {e}")

    for op in ops:
        for spec in shapes.get(op, [{"label": "default"}]):
            label = spec.get("label", "default")
            try:
                fn, bytes_in = build(op, spec)
                for _ in range(3):
                    out = fn()
                sync()

                def make_event():
                    if device.type == "cuda":
                        return torch.cuda.Event(enable_timing=True)
                    if device.type == "npu" and hasattr(torch.npu, "Event"):
                        return torch.npu.Event(enable_timing=True)
                    return None

                # single-step breakdown: dispatch, device span, sync wait, e2e
                sync()
                ev0, ev1 = make_event(), make_event()
                if ev0 is not None:
                    # first Event record on NPU/PPU can initialize the timing
                    # backend; keep it out of the measured sample.
                    ev0.record()
                    ev1.record()
                    sync()
                    ev0.elapsed_time(ev1)
                if ev0 is not None:
                    ev0.record()
                t_dispatch = time.perf_counter()
                out = fn()
                host_us_single = (time.perf_counter() - t_dispatch) * 1e6
                if ev1 is not None:
                    ev1.record()
                t_sync = time.perf_counter()
                sync()
                sync_us = (time.perf_counter() - t_sync) * 1e6
                e2e_us = host_us_single + sync_us
                device_span_us = None
                if ev0 is not None and ev1 is not None:
                    device_span_us = ev0.elapsed_time(ev1) * 1000.0

                before = cpu_times()
                rounds = []
                for _round in range(max(1, args.repeats)):
                    ev_loop0, ev_loop1 = make_event(), make_event()
                    if ev_loop0 is not None:
                        ev_loop0.record()
                    per_iter = []
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        t_call = time.perf_counter()
                        out = fn()
                        per_iter.append((time.perf_counter() - t_call) * 1e6)
                    if ev_loop1 is not None:
                        ev_loop1.record()
                    t_after_dispatch = time.perf_counter()
                    sync()
                    seconds = time.perf_counter() - t0
                    sync_total_us = (time.perf_counter() - t_after_dispatch) * 1e6
                    device_loop_us = None
                    if ev_loop0 is not None and ev_loop1 is not None:
                        device_loop_us = ev_loop0.elapsed_time(ev_loop1) * 1000.0
                    ordered = sorted(per_iter)
                    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
                    rounds.append({
                        "dispatch_median_us": statistics.median(per_iter),
                        "dispatch_mean_us": statistics.mean(per_iter),
                        "dispatch_p95_us": p95,
                        "dispatch_total_us": sum(per_iter),
                        "seconds": seconds,
                        "rate_mbs": (bytes_in * iters / 1e6) / seconds if seconds else 0.0,
                        "sync_total_us": sync_total_us,
                        "device_loop_us": device_loop_us,
                    })
                after = cpu_times()
                dispatch_samples = [x["dispatch_median_us"] for x in rounds]
                seconds_samples = [x["seconds"] for x in rounds]
                rate_samples = [x["rate_mbs"] for x in rounds]
                sync_samples = [x["sync_total_us"] for x in rounds]
                device_samples = [x["device_loop_us"] for x in rounds if x["device_loop_us"] is not None]
                seconds = statistics.median(seconds_samples)
                dispatch_total_us = statistics.median([x["dispatch_total_us"] for x in rounds])
                sync_total_us = statistics.median(sync_samples)
                device_loop_us = statistics.median(device_samples) if device_samples else None
                checksum = int(float(out.reshape(-1)[0].item()) * 1e6)
                rec = make_run(
                    scene_name, f"{op}:{label}", seconds, bytes_in * iters, iters,
                    "ops", checksum, cpus, kind="torch", backend=backend,
                    op_name=op, dtype=args.dtype,
                    extra={"cpu_util": round(cpu_util(before, after), 3),
                           "device": backend, "shape": label,
                           "measure_mode": "cpu_sync" if small else "device_dispatch",
                           "cpu_mode": bool(small),
                           "op_us": round(statistics.median(dispatch_samples), 3),
                           "host_dispatch_us": round(statistics.median(dispatch_samples), 3),
                           "host_dispatch_min_us": round(min(dispatch_samples), 3),
                           "host_dispatch_max_us": round(max(dispatch_samples), 3),
                           "host_dispatch_samples_us": [round(x, 3) for x in dispatch_samples],
                           "host_dispatch_single_us": round(host_us_single, 3),
                           "device_span_us": None if device_span_us is None else round(device_span_us, 3),
                           "sync_us": round(sync_us, 3),
                           "e2e_us": round(e2e_us, 3),
                           "host_dispatch_total_us": round(dispatch_total_us, 3),
                           "host_dispatch_total_min_us": round(min(x["dispatch_total_us"] for x in rounds), 3),
                           "host_dispatch_total_max_us": round(max(x["dispatch_total_us"] for x in rounds), 3),
                           "host_dispatch_avg_us": round(statistics.mean(dispatch_samples), 3),
                           "host_dispatch_mean_us": round(statistics.mean(dispatch_samples), 3),
                           "host_dispatch_round_mean_us": [round(x["dispatch_mean_us"], 3) for x in rounds],
                           "host_dispatch_round_p95_us": [round(x["dispatch_p95_us"], 3) for x in rounds],
                           "host_dispatch_p95_us": round(statistics.median([x["dispatch_p95_us"] for x in rounds]), 3),
                           "warmup_ops": ",".join(warm_names),
                           "device_loop_span_us": None if device_loop_us is None else round(device_loop_us, 3),
                           "device_loop_span_min_us": round(min(device_samples), 3) if device_samples else None,
                           "device_loop_span_max_us": round(max(device_samples), 3) if device_samples else None,
                           "sync_total_us": round(sync_total_us, 3),
                           "sync_total_min_us": round(min(sync_samples), 3),
                           "sync_total_max_us": round(max(sync_samples), 3),
                           "e2e_total_us": round(seconds * 1e6, 3),
                           "rate_mbs_median": round(statistics.median(rate_samples), 3),
                           "rate_mbs_min": round(min(rate_samples), 3),
                           "rate_mbs_max": round(max(rate_samples), 3),
                           "repeats": max(1, args.repeats)},
                )
                rec["iters"] = iters
                data["runs"].append(rec)
            except Exception as e:
                data["runs"].append(skip_run(scene_name, f"{op}:{label} failed: {e}", cpus, f"{op}:{label}"))
    return data


# ---------------------------------------------------------------------------
# dependency check
# ---------------------------------------------------------------------------
def check_deps() -> int:
    """Required dependencies abort the run; optional codec deps only warn."""
    checks = [
        ("python3", shutil.which("python3") or sys.executable, "required", ""),
        ("numpy", None, "required", "python3 -m pip install numpy"),
        ("torch", None, "required", "install the torch build for your backend (CUDA/NPU/PPU)"),
        ("ffmpeg", shutil.which("ffmpeg"), "optional", "install ffmpeg (codec-video only)"),
        ("zstd", shutil.which("zstd"), "optional", "install zstd (codec-zstd/tar.zst only)"),
        ("gzip", shutil.which("gzip"), "optional", "install gzip (codec-gzip/tar.gz only)"),
        ("tar", shutil.which("tar"), "optional", "install tar (codec-tar.* only)"),
    ]
    try:
        import numpy  # noqa: F401
        checks[1] = ("numpy", True, "required", "")
    except Exception:
        pass
    try:
        import torch  # noqa: F401
        checks[2] = ("torch", True, "required", "")
    except Exception:
        pass
    print("dependency status:")
    missing_required = []
    missing_optional = []
    for name, ok, level, hint in checks:
        status = "OK" if ok else "MISSING"
        status_text = status
        if not ok:
            status_text = _paint(status, "1;31" if level == "required" else "1;33", sys.stdout)
        print(f"  {status_text:7s} {name:10s} [{level}]" + (f"  -> {hint}" if not ok else ""))
        if not ok:
            if level == "required":
                missing_required.append(name)
            else:
                missing_optional.append(name)
    for name in missing_optional:
        line = f"[WARN] missing optional dependency: {name}; related codec scene will be skipped"
        print(_paint(line, "1;33", sys.stdout), flush=True)
    for name in missing_required:
        line = f"[ERROR] missing required dependency: {name}; required scenes cannot run"
        print(_paint(line, "1;31", sys.stderr), file=sys.stderr, flush=True)
    return 1 if missing_required else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=["numpy-compute", "codec", "torch-ops", "small-ops", "graph-layers", "pinned", "pipeline"])
    p.add_argument("--cpu-range", default="")
    p.add_argument("--cpu", type=int, default=None)
    p.add_argument("--cpu-count", type=int, default=None)
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3,
                   help="torch-ops: independent measurement rounds; report median/min/max")
    p.add_argument("--size", default="64M")
    p.add_argument("--codec", default="base64")
    p.add_argument("--sizes", default="1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M")
    p.add_argument("--mode", default="both")
    p.add_argument("--host-mem", choices=["pinned", "pageable"], default="pinned")
    p.add_argument("--op", default="")
    p.add_argument("--device", type=int, default=-1)
    p.add_argument("--ops", default="")
    p.add_argument("--matrix", type=int, default=1024)
    p.add_argument("--elements", type=int, default=8 * 1024 * 1024)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--graph-block", default="transformer")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--video-size", default="1280x720")
    p.add_argument("--video-seconds", type=int, default=2)
    p.add_argument("--backend", default="cpu")
    p.add_argument("--check-deps", action="store_true")
    args = p.parse_args(argv)
    if args.check_deps:
        return check_deps()

    cpus = parse_cpu_range(args.cpu_range)
    if not cpus and args.cpu is not None and args.cpu >= 0:
        count = args.cpu_count or 1
        cpus = list(range(args.cpu, args.cpu + count))
    bind_cpus(cpus)
    if cpus:
        n = str(max(1, len(cpus)))
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = n

    if args.scene == "numpy-compute":
        data = numpy_scene(args, cpus)
    elif args.scene == "codec":
        data = codec_scene(args, cpus)
    elif args.scene == "torch-ops":
        data = torch_scene(args, cpus, False)
    elif args.scene == "small-ops":
        data = torch_scene(args, cpus, False, small=True)
    elif args.scene == "graph-layers":
        data = torch_scene(args, cpus, True)
    elif args.scene == "pinned":
        data = pinned_scene(args, cpus)
    elif args.scene == "pipeline":
        data = pipeline_scene(args, cpus)
    else:
        p.print_help()
        return 2
    write_report(args.out, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
