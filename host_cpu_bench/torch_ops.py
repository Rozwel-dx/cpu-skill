#!/usr/bin/env python3
"""Step-4 companion: real PyTorch eager overhead for small ops.

The C `launch` scene measures the raw runtime dispatch floor (~us). This script
measures the *real* eager path — Python interpreter + framework dispatch +
kernel — which is what an actual torch program pays. Also does a device
small-op and a device copy when a torch device backend (cuda/xpu/npu) is present.

Emits host_cpu_bench JSON so `./run.sh compare` can read it alongside the C runs.
Scene names: torch-cpu-op (kind=cpu), torch-dev-op (kind=operator, method=add),
torch-dev-h2d / torch-dev-d2h (kind=copy, host_mem=pageable). Keeping these
fields means compare.py will not silently pair a pageable torch copy with a
pinned C copy.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path

import torch


def xpu_enabled() -> bool:
    """XPU is temporarily out of scope; HOST_CPU_BENCH_ENABLE_XPU=1 restores it."""
    v = os.environ.get("HOST_CPU_BENCH_ENABLE_XPU", "")
    if not v:
        return False
    return v[0] not in "0nNfF"


def detect_device():
    if torch.cuda.is_available():
        return "cuda", torch.cuda
    if xpu_enabled() and hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", torch.xpu
    try:
        import torch_npu  # noqa: F401
    except Exception:
        torch_npu = None
    if torch_npu is not None and torch.npu.is_available():
        return "npu", torch.npu
    return None, None


def _device(dev_name, dev_mod):
    return torch.device(f"{dev_name}:{dev_mod.current_device()}")


def run_record(scene, kind, step, backend, seconds, bytes_in, units_done, unit_name,
               skipped=False, reason="", method=None, host_mem=None):
    ok = seconds > 0 and not skipped
    rec = {
        "scene": scene,
        "kind": kind,
        "step": step,
        "backend": backend,
        "skipped": skipped,
        "skip_reason": reason if skipped else None,
        "bind_cpu": -1,
        "n": 0, "c": 0, "h": 0, "w": 0,
        "iters": int(units_done) if not skipped else 0,
        "seconds": seconds,
        "rate_mbs": (bytes_in / 1e6 / seconds) if ok else 0.0,
        "units_s": (units_done / seconds) if ok else 0.0,
        "unit_name": unit_name,
        "ipc": 0.0, "miss_rate": 0.0, "mhz": 0.0, "cpu_util": 1.0 if ok else 0.0,
        "pmu": "unavailable",
        "cycles": 0, "instructions": 0, "misses": 0, "refs": 0,
        "bytes_in": int(bytes_in) if not skipped else 0,
        "units_done": int(units_done) if not skipped else 0,
        "checksum": 0,
    }
    if method:
        rec["method"] = method
    if host_mem:
        rec["host_mem"] = host_mem
    return rec


def bench_cpu_op(iters: int):
    torch.set_num_threads(1)
    n = 1024
    x = torch.randn(n)
    y = torch.randn(n)
    for _ in range(200):
        z = x + y
    t0 = time.perf_counter()
    for _ in range(iters):
        z = x + y
    dt = time.perf_counter() - t0
    bytes_in = iters * n * 4 * 3  # read x,y write z
    return dt, bytes_in, iters


def bench_device_op(dev_name, dev_mod, iters: int):
    n = 1024
    dev = _device(dev_name, dev_mod)
    x = torch.randn(n, device=dev)
    y = torch.randn(n, device=dev)
    for _ in range(200):
        z = x + y
    dev_mod.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        z = x + y
    dev_mod.synchronize()
    dt = time.perf_counter() - t0
    bytes_in = iters * n * 4 * 3
    return dt, bytes_in, iters


def bench_device_copy(dev_name, dev_mod, direction, iters: int):
    elems = 8 * 64 * 128 * 128  # 8.4M floats ~ 33.5MB
    dev = _device(dev_name, dev_mod)
    cpu = torch.randn(elems)
    dv = torch.empty(elems, device=dev)
    for _ in range(5):
        if direction == "h2d":
            dv.copy_(cpu)
        else:
            cpu.copy_(dv)
    dev_mod.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        if direction == "h2d":
            dv.copy_(cpu)
        else:
            cpu.copy_(dv)
    dev_mod.synchronize()
    dt = time.perf_counter() - t0
    bytes_in = iters * elems * 4
    return dt, bytes_in, iters


def main() -> int:
    try:
        import sys

        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="host_cpu_bench torch eager companion")
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--iters", type=int, default=20000)
    args = p.parse_args()

    host = socket.gethostname()
    label = args.label or host
    runs = []

    try:
        dt, b, u = bench_cpu_op(args.iters)
        runs.append(run_record("torch-cpu-op", "torch", 4, "cpu", dt, b, u, "ops"))
        print(f"[torch] torch-cpu-op {u/dt:.0f} ops/s  {dt/u*1e6:.2f} us/op")
    except Exception as e:
        runs.append(run_record("torch-cpu-op", "torch", 4, "cpu", 0, 0, 0, "ops", True, f"torch cpu failed: {e}"))

    dev_name, dev_mod = detect_device()
    if dev_name:
        try:
            dt, b, u = bench_device_op(dev_name, dev_mod, max(1, args.iters // 10))
            runs.append(run_record("torch-dev-op", "operator", 4, dev_name, dt, b, u, "ops",
                                   method="add"))
            print(f"[torch] torch-dev-op({dev_name}) {u/dt:.0f} ops/s  {dt/u*1e6:.2f} us/op")
        except Exception as e:
            runs.append(run_record("torch-dev-op", "operator", 4, dev_name, 0, 0, 0, "ops", True, str(e)))
        for d in ("h2d", "d2h"):
            try:
                dt, b, u = bench_device_copy(dev_name, dev_mod, d, 20)
                # Source/destination host tensor is pageable; torch may stage
                # internally, so record it rather than claiming pinned.
                runs.append(run_record(f"torch-dev-{d}", "copy", 3, dev_name, dt, b, u, "copies",
                                       host_mem="pageable"))
                print(f"[torch] torch-dev-{d}({dev_name}) {b/dt/1e6:.1f} MB/s")
            except Exception as e:
                runs.append(run_record(f"torch-dev-{d}", "copy", 3, dev_name, 0, 0, 0, "copies", True, str(e)))
    else:
        print("[torch] no device torch backend (cuda/xpu/npu); device scenes skipped")

    payload = {
        "schema": "host_cpu_bench/v1",
        "label": label,
        "host": host,
        "machine": platform.machine(),
        "runs": runs,
    }
    try:
        from hostinfo import collect as _collect_host_info

        payload["host_info"] = _collect_host_info()
    except Exception:
        pass
    if args.out:
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())