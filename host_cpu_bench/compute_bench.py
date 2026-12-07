#!/usr/bin/env python3
"""CPU compute / codec companion for host_cpu_bench.

New v2 scenes:
  numpy-compute : NumPy matmul / elementwise / reduction (optional numpy)
  codec         : base64, gzip, zstd, tar.gz; video requires ffmpeg
  torch-ops     : top-20 torch ops (optional torch)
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


def log(msg: str) -> None:
    print(f"[compute] {msg}", flush=True)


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
        "graph-layers": "graph",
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
        "op_name": variant if scene == "torch-ops" else None,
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


def codec_scene(args, cpus: list[int]) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    if args.codec == "base64":
        codec_base64(args, cpus, data)
    elif args.codec in ("gzip", "zstd", "tar.gz", "tar.zst"):
        codec_archive(args, cpus, data)
    elif args.codec == "video":
        if not shutil.which("ffmpeg"):
            data["runs"].append(skip_run("codec", "ffmpeg not installed; install ffmpeg to run video codec", cpus, "video"))
        else:
            data["runs"].append(skip_run("codec", "video codec scene not implemented yet", cpus, "video"))
    else:
        data["runs"].append(skip_run("codec", f"unsupported codec {args.codec}", cpus, args.codec))
    return data


# ---------------------------------------------------------------------------
# optional torch scenes
# ---------------------------------------------------------------------------
def torch_scene(args, cpus: list[int], graph: bool) -> dict:
    data = base()
    data["label"] = args.label or socket.gethostname()
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        data["runs"].append(skip_run("graph-layers" if graph else "torch-ops",
                                     f"torch unavailable: {e}; install torch first", cpus))
        return data

    if graph:
        data["runs"].append(skip_run(
            "graph-layers",
            "torch graph-layers backend not wired yet; needs CUDA/NPU/PPU graph smoke test",
            cpus,
        ))
        return data

    backend = args.backend or "cpu"
    try:
        device = torch.device(backend)
        if device.type == "cpu":
            torch.set_num_threads(max(1, len(cpus)))
    except Exception as e:
        data["runs"].append(skip_run("torch-ops", f"cannot use torch device {backend}: {e}", cpus))
        return data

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

    def build(op):
        if op in ("add", "mul"):
            a = t(torch.randn(4 * 1024 * 1024))
            b = t(torch.randn(4 * 1024 * 1024))
            fn = (lambda: a + b) if op == "add" else (lambda: a * b)
            return fn, a.numel() * 4 * 3
        if op == "matmul":
            a = t(torch.randn(1024, 1024))
            b = t(torch.randn(1024, 1024))
            return (lambda: a @ b), 1024 * 1024 * 4 * 3
        if op in ("relu", "gelu", "sigmoid", "tanh"):
            a = t(torch.randn(8 * 1024 * 1024))
            f = {"relu": F.relu, "gelu": F.gelu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}[op]
            return (lambda: f(a)), a.numel() * 4 * 2
        if op == "softmax":
            a = t(torch.randn(32, 4096))
            return (lambda: torch.softmax(a, dim=-1)), a.numel() * 4 * 2
        if op == "layer_norm":
            a = t(torch.randn(32, 4096))
            return (lambda: F.layer_norm(a, (4096,))), a.numel() * 4 * 2
        if op == "batch_norm":
            a = t(torch.randn(8, 64, 32, 32))
            m = t(torch.zeros(64))
            v = t(torch.ones(64))
            return (lambda: F.batch_norm(a, m, v, training=False)), a.numel() * 4 * 2
        if op == "conv2d":
            a = t(torch.randn(1, 3, 224, 224))
            w = t(torch.randn(64, 3, 3, 3))
            return (lambda: F.conv2d(a, w)), a.numel() * 4 * 2
        if op in ("max_pool2d", "avg_pool2d"):
            a = t(torch.randn(1, 64, 112, 112))
            f = F.max_pool2d if op == "max_pool2d" else F.avg_pool2d
            return (lambda: f(a, 2)), a.numel() * 4 * 2
        if op == "embedding":
            idx = torch.randint(0, 30000, (32, 512), device=device)
            w = t(torch.randn(30000, 1024))
            return (lambda: F.embedding(idx, w)), idx.numel() * 4 * 2
        if op == "dropout":
            a = t(torch.randn(8 * 1024 * 1024))
            return (lambda: F.dropout(a, p=0.1, training=True)), a.numel() * 4 * 2
        if op == "cat":
            a = t(torch.randn(1, 2048, 2048))
            b = t(torch.randn(1, 2048, 2048))
            return (lambda: torch.cat([a, b], dim=0)), a.numel() * 4 * 3
        if op == "transpose":
            a = t(torch.randn(2048, 2048))
            return (lambda: torch.transpose(a, 0, 1)), a.numel() * 4 * 2
        if op == "reshape":
            a = t(torch.randn(2048, 2048))
            return (lambda: a.reshape(-1)), a.numel() * 4 * 2
        if op == "index_select":
            a = t(torch.randn(100000, 64))
            idx = torch.randint(0, 100000, (100000,), device=device)
            return (lambda: torch.index_select(a, 0, idx)), a.numel() * 4 * 2
        if op == "scaled_dot_product_attention":
            q = t(torch.randn(1, 8, 512, 64))
            k = t(torch.randn(1, 8, 512, 64))
            v = t(torch.randn(1, 8, 512, 64))
            return (lambda: F.scaled_dot_product_attention(q, k, v)), q.numel() * 4 * 4
        raise ValueError(f"unsupported op {op}")

    for op in ops:
        try:
            fn, bytes_in = build(op)
            out = fn()
            sync()
            before = cpu_times()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn()
            sync()
            seconds = time.perf_counter() - t0
            after = cpu_times()
            checksum = int(float(out.reshape(-1)[0].item()) * 1e6)
            data["runs"].append(make_run(
                "torch-ops", op, seconds, bytes_in * iters, iters, "ops", checksum, cpus,
                kind="torch", backend=backend, op_name=op, dtype=args.dtype,
                extra={"cpu_util": round(cpu_util(before, after), 3),
                       "device": backend},
            ))
        except Exception as e:
            data["runs"].append(skip_run("torch-ops", f"{op} failed: {e}", cpus, op))
    return data


# ---------------------------------------------------------------------------
# dependency check
# ---------------------------------------------------------------------------
def check_deps() -> int:
    checks = [
        ("python3", shutil.which("python3") or sys.executable, ""),
        ("numpy", None, "python3 -m pip install numpy"),
        ("torch", None, "install the torch build for your backend (CUDA/NPU/PPU)"),
        ("ffmpeg", shutil.which("ffmpeg"), "install ffmpeg"),
        ("zstd", shutil.which("zstd"), "install zstd"),
        ("gzip", shutil.which("gzip"), "install gzip"),
        ("tar", shutil.which("tar"), "install tar"),
    ]
    try:
        import numpy  # noqa: F401
        checks[1] = ("numpy", True, "")
    except Exception:
        pass
    try:
        import torch  # noqa: F401
        checks[2] = ("torch", True, "")
    except Exception:
        pass
    print("dependency status:")
    missing = []
    for name, ok, hint in checks:
        status = "OK" if ok else "MISSING"
        print(f"  {status:7} {name}" + (f"  -> {hint}" if not ok else ""))
        if not ok:
            missing.append(name)
    return 0 if not missing else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=["numpy-compute", "codec", "torch-ops", "graph-layers"])
    p.add_argument("--cpu-range", default="")
    p.add_argument("--cpu", type=int, default=None)
    p.add_argument("--cpu-count", type=int, default=None)
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--size", default="64M")
    p.add_argument("--codec", default="base64")
    p.add_argument("--ops", default="")
    p.add_argument("--matrix", type=int, default=1024)
    p.add_argument("--elements", type=int, default=8 * 1024 * 1024)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--graph-block", default="transformer")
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
    elif args.scene == "graph-layers":
        data = torch_scene(args, cpus, True)
    else:
        p.print_help()
        return 2
    write_report(args.out, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
