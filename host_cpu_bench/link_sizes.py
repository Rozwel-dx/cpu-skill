#!/usr/bin/env python3
"""Run h2d/d2h over a size matrix and merge results into one JSON.

The C h2d/d2h scenes take n*c*h*w floats.  For a raw byte count we use
n=c=h=1 and w=bytes/4, then run one C process per size.  Small sizes get many
iterations (latency), large sizes few (bandwidth).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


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


def default_iters(nbytes: int) -> int:
    if nbytes <= 64 * 1024:
        return 2000
    if nbytes <= 1024 * 1024:
        return 500
    if nbytes <= 64 * 1024 * 1024:
        return 50
    return 10


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=["h2d", "d2h"], required=True)
    p.add_argument("--sizes", default="1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M")
    p.add_argument("--iters", type=int, default=0, help="0 = adaptive per size")
    p.add_argument("--backend", default="auto")
    p.add_argument("--device", type=int, default=-1)
    p.add_argument("--cpu", type=int, default=0)
    p.add_argument("--cpu-range", default="")
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.cpu_range and hasattr(os, "sched_setaffinity"):
        cpus = []
        for part in args.cpu_range.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                cpus.extend(range(int(a), int(b) + 1))
            elif part.strip():
                cpus.append(int(part))
        try:
            os.sched_setaffinity(0, set(cpus))
        except OSError:
            pass

    merged = None
    runs = []
    for raw in args.sizes.split(","):
        raw = raw.strip()
        if not raw:
            continue
        nbytes = parse_size(raw)
        if nbytes % 4:
            print(f"skip {raw}: not a multiple of 4 bytes", file=sys.stderr)
            continue
        words = nbytes // 4
        if words > 2**31 - 1:
            print(f"skip {raw}: too large for one w dimension", file=sys.stderr)
            continue
        iters = args.iters or default_iters(nbytes)
        with tempfile.TemporaryDirectory(prefix="hcb-link-") as td:
            tmp = Path(td) / "one.json"
            cmd = [
                str(HERE / "host-cpu-bench"), "--scene", args.scene,
                "--backend", args.backend, "--cpu", "-1",
                "--n", "1", "--c", "1", "--h", "1", "--w", str(words),
                "--iters", str(iters), "--warmup", "1",
                "--label", args.label, "--out", str(tmp),
            ]
            if args.device >= 0:
                cmd.extend(["--device", str(args.device)])
            print(f"link {raw}: {nbytes} B, iters={iters}", flush=True)
            proc = subprocess.run(cmd, cwd=str(HERE))
            if proc.returncode != 0 or not tmp.is_file():
                print(f"skip {raw}: C scene failed rc={proc.returncode}", file=sys.stderr)
                continue
            one = json.loads(tmp.read_text(encoding="utf-8"))
            if merged is None:
                merged = one
            for r in one.get("runs", []):
                if r.get("skipped"):
                    continue
                r["variant"] = raw
                r["size_bytes"] = nbytes
                r["direction"] = args.scene
                r["sizes_arg"] = args.sizes
                r["cpu_range"] = args.cpu_range
                r["cpu_count"] = len(cpus) if args.cpu_range else 1
                runs.append(r)
    if merged is None:
        print("no link sizes completed", file=sys.stderr)
        return 1
    merged["runs"] = runs
    if "host_info" not in merged:
        try:
            from hostinfo import collect as _collect_host_info

            merged["host_info"] = _collect_host_info()
        except Exception:
            pass
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(runs)} sizes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
