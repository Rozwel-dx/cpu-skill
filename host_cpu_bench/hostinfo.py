#!/usr/bin/env python3
"""Collect host topology / memory / OS facts for host_cpu_bench reports.

The benchmark JSON is produced by C (and speccpu.py); this module augments it
with a `host_info` object so a later `report`/`compare` can explain why two
machines differ (CPU model, DIMM speed, NUMA layout, governor, ...).

Only standard-library + /proc + /sys + optional lscpu/dmidecode are used.
Everything is best-effort: missing tools or permissions leave fields empty
instead of failing the benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def _read(path: str, default: str = "") -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "LC_ALL": "C", "LANG": "C"},
        )
        return p.stdout if p.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _int(value, default=None):
    if value is None:
        return default
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        m = re.search(r"-?\d+", str(value))
        return int(m.group(0)) if m else default


def _float(value, default=None):
    if value is None:
        return default
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return float(m.group(0)) if m else default


def _size_kb(value) -> int | None:
    """'512 KiB' / '32 MiB' / '1.5 GiB' / '64K' -> KiB."""
    if value is None:
        return None
    s = str(value).strip().lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?", s)
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2)
    mult = {"": 1, "k": 1, "m": 1024, "g": 1024**2, "t": 1024**3}[unit]
    return int(n * mult)


def _lscpu() -> tuple[dict, str]:
    raw = _run(["lscpu", "-J"])
    fields: dict[str, str] = {}
    if raw:
        try:
            obj = json.loads(raw)
            for item in obj.get("lscpu", []):
                key = str(item.get("field", "")).rstrip(":").strip()
                if key:
                    fields[key] = str(item.get("data", "")).strip()
        except (ValueError, TypeError):
            fields = {}
    if not fields:
        raw = _run(["lscpu"])
        for line in raw.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fields[k.strip()] = v.strip()
    return fields, raw


def _pick(fields: dict, *names: str) -> str:
    for n in names:
        if n in fields and fields[n]:
            return fields[n]
    return ""


def _cpu_info() -> dict:
    fields, _ = _lscpu()
    model = _pick(fields, "Model name", "Model")
    if not model:
        for line in _read("/proc/cpuinfo").splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {
        "model": model,
        "vendor": _pick(fields, "Vendor ID", "CPU implementer"),
        "architecture": _pick(fields, "Architecture") or platform.machine(),
        "sockets": _int(_pick(fields, "Socket(s)")),
        "cores_per_socket": _int(_pick(fields, "Core(s) per socket")),
        "threads_per_core": _int(_pick(fields, "Thread(s) per core")),
        "logical_cpus": _int(_pick(fields, "CPU(s)")),
        "numa_nodes": _int(_pick(fields, "NUMA node(s)")),
        "max_mhz": _float(_pick(fields, "CPU max MHz")),
        "min_mhz": _float(_pick(fields, "CPU min MHz")),
        "cache_kb": {
            "l1d": _size_kb(_pick(fields, "L1d cache")),
            "l1i": _size_kb(_pick(fields, "L1i cache")),
            "l2": _size_kb(_pick(fields, "L2 cache")),
            "l3": _size_kb(_pick(fields, "L3 cache")),
        },
        "isa_flags": _pick(fields, "Flags"),
    }


def _meminfo() -> dict:
    out = {}
    for line in _read("/proc/meminfo").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        n = _int(v)
        if n is not None:
            out[k.strip()] = n
    return out


def _governor() -> dict:
    gov = set()
    cur = []
    for cpu in range(64):
        base = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq"
        g = _read(base + "/scaling_governor")
        if g:
            gov.add(g)
        f = _int(_read(base + "/scaling_cur_freq"))
        if f:
            cur.append(f / 1000.0)
        if not Path(base).exists() and cpu > 0:
            break
    return {
        "governor": "+".join(sorted(gov)) if gov else "",
        "cur_mhz_avg": round(sum(cur) / len(cur), 1) if cur else None,
    }


def _numa() -> list[dict]:
    nodes = []
    base = Path("/sys/devices/system/node")
    if not base.is_dir():
        return nodes
    for p in sorted(base.glob("node[0-9]*")):
        node = _int(p.name[4:])
        mem = {}
        for line in _read(str(p / "meminfo")).splitlines():
            if "MemTotal:" in line:
                mem["mem_total_kb"] = _int(line.split(":", 1)[1])
        nodes.append(
            {
                "node": node,
                "cpulist": _read(str(p / "cpulist")),
                "mem_total_kb": mem.get("mem_total_kb"),
                "distance": _read(str(p / "distance")),
            }
        )
    return nodes


def _dimms() -> dict:
    if not _run(["sh", "-c", "command -v dmidecode"]).strip():
        return {"source": "dmidecode not installed", "dimms": []}
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return {"source": "dmidecode requires root", "dimms": []}
    raw = _run(["dmidecode", "-t", "17"], timeout=8.0)
    if not raw:
        return {"source": "dmidecode -t 17 failed", "dimms": []}

    blocks = re.split(r"\n(?=Memory Device\n)", raw)
    dimms = []
    for block in blocks:
        if "Memory Device" not in block:
            continue
        f = {}
        for line in block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                f[k.strip()] = v.strip()
        size_s = f.get("Size", "")
        if not size_s or "No Module" in size_s or size_s.lower().startswith("unknown"):
            continue
        size_kb = _size_kb(size_s)
        if not size_kb:
            continue
        dimms.append(
            {
                "locator": f.get("Locator", ""),
                "bank": f.get("Bank Locator", ""),
                "size_gb": round(size_kb / 1024 / 1024, 2),
                "type": f.get("Type", ""),
                "speed_mts": _int(f.get("Speed")),
                "configured_mts": _int(f.get("Configured Memory Speed")),
                "manufacturer": f.get("Manufacturer", ""),
                "part": f.get("Part Number", ""),
                "rank": f.get("Rank", ""),
            }
        )

    speeds = sorted({d["speed_mts"] for d in dimms if d.get("speed_mts")})
    configured = sorted(
        {d["configured_mts"] for d in dimms if d.get("configured_mts")}
    )
    types = sorted({d["type"] for d in dimms if d.get("type")})
    channels = sorted(
        {
            m.group(1)
            for d in dimms
            if (m := re.search(r"CHANNEL\s+([A-Z])", d.get("locator", ""), re.I))
        }
    )
    return {
        "source": "dmidecode -t 17",
        "dimm_count": len(dimms),
        "total_gb": round(sum(d["size_gb"] for d in dimms), 1),
        "types": types,
        "speeds_mts": speeds,
        "configured_speeds_mts": configured,
        "channel_labels": channels,
        "dimms": dimms,
    }


def _os_info() -> dict:
    osr = {}
    for line in _read("/etc/os-release").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            osr[k] = v.strip().strip('"')
    return {
        "sysname": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "distro": osr.get("PRETTY_NAME") or osr.get("NAME", ""),
        "glibc": (_run(["ldd", "--version"]).splitlines() or [""])[0],
        "gcc": (_run(["gcc", "--version"]).splitlines() or [""])[0],
    }


def collect() -> dict:
    mem = _meminfo()
    dimm = _dimms()
    cpu = _cpu_info()
    gov = _governor()
    if cpu.get("max_mhz") is None and gov.get("cur_mhz_avg"):
        cpu["max_mhz"] = gov["cur_mhz_avg"]
    memory = {
        "total_kb": mem.get("MemTotal"),
        "available_kb": mem.get("MemAvailable"),
        "swap_total_kb": mem.get("SwapTotal"),
        "hugepages_total": mem.get("HugePages_Total"),
        "hugepages_free": mem.get("HugePages_Free"),
        "anon_hugepages_kb": mem.get("AnonHugePages"),
        "transparent_hugepage": _read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "dimms": dimm,
    }
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu": cpu,
        "cpu_clock": gov,
        "memory": memory,
        "numa": _numa(),
        "os": _os_info(),
    }


def augment(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["host_info"] = collect()
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="print host_info JSON")
    p.add_argument("--augment", type=Path, metavar="REPORT.json",
                   help="add/replace host_info in an existing report")
    args = p.parse_args(argv)
    if args.augment:
        augment(args.augment)
        return 0
    print(json.dumps(collect(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
