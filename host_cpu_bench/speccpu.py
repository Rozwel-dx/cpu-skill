#!/usr/bin/env python3
"""Step 1: run an already-installed SPEC CPU 2017 via `source shrc && runcpu`.

No install, no ISO. The operator gives the SPEC tree (working directory); if
it is not present on this host, speccpu is skipped (exit 5, or 0 with
--allow-skip). This script only wraps the licensed runcpu that is already on
the machine.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


SUITES = ("intspeed", "fpspeed", "intrate", "fprate")
SIZES = ("test", "train", "ref")
SPEC_CPU2017_URL = "https://www.spec.org/cpu2017/"
SPEC_ORDER_URL = "https://www.spec.org/order/"
DEFAULT_ROOTS = [
    Path("/home/s30027115/cpu2017"),
    Path("/opt/cpu2017"),
    Path("/opt/spec/cpu2017"),
    Path("/usr/cpu2017"),
    Path("/usr/local/cpu2017"),
    Path("/spec/cpu2017"),
    Path.home() / "cpu2017",
]


def log(msg: str) -> None:
    print(f"[speccpu] {msg}", flush=True)


def machine() -> str:
    return platform.machine().lower()


def is_spec_root(path: Path | None) -> bool:
    if not path or not path.is_dir():
        return False
    return (path / "bin" / "runcpu").is_file() and (path / "shrc").is_file()


def find_runcpu_on_path() -> Path | None:
    exe = shutil.which("runcpu")
    if not exe:
        return None
    p = Path(exe).resolve()
    root = p.parent.parent  # $SPEC/bin/runcpu
    return root if is_spec_root(root) else None


def find_existing_root(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if is_spec_root(p) else None
    env = os.environ.get("SPEC") or os.environ.get("SPEC_CPU2017_ROOT")
    if env:
        p = Path(env).expanduser()
        if is_spec_root(p):
            return p
    found = find_runcpu_on_path()
    if found:
        return found
    for p in DEFAULT_ROOTS:
        if is_spec_root(p):
            return p
    return None


def prompt_root() -> Path | None:
    """Ask the operator for the SPEC working directory (interactive fallback)."""
    try:
        s = input(
            "SPEC CPU 2017 工作目录（含 bin/runcpu 和 shrc，例如 /home/s30027115/cpu2017）: "
        ).strip()
    except EOFError:
        return None
    if not s:
        return None
    return Path(s).expanduser().resolve()


def ensure_root(args_root: str | None, allow_skip: bool) -> tuple[Path | None, dict]:
    info = {"installed": False, "root": "", "action": "missing"}
    root = find_existing_root(args_root)
    if root:
        info.update(installed=True, root=str(root), action="found")
        log(f"found SPEC CPU 2017 at {root}")
        return root, info
    if sys.stdin.isatty():
        root = prompt_root()
        if root and not is_spec_root(root):
            log(f"{root} 不是有效的 SPEC 树（需含 bin/runcpu 和 shrc）")
            root = None
        if root:
            info.update(installed=True, root=str(root), action="user-input")
            log(f"using SPEC tree {root}")
            return root, info
    info["action"] = "missing"
    log("SPEC CPU 2017 not installed on this host; skipping speccpu")
    return None, info


def gcc_prefix() -> str:
    gcc = shutil.which("gcc") or "/usr/bin/gcc"
    bindir = Path(gcc).resolve().parent
    return str(bindir.parent) if bindir.name == "bin" else "/usr"


def example_config_name() -> str:
    arch = machine()
    if arch in ("aarch64", "arm64"):
        return "Example-gcc-linux-aarch64.cfg"
    return "Example-gcc-linux-x86.cfg"


def prepare_config(root: Path) -> str:
    cfgdir = root / "config"
    example = cfgdir / example_config_name()
    if not example.is_file():
        alts = sorted(cfgdir.glob("Example-gcc-linux*.cfg"))
        if not alts:
            raise FileNotFoundError(f"no Example-gcc-linux*.cfg under {cfgdir}")
        example = alts[0]
    dest = cfgdir / "host_cpu_bench.cfg"
    text = example.read_text(encoding="utf-8", errors="replace")
    prefix = gcc_prefix()
    text = re.sub(r"%define\s+gcc_dir\s+\S+", f"%define gcc_dir {prefix}", text, count=1)
    if "%define gcc_dir" not in text:
        text = f"%define gcc_dir {prefix}\n" + text
    # GCC 10+ defaults to -fno-common; SPEC's 625.x264_s (ldecod_s) declares
    # `cfgparams` in a header (not extern), so it fails to link with
    # "multiple definition of `cfgparams'". -fcommon restores the pre-GCC-10
    # behavior and is the SPEC-recommended workaround.
    if re.search(r"(?m)^\s*EXTRA_COPTIMIZE\s*=", text):
        text = re.sub(r"(?m)(^\s*EXTRA_COPTIMIZE\s*=.*)$", r"\1 -fcommon", text)
    else:
        text += "\nEXTRA_COPTIMIZE = -fcommon\n"
    extra = f"""
# host_cpu_bench overrides
default:
   reportable      = 1
   mean_anyway     = 1
   ignore_errors   = 1
   output_format   = text,csv
   teeout          = 1
   makeflags       = -j{max(1, os.cpu_count() or 1)}
"""
    final = text + extra
    if dest.is_file() and dest.read_text(encoding="utf-8", errors="replace") == final:
        log(f"config {dest} unchanged")
    else:
        dest.write_text(final, encoding="utf-8")
        log(f"config {dest} (from {example.name}, gcc_dir={prefix})")
    return dest.name


def newest_result(root: Path, suite: str) -> Path | None:
    res = root / "result"
    if not res.is_dir():
        return None
    # SPEC result text files are named like CPU2017.009.intspeed.test.txt
    files = list(res.glob(f"CPU2017.*.{suite}.*.txt")) + list(res.glob(f"*{suite}*.txt"))
    if not files:
        files = list(res.glob("CPU2017.*.txt"))
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def parse_result_txt(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    benches = []
    score = None
    metric = None

    # Results table row: "600.perlbench_s   4   27.4   2.14 ..." -> name, threads,
    # run time, ratio. Require the integer threads column so we only hit the
    # results table, not per-iteration run-time lines. The ratio is the value
    # AFTER the run time; it is "--"/blank when SPEC marks the run invalid.
    row = re.compile(r"^\s*(\d{3}\.[A-Za-z0-9_]+)\s+\d+\s+([0-9.]+)\s+([0-9.]+)")
    # Metric line: "SPECspeed2017_int_base" (or _peak) followed by a float.
    met = re.compile(
        r"(SPEC(?:speed|rate)2017_(?:int|fp)_(?:base|peak))\b[^\d]*?([0-9]+\.[0-9]+)"
    )

    for line in text.splitlines():
        m = met.search(line)
        if m and m.group(1).endswith("_base"):
            metric = m.group(1)
            score = float(m.group(2))
        m = row.match(line)
        if m:
            benches.append(
                {
                    "name": m.group(1),
                    "seconds": float(m.group(2)),
                    "copies": 1,
                    "ratio": float(m.group(3)),
                }
            )

    if score is None and benches:
        ratios = [b["ratio"] for b in benches if b.get("ratio") and b["ratio"] > 0]
        if ratios:
            import math

            score = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            metric = metric or "geo_mean_ratio"

    # SPEC prints an "INVALID RUN" banner when the run isn't reportable
    # (e.g. size=test, iterations<3, unknown flags). Surface the reasons so the
    # operator understands why spec_score is 0.00 / ratios are "--".
    invalid = ""
    if "INVALID RUN" in text:
        reasons = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("#") and s.endswith("#"):
                inner = s.strip("#").strip()
                if inner and "INVALID RUN" not in inner and not set(inner) <= set("=- "):
                    reasons.append(inner)
        if reasons:
            invalid = "; ".join(reasons)

    return {
        "benchmarks": benches,
        "spec_score": score,
        "spec_metric": metric,
        "result_txt": str(path),
        "invalid": invalid,
    }


def run_runcpu(root: Path, suite: str, size: str, iters: int, copies: int, timeout: int, no_build: bool = False) -> dict:
    cfg = prepare_config(root)
    shrc = root / "shrc"
    if not shrc.is_file():
        raise FileNotFoundError(f"no shrc under {root}")
    runcpu_args = [
        f"--config={cfg}",
        "--action=run",
        "--tune=base",
        f"--size={size}",
        f"--iterations={iters}",
        "--output_format=text,csv",
    ]
    if no_build:
        runcpu_args.append("--nobuild")
    runcpu_args.append(suite)
    if suite.endswith("rate"):
        runcpu_args.append(f"--copies={copies}")
    cmd = f"cd {shlex.quote(str(root))} && source ./shrc && runcpu " + " ".join(runcpu_args)
    log("+ " + cmd)
    t0 = time.time()
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd],
            cwd=str(root),
            text=True,
            input="y\n" * 20,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise
    elapsed = time.time() - t0
    log_path = root / "result" / "host_cpu_bench-runcpu.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(proc.stdout or "", encoding="utf-8", errors="replace")
    sys.stdout.write((proc.stdout or "")[-12000:])
    parsed = {"benchmarks": [], "spec_score": None, "spec_metric": None, "result_txt": ""}
    txt = newest_result(root, suite)
    if txt:
        parsed = parse_result_txt(txt)
    parsed["seconds"] = elapsed
    parsed["runcpu_rc"] = proc.returncode
    parsed["runcpu_log"] = str(log_path)
    parsed["config"] = cfg
    if proc.returncode != 0 and not parsed.get("benchmarks"):
        parsed["error"] = f"runcpu rc={proc.returncode}"
    return parsed


def host_ident() -> tuple[str, str]:
    return socket.gethostname(), platform.machine()


def skip_reason_text() -> str:
    return (
        "SPEC CPU 2017 not installed on this host. Run runcpu is skipped; "
        "provide a SPEC tree (source shrc) to enable step 1."
    )


def build_run(parsed: dict | None, skipped: bool, reason: str, args) -> dict:
    score = None if not parsed else parsed.get("spec_score")
    seconds = 0.0 if not parsed else float(parsed.get("seconds") or 0)
    units_s = float(score) if score else (1.0 / seconds if seconds > 0 else 0.0)
    return {
        "scene": "speccpu",
        "kind": "spec",
        "step": 1,
        "backend": f"{args.suite}-{args.size}",
        "skipped": skipped,
        "skip_reason": reason if skipped else None,
        "bind_cpu": -1,
        "n": args.copies,
        "c": 0,
        "h": 0,
        "w": 0,
        "iters": args.iters,
        "seconds": seconds,
        "rate_mbs": 0.0,
        "units_s": units_s,
        "unit_name": "spec_ratio",
        "ipc": 0.0,
        "miss_rate": 0.0,
        "mhz": 0.0,
        "cpu_util": 1.0 if not skipped else 0.0,
        "pmu": "unavailable",
        "cycles": 0,
        "instructions": 0,
        "misses": 0,
        "refs": 0,
        "bytes_in": 0,
        "units_done": 0,
        "checksum": 0,
        "spec_suite": args.suite,
        "spec_size": args.size,
        "spec_score": score,
        "spec_metric": None if not parsed else parsed.get("spec_metric"),
        "spec_config": None if not parsed else parsed.get("config"),
        "spec_result": None if not parsed else parsed.get("result_txt"),
        "benchmarks": [] if not parsed else parsed.get("benchmarks") or [],
    }


def write_report(path: Path, label: str, spec_check: dict, rec: dict, idle_check: dict | None = None) -> None:
    host, mach = host_ident()
    payload = {
        "schema": "host_cpu_bench/v1",
        "label": label or host,
        "host": host,
        "machine": mach,
        "spec_check": spec_check,
        "runs": [rec],
    }
    if idle_check:
        payload["idle_check"] = idle_check
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"wrote {path}")


def merge_reports(spec_path: Path, bench_path: Path, out_path: Path) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    runs = (spec.get("runs") or []) + (bench.get("runs") or [])
    bench["runs"] = runs
    if spec.get("spec_check"):
        bench["spec_check"] = spec["spec_check"]
    out_path.write_text(json.dumps(bench, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"merged {spec_path} + {bench_path} -> {out_path}")


def _read_proc_stat_total() -> tuple[int, int] | None:
    """Aggregate /proc/stat 'cpu ' line -> (busy, total) ticks."""
    try:
        with open("/proc/stat", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("cpu "):
                    v = [int(x) for x in line.split()[1:]]
                    idle = v[3] + (v[4] if len(v) > 4 else 0)  # idle + iowait
                    return sum(v) - idle, sum(v)
    except (OSError, ValueError):
        pass
    return None


def sample_system_busy_pct(window: float = 1.0) -> float:
    """Sample whole-system CPU busy% over `window` seconds. Returns -1 on error."""
    a = _read_proc_stat_total()
    if not a:
        return -1.0
    time.sleep(max(0.2, window))
    b = _read_proc_stat_total()
    if not b or b[1] <= a[1]:
        return -1.0
    return 100.0 * (b[0] - a[0]) / (b[1] - a[1])


# Build-time tools each suite needs, so we can warn up front which benchmarks
# would fail to compile (CE) if a tool is missing.
# (tool, suites, archs-or-None, why)
DEP_TABLE = [
    ("gcc", ("intspeed", "intrate", "fpspeed", "fprate"), None, "C benchmarks"),
    ("g++", ("intspeed", "intrate", "fpspeed", "fprate"), None,
     "C++ benchmarks (620.omnetpp_s, 623.xalancbmk_s, 631.deepsjeng_s, 641.leela_s, ...)"),
    ("gfortran", ("intspeed", "intrate", "fpspeed", "fprate"), None,
     "Fortran benchmarks (648.exchange2_s, and most of the fp suite)"),
    ("nasm", ("intspeed", "intrate"), ("x86_64", "amd64"),
     "625.x264_s assembly"),
]

# Package name per tool, per package manager (Debian vs RHEL/openEuler).
PKG_NAMES = {
    "gcc":      {"apt": "gcc",         "dnf": "gcc",           "yum": "gcc"},
    "g++":      {"apt": "g++",         "dnf": "gcc-c++",       "yum": "gcc-c++"},
    "gfortran": {"apt": "gfortran",    "dnf": "gcc-gfortran",  "yum": "gcc-gfortran"},
    "nasm":     {"apt": "nasm",        "dnf": "nasm",          "yum": "nasm"},
}


def pkg_manager() -> str | None:
    if shutil.which("dnf"):
        return "dnf"
    if shutil.which("yum"):
        return "yum"
    if shutil.which("apt-get") or shutil.which("apt"):
        return "apt"
    return None


def install_cmd(missing: list) -> str | None:
    pm = pkg_manager()
    if not pm:
        return None
    pkgs = [PKG_NAMES[tool][pm] for tool, _ in missing]
    return f"{pm} install -y " + " ".join(pkgs)


def check_deps(suite: str, arch: str) -> list:
    """Return [(tool, why), ...] for missing required build tools."""
    missing = []
    for tool, suites, archs, why in DEP_TABLE:
        if suites and suite not in suites:
            continue
        if archs and arch not in archs:
            continue
        if not shutil.which(tool):
            missing.append((tool, why))
    return missing


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="host_cpu_bench step 1: run installed SPEC CPU 2017")
    p.add_argument("--root", default=os.environ.get("SPEC_CPU2017_ROOT") or "",
                   help="SPEC working directory (contains bin/runcpu and shrc)")
    p.add_argument("--suite", default="intspeed", choices=SUITES)
    p.add_argument("--size", default="train", choices=SIZES)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--copies", type=int, default=1)
    p.add_argument("--timeout", type=int, default=int(os.environ.get("SPEC_TIMEOUT", "10800")))
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--allow-skip", action="store_true")
    p.add_argument("--busy-pct", type=float, default=5.0,
                   help="warn if whole-system CPU is busier than N%% before the run (default 5)")
    p.add_argument("--fail-if-busy", action="store_true",
                   help="exit 3 without running if the idle check warns")
    p.add_argument("--no-build", action="store_true",
                   help="pass --nobuild to runcpu: reuse already-built binaries (skip compile)")
    p.add_argument("--merge", nargs=2, metavar=("SPEC_JSON", "BENCH_JSON"))
    p.add_argument("--merge-out", type=Path, default=None)
    args = p.parse_args()

    if args.merge:
        out = args.merge_out or args.out
        if not out:
            p.error("--merge needs --merge-out or --out")
        merge_reports(Path(args.merge[0]), Path(args.merge[1]), out)
        return 0

    arch = machine()
    missing = check_deps(args.suite, arch)
    if missing:
        # Fail fast: running SPEC with a missing tool would waste time compiling
        # and then produce an unusable (incomplete) score.
        for tool, why in missing:
            log(f"missing build dependency: {tool}  ({why})")
        reason = "missing build deps: " + ", ".join(f"{t}({w})" for t, w in missing)
        cmd = install_cmd(missing)
        if cmd:
            log(f"install: {cmd}")
        log("install them and re-run, otherwise those benchmarks fail to compile (CE) "
            "and the SPEC score is unusable.")
        if args.out:
            rec = build_run(None, True, reason, args)
            write_report(args.out, args.label, {"action": "missing-deps"}, rec)
        print(f"result scene=speccpu kind=spec step=1 skipped=1 reason={reason}")
        return 6

    root, spec_check = ensure_root(args.root or None, args.allow_skip)
    label = args.label
    if not root:
        rec = build_run(None, True, skip_reason_text(), args)
        if args.out:
            write_report(args.out, label, spec_check, rec)
        print("result scene=speccpu kind=spec step=1 skipped=1 reason=%s" % rec["skip_reason"])
        return 0 if args.allow_skip else 5

    spec_check["suite"] = args.suite
    spec_check["size"] = args.size
    log(f"runcpu suite={args.suite} size={args.size} iters={args.iters} copies={args.copies}")

    # Whole-system idle check: SPEC uses more than one core (OpenMP threads, or
    # many copies for *rate), so sample the aggregate, not a single core.
    idle_check = None
    busy = sample_system_busy_pct(1.0)
    if busy >= 0:
        idle_check = {
            "cpu": "all",
            "window_s": 1.0,
            "busy_pct": round(busy, 2),
            "threshold_pct": args.busy_pct,
            "warn": busy > args.busy_pct,
        }
        if busy > args.busy_pct:
            log(f"[warn] system is {busy:.2f}% busy (> {args.busy_pct:.1f}% threshold); "
                "SPEC score will be skewed low")
            if args.fail_if_busy:
                rec = build_run(None, True, f"system busy {busy:.2f}% > {args.busy_pct:.1f}%", args)
                if args.out:
                    write_report(args.out, label, spec_check, rec, idle_check)
                print(f"result scene=speccpu kind=spec step=1 skipped=1 reason=system busy {busy:.2f}%")
                return 3
    else:
        log("[warn] could not sample /proc/stat for idle check")

    try:
        parsed = run_runcpu(root, args.suite, args.size, args.iters, args.copies, args.timeout, args.no_build)
    except subprocess.TimeoutExpired:
        rec = build_run(None, True, f"runcpu timed out after {args.timeout}s", args)
        if args.out:
            write_report(args.out, label, spec_check, rec, idle_check)
        return 1
    except Exception as e:
        rec = build_run(None, True, f"runcpu failed: {e}", args)
        if args.out:
            write_report(args.out, label, spec_check, rec, idle_check)
        log(str(e))
        return 1 if not args.allow_skip else 0

    skipped = not parsed.get("benchmarks") and not parsed.get("spec_score")
    reason = parsed.get("error") or ""
    if skipped and parsed.get("invalid"):
        reason = f"invalid run: {parsed['invalid']}"
    rec = build_run(parsed, skipped, reason, args)
    rec["skip_reason"] = reason if skipped else None
    if args.out:
        write_report(args.out, label, spec_check, rec, idle_check)
    print(
        "result scene=speccpu kind=spec step=1 skipped=%d "
        "spec_score=%s spec_metric=%s seconds=%.3f size=%s suite=%s"
        % (
            1 if skipped else 0,
            rec.get("spec_score"),
            rec.get("spec_metric"),
            rec.get("seconds") or 0,
            args.size,
            args.suite,
        )
    )
    if skipped and not args.allow_skip:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())