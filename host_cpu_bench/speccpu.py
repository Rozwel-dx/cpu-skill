#!/usr/bin/env python3
"""Step 1: run an already-installed SPEC CPU 2017 via `source shrc && runcpu`.

No install, no ISO. The operator gives the SPEC tree (working directory); if
it is not present on this host, speccpu is skipped (exit 5, or 0 with
--allow-skip). This script only wraps the licensed runcpu that is already on
the machine.

Fairness rules enforced here:
  * only a result file created by THIS run is accepted (no stale result reuse);
  * a run must contain the expected number of benchmarks, all with a valid
    ratio, otherwise it is reported as skipped instead of scored;
  * `--spec-size test` is a build/run validation only and never produces a score;
  * missing build deps are checked only after a SPEC tree is found, and
    --allow-skip turns them into a skip (exit 0).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path


SUITES = ("intspeed", "fpspeed", "intrate", "fprate")
SIZES = ("test", "train", "ref")
SPEC_CPU2017_URL = "https://www.spec.org/cpu2017/"
SPEC_ORDER_URL = "https://www.spec.org/order/"

# CPU2017 ships 10 benchmarks per suite. A run with fewer rows is partial and is
# not comparable, even if runcpu managed to print a mean.
EXPECTED_BENCHMARKS = {"intspeed": 10, "fpspeed": 10, "intrate": 10, "fprate": 13}

# Ref runs are much longer than test/train. --timeout / SPEC_TIMEOUT overrides.
DEFAULT_TIMEOUT = {"test": 1800, "train": 7200, "ref": 21600}

DEFAULT_ROOTS = [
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


def find_existing_root() -> Path | None:
    env = os.environ.get("SPEC_CPU2017_ROOT") or os.environ.get("SPEC")
    if env:
        p = Path(env).expanduser()
        if is_spec_root(p):
            return p
    found = find_runcpu_on_path()
    if found:
        return found
    for p in DEFAULT_ROOTS:
        if is_spec_root(p.expanduser()):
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


def ensure_root() -> tuple[Path | None, dict]:
    info = {"installed": False, "root": "", "action": "missing"}
    root = find_existing_root()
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


def _add_fcommon(text: str) -> str:
    """Append -fcommon to EXTRA_COPTIMIZE, keeping any trailing comment intact."""

    def repl(m: re.Match) -> str:
        head, rest = m.group(1), m.group(2)
        hash_at = rest.find("#")
        body, comment = (rest[:hash_at], rest[hash_at:]) if hash_at >= 0 else (rest, "")
        if "-fcommon" not in body:
            body = body.rstrip() + " -fcommon"
        if comment:
            return head + body + " " + comment.lstrip()
        return head + body

    new, n = re.subn(r"(?m)^(\s*EXTRA_COPTIMIZE\s*=)([^\n]*)$", repl, text)
    if n == 0:
        if not new.endswith("\n"):
            new += "\n"
        new += "EXTRA_COPTIMIZE = -fcommon\n"
    return new


def prepare_flags(root: Path) -> Path:
    """Write a local flags description for -fcommon.

    SPEC's flags checker marks -fcommon as unknown unless it is described in a
    flags file, which makes the whole run INVALID and leaves every ratio as
    "--". Declare it locally so the GCC 10+ x264 workaround stays usable.
    """
    path = root / "config" / "host_cpu_bench.flags.xml"
    text = """<?xml version="1.0"?>
<!DOCTYPE flagsdescription SYSTEM "http://www.spec.org/dtd/cpuflags2.dtd">
<flagsdescription>
<filename>host_cpu_bench</filename>
<title>host_cpu_bench local GCC flags</title>
<header>
<![CDATA[
<p>Local workaround flags for host_cpu_bench.</p>
]]>
</header>
<flag name="fcommon" class="portability" regexp="-fcommon">
<example>-fcommon</example>
<![CDATA[
<p>Place uninitialized global variables in a common block. GCC 10+ defaults
to -fno-common, which breaks SPEC CPU 2017 625.x264_s.</p>
]]>
</flag>
<flag name="F-march-native" class="optimization" regexp="-march=native">
<example>-march=native</example>
<![CDATA[
<p>Generate code for the build host's CPU; local GCC tuning flag.</p>
]]>
</flag>
<flag name="F-fallow-argument-mismatch" class="portability" regexp="-fallow-argument-mismatch">
<example>-fallow-argument-mismatch</example>
<![CDATA[
<p>Permit legacy Fortran argument type mismatches; GCC 10+ workaround for
SPEC CPU 2017 WRF (621.wrf_s / 521.wrf_r).</p>
]]>
</flag>
<flag name="F-fallow-invalid-boz" class="portability" regexp="-fallow-invalid-boz">
<example>-fallow-invalid-boz</example>
<![CDATA[
<p>Permit invalid BOZ literals in legacy Fortran; GCC 10+ workaround.</p>
]]>
</flag>
</flagsdescription>
"""
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
        log(f"flags {path}")
    return path


def _add_fortran_compat(text: str) -> str:
    """GCC 10+ needs these for legacy Fortran in WRF (621.wrf_s/521.wrf_r)."""
    want = ["-fallow-argument-mismatch", "-fallow-invalid-boz"]

    def repl(m: re.Match) -> str:
        head, rest = m.group(1), m.group(2)
        hash_at = rest.find("#")
        body, comment = (rest[:hash_at], rest[hash_at:]) if hash_at >= 0 else (rest, "")
        for flag in want:
            if flag not in body:
                body = body.rstrip() + " " + flag
        if comment:
            return head + body + " " + comment.lstrip()
        return head + body

    new, n = re.subn(r"(?m)^(\s*EXTRA_FOPTIMIZE\s*=)([^\n]*)$", repl, text)
    if n == 0:
        if not new.endswith("\n"):
            new += "\n"
        new += "EXTRA_FOPTIMIZE = " + " ".join(want) + "\n"
    return new


def existing_flagsurls(root: Path, cfg_name: str) -> list[str]:
    """Keep flagsurl entries already present in the generated config.

    Passing --flagsurl on the command line overrides config flagsurl values.
    The example config may already point at a vendor/compiler flags file; dropping
    it makes every compiler flag look unknown. Combine both files instead.
    """
    path = root / "config" / cfg_name
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    urls: list[str] = []
    for line in text.splitlines():
        m = re.match(r"\s*flagsurl\s*=\s*(\S+)", line)
        if m:
            raw = m.group(1)
            # flagsurl in a config may use SPEC's $[top] macro. It is
            # expanded by runcpu only when read from the config file, not when
            # passed on the command line; resolve it to the actual SPEC root.
            raw = raw.replace("$[top]", str(root)).replace("${top}", str(root))
            urls.extend(x for x in re.split(r",", raw) if x)
    return urls


def prepare_config(root: Path, size: str = "train") -> str:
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
    text = re.sub(
        r"%define\s+gcc_dir\s+\S+",
        lambda _m: f"%define gcc_dir {prefix}",
        text,
        count=1,
    )
    if "%define gcc_dir" not in text:
        text = f"%define gcc_dir {prefix}\n" + text

    # GCC 10+ defaults to -fno-common; SPEC's 625.x264_s (ldecod_s) declares
    # `cfgparams` in a header (not extern), so it fails to link with
    # "multiple definition of `cfgparams'". -fcommon restores the pre-GCC-10
    # behavior and is the SPEC-recommended workaround.
    text = _add_fcommon(text)
    text = _add_fortran_compat(text)

    # Strict on purpose: a partial/invalid run must not produce a comparable
    # score. Deps are prechecked and a failure is reported as skipped.
    # Only ref is a SPEC-reportable run. For train/test, reportable=1 makes
    # runcpu silently append a 'test' and a 'refspeed (ref)' run, which can
    # consume the whole timeout and is not what the user asked to measure.
    reportable = 1 if size == "ref" else 0
    extra = f"""
# host_cpu_bench overrides
default:
   reportable      = {reportable}
   mean_anyway     = 0
   ignore_errors   = 0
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


def result_files(root: Path, suite: str, size: str) -> list[Path]:
    """Result .txt files for exactly this suite+size, oldest first."""
    res = root / "result"
    if not res.is_dir():
        return []
    if size == "ref":
        # SPEC names ref results CPU2017.NNN.<suite>.txt, without ".ref".
        files = [
            p for p in res.glob(f"CPU2017.*.{suite}.txt")
            if p.is_file() and ".test." not in p.name and ".train." not in p.name
        ]
    else:
        files = [p for p in res.glob(f"CPU2017.*.{suite}.{size}.txt") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime)
    return files


def parse_result_txt(path: Path, suite: str = "") -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    benches_by_name: dict[str, dict] = {}
    score = None
    metric = None

    # Results table row: "600.perlbench_s   1   27.4   12.1   *" (speed) or
    # "600.perlbench_r   8   27.4   120" (rate). The 4th column is the ratio;
    # it is "--"/"NC" for test runs or invalid runs, which we keep as None so
    # a test run can still be validated by benchmark count.
    row = re.compile(r"^\s*(\d{3}\.[A-Za-z0-9_]+)\s+(\d+)\s+([0-9.]+)\s+(\S+)")
    # Metric line: "SPECspeed2017_int_base" (or _peak) followed by a float.
    met = re.compile(
        r"(SPEC(?:speed|rate)2017_(?:int|fp)_(?:base|peak))\b[^\d]*?([0-9]+\.[0-9]+)"
    )

    is_rate = suite.endswith("rate")

    for line in text.splitlines():
        m = met.search(line)
        if m:
            name, value = m.group(1), float(m.group(2))
            # --tune=base is what we pass; if a peak line also appears, prefer base.
            if name.endswith("_base") or metric is None:
                metric, score = name, value
        m = row.match(line)
        if m:
            name = m.group(1)
            token = m.group(4)
            ratio = float(token) if re.fullmatch(r"\d+(?:\.\d+)?", token) else None
            second = int(m.group(2))
            entry = {
                "name": name,
                "seconds": float(m.group(3)),
                "copies": second if is_rate else 1,
                "threads": 1 if is_rate else second,
                "ratio": ratio,
            }
            prev = benches_by_name.get(name)
            if prev is None:
                benches_by_name[name] = entry
            elif prev.get("ratio") is None and ratio is not None:
                # A summary row may appear before the run-time row; keep the
                # row that actually carries a numeric ratio.
                prev.update(seconds=entry["seconds"], ratio=ratio)

    benches = list(benches_by_name.values())

    if score is None and benches:
        ratios = [b["ratio"] for b in benches if b.get("ratio") and b["ratio"] > 0]
        if ratios:
            score = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            metric = metric or "geo_mean_ratio"

    # SPEC prints an "INVALID RUN" banner when the run isn't reportable
    # (test size, iterations<3, unknown flags). Surface the reasons so the
    # operator understands why the run is skipped. For test size the banner is
    # expected and is ignored by validate_run().
    invalid = ""
    if "INVALID RUN" in text.upper():
        lines = text.splitlines()
        start = next(
            (i for i, l in enumerate(lines) if "INVALID RUN" in l.upper()), None
        )
        reasons = []
        if start is not None:
            for line in lines[start : start + 30]:
                s = line.strip()
                if s.startswith("#"):
                    inner = s.lstrip("#; \t").strip()
                    if (
                        inner
                        and "INVALID RUN" not in inner.upper()
                        and not set(inner) <= set("=- ")
                    ):
                        reasons.append(inner)
                elif reasons:
                    break
        invalid = "; ".join(reasons[:10])

    return {
        "benchmarks": benches,
        "spec_score": score,
        "spec_metric": metric,
        "result_txt": str(path),
        "invalid": invalid,
    }


def validate_run(parsed: dict, suite: str, size: str) -> str:
    """Return "" when the run is comparable, else a human-readable reason.

    test size is a build/run check: it only needs all benchmarks to have run,
    not a ratio or a score (SPEC marks test runs INVALID on purpose).
    """
    if not parsed:
        return "no result parsed"
    benches = parsed.get("benchmarks") or []
    expected = EXPECTED_BENCHMARKS.get(suite, 0)
    if len(benches) != expected:
        return f"ran {len(benches)}/{expected} benchmarks"
    if size == "test":
        return ""
    if parsed.get("invalid"):
        # A non-reportable train run can still print INVALID RUN because SPEC
        # wants a test/ref run for reportability. Ignore only those reasons;
        # real errors still make the run non-comparable.
        reasons = [
            x.strip().lower()
            for x in parsed["invalid"].split(";")
            if x.strip() and any(ch.isalnum() for ch in x)
        ]
        benign = (
            size == "train"
            and not parsed.get("reportable")
            and reasons
            and all(
                any(k in r for k in ("reportable", "test run", "refspeed", "ref run", "run list"))
                for r in reasons
            )
        )
        if not benign:
            return f"invalid run: {parsed['invalid']}"
    bad = [b["name"] for b in benches if not b.get("ratio") or b["ratio"] <= 0]
    if bad:
        if size == "train":
            return (
                "train workload has no scored ratios (SPEC prints '--' for train); "
                "use --spec-size ref for a comparable SPEC score"
            )
        return "no valid ratio for " + ", ".join(bad[:5])
    metric = parsed.get("spec_metric")
    if metric and metric != "geo_mean_ratio":
        prefix = "SPECspeed2017_" if suite.endswith("speed") else "SPECrate2017_"
        if not metric.startswith(prefix):
            return f"result metric {metric} does not match suite {suite}"
    if not (parsed.get("spec_score") or 0) > 0:
        return "no SPEC score"
    return ""


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill runcpu and the benchmark children, not just the bash wrapper."""
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _runcpu_progress(lines: list[str]) -> dict:
    """Best-effort progress from runcpu's stdout, for timeout diagnostics.

    A timeout can kill runcpu before it writes a result file; the JSON should
    still say which phase/benchmark it reached instead of only "skipped".
    """
    run_re = re.compile(
        r"^\s*Running\s+(?:\(#(\d+)\)\s+)?(\d{3}\.[A-Za-z0-9_]+)\s+(\S+)"
    )
    cmp_re = re.compile(
        r"benchspec/CPU/(\d{3}\.[A-Za-z0-9_]+)/run/.*compare\.cmd"
    )
    started: list[dict] = []
    completed: list[str] = []
    phases: set[str] = set()
    started_by_phase: dict[str, int] = {}
    completed_by_phase: dict[str, set[str]] = {}
    last: dict | None = None
    run_dir_phase = re.compile(r"run_base_([A-Za-z0-9]+)_")
    for line in lines:
        m = run_re.match(line)
        if m:
            phase = m.group(3)
            last = {
                "iteration": m.group(1),
                "benchmark": m.group(2),
                "phase": phase,
            }
            started.append(last)
            phases.add(phase)
            started_by_phase[phase] = started_by_phase.get(phase, 0) + 1
        m = cmp_re.search(line)
        if m:
            name = m.group(1)
            if name not in completed:
                completed.append(name)
            pm = run_dir_phase.search(line)
            phase = pm.group(1) if pm else "unknown"
            completed_by_phase.setdefault(phase, set()).add(name)
    return {
        "last": last,
        "started": len(started),
        "completed": completed,
        "phases": sorted(phases),
        "started_by_phase": started_by_phase,
        "completed_by_phase": {
            k: sorted(v) for k, v in completed_by_phase.items()
        },
    }


def run_runcpu(
    root: Path,
    suite: str,
    size: str,
    iters: int,
    copies: int,
    timeout: int,
    no_build: bool = False,
    threads: int | None = None,
) -> dict:
    cfg = prepare_config(root, size)
    flags = prepare_flags(root)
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
    if threads:
        runcpu_args.append(f"--threads={threads}")
    flag_urls = existing_flagsurls(root, cfg)
    if str(flags) not in flag_urls:
        flag_urls.append(str(flags))
    runcpu_args.append("--flagsurl=" + ",".join(shlex.quote(x) for x in flag_urls))
    parsed_flags = flag_urls
    if no_build:
        runcpu_args.append("--nobuild")
    if suite.endswith("rate"):
        # Keep options before the suite; some runcpu versions treat a trailing
        # token as a benchmark name.
        runcpu_args.append(f"--copies={copies}")
    runcpu_args.append(suite)
    # 627.cam4_s is the known SPEC stack hog: with default 8MB stacks it
    # segfaults in the test phase before ref even starts. Raise the process
    # stack and OpenMP stack in the same shell that launches runcpu.
    cmd = (
        "ulimit -s unlimited 2>/dev/null || ulimit -s 262144 2>/dev/null || true; "
        "export OMP_STACKSIZE=256M; "
        f"cd {shlex.quote(str(root))} && source ./shrc && runcpu "
        + " ".join(runcpu_args)
    )
    log("+ " + cmd)
    bash = os.environ.get("SPEC_BASH") or os.environ.get("BASH") or "bash"

    before = {p.resolve(): p.stat().st_mtime_ns for p in result_files(root, suite, size)}
    t0 = time.time()
    lines: list[str] = []
    timed_out = False
    proc: subprocess.Popen | None = None
    run_end: float | None = None
    try:
        kwargs = {}
        if os.name == "posix":
            # New session so a timeout can kill the whole tree.
            kwargs["preexec_fn"] = os.setsid
        proc = subprocess.Popen(
            [bash, "-c", cmd],
            cwd=str(root),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            **kwargs,
        )

        def _reader() -> None:
            assert proc is not None and proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                sys.stdout.write(line)
                sys.stdout.flush()

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()
        try:
            if proc.stdin:
                # Auto-answer runcpu's "Continue? [y/N]" style prompts.
                proc.stdin.write("y\n" * 20)
                proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group(proc)
            proc.wait()
        # Stop the clock when runcpu is done; draining the pipe/reader must not
        # inflate runcpu_seconds (it can block on an orphaned child).
        run_end = time.time()
        reader.join(timeout=2)
    finally:
        if proc is not None and proc.poll() is None:
            _kill_process_group(proc)
            proc.wait()

    elapsed = (run_end if run_end is not None else time.time()) - t0
    log_path = root / "result" / "host_cpu_bench-runcpu.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("".join(lines), encoding="utf-8", errors="replace")

    # Only files created/updated by this invocation count. If runcpu failed
    # before writing one, do not fall back to an older result.
    now = []
    for p in result_files(root, suite, size):
        rp = p.resolve()
        if rp not in before or p.stat().st_mtime_ns > before[rp]:
            now.append(p)
    txt = max(now, key=lambda p: p.stat().st_mtime) if now else None

    parsed = {
        "benchmarks": [],
        "spec_score": None,
        "spec_metric": None,
        "result_txt": "",
        "invalid": "",
        "reportable": size == "ref",
    }
    if txt:
        parsed = parse_result_txt(txt, suite)
    parsed["reportable"] = size == "ref"
    # Benchmark run time only: excludes compilation and harness overhead.
    parsed["seconds"] = sum(float(b.get("seconds") or 0) for b in parsed["benchmarks"])
    parsed["runcpu_seconds"] = elapsed
    parsed["runcpu_rc"] = proc.returncode if proc else -1
    parsed["runcpu_log"] = str(log_path)
    parsed["cmd"] = cmd
    parsed["config"] = cfg
    parsed["flags"] = parsed_flags
    parsed["threads_requested"] = threads
    if suite.endswith("speed"):
        speed_threads = sorted({b.get("threads") for b in parsed.get("benchmarks") or [] if b.get("threads")})
        parsed["omp_threads"] = speed_threads[0] if len(speed_threads) == 1 else threads
    else:
        # The rate table's second column is copies, not OpenMP threads.
        parsed["omp_threads"] = threads
    parsed["timed_out"] = timed_out
    parsed["progress"] = _runcpu_progress(lines)
    if timed_out:
        parsed["error"] = f"runcpu timed out after {timeout}s"
    elif not txt:
        parsed["error"] = (
            f"no new {suite}/{size} result file (runcpu rc="
            f"{proc.returncode if proc else -1}); refusing to reuse an old result"
        )
    return parsed


def host_ident() -> tuple[str, str]:
    return socket.gethostname(), platform.machine()


def skip_reason_text() -> str:
    return (
        "SPEC CPU 2017 not installed on this host. Run runcpu is skipped; "
        "provide a SPEC tree (source shrc) to enable step 1."
    )


def build_run(parsed: dict | None, skipped: bool, reason: str, args) -> dict:
    # A skipped run must not expose a residual/partial score; the raw
    # benchmarks/result path stay in the record for diagnostics.
    score = None if (skipped or not parsed) else parsed.get("spec_score")
    seconds = 0.0 if not parsed else float(parsed.get("seconds") or 0)
    units_s = float(score) if score else 0.0
    return {
        "scene": "speccpu",
        "kind": "spec",
        "step": 1,
        "backend": f"{args.suite}-{args.size}",
        "skipped": skipped,
        "skip_reason": reason if skipped else None,
        "bind_cpu": -1,
        # copies only matter for *rate suites; --copies is ignored elsewhere.
        "n": args.copies if args.suite.endswith("rate") else 1,
        "c": 0,
        "h": 0,
        "w": 0,
        "iters": args.iters,
        "seconds": seconds,
        "runcpu_seconds": None if not parsed else parsed.get("runcpu_seconds"),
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
        "spec_flags": None if not parsed else parsed.get("flags"),
        "spec_threads": None if not parsed else parsed.get("threads_requested"),
        "spec_omp_threads": None if not parsed else parsed.get("omp_threads"),
        "spec_result": None if not parsed else parsed.get("result_txt"),
        "spec_runcpu_rc": None if not parsed else parsed.get("runcpu_rc"),
        "spec_progress": None if not parsed else parsed.get("progress"),
        "spec_reportable": bool(parsed and parsed.get("reportable")),
        "spec_cmd": None if not parsed else parsed.get("cmd"),
        "spec_runcpu_log": None if not parsed else parsed.get("runcpu_log"),
        "spec_timed_out": bool(parsed and parsed.get("timed_out")),
        "benchmarks": [] if not parsed else parsed.get("benchmarks") or [],
    }


def write_report(
    path: Path,
    label: str,
    spec_check: dict,
    rec: dict,
    idle_check: dict | None = None,
) -> None:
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
    try:
        from hostinfo import collect as _collect_host_info

        payload["host_info"] = _collect_host_info()
    except Exception:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"wrote {path}")


def merge_reports(spec_path: Path, bench_path: Path, out_path: Path) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    runs = (spec.get("runs") or []) + (bench.get("runs") or [])
    bench["runs"] = runs
    if spec.get("spec_check"):
        bench["spec_check"] = spec["spec_check"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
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


def resolve_timeout(args) -> int:
    if args.timeout is not None:
        return args.timeout
    env = os.environ.get("SPEC_TIMEOUT")
    if env:
        try:
            return int(env)
        except ValueError:
            log(f"[warn] ignoring non-numeric SPEC_TIMEOUT={env!r}")
    return DEFAULT_TIMEOUT[args.size]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="host_cpu_bench step 1: run installed SPEC CPU 2017")
    p.add_argument("--root", default="",
                   help="SPEC working directory (contains bin/runcpu and shrc); "
                        "also SPEC_CPU2017_ROOT / SPEC env")
    p.add_argument("--suite", default="intspeed", choices=SUITES)
    p.add_argument("--size", default="train", choices=SIZES)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--threads", type=int, default=None,
                   help="runcpu --threads N (OpenMP threads; speed suites)")
    p.add_argument("--copies", type=int, default=1)
    p.add_argument("--timeout", type=int, default=None,
                   help="runcpu timeout seconds (default: test 1800 / train 7200 / ref 21600, "
                        "or SPEC_TIMEOUT)")
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--allow-skip", action="store_true")
    p.add_argument("--busy-pct", type=float, default=5.0,
                   help="warn if whole-system CPU is busier than N%% before the run (default 5)")
    p.add_argument("--fail-if-busy", action="store_true",
                   help="exit 3 without running if the idle check warns")
    p.add_argument("--no-build", action="store_true",
                   help="pass --nobuild to runcpu: reuse built binaries; "
                        "works for train/test, reportable ref may reject nobuild")
    p.add_argument("--from-result", type=Path,
                   help="parse an existing CPU2017 result .txt instead of running")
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

    # An explicit --root that is wrong must be reported, not silently replaced
    # by an env/default tree. A valid --root is used as-is.
    if args.root:
        explicit = Path(args.root).expanduser()
        if not is_spec_root(explicit):
            reason = f"invalid --root: {explicit} (need bin/runcpu and shrc)"
            log(reason)
            rec = build_run(None, True, reason, args)
            if args.out:
                write_report(
                    args.out,
                    args.label,
                    {"installed": False, "root": str(explicit), "action": "invalid-root"},
                    rec,
                )
            print(f"result scene=speccpu kind=spec step=1 skipped=1 reason={reason}")
            return 2
        root, spec_check = explicit, {
            "installed": True,
            "root": str(explicit),
            "action": "user-input",
        }
    else:
        # Find/verify the SPEC tree BEFORE checking compiler deps: on a host
        # with no SPEC at all, speccpu should skip (5/0), not fail on gcc.
        root, spec_check = ensure_root()
    if not root:
        rec = build_run(None, True, skip_reason_text(), args)
        if args.out:
            write_report(args.out, args.label, spec_check, rec)
        print("result scene=speccpu kind=spec step=1 skipped=1 reason=%s" % rec["skip_reason"])
        return 0 if args.allow_skip else 5

    spec_check["suite"] = args.suite
    spec_check["size"] = args.size

    if args.from_result:
        parsed = parse_result_txt(args.from_result, args.suite)
        parsed["reportable"] = args.size == "ref"
        parsed["seconds"] = sum(float(b.get("seconds") or 0) for b in parsed.get("benchmarks") or [])
        parsed["runcpu_seconds"] = None
        parsed["runcpu_rc"] = 0
        parsed["result_txt"] = str(args.from_result)
        parsed["config"] = "host_cpu_bench.cfg"
        parsed["flags"] = []
        parsed["progress"] = None
        reason = validate_run(parsed, args.suite, args.size)
        rec = build_run(parsed, bool(reason), reason, args)
        if args.out:
            write_report(args.out, args.label, spec_check, rec)
        print(
            "result scene=speccpu kind=spec step=1 skipped=%d spec_score=%s "
            "spec_metric=%s seconds=%.3f size=%s suite=%s%s"
            % (
                1 if reason else 0,
                rec.get("spec_score"),
                rec.get("spec_metric"),
                rec.get("seconds") or 0,
                args.size,
                args.suite,
                f" reason={reason}" if reason else "",
            )
        )
        return 0 if not reason else 1

    missing = check_deps(args.suite, arch)
    if missing:
        for tool, why in missing:
            log(f"missing build dependency: {tool}  ({why})")
        reason = "missing build deps: " + ", ".join(f"{t}({w})" for t, w in missing)
        cmd = install_cmd(missing)
        if cmd:
            log(f"install: {cmd}")
        log("install them and re-run, otherwise those benchmarks fail to compile (CE) "
            "and the SPEC score is unusable.")
        spec_check = {**spec_check, "action": "missing-deps"}
        rec = build_run(None, True, reason, args)
        if args.out:
            write_report(args.out, args.label, spec_check, rec)
        print(f"result scene=speccpu kind=spec step=1 skipped=1 reason={reason}")
        return 0 if args.allow_skip else 6

    timeout = resolve_timeout(args)
    if args.size == "train":
        log("[info] train is a build/FDO workload: SPEC prints '--' for train ratios; "
            "use --size ref for a scored SPEC comparison")
    if args.size == "ref" and args.no_build:
        log("[warn] --no-build with a reportable ref run may be rejected by runcpu; "
            "build normally for ref")
    if args.iters < 3 and args.size != "test":
        log(f"[warn] --iters={args.iters}: SPEC needs >=3 iterations for a reportable "
            "score; this run will likely be marked invalid")
    if args.copies != 1 and not args.suite.endswith("rate"):
        log(f"[warn] --copies is ignored for {args.suite} (only *rate suites use copies)")
    log(f"runcpu suite={args.suite} size={args.size} iters={args.iters} copies={args.copies} "
        f"timeout={timeout}s")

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
                    write_report(args.out, args.label, spec_check, rec, idle_check)
                print(f"result scene=speccpu kind=spec step=1 skipped=1 reason=system busy {busy:.2f}%")
                return 3
    else:
        log("[warn] could not sample /proc/stat for idle check")

    try:
        parsed = run_runcpu(
            root, args.suite, args.size, args.iters, args.copies, timeout, args.no_build, args.threads
        )
    except Exception as e:
        rec = build_run(None, True, f"runcpu failed: {e}", args)
        if args.out:
            write_report(args.out, args.label, spec_check, rec, idle_check)
        log(str(e))
        return 0 if args.allow_skip else 1

    validation = validate_run(parsed, args.suite, args.size)
    failed = False
    if parsed.get("timed_out"):
        skipped = True
        failed = True
        reason = parsed.get("error") or f"runcpu timed out after {timeout}s"
    elif args.size == "test":
        # test is explicitly a build/run check; SPEC marks it INVALID on purpose.
        skipped = True
        reason = "SPEC test size only validates build/run; no score (use train/ref)"
        if validation:
            failed = True
            reason = validation
    else:
        skipped = bool(validation)
        failed = skipped
        reason = parsed.get("error") or validation

    rec = build_run(parsed, skipped, reason, args)
    if args.out:
        write_report(args.out, args.label, spec_check, rec, idle_check)
    print(
        "result scene=speccpu kind=spec step=1 skipped=%d "
        "spec_score=%s spec_metric=%s seconds=%.3f runcpu_seconds=%.3f size=%s suite=%s%s"
        % (
            1 if skipped else 0,
            rec.get("spec_score"),
            rec.get("spec_metric"),
            rec.get("seconds") or 0,
            rec.get("runcpu_seconds") or 0,
            args.size,
            args.suite,
            f" reason={reason}" if skipped else "",
        )
    )
    if failed and not args.allow_skip:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
