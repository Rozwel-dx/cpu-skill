#!/usr/bin/env python3
"""Step 1: detect / install / run SPEC CPU 2017 and emit host_cpu_bench JSON.

SPEC CPU 2017 is licensed. There is no public free ISO. Official source:
https://www.spec.org/order/  (SPEC CPU 2017 V1.1.9)
This script installs from a local ISO/tar, or downloads a URL the operator
already obtained from SPEC. It does not scrape unofficial mirrors.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


SUITES = ("intspeed", "fpspeed", "intrate", "fprate")
SIZES = ("test", "train", "ref")
SPEC_ORDER_URL = "https://www.spec.org/order/"
SPEC_CPU2017_URL = "https://www.spec.org/cpu2017/"
DEFAULT_INSTALL_ROOT = Path("/home/s30027115/cpu2017")
DEFAULT_ROOTS = [
    Path("/home/s30027115/cpu2017"),
    Path("/opt/cpu2017"),
    Path("/opt/spec/cpu2017"),
    Path("/usr/cpu2017"),
    Path("/usr/local/cpu2017"),
    Path("/spec/cpu2017"),
    Path.home() / "cpu2017",
]
SEARCH_DIRS = [
    Path("/home/s30027115"),
    Path("/opt"),
    Path("/usr/local"),
    Path("/data"),
    Path("/mnt"),
    Path("/media"),
    Path("/spec"),
    Path("/root"),
    Path("/tmp"),
]


def log(msg: str) -> None:
    print(f"[speccpu] {msg}", flush=True)


def run(cmd, cwd=None, env=None, timeout=None, check=True):
    log("+ " + " ".join(str(x) for x in cmd))
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        timeout=timeout,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def machine() -> str:
    return platform.machine().lower()


def is_spec_root(path: Path) -> bool:
    if not path or not path.is_dir():
        return False
    return (path / "bin" / "runcpu").is_file() and (path / "shrc").is_file()


def find_runcpu_on_path() -> Path | None:
    exe = shutil.which("runcpu")
    if not exe:
        return None
    p = Path(exe).resolve()
    # $SPEC/bin/runcpu
    root = p.parent.parent
    return root if is_spec_root(root) else None


def find_existing_root(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if is_spec_root(p):
            return p
        log(f"SPEC_CPU2017_ROOT={p} is not an installed tree")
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
    for base in SEARCH_DIRS:
        if not base.is_dir():
            continue
        try:
            for child in base.iterdir():
                if child.is_dir() and is_spec_root(child):
                    return child
                runcpu = child / "bin" / "runcpu"
                if runcpu.is_file() and is_spec_root(child):
                    return child
        except OSError:
            continue
    return None


def looks_like_iso(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and (
        "cpu2017" in name or "speccpu2017" in name or "spec-cpu2017" in name
    ) and (name.endswith(".iso") or ".iso." in name)


def looks_like_tarball(path: Path) -> bool:
    name = path.name.lower()
    if not path.is_file() or "cpu2017" not in name:
        return False
    return name.endswith((".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2"))


def find_media(explicit: str | None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    env = os.environ.get("SPEC_CPU2017_ISO")
    if env:
        cands.append(Path(env).expanduser())
    for base in SEARCH_DIRS + [Path.cwd()]:
        if not base.is_dir():
            continue
        try:
            for child in base.iterdir():
                if looks_like_iso(child) or looks_like_tarball(child):
                    cands.append(child)
        except OSError:
            continue
    for p in cands:
        try:
            if p.is_file() and p.stat().st_size > 10 * 1024 * 1024:
                return p.resolve()
        except OSError:
            continue
    return None


def gcc_prefix() -> str:
    gcc = shutil.which("gcc") or "/usr/bin/gcc"
    bindir = Path(gcc).resolve().parent
    return str(bindir.parent) if bindir.name == "bin" else "/usr"


def example_config_name() -> str:
    arch = machine()
    if arch in ("x86_64", "amd64"):
        return "Example-gcc-linux-x86.cfg"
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
    extra = f"""
# host_cpu_bench overrides: not a SPEC publication run
default:
   reportable      = 0
   mean_anyway     = 1
   ignore_errors   = 1
   output_format   = text,csv
   teeout          = 1
   makeflags       = -j{max(1, os.cpu_count() or 1)}
"""
    dest.write_text(text + extra, encoding="utf-8")
    log(f"config {dest} (from {example.name}, gcc_dir={prefix})")
    return dest.name


def spec_env(root: Path) -> dict:
    env = os.environ.copy()
    env["SPEC"] = str(root)
    env["LC_ALL"] = "C"
    path = str(root / "bin")
    env["PATH"] = path + os.pathsep + env.get("PATH", "")
    return env


def install_from_iso(iso: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    mnt = Path("/tmp/cpu2017-iso")
    mnt.mkdir(parents=True, exist_ok=True)
    mounted = False
    try:
        r = subprocess.run(
            ["mount", "-t", "iso9660", "-o", "ro,exec,loop", str(iso), str(mnt)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if r.returncode != 0:
            raise RuntimeError(f"mount ISO failed: {r.stdout}")
        mounted = True
        installer = mnt / "install.sh"
        if not installer.is_file():
            raise RuntimeError(f"{iso} does not look like SPEC CPU 2017 (no install.sh)")
        log("installing SPEC CPU 2017 (licensed media already on this host)")
        attempts = [["-d", str(dest)]]
        if machine() in ("aarch64", "arm64"):
            attempts.append(["-u", "linux-aarch64", "-d", str(dest)])
        elif machine() in ("x86_64", "amd64"):
            attempts.append(["-u", "linux-x86_64", "-d", str(dest)])
        proc = None
        for extra in attempts:
            cmd = ["bash", str(installer)] + extra
            proc = subprocess.run(
                cmd,
                input="yes\n" * 8,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=str(mnt),
            )
            sys.stdout.write(proc.stdout[-8000:] if proc.stdout else "")
            if is_spec_root(dest):
                break
        if not is_spec_root(dest):
            rc = proc.returncode if proc else -1
            raise RuntimeError(f"install.sh failed rc={rc}")
        if not is_spec_root(dest):
            raise RuntimeError(f"install finished but {dest} has no bin/runcpu")
        return dest
    finally:
        if mounted:
            subprocess.run(["umount", str(mnt)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def install_from_tar(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    log(f"extracting {archive} -> {dest}")
    if archive.name.endswith(".tar.xz"):
        cmd = ["tar", "-xJf", str(archive), "-C", str(dest), "--strip-components=1"]
    elif archive.name.endswith((".tar.gz", ".tgz")):
        cmd = ["tar", "-xzf", str(archive), "-C", str(dest), "--strip-components=1"]
    elif archive.name.endswith(".tar.bz2"):
        cmd = ["tar", "-xjf", str(archive), "-C", str(dest), "--strip-components=1"]
    else:
        cmd = ["tar", "-xf", str(archive), "-C", str(dest), "--strip-components=1"]
    subprocess.run(cmd, check=True)
    installer = dest / "install.sh"
    if installer.is_file() and not (dest / "bin" / "runcpu").is_file():
        proc = subprocess.run(
            ["bash", str(installer), "-d", str(dest)],
            input="yes\n" * 8,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(dest),
        )
        sys.stdout.write(proc.stdout[-4000:] if proc.stdout else "")
    if not is_spec_root(dest):
        raise RuntimeError(f"extracted {archive} but {dest} is not a SPEC tree")
    return dest


def looks_like_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def default_install_root() -> Path:
    if DEFAULT_INSTALL_ROOT.parent.is_dir():
        return DEFAULT_INSTALL_ROOT
    return Path.home() / "cpu2017"


def prompt_line(msg: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        s = input(f"{msg}{suffix}: ").strip()
    except EOFError:
        return default
    return s or default


def prompt_yes(msg: str) -> bool:
    s = prompt_line(f"{msg} [yes/no]", "no").lower()
    return s in ("y", "yes")


def filename_from_source(src: str) -> str:
    name = Path(src.split("?", 1)[0]).name
    if name and ("cpu2017" in name.lower() or name.lower().endswith((".iso", ".tar", ".tgz", ".gz", ".xz", ".bz2"))):
        return name
    return "cpu2017.iso"


def download_media(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading licensed media {url} -> {dest}")
    if shutil.which("curl"):
        cmd = ["curl", "-L", "--fail", "--progress-bar", "-o", str(dest), url]
    elif shutil.which("wget"):
        cmd = ["wget", "-O", str(dest), url]
    else:
        cmd = None
    if cmd:
        subprocess.run(cmd, check=True)
    else:
        import urllib.request

        urllib.request.urlretrieve(url, str(dest))
    if dest.stat().st_size < 10 * 1024 * 1024:
        raise RuntimeError(f"downloaded file too small ({dest.stat().st_size} bytes); not a SPEC ISO")
    return dest


def install_media(media: Path, dest: Path) -> Path:
    if looks_like_iso(media):
        return install_from_iso(media, dest)
    if looks_like_tarball(media):
        return install_from_tar(media, dest)
    raise RuntimeError(f"not a cpu2017 ISO/tar: {media}")


def cmd_install(root_arg: str | None, iso_arg: str | None, assume_yes: bool) -> int:
    print("SPEC CPU 2017 没有公开免费 ISO，只能从 SPEC 购买后下载：")
    print(f"  产品页  {SPEC_CPU2017_URL}")
    print(f"  订购页  {SPEC_ORDER_URL}")
    print("  当前版本 SPEC CPU 2017 V1.1.9（商业约 $1000；非营利/高校有折扣）")
    print("本命令只会：向你确认许可 → 问安装目录 → 用你提供的本地 ISO 或 SPEC 客户下载 URL 安装。")
    print("不会从网盘/镜像站抓未授权副本。")
    print()
    existing = find_existing_root(root_arg)
    if existing:
        log(f"already installed at {existing}")
        print(f"已安装：{existing}")
        print("接着跑： ./run.sh run --scene speccpu --spec-root %s --label w24 --out w24-spec.json" % existing)
        return 0
    if not assume_yes:
        if not prompt_yes("确认本单位已持有 SPEC CPU 2017 许可，并同意安装到本机"):
            log("install cancelled")
            return 2
    dest = Path(root_arg).expanduser() if root_arg else Path(
        prompt_line("安装目录", str(default_install_root()))
    ).expanduser()
    source = iso_arg or prompt_line(
        "许可 ISO/tar 的本地路径，或你从 SPEC 客户区复制的下载 URL（没有就回车退出）",
        "",
    )
    if not source:
        print("没有介质，无法安装。请先到 %s 订购，把 cpu2017*.iso 放到本机后再运行：" % SPEC_ORDER_URL)
        print("  ./run.sh spec-install")
        return 5
    if looks_like_url(source):
        media = download_media(source, dest.parent / filename_from_source(source))
    else:
        media = Path(source).expanduser().resolve()
        if not media.is_file():
            raise FileNotFoundError(f"ISO/tar not found: {media}")
    log(f"installing from {media} to {dest}")
    root = install_media(media, dest)
    print(f"installed {root}")
    print("接着跑： ./run.sh run --scene speccpu --spec-root %s --label w24 --out w24-spec.json" % root)
    return 0


def ensure_install(root_arg: str | None, iso_arg: str | None) -> tuple[Path | None, dict]:
    info = {"installed": False, "root": "", "media": "", "action": "missing"}
    existing = find_existing_root(root_arg)
    if existing:
        info.update(installed=True, root=str(existing), action="found")
        log(f"found SPEC CPU 2017 at {existing}")
        return existing, info
    dest = Path(root_arg).expanduser() if root_arg else default_install_root()
    media = find_media(iso_arg)
    if not media:
        info["action"] = "no-media"
        log("SPEC CPU 2017 not installed, and no licensed ISO/tar found")
        return None, info
    info["media"] = str(media)
    log(f"installing from {media} to {dest}")
    if looks_like_iso(media):
        root = install_from_iso(media, dest)
    else:
        root = install_from_tar(media, dest)
    info.update(installed=True, root=str(root), action="installed")
    return root, info


def newest_result(root: Path, suite: str) -> Path | None:
    res = root / "result"
    if not res.is_dir():
        return None
    files = list(res.glob(f"CPU2017.*.{suite}.txt")) + list(res.glob(f"*.{suite}.txt"))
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
    # 600.perlbench_s                    1776        1        3.21
    row = re.compile(
        r"^\s*(\d{3}\.[A-Za-z0-9_]+)\s+([0-9.]+)\s+([0-9]+)\s+([0-9.]+)"
    )
    # Est. SPECspeed2017_int_base            3.21
    met = re.compile(
        r"^\s*(?:Est\.\s+)?(SPEC(?:speed|rate)2017_[a-z]+_base)\s+([0-9.]+)",
        re.I,
    )
    for line in text.splitlines():
        m = row.match(line)
        if m:
            benches.append(
                {
                    "name": m.group(1),
                    "seconds": float(m.group(2)),
                    "copies": int(m.group(3)),
                    "ratio": float(m.group(4)),
                }
            )
            continue
        m = met.search(line)
        if m:
            metric = m.group(1)
            score = float(m.group(2))
    if score is None and benches:
        ratios = [b["ratio"] for b in benches if b.get("ratio")]
        if ratios:
            import math

            score = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            metric = metric or "geo_mean_ratio"
    return {"benchmarks": benches, "spec_score": score, "spec_metric": metric, "result_txt": str(path)}


def run_runcpu(root: Path, suite: str, size: str, iters: int, copies: int, timeout: int) -> dict:
    cfg = prepare_config(root)
    env = spec_env(root)
    runcpu = root / "bin" / "runcpu"
    cmd = [
        str(runcpu),
        f"--config={cfg}",
        "--action=run",
        "--tune=base",
        f"--size={size}",
        f"--iterations={iters}",
        "--noreportable",
        "--output_format=text,csv",
        suite,
    ]
    if suite.endswith("rate"):
        cmd.insert(-1, f"--copies={copies}")
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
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
    host = socket.gethostname()
    mach = platform.machine()
    return host, mach


def skip_reason_text() -> str:
    return (
        "SPEC CPU 2017 not installed and no licensed ISO/tar found. "
        "Buy from https://www.spec.org/order/ then run: ./run.sh spec-install"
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


def write_report(path: Path, label: str, spec_check: dict, rec: dict) -> None:
    host, mach = host_ident()
    payload = {
        "schema": "host_cpu_bench/v1",
        "label": label or host,
        "host": host,
        "machine": mach,
        "spec_check": spec_check,
        "runs": [rec],
    }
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


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="host_cpu_bench step 1: SPEC CPU 2017")
    p.add_argument("--root", default=os.environ.get("SPEC_CPU2017_ROOT") or "")
    p.add_argument("--iso", default=os.environ.get("SPEC_CPU2017_ISO") or "")
    p.add_argument("--suite", default="intspeed", choices=SUITES)
    p.add_argument("--size", default="test", choices=SIZES)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--copies", type=int, default=1)
    p.add_argument("--timeout", type=int, default=int(os.environ.get("SPEC_TIMEOUT", "10800")))
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--allow-skip", action="store_true")
    p.add_argument("--install", action="store_true", help="interactive licensed install; does not run runcpu")
    p.add_argument("--yes", action="store_true", help="with --install, skip the yes/no prompt")
    p.add_argument("--merge", nargs=2, metavar=("SPEC_JSON", "BENCH_JSON"))
    p.add_argument("--merge-out", type=Path, default=None)
    args = p.parse_args()

    if args.install:
        try:
            return cmd_install(args.root or None, args.iso or None, args.yes)
        except Exception as e:
            log(str(e))
            return 1

    if args.merge:
        out = args.merge_out or args.out
        if not out:
            p.error("--merge needs --merge-out or --out")
        merge_reports(Path(args.merge[0]), Path(args.merge[1]), out)
        return 0

    for exe in ("gcc", "g++"):
        if not shutil.which(exe):
            log(f"missing {exe}; SPEC compile will fail")
    if args.suite in ("intspeed", "intrate", "fpspeed", "fprate") and not shutil.which("gfortran"):
        log("gfortran not on PATH; Fortran benches (e.g. 648.exchange2) may fail")

    root, spec_check = ensure_install(args.root or None, args.iso or None)
    label = args.label
    if not root:
        rec = build_run(None, True, skip_reason_text(), args)
        if args.out:
            write_report(args.out, label, spec_check, rec)
        print(
            "result scene=speccpu kind=spec step=1 skipped=1 "
            f"reason={rec['skip_reason']}"
        )
        return 0 if args.allow_skip else 5

    spec_check["suite"] = args.suite
    spec_check["size"] = args.size
    log(f"runcpu suite={args.suite} size={args.size} iters={args.iters} copies={args.copies}")
    try:
        parsed = run_runcpu(root, args.suite, args.size, args.iters, args.copies, args.timeout)
    except subprocess.TimeoutExpired:
        rec = build_run(None, True, f"runcpu timed out after {args.timeout}s", args)
        if args.out:
            write_report(args.out, label, spec_check, rec)
        return 1
    except Exception as e:
        rec = build_run(None, True, f"runcpu failed: {e}", args)
        if args.out:
            write_report(args.out, label, spec_check, rec)
        log(str(e))
        return 1 if not args.allow_skip else 0

    skipped = not parsed.get("benchmarks") and not parsed.get("spec_score")
    reason = parsed.get("error") or ""
    rec = build_run(parsed, skipped, reason, args)
    rec["skip_reason"] = reason if skipped else None
    if args.out:
        write_report(args.out, label, spec_check, rec)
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
