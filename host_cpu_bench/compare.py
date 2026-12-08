#!/usr/bin/env python3
"""Compare host_cpu_bench JSON reports and score CPUs.

Score uses rate (or 1/seconds) only. IPC / miss / MHz / cpu_util explain
why a scene is fast or slow; they are not mixed into the 0-100 points.

Prefer ./run.sh report|compare|glossary (this file is the implementation).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


CPU_KINDS = {"cpu"}          # single-core host scenes
MT_KINDS = {"mt"}            # multi-core host scene (agent serving)
MIN_UTIL_FOR_CPU_SCORE = 0.2
MIN_UTIL_FOR_MT_SCORE = 1.0  # >1 core busy = real multi-core

GLOSSARY = [
    {
        "name": "rate_mbs",
        "role": "score",
        "meaning": "完成速率：bytes_in / 墙钟秒数，单位 MB/s（按 1e6 字节）。",
        "how": "同场景同 shape 下越大越好。打分只用这一项（没有则用 1/seconds）。",
        "not": "不是频率，也不是 IPC×Hz。时间里已经包含快慢，不要再乘主频。",
    },
    {
        "name": "seconds",
        "role": "score",
        "meaning": "做完固定 iters 的墙钟时间（CLOCK_MONOTONIC）。",
        "how": "同工作量下越小越好，和 rate_mbs 互为倒数关系。",
        "not": "不要把不同 iters/shape 的 seconds 直接比。",
    },
    {
        "name": "points",
        "role": "score",
        "meaning": "这次对比里的相对分 = 100 × 本机 rate / 本轮最高 rate。",
        "how": "100 分是本轮该场景最快的 CPU，不是绝对满分。「单核分」= kind=cpu 且 cpu_util>=0.2 的几何平均；「多核分」= kind=mt 且 cpu_util>=1.0 的几何平均。",
        "not": "换一组对比对象，分数会变。copy/launch/operator 不进 CPU 总分。",
    },
    {
        "name": "bytes_in",
        "role": "score",
        "meaning": "计时窗口里处理的输入字节数（所有 iters 合计）。",
        "how": "rate_mbs = bytes_in / 1e6 / seconds。两边必须同一份工作量。",
        "not": "不是 DRAM 峰值带宽，也不是 PCIe 带宽。",
    },
    {
        "name": "units_s / unit_name",
        "role": "score",
        "meaning": "业务单位速率：samples/s、tokens/s、batches/s、launches/s（launch/dispatch）、ops/s。",
        "how": "和 rate_mbs 同源（同一段墙钟）。看吞吐时用这个更直观。",
        "not": "不要把 tokens/s 和 samples/s 混成一个数。",
    },
    {
        "name": "cpu_util",
        "role": "gate",
        "meaning": "进程 CPU 时间 / 墙钟。接近 1 表示核在干活。",
        "how": "<0.2 时多半在等设备/IO，这一行不要当 CPU 算力分。",
        "not": "高占用只说明没在睡，不说明算得快。",
    },
    {
        "name": "ipc",
        "role": "explain",
        "meaning": "instructions / cycles，每个时钟周期完成多少条指令。",
        "how": "同场景、相近 ISA 下可参考：更高通常表示 stall 更少。跨 x86/ARM 不能当总分。",
        "not": "没有全局标准值。preprocess 这类 transpose 常见 0.3–0.8；查表型 tokenize 可以更高。频率更高时内存型负载 IPC 往往更低。",
    },
    {
        "name": "miss_rate",
        "role": "explain",
        "meaning": "cache-misses / cache-references。",
        "how": "同场景下更高说明更多访问落到更外层缓存或 DRAM。",
        "not": "不同 CPU 的缓存容量不同，绝对值不能跨机当标准线。",
    },
    {
        "name": "mhz",
        "role": "explain",
        "meaning": "实测频率 = cycles / CPU 时间 / 1e6，不是规格书主频。",
        "how": "对比时若明显低于对方且成绩差，先看有没有降频。",
        "not": "不要用规格书 GHz 去乘 IPC。访存型负载常常吃不满 turbo。",
    },
    {
        "name": "idle_check.busy_pct",
        "role": "gate",
        "meaning": "压测前 1 秒内，绑定核上非 idle 时间占比（user/system/irq 等，不含 iowait）。",
        "how": "默认阈值 5%。超过会告警（可 --fail-if-busy 直接退出）。说明这颗核上已有其它任务，rate_mbs/IPC 会偏。",
        "not": "1% 过严：定时器、ksoftirqd 常超过 1%。空闲机 2–4% 也常见，故默认 5%。",
    },
    {
        "name": "pmu",
        "role": "explain",
        "meaning": "硬件计数是否采到：ok / multiplexed / unavailable。",
        "how": "unavailable 时仍可按 rate_mbs 打分，只是没有 IPC/miss/mhz。",
        "not": "multiplexed 表示计数器被分时，IPC 精度下降。",
    },
    {
        "name": "kind",
        "role": "gate",
        "meaning": "场景类别：spec / cpu / mt / torch / copy / launch / operator。",
        "how": "单核场景 kind=cpu 进「单核 CPU 分」，多核场景 kind=mt（agent）进「多核分」，两者分开几何平均。kind=torch 是 torch eager 参照，不进任何总分。spec 是步骤 1 基线单独对比；copy/launch/operator 也按场景单独对比（launch 看真 Add 下发，dispatch 看四后端同一套 D2D 下发地板）。",
        "not": "不要把 SPEC 分数、预处理 MB/s、下发 us、以及单核/多核分合成一个数。",
    },
    {
        "name": "step",
        "role": "gate",
        "meaning": "规划步骤：1 speccpu，2 dataloader，3 拷贝，4 预处理/下发/完整算子，5 tokenize。",
        "how": "和 kind 一起看覆盖范围。",
        "not": "不要按 step 把不同 kind 合成一个总分。",
    },
    {
        "name": "spec_score",
        "role": "score",
        "meaning": "SPEC CPU 2017 套件分（如 SPECspeed2017_int_base）。没有官方 metric 时退回 1/seconds。",
        "how": "同 suite、同 size 下越大越好。kind=spec 用它打相对分，不进 CPU 总分。",
        "not": "train 不是 SPEC 官方发表分（对外发表要用 ref）；内部 x86/ARM 对比用 train 就够。不要和 rate_mbs 混用。",
    },
    {
        "name": "checksum",
        "role": "gate",
        "meaning": "防止编译器把循环优化掉的校验和。",
        "how": "同场景同 shape 两边必须一致，否则工作量变了不能比。",
        "not": "不是正确性测试套件，只保证两边跑的是同一条路径。",
    },
    {
        "name": "method",
        "role": "gate",
        "meaning": "launch/operator 实际下发的东西：add（真 Add 算子）或 copy（异步 D2D 拷贝占位）。",
        "how": "两边 method 相同才可打分。copy 只在 --allow-copy-fallback 时出现，且不与 add 互比。",
        "not": "copy 的「一次下发」走拷贝引擎，和 kernel 下发不是同一量纲。",
    },
    {
        "name": "host_mem",
        "role": "gate",
        "meaning": "计时内 H2D/D2H/operator 用的主机内存：pinned 或 pageable。",
        "how": "两边必须同为 pinned（或同为 pageable）。pageable 会多一次驱动内部暂存，带宽偏低。",
        "not": "pinned 申请失败自动退回 pageable 时，这一行会显示 pageable，成绩不能当 pinned 对比。",
    },
    {
        "name": "build.native",
        "role": "gate",
        "meaning": "该二进制是否用 -march=native 编译。",
        "how": "对比 CPU 场景（kind=cpu/mt）时两边必须同开或同关；不同则该场景 points=null。",
        "not": "一边 native、一边默认 -O3 时，比的是不同 ISA 代码，CPU 总分不可信。",
    },
    {
        "name": "device_check",
        "role": "gate",
        "meaning": "插卡场景开跑前的空闲卡检查：backend、device_id、util/进程/显存摘要。",
        "how": "必须有空闲卡才执行 h2d/d2h/launch/operator/dispatch。空闲 = 计算占用<5%、无 compute 进程、已用显存<容量的10%。GPU 用 nvidia-smi，NPU 用 npu-smi，PPU 用 ppu-smi（XPU 暂时停用）。失败退出码 4，不跑这些场景。",
        "not": "显存剩余够用不算空闲。忙卡上的拷贝/下发会偏，本工具直接拒绝。",
    },
]


def load_report(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "runs" not in data:
        data = {
            "schema": data.get("schema", "host_cpu_bench/v1"),
            "label": data.get("label") or data.get("host") or path.stem,
            "host": data.get("host", ""),
            "machine": data.get("machine", ""),
            "runs": [data],
        }
    data["_path"] = str(path)
    if not data.get("label"):
        data["label"] = data.get("host") or path.stem
    return data


def work_key(run: dict) -> tuple:
    # Join by scene + shape + iters. SPEC also needs suite+size: intspeed and
    # fpspeed (or test vs train) are different workloads even with the same
    # iters/copies and must not be ranked against each other. Device/CPU runs
    # carry empty strings here, so their pairing is unchanged.
    return (
        run.get("scene"),
        run.get("spec_suite") or "",
        run.get("spec_size") or "",
        run.get("variant") or "",
        run.get("op_name") or "",
        run.get("size_bytes") or 0,
        run.get("codec") or "",
        run.get("n"),
        run.get("c"),
        run.get("h"),
        run.get("w"),
        run.get("iters"),
    )


def rate_of(run: dict) -> float | None:
    if run.get("skipped"):
        return None
    if run.get("kind") == "spec":
        # A SPEC run without a positive score (test size, invalid/partial run)
        # is not comparable. Never fall back to 1/seconds: that would rank by
        # compile time.
        spec = float(run.get("spec_score") or 0)
        return spec if spec > 0 else None
    r = float(run.get("rate_mbs") or 0)
    if r > 0:
        return r
    sec = float(run.get("seconds") or 0)
    if sec > 0:
        return 1.0 / sec
    return None


def counts_for_cpu_score(run: dict) -> bool:
    if run.get("skipped"):
        return False
    if run.get("kind") not in CPU_KINDS:
        return False
    util = float(run.get("cpu_util") or 0)
    return util >= MIN_UTIL_FOR_CPU_SCORE


def counts_for_mt_score(run: dict) -> bool:
    if run.get("skipped"):
        return False
    if run.get("kind") not in MT_KINDS:
        return False
    util = float(run.get("cpu_util") or 0)
    return util >= MIN_UTIL_FOR_MT_SCORE


def geo_mean(xs: list[float]) -> float | None:
    vals = [x for x in xs if x > 0]
    if not vals:
        return None
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def _num(x):
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def comment_scene(scene: dict) -> list[str]:
    """Rule-based notes for first-time readers. Score stays on rate; this is commentary."""
    notes = []
    kind = scene.get("kind")
    name = scene.get("scene")
    cpus = [c for c in scene.get("cpus") or [] if not c.get("missing") and not c.get("skipped")]
    if not cpus:
        reasons = [
            c.get("skip_reason")
            for c in scene.get("cpus") or []
            if c.get("skipped") and c.get("skip_reason")
        ]
        if reasons:
            notes.append("该场景未跑：%s" % reasons[0])
        elif any(c.get("skipped") for c in scene.get("cpus") or []):
            notes.append("该场景尚未实现或后端缺失，没有成绩。")
        return notes

    for c in scene.get("cpus") or []:
        if c.get("skipped"):
            notes.append(
                "%s 该场景未跑：%s" % (c.get("label"), c.get("skip_reason") or "unknown")
            )
            break

    if scene.get("incompat"):
        notes.append("不可直接对比：%s" % "；".join(scene["incompat"]))
        return notes

    ranked = [c for c in cpus if c.get("points") is not None]
    ranked.sort(key=lambda x: x["points"], reverse=True)
    if len(ranked) >= 2:
        win, lose = ranked[0], ranked[-1]
        if win["points"] == lose["points"]:
            notes.append(
                "本场景 %s 与 %s 完成速率接近（都是 %.1f 分），差距主要看下面解释项。"
                % (win["label"], lose["label"], win["points"])
            )
        elif kind == "spec":
            notes.append(
                "本场景按 SPEC 分数排名：%s（%.1f 分，spec_score=%s）优于 %s（%.1f 分，spec_score=%s）。"
                % (
                    win["label"],
                    win["points"],
                    win.get("spec_score"),
                    lose["label"],
                    lose["points"],
                    lose.get("spec_score"),
                )
            )
        else:
            notes.append(
                "本场景按完成速率排名：%s（%.1f 分，%.3f MB/s）优于 %s（%.1f 分，%.3f MB/s）。"
                % (
                    win["label"],
                    win["points"],
                    float(win.get("rate_mbs") or 0),
                    lose["label"],
                    lose["points"],
                    float(lose.get("rate_mbs") or 0),
                )
            )

    for c in cpus:
        util = _num((c.get("explain") or {}).get("cpu_util"))
        if util is not None and util < MIN_UTIL_FOR_CPU_SCORE:
            notes.append(
                "%s 的 cpu_util=%.2f，核大部分时间在等，不能当成 CPU 算力对比。"
                % (c["label"], util)
            )

    if len(ranked) >= 2:
        win, lose = ranked[0], ranked[-1]
        wex, lex = win.get("explain") or {}, lose.get("explain") or {}
        w_ipc, l_ipc = _num(wex.get("ipc")), _num(lex.get("ipc"))
        w_miss, l_miss = _num(wex.get("miss_rate")), _num(lex.get("miss_rate"))
        w_mhz, l_mhz = _num(wex.get("mhz")), _num(lex.get("mhz"))

        if w_ipc is not None and l_ipc is not None and l_ipc > w_ipc * 1.15 and win["points"] > lose["points"]:
            notes.append(
                "%s 更快但 IPC 更低（%.3f vs %.3f）。跨架构时很常见：指令更宽或频率更高也能赢，"
                "不要用 IPC 否定 rate_mbs。"
                % (win["label"], w_ipc, l_ipc)
            )
        if l_miss is not None and w_miss is not None and l_miss > w_miss * 1.2 and lose["points"] < win["points"]:
            notes.append(
                "%s miss_rate 更高（%.3f vs %.3f），更像卡在缓存/内存，而不只是频率。"
                % (lose["label"], l_miss, w_miss)
            )
        if l_mhz is not None and w_mhz is not None and w_mhz > 1 and l_mhz < w_mhz * 0.85:
            notes.append(
                "%s 实测 mhz=%.0f，低于 %s 的 %.0f，成绩差时先核对是否降频、没绑到 performance。"
                % (lose["label"], l_mhz, win["label"], w_mhz)
            )

    if kind == "cpu" and name == "preprocess":
        notes.append(
            "preprocess 是访存型（layout+cast），IPC 中低、miss 偏高都正常；只把 rate_mbs 当好坏。"
        )
    elif kind == "cpu" and name == "tokenize":
        notes.append(
            "tokenize（step=5）是稳态 BPE，对应 serving / Agent 的 prompt encode，不是词表加载。"
        )
    elif kind == "mt" and name == "agent":
        notes.append(
            "agent（step=5）是并发 serving/agent 微观模型：encode + 内存受限 decode + 共享权重。"
            "n=worker 线程，cpu_util>1 属正常，看聚合吞吐随核数扩展。"
        )
    elif kind == "cpu" and name == "dataloader":
        notes.append(
            "dataloader（step=2）是内存态 decode+pad/collate，不含磁盘。cpu_util 应接近 1。"
        )
    elif kind == "copy":
        notes.append("拷贝场景（step=3）看 Host↔设备路径；cpu_util 低时应记为互连/DMA，而不是 CPU 弱。")
    elif kind == "launch":
        if name == "graph":
            notes.append(
                "graph（step=4）是 64 节点 Add 图的整图 replay；只和另一份 graph 比，"
                "不要和 launch 的 per-op 下发或 dispatch（D2D 拷贝）混成一个分。"
            )
        elif name == "dispatch":
            notes.append(
                "dispatch（step=4）是三个后端同一套 async D2D 下发地板；它不测 Add，"
                "看每次下发 us，不要和 launch（真 Add）混成一个分。"
            )
        else:
            notes.append(
                "launch（step=4）看每次下发墙钟；只有 method=add 之间可比，"
                "不要和 graph（整图 replay）、dispatch（D2D 拷贝）或 operator 整算子混成一个分。"
            )
    elif kind == "operator":
        notes.append(
            "operator（step=4）是完整 Add：H2D 输入 → 设备 Add → D2H。不是把其它场景串行拼接，也不代表 GEMM 算力。"
            "method=copy 时中间那一步是 D2D 拷贝，不能和 method=add 混比。"
        )
    elif kind == "spec":
        notes.append(
            "speccpu（step=1）是 SPEC CPU 2017 硬件基线，不与 Host 路径的 rate_mbs 合成总分。"
            "train 已经能出分、够做 x86/ARM 相对对比；ref 是 SPEC 官方发表分（更准但耗时数小时），"
            "只有对外发表才需要，内部对比用 train 即可。"
        )
    return notes


def compare(reports: list[dict]) -> dict:
    keys = []
    seen = set()
    for rep in reports:
        for run in rep.get("runs") or []:
            k = work_key(run)
            if k[0] and k not in seen:
                seen.add(k)
                keys.append(k)

    scenes = []
    overall = {rep["label"]: [] for rep in reports}
    overall_mt = {rep["label"]: [] for rep in reports}

    for key in keys:
        scene, spec_suite, spec_size, variant, op_name, size_bytes, codec, n, c, h, w, iters = key
        rows = []
        rates = []
        for rep in reports:
            run = next((r for r in rep.get("runs") or [] if work_key(r) == key), None)
            rows.append((rep, run))
            if run:
                rt = rate_of(run)
                if rt is not None:
                    rates.append(rt)
        best = max(rates) if rates else 0.0
        backends = sorted({
            str(r.get("backend") or "")
            for _, r in rows if r and r.get("backend")
        })
        live = [r for _, r in rows if r and not r.get("skipped")]
        kind = next((r.get("kind") for _, r in rows if r), "")

        def gate_value(run: dict, key: str) -> str:
            # Old JSONs predate these fields; "unknown" must not silently pair
            # with a known method/host_mem, otherwise copy and add could be
            # scored together.
            return str(run.get(key) or "unknown")

        methods = []
        if kind in ("launch", "operator"):
            methods = sorted({gate_value(r, "method") for r in live})
        host_mems = []
        if kind in ("copy", "operator"):
            host_mems = sorted({gate_value(r, "host_mem") for r in live})

        def build_state(rep: dict) -> str:
            b = rep.get("build") or {}
            if "native" not in b:
                return "unknown"
            return "true" if b.get("native") else "false"

        natives = []
        if kind in ("cpu", "mt"):
            natives = sorted(
                {build_state(rep) for rep, r in rows if r and not r.get("skipped")}
            )
        checksums = sorted({r.get("checksum") for r in live if r.get("checksum") is not None})
        incompat = []
        if len(methods) > 1:
            incompat.append("method 不同（%s）" % " vs ".join(methods))
        if len(host_mems) > 1:
            incompat.append("host 内存类型不同（%s）" % " vs ".join(host_mems))
        if len(natives) > 1:
            incompat.append("build.native 不同（%s）" % " vs ".join(natives))
        if len(checksums) > 1:
            incompat.append("checksum 不同：两边执行路径/工作量不一致")
        comparable = not incompat
        scene_out = {
            "scene": scene,
            "kind": kind,
            "work": {
                "n": n, "c": c, "h": h, "w": w, "iters": iters,
                "spec_suite": spec_suite, "spec_size": spec_size,
                "variant": variant, "op_name": op_name,
                "size_bytes": size_bytes, "codec": codec,
                "backend": "+".join(backends) if backends else "",
            },
            "best_rate_mbs": best,
            "methods": methods,
            "host_mems": host_mems,
            "comparable": comparable,
            "incompat": incompat,
            "cpus": [],
        }
        for rep, run in rows:
            if not run:
                scene_out["cpus"].append(
                    {"label": rep["label"], "missing": True, "points": None}
                )
                continue
            rt = rate_of(run)
            points = (100.0 * rt / best) if (comparable and rt is not None and best > 0) else None
            entry = {
                "label": rep["label"],
                "missing": False,
                "skipped": bool(run.get("skipped")),
                "skip_reason": run.get("skip_reason"),
                "seconds": run.get("seconds"),
                "rate_mbs": run.get("rate_mbs"),
                "units_s": run.get("units_s"),
                "method": run.get("method"),
                "host_mem": run.get("host_mem"),
                "checksum": run.get("checksum"),
                "spec_score": run.get("spec_score"),
                "spec_metric": run.get("spec_metric"),
                "spec_reportable": (
                    run.get("spec_reportable")
                    if run.get("spec_reportable") is not None
                    else run.get("spec_size") == "ref"
                ),
                "spec_benchmarks": len(run.get("benchmarks") or []),
                "spec_progress": run.get("spec_progress"),
                "host_dispatch_us": run.get("host_dispatch_us"),
                "device_span_us": run.get("device_span_us"),
                "sync_us": run.get("sync_us"),
                "e2e_us": run.get("e2e_us"),
                "host_dispatch_total_us": run.get("host_dispatch_total_us"),
                "device_loop_span_us": run.get("device_loop_span_us"),
                "sync_total_us": run.get("sync_total_us"),
                "e2e_total_us": run.get("e2e_total_us"),
                "stages": run.get("stages"),
                "graph_mode": run.get("graph_mode"),
                "mode": run.get("mode"),
                "direction": run.get("direction"),
                "runcpu_seconds": run.get("runcpu_seconds"),
                "spec_runcpu_rc": run.get("spec_runcpu_rc"),
                "spec_cmd": run.get("spec_cmd"),
                "spec_runcpu_log": run.get("spec_runcpu_log"),
                "spec_timed_out": run.get("spec_timed_out"),
                "spec_result": run.get("spec_result"),
                "points": None if points is None else round(points, 1),
                "incomparable": not comparable,
                "explain": {
                    "ipc": run.get("ipc"),
                    "miss_rate": run.get("miss_rate"),
                    "mhz": run.get("mhz"),
                    "cpu_util": run.get("cpu_util"),
                    "pmu": run.get("pmu"),
                },
            }
            if run.get("cpu_util") is not None and float(run["cpu_util"]) < MIN_UTIL_FOR_CPU_SCORE:
                entry["note"] = "cpu_util < 0.2; not a CPU-compute score"
            scene_out["cpus"].append(entry)
            if points is not None and counts_for_cpu_score(run):
                overall[rep["label"]].append(points)
            if points is not None and counts_for_mt_score(run):
                overall_mt[rep["label"]].append(points)
        scene_out["comments"] = comment_scene(scene_out)
        scenes.append(scene_out)

    totals = []
    for rep in reports:
        g = geo_mean(overall[rep["label"]])
        gm = geo_mean(overall_mt[rep["label"]])
        totals.append(
            {
                "label": rep["label"],
                "host": rep.get("host"),
                "machine": rep.get("machine"),
                "path": rep.get("_path"),
                "cpu_points": None if g is None else round(g, 1),
                "scenes_in_score": len(overall[rep["label"]]),
                "mt_points": None if gm is None else round(gm, 1),
                "mt_scenes_in_score": len(overall_mt[rep["label"]]),
                "idle_check": rep.get("idle_check"),
                "device_check": rep.get("device_check"),
                "spec_check": rep.get("spec_check"),
                "build": rep.get("build"),
                "host_info": rep.get("host_info"),
            }
        )
    totals.sort(key=lambda x: (x["cpu_points"] is None, -(x["cpu_points"] or 0)))
    return {
        "schema": "host_cpu_bench/compare/v1",
        "rule": "points = 100 * rate / best_rate_in_this_compare; "
        "single-core score = geometric mean of kind=cpu scenes with cpu_util>=0.2; "
        "multi-core score = geometric mean of kind=mt scenes with cpu_util>=1.0; "
        "scenes with different method/host_mem/build.native/checksum get points=null; "
        "IPC/miss/mhz are explain-only",
        "glossary": GLOSSARY,
        "totals": totals,
        "scenes": scenes,
    }


def print_glossary() -> None:
    print("指标详解（初次使用先看这个）")
    print("  对比只拿带 [成绩] 的项排名；[解释] 用来说明为什么快/慢，不进总分。")
    print()
    for g in GLOSSARY:
        tag = {"score": "成绩", "gate": "门槛", "explain": "解释"}[g["role"]]
        print(f"  [{tag}] {g['name']}")
        print(f"      含义: {g['meaning']}")
        print(f"      怎么用: {g['how']}")
        print(f"      注意: {g['not']}")
        print()


def host_info_summary(hi: dict) -> str:
    """One-line human summary of host_info for report/compare."""
    cpu = (hi or {}).get("cpu") or {}
    mem = (hi or {}).get("memory") or {}
    dimm = mem.get("dimms") or {}
    clock = (hi or {}).get("cpu_clock") or {}
    parts = []
    if cpu.get("model"):
        parts.append(str(cpu["model"]))
    if cpu.get("sockets") or cpu.get("cores_per_socket") or cpu.get("threads_per_core"):
        parts.append(
            f"sockets={cpu.get('sockets') or '?'} "
            f"cores/socket={cpu.get('cores_per_socket') or '?'} "
            f"threads/core={cpu.get('threads_per_core') or '?'}"
        )
    if cpu.get("logical_cpus"):
        parts.append(f"cpus={cpu['logical_cpus']}")
    if cpu.get("numa_nodes"):
        parts.append(f"numa={cpu['numa_nodes']}")
    if mem.get("total_kb"):
        parts.append(f"mem={float(mem['total_kb']) / 1024 / 1024:.0f}GiB")
    if dimm.get("dimm_count"):
        count = dimm["dimm_count"]
        total = dimm.get("total_gb")
        per = (float(total) / count) if total and count else None
        if per and abs(per - round(per)) < 0.01:
            s = f"dimm={count}x{per:g}GB"
        else:
            s = f"dimm={count} total={total or '?'}GB"
        if total:
            s += f" total={float(total):g}GB"
        if dimm.get("types"):
            s += " " + "/".join(dimm["types"])
        configured = dimm.get("configured_speeds_mts") or []
        raw = dimm.get("speeds_mts") or []
        if configured:
            s += "@" + "/".join(str(x) for x in configured) + "MT/s"
        elif raw:
            s += "@" + "/".join(str(x) for x in raw) + "MT/s"
        if configured and raw and sorted(set(raw)) != sorted(set(configured)):
            s += "(raw " + "/".join(str(x) for x in raw) + ")"
        parts.append(s)
    if clock.get("governor"):
        parts.append(f"gov={clock['governor']}")
    return "  ".join(parts)


def host_info_diffs(hosts: list[tuple[str, dict]]) -> list[str]:
    """Differences worth reading before trusting a cross-machine comparison."""
    if len(hosts) < 2:
        return []

    def vals(path: tuple[str, ...]):
        out = {}
        for label, hi in hosts:
            cur = hi or {}
            for key in path:
                cur = (cur or {}).get(key) if isinstance(cur, dict) else None
            out[label] = cur
        return out

    def _fmt(path: tuple[str, ...], value):
        if path == ("memory", "total_kb") and isinstance(value, (int, float)):
            return f"{float(value) / 1024 / 1024:.0f}GiB"
        if isinstance(value, list):
            return "/".join(str(x) for x in value) or "-"
        return str(value)

    diffs = []
    for name, path in [
        ("CPU model", ("cpu", "model")),
        ("sockets", ("cpu", "sockets")),
        ("cores/socket", ("cpu", "cores_per_socket")),
        ("threads/core", ("cpu", "threads_per_core")),
        ("NUMA nodes", ("cpu", "numa_nodes")),
        ("memory total", ("memory", "total_kb")),
        ("DIMM total", ("memory", "dimms", "total_gb")),
        ("DIMM speed", ("memory", "dimms", "speeds_mts")),
        ("DIMM configured speed", ("memory", "dimms", "configured_speeds_mts")),
        ("DIMM type", ("memory", "dimms", "types")),
        ("CPU max MHz", ("cpu", "max_mhz")),
        ("CPU governor", ("cpu_clock", "governor")),
    ]:
        v = vals(path)
        if len({repr(x) for x in v.values()}) > 1:
            body = " vs ".join(f"{k}={_fmt(path, x)}" for k, x in v.items())
            diffs.append(f"{name}: {body}")
    return diffs


def print_report(cmp: dict, show_glossary: bool, mode: str) -> None:
    if show_glossary:
        print_glossary()
    if mode == "compare":
        print("CPU 分数（越高越好，100 = 本轮该集合里最快）")
        print("  " + cmp["rule"])
        print()
        for t in cmp["totals"]:
            pts = t["cpu_points"]
            pts_s = " n/a" if pts is None else f"{pts:5.1f}"
            mt = t.get("mt_points")
            mt_s = " n/a" if mt is None else f"{mt:5.1f}"
            print(
                f"  cpu={pts_s}  mt={mt_s}  {t['label']}  "
                f"({t['machine'] or '?'} {t['host'] or ''}  "
                f"n={t['scenes_in_score']}/{t.get('mt_scenes_in_score', 0)})"
            )
        print()
    else:
        t = (cmp.get("totals") or [{}])[0]
        print(
            "报告  label=%s  host=%s  machine=%s"
            % (t.get("label"), t.get("host") or "?", t.get("machine") or "?")
        )
        print("  本命令只解读一份结果，不打相对分。多机对比请用: ./run.sh compare a.json b.json")
        print()
    for t in cmp.get("totals") or []:
        ic = t.get("idle_check") or {}
        if not ic:
            continue
        warn = ic.get("warn")
        print(
            "  idle_check  %s  cpu=%s busy_pct=%s threshold=%s%s"
            % (
                t.get("label"),
                ic.get("cpu"),
                ic.get("busy_pct"),
                ic.get("threshold_pct"),
                "  WARN: 压测前该核已有其它负载" if warn else "",
            )
        )
    if any((t.get("idle_check") or {}).get("warn") for t in cmp.get("totals") or []):
        print()
    for t in cmp.get("totals") or []:
        dc = t.get("device_check") or {}
        if not dc:
            continue
        print(
            "  device_check  %s  ok=%s backend=%s device_id=%s"
            % (t.get("label"), dc.get("ok"), dc.get("backend"), dc.get("device_id"))
        )
        if dc.get("detail"):
            print("           %s" % dc.get("detail"))
    if any(t.get("device_check") for t in cmp.get("totals") or []):
        print()
    builds = [t for t in cmp.get("totals") or [] if t.get("build")]
    if builds:
        for t in builds:
            b = t.get("build") or {}
            print(
                "  build  %s  native=%s cc=%s"
                % (t.get("label"), b.get("native"), b.get("cc") or "?")
            )
        natives = {bool((t.get("build") or {}).get("native")) for t in builds}
        if len(natives) > 1:
            print(
                "  WARN: 两边 -march=native 不同；CPU 场景（kind=cpu/mt）不可直接比，"
                "请同开或同关后重跑"
            )
        print()
    hosts = [
        (t.get("label"), t.get("host_info"))
        for t in cmp.get("totals") or []
        if t.get("host_info")
    ]
    if hosts:
        for label, hi in hosts:
            summary = host_info_summary(hi or {})
            if summary:
                print(f"  host_info  {label}  {summary}")
        diffs = host_info_diffs(hosts)
        if diffs:
            print("  WARN: 两台机器硬件口径不同（不直接改分，但会解释速率差异）：")
            for d in diffs:
                print(f"         {d}")
        print()
    for t in cmp.get("totals") or []:
        sc = t.get("spec_check") or {}
        if not sc:
            continue
        print(
            "  spec_check  %s  installed=%s action=%s root=%s"
            % (t.get("label"), sc.get("installed"), sc.get("action"), sc.get("root") or "")
        )
        if sc.get("media"):
            print("           media=%s" % sc.get("media"))
    if any(t.get("spec_check") for t in cmp.get("totals") or []):
        print()
    for sc in cmp["scenes"]:
        w = sc["work"]
        hdr = (
            f"scene={sc['scene']} kind={sc['kind']} "
            f"shape={w['n']}x{w['c']}x{w['h']}x{w['w']} iters={w['iters']}"
        )
        if w.get("spec_suite"):
            hdr += f" suite={w['spec_suite']} size={w.get('spec_size') or '?'}"
        if w.get("variant"):
            hdr += f" variant={w['variant']}"
        if w.get("op_name"):
            hdr += f" op={w['op_name']}"
        if w.get("size_bytes"):
            hdr += f" bytes={w['size_bytes']}"
        if sc.get("methods"):
            hdr += " method=" + "+".join(sc["methods"])
        if sc.get("host_mems"):
            hdr += " host_mem=" + "+".join(sc["host_mems"])
        print(hdr)
        if sc.get("incompat"):
            print("  不可直接对比: " + "; ".join(sc["incompat"]))
        for cpu in sc["cpus"]:
            if cpu.get("missing"):
                print(f"  {cpu['label']}: missing")
                continue
            if cpu.get("skipped"):
                print(f"  {cpu['label']}: skipped ({cpu.get('skip_reason')})")
                if sc.get("kind") == "spec":
                    prog = cpu.get("spec_progress") or {}
                    last = prog.get("last") or {}
                    if last.get("benchmark"):
                        print(
                            "           进度  "
                            f"phase={last.get('phase')} benchmark={last.get('benchmark')} "
                            f"iteration={last.get('iteration') or '?'} "
                            f"started={prog.get('started') or 0} "
                            f"completed={len(prog.get('completed') or [])}"
                        )
                    by_phase = prog.get("completed_by_phase") or {}
                    st_phase = prog.get("started_by_phase") or {}
                    if by_phase:
                        print(
                            "           phases  "
                            + " ".join(
                                f"{k}={len(v)}/{st_phase.get(k, 0)}"
                                for k, v in sorted(by_phase.items())
                            )
                        )
                    if cpu.get("runcpu_seconds") is not None:
                        print(
                            "           runcpu  "
                            f"seconds={cpu.get('runcpu_seconds')} "
                            f"rc={cpu.get('spec_runcpu_rc')} "
                            f"benchmarks={cpu.get('spec_benchmarks') or 0}/10"
                        )
                    if cpu.get("spec_cmd"):
                        print(f"           cmd     {cpu.get('spec_cmd')}")
                    if cpu.get("spec_runcpu_log"):
                        print(f"           log     {cpu.get('spec_runcpu_log')}")
                continue
            ex = cpu.get("explain") or {}
            extra = f"  {cpu['note']}" if cpu.get("note") else ""
            tag = ""
            if cpu.get("method"):
                tag += f" method={cpu['method']}"
            if cpu.get("host_mem"):
                tag += f" host_mem={cpu['host_mem']}"
            if sc.get("kind") == "spec":
                spec_s = cpu.get("spec_score")
                spec_tag = "" if cpu.get("spec_reportable") else "  reportable=False(train)"
                if mode == "compare":
                    print(
                        f"  {cpu['label']}: points={cpu['points']}  "
                        f"spec_score={spec_s} seconds={cpu['seconds']}{spec_tag}"
                    )
                else:
                    print(
                        f"  {cpu['label']}: spec_score={spec_s} seconds={cpu['seconds']}{spec_tag}"
                    )
            elif mode == "compare":
                print(
                    f"  {cpu['label']}: points={cpu['points']}  "
                    f"rate_mbs={cpu['rate_mbs']} seconds={cpu['seconds']}{tag}"
                )
            else:
                print(
                    f"  {cpu['label']}: rate_mbs={cpu['rate_mbs']} seconds={cpu['seconds']}{tag}"
                )
            us = cpu.get("units_s")
            if sc.get("scene") == "graph":
                it = w.get("iters") or 0
                sec = cpu.get("seconds") or 0
                if it:
                    print(f"           us/graph={float(sec) * 1e6 / float(it):.2f}")
            if sc.get("kind") in ("launch", "operator") and us:
                print(f"           us/unit={1e6 / float(us):.2f}")
            if sc.get("kind") == "torch" and cpu.get("host_dispatch_us") is not None:
                print(
                    "           steps(us): dispatch="
                    f"{cpu.get('host_dispatch_us')}  device_span="
                    f"{cpu.get('device_span_us')}  sync={cpu.get('sync_us')}  "
                    f"e2e={cpu.get('e2e_us')}"
                )
            if cpu.get("stages"):
                st = " ".join(f"{s.get('name')}={float(s.get('us') or 0):.2f}us" for s in cpu["stages"])
                print(f"           stages: {st}")
            if sc.get("kind") == "graph" and cpu.get("graph_mode"):
                print(f"           graph_mode={cpu.get('graph_mode')}")
            if sc.get("scene") == "pinned" and cpu.get("mode"):
                print(f"           mode={cpu.get('mode')} direction={cpu.get('direction') or '-'}")
            print(
                f"           解释  ipc={ex.get('ipc')}  miss_rate={ex.get('miss_rate')}  "
                f"mhz={ex.get('mhz')}  cpu_util={ex.get('cpu_util')}  pmu={ex.get('pmu')}"
                f"{extra}"
            )
        for line in sc.get("comments") or []:
            print(f"  点评: {line}")
        print()


def _run_files(paths: list[Path], out: Path | None, show_glossary: bool, mode: str) -> int:
    reports = [load_report(x) for x in paths]
    cmp = compare(reports)
    print_report(cmp, show_glossary=show_glossary, mode=mode)
    if out:
        payload = dict(cmp)
        payload["mode"] = mode
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser(
        description="host_cpu_bench 报告工具。请用子命令: report | compare | glossary"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("glossary", help="指标含义（初次使用）")

    pr = sub.add_parser("report", help="解读一份 JSON 报告，不打相对分")
    pr.add_argument("report", type=Path)
    pr.add_argument("--out", type=Path, help="write JSON dump")

    pc = sub.add_parser("compare", help="对比两份及以上 JSON 并打分")
    pc.add_argument("reports", nargs="+", type=Path)
    pc.add_argument("--out", type=Path, help="write compare JSON")

    args = p.parse_args()
    if args.cmd == "glossary":
        print_glossary()
        return 0
    if args.cmd == "report":
        return _run_files([args.report], args.out, False, "report")
    if len(args.reports) < 2:
        p.error("compare 至少需要两份 JSON，读一份请用: report FILE")
    return _run_files(args.reports, args.out, False, "compare")


if __name__ == "__main__":
    sys.exit(main())
