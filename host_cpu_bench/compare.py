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
import tarfile
from pathlib import Path


CPU_KINDS = {"cpu"}          # single-core host scenes
MT_KINDS = {"mt"}            # multi-core host scene (agent serving)
MIN_UTIL_FOR_CPU_SCORE = 0.2
MIN_UTIL_FOR_MT_SCORE = 1.0  # >1 core busy = real multi-core

# Only these scenes have deterministic integer/byte checksums. Python scenes
# with random inputs or floating reductions cannot use checksum as a gate.
CHECKSUM_GATED_SCENES = {
    "dataloader", "preprocess", "tokenize", "agent",
    "h2d", "d2h", "launch", "operator", "dispatch", "graph",
}

GLOSSARY = [
    {
        "name": "rate_mbs",
        "role": "score",
        "meaning": "完成速率：bytes_in / 墙钟秒数，单位 MB/s（1e6 字节）。",
        "how": "同场景、同 shape、同 iters 下越大越好；compare 的 points 主要按它计算。",
        "not": "不是 DRAM 峰值带宽，也不是 PCIe 带宽；不同场景的 bytes_in 含义不同。",
    },
    {
        "name": "seconds",
        "role": "score",
        "meaning": "场景函数完成固定 iters 的墙钟时间，包含场景内部 setup、同步和等待。",
        "how": "同工作量下越小越好；和 rate_mbs 互为倒数关系。",
        "not": "不要把不同 iters/shape 的 seconds 直接比较。",
    },
    {
        "name": "points",
        "role": "score",
        "meaning": "本轮对比里的相对分 = 100 × 本机 rate / 本轮该场景最高 rate。",
        "how": "100 = 本轮该场景最快；CPU 总分 = kind=cpu 且 cpu_util>=0.2 的几何平均；MT 总分 = kind=mt 且 cpu_util>=1.0 的几何平均。",
        "not": "换一组对比对象分数会变；device/codec/numpy/torch/graph 不汇总成 CPU/MT 总分。",
    },
    {
        "name": "bytes_in",
        "role": "score",
        "meaning": "计时窗口内声明的输入字节数（所有 iters 合计）。",
        "how": "rate_mbs = bytes_in / 1e6 / seconds；两边必须同工作量。",
        "not": "不同场景口径不同：h2d/d2h 是真实拷贝，preprocess 只算输入，agent 是名义权重读取。",
    },
    {
        "name": "units_s / unit_name",
        "role": "score",
        "meaning": "业务单位速率：batches/s、samples/s、tokens/s、copies/s、ops/s、graphs/s、launches/s。",
        "how": "和 rate_mbs 同源；看吞吐时更直观。",
        "not": "不要把 tokens/s、samples/s、graphs/s 混成一个数。",
    },
    {
        "name": "cpu_util",
        "role": "gate",
        "meaning": "进程 CPU 时间 / 墙钟。接近 1 表示一个核在干活；>1 表示多线程。",
        "how": "kind=cpu 要求 >=0.2 才进单核分；kind=mt 要求 >=1.0 才进多核分。",
        "not": "高占用只说明没在睡，不说明算得快；拷贝场景低占用是等 DMA，不是 CPU 弱。",
    },
    {
        "name": "ipc",
        "role": "explain",
        "meaning": "instructions / cycles，每个时钟周期完成多少条指令。",
        "how": "同场景、相近 ISA 下更高通常表示 stall 更少；跨 x86/ARM 只作解释，不进总分。",
        "not": "没有全局标准值；访存型负载 IPC 通常更低。",
    },
    {
        "name": "miss_rate",
        "role": "explain",
        "meaning": "cache-misses / cache-references。",
        "how": "同场景下更高说明更多访问落到外层缓存或 DRAM。",
        "not": "不同 CPU 缓存容量不同，不能跨机当绝对标准；PPU 上全 0 通常表示 PMU 未映射，不是没有 miss。",
    },
    {
        "name": "mhz",
        "role": "explain",
        "meaning": "实测频率 = cycles / CPU 时间 / 1e6，不是规格书主频。",
        "how": "成绩差且明显低于对方时，先检查降频、governor、绑核。",
        "not": "不要用规格 GHz 乘 IPC 当分数。",
    },
    {
        "name": "idle_check.busy_pct",
        "role": "gate",
        "meaning": "压测前 1 秒内绑定核上非 idle 时间占比。",
        "how": "默认阈值 5%；超过只告警，--fail-if-busy 才会退出 3。",
        "not": "空闲机 2–4% 也常见；1% 阈值过严。",
    },
    {
        "name": "pmu",
        "role": "explain",
        "meaning": "硬件计数是否采到：ok / multiplexed / unavailable。",
        "how": "unavailable 时仍可按 rate_mbs 打分，只是没有 IPC/miss/mhz。",
        "not": "multiplexed 表示计数器分时，IPC 精度下降。",
    },
    {
        "name": "kind",
        "role": "gate",
        "meaning": "场景类别：spec / cpu / mt / compute / codec / torch / graph / copy / operator。",
        "how": "kind=cpu 进单核总分；kind=mt 进多核总分；其余按场景单独对比。",
        "not": "不要把所有 kind 合成一个总分；codec/numpy/torch/graph 不能和 CPU 分混算。",
    },
    {
        "name": "step",
        "role": "gate",
        "meaning": "场景所在阶段：1 SPEC、2 dataloader、3 h2d/d2h、4 preprocess/pipeline、5 tokenize/agent、6 numpy/codec。",
        "how": "和 kind 一起看覆盖范围。",
        "not": "不要按 step 把不同 kind 合成一个总分。",
    },
    {
        "name": "spec_score",
        "role": "score",
        "meaning": "SPEC CPU 2017 套件分（如 SPECspeed2017_int_base）。",
        "how": "同 suite、同 size 下越大越好；kind=spec 单独对比，不进 CPU 总分。",
        "not": "train 不是 SPEC 官方发表分；正式发表用 ref。",
    },
    {
        "name": "checksum",
        "role": "gate",
        "meaning": "防止编译器把循环优化掉的校验和。",
        "how": "C 整数场景两边必须一致；Python 随机输入/浮点场景 checksum 通常不同，不能当硬门槛。",
        "not": "不是正确性测试；codec/numpy/torch/graph/pinned 的 checksum 随机，compare 判 null 不代表性能不可比。",
    },
    {
        "name": "method",
        "role": "gate",
        "meaning": "旧 launch/operator 实际下发的内容：add（真 Add）或 copy（D2D 拷贝替代）。",
        "how": "两边 method 相同才可打分；旧场景已从 CLI 移除，仍可能出现在历史 JSON。",
        "not": "copy 和 add 不是同一量纲。",
    },
    {
        "name": "host_mem",
        "role": "gate",
        "meaning": "H2D/D2H/operator/pinned 使用的主机内存：pinned 或 pageable。",
        "how": "两边必须同为 pinned 或同为 pageable。",
        "not": "pinned 申请失败退回 pageable 时，bandwidth 不能当 pinned 对比。",
    },
    {
        "name": "build.native",
        "role": "gate",
        "meaning": "二进制是否用 -march=native 编译。",
        "how": "kind=cpu/mt 对比时两边必须同开或同关。",
        "not": "一边 native、一边默认 -O3 时，比的是不同 ISA 代码。",
    },
    {
        "name": "device_check",
        "role": "gate",
        "meaning": "设备场景开跑前的空闲卡检查：backend、device_id、util/进程/显存。",
        "how": "h2d/d2h/pinned/pipeline 等设备场景需要空闲卡；失败退出 4。",
        "not": "显存够用不等于空闲；忙卡上的拷贝/下发会偏。",
    },
    {
        "name": "variant / op_name / size_bytes",
        "role": "gate",
        "meaning": "同一场景内的细分：codec 变体、op 名称、h2d/d2h/pinned 数据量、torch shape。",
        "how": "compare 会把不同 variant/op/size 分开配对；不要跨 size 或跨 op 比。",
        "not": "1K 和 512M、matmul 和 softmax 不能合并成一个平均分。",
    },
    {
        "name": "host_dispatch_us",
        "role": "explain",
        "meaning": "torch 每轮 N 次下发的轮内中位数，再对多轮取中位数；min/max/p95/mean 分别记录。原始单次冷样本在 host_dispatch_single_us。",
        "how": "包含 Python/torch dispatcher、参数检查、allocator/stream、后端 launch API；不含设备执行完成和 sync。",
        "not": "不是 kernel 时间；单次样本受冷启动影响，优先看这个平均值。",
    },
    {
        "name": "device_span_us",
        "role": "explain",
        "meaning": "torch 用 CUDA/NPU Event 测的单次设备事件跨度。",
        "how": "比 host_dispatch_us 更接近设备执行；可能包含流上的 host 下发间隙。",
        "not": "不是绝对纯 kernel 时间；要更纯用 torch.profiler。",
    },
    {
        "name": "sync_us",
        "role": "explain",
        "meaning": "torch 单次算子调用后 synchronize() 的等待时间。",
        "how": "小算子上 sync 往往占主导，说明瓶颈在调度/同步，不是 kernel。",
        "not": "不要把 sync_us 当设备执行时间。",
    },
    {
        "name": "e2e_us",
        "role": "explain",
        "meaning": "torch 单次 host_dispatch_us + sync_us。",
        "how": "看单算子端到端延迟；和 device_span_us 对比可判断 host/同步占比。",
        "not": "不含 H2D/D2H；完整往返看 pipeline。",
    },
    {
        "name": "host_dispatch_total_us / sync_total_us / e2e_total_us",
        "role": "explain",
        "meaning": "torch N 次循环的总下发、总同步等待、总墙钟。",
        "how": "host_dispatch_total_us/iters 是比单次采样更稳的每算子下发成本。",
        "not": "不同 iters 不能直接比总量。",
    },
    {
        "name": "stages",
        "role": "explain",
        "meaning": "pipeline 的 h2d / kernel / d2h 分阶段微秒数。",
        "how": "用来看完整往返中哪一段占比最大。",
        "not": "每段仍是 host 调用 + sync 的组合，不是纯 kernel/纯拷贝时间。",
    },
    {
        "name": "graph_mode",
        "role": "explain",
        "meaning": "graph-layers 实际使用的模式：npu-graph / cuda-graph / eager-fallback。",
        "how": "只有 npu-graph/cuda-graph 才能当图模式结果；eager-fallback 只能当 eager 参考。",
        "not": "空图或 fallback 不能当 graph 成绩。",
    },
    {
        "name": "mode / direction",
        "role": "explain",
        "meaning": "pinned 场景的动作：alloc / free / copy；copy 再分 h2d / d2h。",
        "how": "同一 mode/direction/size 才能对比。",
        "not": "不要把 alloc 和 copy、h2d 和 d2h 混在一起。",
    },
    {
        "name": "host_info",
        "role": "explain",
        "meaning": "CPU 型号、sockets/cores/threads、NUMA、L3、内存、DIMM 速率、governor、OS。",
        "how": "compare 会打印差异；硬件不同不直接改分，但解释速率差异时必须看。",
        "not": "host_info 是主机信息，不是设备 HBM 带宽。",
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


def compare(reports: list[dict], include_missing: bool = False) -> dict:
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
        checksums = []
        if scene in CHECKSUM_GATED_SCENES:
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
        labels = sorted({rep["label"] for rep in reports})
        present_labels = sorted({rep["label"] for rep, run in rows if run is not None})
        missing_labels = sorted(set(labels) - set(present_labels))
        if missing_labels:
            incompat.append("缺少场景: " + ", ".join(missing_labels))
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
            "present_labels": present_labels,
            "missing_labels": missing_labels,
            "cpus": [],
        }
        for rep, run in rows:
            if not run:
                if include_missing:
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
                "spec_threads": run.get("spec_threads"),
                "spec_omp_threads": run.get("spec_omp_threads"),
                "spec_progress": run.get("spec_progress"),
                "host_dispatch_us": run.get("host_dispatch_us"),
                "host_dispatch_min_us": run.get("host_dispatch_min_us"),
                "host_dispatch_max_us": run.get("host_dispatch_max_us"),
                "host_dispatch_samples_us": run.get("host_dispatch_samples_us"),
                "host_dispatch_p95_us": run.get("host_dispatch_p95_us"),
                "host_dispatch_mean_us": run.get("host_dispatch_mean_us"),
                "host_dispatch_single_us": run.get("host_dispatch_single_us"),
                "rate_mbs_min": run.get("rate_mbs_min"),
                "rate_mbs_max": run.get("rate_mbs_max"),
                "repeats": run.get("repeats"),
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
    seen_total_labels = set()
    for rep in reports:
        if rep["label"] in seen_total_labels:
            continue
        seen_total_labels.add(rep["label"])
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
        "scenes with different method/host_mem/build.native, or a deterministic checksum mismatch, get points=null; "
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


def print_report(cmp: dict, show_glossary: bool, mode: str, show_missing: bool = False) -> None:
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
        if show_missing and sc.get("missing_labels"):
            print("  missing: " + ", ".join(sc["missing_labels"]))
        for cpu in sc["cpus"]:
            if cpu.get("missing"):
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
            detail = []
            us = cpu.get("units_s")
            if sc.get("scene") == "graph":
                it = w.get("iters") or 0
                sec = cpu.get("seconds") or 0
                if it:
                    detail.append(f"us/graph={float(sec) * 1e6 / float(it):.2f}")
            if sc.get("kind") in ("launch", "operator") and us:
                detail.append(f"us/unit={1e6 / float(us):.2f}")
            if sc.get("kind") == "torch" and cpu.get("host_dispatch_us") is not None:
                detail.append(
                    "steps(us): dispatch="
                    f"{cpu.get('host_dispatch_us')} "
                    f"(min={cpu.get('host_dispatch_min_us')} max={cpu.get('host_dispatch_max_us')} "
                    f"mean={cpu.get('host_dispatch_mean_us')} p95={cpu.get('host_dispatch_p95_us')})"
                    f" device_span={cpu.get('device_span_us')} sync={cpu.get('sync_us')} "
                    f"e2e={cpu.get('e2e_us')} repeats={cpu.get('repeats')}"
                )
            if cpu.get("stages"):
                st = " ".join(
                    f"{s.get('name')}={float(s.get('us') or 0):.2f}us"
                    for s in cpu["stages"]
                )
                detail.append(f"stages: {st}")
            if sc.get("kind") == "graph" and cpu.get("graph_mode"):
                detail.append(f"graph_mode={cpu.get('graph_mode')}")
            if sc.get("scene") == "pinned" and cpu.get("mode"):
                detail.append(f"mode={cpu.get('mode')} direction={cpu.get('direction') or '-'}")

            ipc_v = ex.get("ipc")
            if ipc_v is not None and float(ipc_v or 0) > 0:
                detail.append(f"ipc={ipc_v}")
            miss_v = ex.get("miss_rate")
            pmu_v = ex.get("pmu")
            if miss_v is not None and (float(miss_v or 0) > 0 or (pmu_v and pmu_v != "unavailable")):
                detail.append(f"miss_rate={miss_v}")
            mhz_v = ex.get("mhz")
            if mhz_v is not None and float(mhz_v or 0) > 0:
                detail.append(f"mhz={mhz_v}")
            util_v = ex.get("cpu_util")
            if util_v is not None and float(util_v or 0) > 0:
                detail.append(f"cpu_util={util_v}")
            if pmu_v and pmu_v != "unavailable":
                detail.append(f"pmu={pmu_v}")
            if cpu.get("note"):
                detail.append(cpu["note"])

            if sc.get("kind") == "spec":
                spec_s = cpu.get("spec_score")
                spec_tag = "" if cpu.get("spec_reportable") else " reportable=False(train)"
                threads = cpu.get("spec_omp_threads") or cpu.get("spec_threads")
                th_tag = f" threads={threads}" if threads else ""
                base = (
                    f"  {cpu['label']}: points={cpu['points']}  spec_score={spec_s} "
                    f"seconds={cpu['seconds']}{th_tag}{spec_tag}"
                ) if mode == "compare" else (
                    f"  {cpu['label']}: spec_score={spec_s} seconds={cpu['seconds']}{th_tag}{spec_tag}"
                )
            elif mode == "compare":
                base = (
                    f"  {cpu['label']}: points={cpu['points']}  "
                    f"rate_mbs={cpu['rate_mbs']} seconds={cpu['seconds']}{tag}"
                )
            else:
                base = f"  {cpu['label']}: rate_mbs={cpu['rate_mbs']} seconds={cpu['seconds']}{tag}"
            if detail:
                base += "  " + "  ".join(detail)
            print(base)
        seen_comments = set()
        for line in sc.get("comments") or []:
            if line in seen_comments:
                continue
            seen_comments.add(line)
            print(f"  点评: {line}")
        print()


def expand_report_paths(paths: list[Path]) -> list[Path]:
    """Expand directories to their *.json files, preserving order and deduping."""
    out: list[Path] = []
    seen = set()
    for p in paths:
        candidates = sorted(p.glob("*.json")) if p.is_dir() else [p]
        for f in candidates:
            key = str(f.resolve())
            if key in seen:
                continue
            seen.add(key)
            out.append(f)
    return out



def _tar_add(tar: tarfile.TarFile, path: Path, arcname: str, seen: set[str]) -> None:
    try:
        key = str(path.resolve())
    except OSError:
        return
    if key in seen or not path.is_file():
        return
    seen.add(key)
    tar.add(str(path), arcname=arcname)


def pack_report(inputs: list[Path], out: Path) -> Path | None:
    """Bundle report input(s) into a tar.gz.

    A directory is archived as-is. A single scene JSON is archived with the
    SPEC result/config/flag/log files referenced by that JSON (when present),
    so a SPEC report stays self-contained.
    """
    seen: set[str] = set()
    with tarfile.open(out, "w:gz") as tar:
        for p in inputs:
            if p.is_dir():
                base = p.name
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        _tar_add(tar, f, str(Path(base) / f.relative_to(p)), seen)
                continue
            if not p.is_file():
                continue
            _tar_add(tar, p, p.name, seen)
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            runs = data.get("runs") or []
            if not any(r.get("scene") == "speccpu" for r in runs):
                continue
            root_s = (data.get("spec_check") or {}).get("root") or ""
            root = Path(root_s) if root_s else Path()
            for r in runs:
                if r.get("scene") != "speccpu":
                    continue
                txt = r.get("spec_result") or ""
                if txt:
                    txtp = Path(txt)
                    _tar_add(tar, txtp, f"spec/result/{txtp.name}", seen)
                    for suffix in (".rsf", ".csv"):
                        q = txtp.with_suffix(suffix)
                        _tar_add(tar, q, f"spec/result/{q.name}", seen)
                log = r.get("spec_runcpu_log") or ""
                if log:
                    lp = Path(log)
                    _tar_add(tar, lp, f"spec/log/{lp.name}", seen)
                cfg = r.get("spec_config") or ""
                if cfg:
                    cp = Path(cfg)
                    if not cp.is_absolute():
                        cp = root / "config" / cp
                    _tar_add(tar, cp, f"spec/config/{cp.name}", seen)
                for flag in r.get("spec_flags") or []:
                    fp = Path(str(flag).replace("$[top]", str(root)))
                    if not fp.is_absolute():
                        fp = root / "config" / fp
                    _tar_add(tar, fp, f"spec/config/{fp.name}", seen)
    return out

def _run_files(paths: list[Path], out: Path | None, show_glossary: bool, mode: str,
               show_missing: bool = False) -> int:
    paths = expand_report_paths(paths)
    if not paths:
        print("no JSON reports found", file=sys.stderr)
        return 2
    reports = [load_report(x) for x in paths]
    cmp = compare(reports, include_missing=show_missing)
    print_report(cmp, show_glossary=show_glossary, mode=mode, show_missing=show_missing)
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

    pr = sub.add_parser("report", help="解读一份或多份 JSON；也可直接给目录")
    pr.add_argument("report", nargs="+", type=Path, help="JSON 文件或包含 *.json 的目录")
    pr.add_argument("--out", type=Path, help="write JSON dump")
    pr.add_argument("--show-missing", action="store_true", help="显示某机器缺失的场景（默认隐藏）")
    pr.add_argument("--pack", nargs="?", const="", default=None, metavar="TAR",
                    help="把报告输入打包成 tar.gz；SPEC JSON 会连同其 result/config/flags/log 一起打包")

    pc = sub.add_parser("compare", help="对比两份及以上 JSON；也可直接给目录")
    pc.add_argument("reports", nargs="+", type=Path, help="JSON 文件或包含 *.json 的目录")
    pc.add_argument("--out", type=Path, help="write compare JSON")
    pc.add_argument("--show-missing", action="store_true", help="显示某机器缺失的场景（默认隐藏）")

    args = p.parse_args()
    if args.cmd == "glossary":
        print_glossary()
        return 0
    if args.cmd == "report":
        rc = _run_files(args.report, args.out, False, "report", args.show_missing)
        if args.pack is not None:
            if args.pack:
                pack_path = Path(args.pack)
            elif len(args.report) == 1:
                p0 = args.report[0]
                pack_path = Path((p0.name if p0.is_dir() else p0.stem) + "-report.tar.gz")
            else:
                pack_path = Path("report-bundle.tar.gz")
            pack_report(args.report, pack_path)
            print(f"packed {pack_path}")
        return rc
    if len(expand_report_paths(args.reports)) < 2:
        p.error("compare 至少需要两份 JSON；读一份请用: report FILE|DIR")
    return _run_files(args.reports, args.out, False, "compare", args.show_missing)


if __name__ == "__main__":
    sys.exit(main())
