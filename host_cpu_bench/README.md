# Host CPU bench

用于对比 x86 / ARM 服务器在推理/训练中 Host 侧路径的性能，不把 IPC×频率或设备 GEMM 当作总分。

当前版本为 v2：

- `speccpu` 保持独立；
- 新场景统一由 `./run.sh all-v2` 一键执行；
- **旧 `launch` / `graph` / `operator` / `dispatch` 已从 CLI 和 C registry 移除**；
- `h2d` / `d2h` 只保留多 size 包装器：必须用 `--sizes`；
- 完整旧场景说明仅作历史参考，实际请以 `./run.sh list` 和 `./run.sh --help` 为准。

每个场景的完整设计说明见 [SCENES.md](SCENES.md)。

| 类别 | 场景 | kind | 说明 |
|---|---|---|---|
| SPEC | `speccpu` | `spec` | 单独运行，不进 all-v2 |
| CPU | `dataloader` | `cpu` | 内存态 decode + pad/collate |
| CPU | `preprocess` | `cpu` | NHWC fp32 → NCHW fp16 |
| CPU | `tokenize` | `cpu` | BPE encode |
| CPU | `agent` | `mt` | 多核 serving 微观模型 |
| CPU | `numpy-compute` | `compute` | matmul / elementwise / reduction |
| CPU | `codec` | `codec` | base64 / gzip / zstd / tar.gz / video |
| 设备 | `h2d` / `d2h` | `copy` | 多 size，必须 `--sizes` |
| 设备 | `pinned` | `copy` | alloc / free / h2d / d2h |
| 设备 | `pipeline` | `operator` | top20 每个算子的 H2D → kernel → D2H 完整往返 |
| 设备 | `torch-ops` | `torch` | top20 设备内算子，带 dispatch/device/sync 分步；每算子 6 个 shape |
| CPU | `small-ops` | `torch` | top20 小 shape CPU 延迟，强制 CPU、单线程；每算子 6 个 shape |
| 图 | `graph-layers` | `graph` | transformer / cnn / mlp / attention |

## PPU 运行前环境

PPU 的 torch 是 CUDA 兼容构建，`torch.cuda.is_available()` 必须为 `True`；不要使用 `torch.device("ppu")` 或 `torch.privateuseone`。

```bash
source /path/to/ppu/set_env.sh     # 路径以实际 PPU/HGGC 安装为准
export CUDA_VISIBLE_DEVICES=7      # 物理卡号
python3 - <<'PY'
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())
PY
```

必须看到：

```text
... True 1
```
（device_count 可以大于 1）

如果看到 `No module named 'torch.privateuseone'`，说明 PPU 环境没有生效，或 `CUDA_VISIBLE_DEVICES` 在 import torch 前没有设置。

## 1. 常用命令

```bash
# ARM：CPU 16-30（15 个逻辑核），NPU7，20 iters
./run.sh all-v2 --backend ascend --device 7 \
  --cpu-range 16-30 --agent-range 16-30 --link-range 0-3 \
  --iters 20 --outdir bench-arm

# PPU：物理 PPU2 映射为逻辑 0，CPU 64-79，20 iters
CUDA_VISIBLE_DEVICES=2 ./run.sh all-v2 --backend ppu --device 0 \
  --cpu-range 64-79 --agent-range 64-79 --link-range 64-67 \
  --iters 20 --outdir bench-ppu

# torch 单场景：带 dispatch/device/sync 分步
./run.sh run --scene torch-ops --backend npu --device 7 \
  --ops add,matmul --iters 3 --cpu-range 16 --out torch-steps.json

# 小 shape CPU 场景：ARM/x86 都可以跑，不需要 NPU/PPU
./run.sh run --scene small-ops --backend cpu \
  --cpu-range 16 --iters 50 --repeats 3 --out small-ops.json

# 完整往返：top20 每个算子的 H2D/kernel/D2H 分阶段
./run.sh run --scene pipeline --backend npu --device 7 \
  --ops add,matmul,softmax --cpu-range 16-30 --out pipeline.json

# 多 size 拷贝：必须给 --sizes
./run.sh run --scene h2d --backend ascend --device 7 \
  --sizes 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M --cpu-range 0-3 --out h2d-sizes.json

./run.sh report bench-arm --pack bench-arm-report.tar.gz
./run.sh report ../../w24-spec.json --pack w24-spec-pack.tar.gz
./run.sh compare bench-arm bench-ppu
./run.sh compare --show-missing bench-arm bench-ppu   # 需要看缺失场景时
./run.sh glossary
```

## 2. 字段说明

### 通用字段

| 字段 | 含义 | 怎么用 |
|---|---|---|
| `rate_mbs` | `bytes_in / seconds / 1e6`，完成速率 MB/s | 同场景同 shape 下越大越好；points 主要按它算 |
| `seconds` | 完成固定 iters 的墙钟，含场景内部 setup/sync | 同工作量下越小越好 |
| `units_s` / `unit_name` | 业务单位速率：batches/s、samples/s、tokens/s、copies/s、ops/s、graphs/s | 看吞吐更直观；不同单位不能混 |
| `bytes_in` | 计时窗口内声明的输入字节数（所有 iters 合计） | 不同场景口径不同，不是 DRAM 峰值 |
| `checksum` | 防止循环被优化掉的校验和 | C 整数场景两边必须一致；Python 随机场景通常不同 |
| `cpu_util` | 进程 CPU 时间 / 墙钟 | `kind=cpu` 需 >=0.2；`kind=mt` 需 >=1.0 才进总分 |
| `ipc` | instructions / cycles | 解释项，跨 x86/ARM 不进总分 |
| `miss_rate` | cache-misses / cache-references | 解释项；PPU 全 0 通常是 PMU 未映射 |
| `mhz` | 实测频率 | 解释项；成绩差先看降频/governor |
| `points` | 100 × 本机 rate / 本轮最高 rate | 100=本轮最快；换对象会变 |
| `host_info` | CPU/内存/DIMM/NUMA/OS/governor | 跨机对比先看硬件差异 |
| `build.native` | 是否 `-march=native` | CPU 对比两边必须同开同关 |
| `device_check` | 设备场景空闲检查 | 无空闲卡退出 4 |
| `idle_check.busy_pct` | 压测前绑定核非 idle 占比 | 默认 5% 只告警 |
| `pmu` | 硬件计数状态 | unavailable 时仍可按 rate 打分 |

### 场景专有字段

| 字段 | 适用场景 | 含义 |
|---|---|---|
| `variant` | codec/numpy/torch/graph/pinned/h2d | 同一场景内的细分：codec 变体、op、size、block |
| `op_name` | numpy/torch/pipeline | 算子名 |
| `size_bytes` | h2d/d2h/pinned/torch | 单次数据量 |
| `host_mem` | h2d/d2h/pinned/pipeline | pinned 或 pageable |
| `direction` | h2d/d2h/pinned | h2d 或 d2h |
| `mode` | pinned | alloc / free / copy |
| `stages` | pipeline | 每个 top20 算子的 `h2d` / `kernel` / `d2h` us |
| `graph_mode` | graph-layers | npu-graph / cuda-graph / eager-fallback |
| `host_dispatch_us` | torch-ops / small-ops | 每轮 N 次下发的轮内中位数，再多轮取中位数；min/max/mean/p95 见对应字段 |
| `measure_mode` / `cpu_mode` | small-ops | `cpu_sync` / true；small-ops 的 host_dispatch_us 包含 CPU 执行 |
| `op_us` | small-ops | 同 host_dispatch_us，CPU 小 shape 延迟别名 |
| `device_span_us` | torch-ops | 单次设备 event 跨度，接近 kernel 执行 |
| `sync_us` | torch-ops | 单次 synchronize 等待 |
| `e2e_us` | torch-ops | `host_dispatch_us + sync_us` |
| `host_dispatch_total_us` | torch-ops | 多轮每轮 N 次下发总时间的中位数 |
| `host_dispatch_single_us` | torch-ops | 原始单次 host 下发冷样本 |
| `host_dispatch_samples_us` | torch-ops | 每轮的轮内中位数（长度=repeats） |
| `host_dispatch_round_mean_us` / `p95` | torch-ops | 每轮的均值和 p95 |
| `repeats` | torch-ops | 独立测量轮数；默认 3 |
| `device_loop_span_us` | torch-ops | N 次循环设备 event 跨度 |
| `sync_total_us` | torch-ops | N 次循环后的同步等待 |
| `e2e_total_us` | torch-ops | N 次循环总墙钟 |
| `spec_score` | speccpu | SPEC 套件分；只有 ref 有可比值，train 的 ratio 为 `--` |

### 计分规则

- **单核 CPU 总分**：`kind=cpu` 且 `cpu_util>=0.2` 的几何平均（dataloader/preprocess/tokenize）。
- **多核 CPU 总分**：`kind=mt` 且 `cpu_util>=1.0` 的几何平均（agent）。
- **设备/编码/计算/图场景**：各自按场景对比，不汇总成 CPU/MT 总分。
- `method`、`host_mem`、`build.native`、`checksum` 不同会 `points=null`。
- Python 随机场景（codec/numpy/torch/graph/pinned/pipeline）checksum 通常不同，不能把它当“性能不可比”；要按 rate/seconds 手工看。

## 3. 命令参数说明

完整参数解释和示例见 `./run.sh --help`。最常影响的参数：

| 参数 | 影响 |
|---|---|
| `--backend` | C 设备场景用 ascend/ppu/cuda；torch 场景 ARM 用 npu，PPU 用 ppu（自动映射 cuda） |
| `--device N` | 逻辑设备号；PPU 用 `CUDA_VISIBLE_DEVICES=物理号` 时这里写 0 |
| `--cpu-range A-B` | 新 CPU 场景的 CPU 闭区间；agent 的 worker 数=区间大小 |
| `--agent-range A-B` | agent worker 范围；通常和 cpu-range 相同 |
| `--link-range A-B` | h2d/d2h 包装器的 CPU 范围 |
| `--iters N` | 计时内循环轮数；越大越稳越久 |
| `--warmup N` | 计时前预热，不计入 seconds |
| `--sizes LIST` | h2d/d2h/pinned 数据量；不同 size 分开记 |
| `--codec` / `--size` | codec 类型和数据量 |
| `--ops` / `--matrix` / `--elements` | numpy/torch 算子和规模 |
| `--op` / `--size` | pipeline 算子与数据量 |
| `--graph-block` / `--batch-size` / `--seq-len` / `--dim` / `--heads` | graph-layers 形状 |
| `--mode` / `--host-mem` | pinned 动作与内存类型 |
| `--native` | C 场景 `-march=native`；CPU 对比必须同开同关 |
| `--repeats N` | torch-ops/small-ops 测量轮数，默认 3；轮内中位数+轮间中位数 |
| `--quick` | all-v2 冒烟：C iters=2、codec 16M、link 到 32M、graph 只跑 mlp、small-ops 10 iters |
| `--skip-pinned-pipeline` | all-v2 跳过 pinned、pinned-pageable、pipeline |
`--native` 要么两边都开，要么都不开。  
插卡场景还要相同：`method`（真 Add / D2D 拷贝）、`host_mem`（pinned / pageable）、设备型号与驱动/SDK 版本。

---

## 1. 子命令

| 子命令 | 做什么 |
|---|---|
| `run` | 编译、绑核、闲核检查、压测，可选把 JSON 落到 `--out` |
| `torch` | 真实 torch eager 小算子/拷贝开销（框架开销，`launch`/`operator` 的参照），需 torch 已安装 |
| `report` | 读 **一份** JSON：打印绝对值 + 指标含义 + 点评，**不打相对分** |
| `compare` | 两份及以上 JSON：每场景 0–100 分 + 总分 + 点评 |
| `glossary` | 只打印指标含义 |
| `list` | 列出场景名、`kind`、一句话说明 |
| `help` | 短帮助 |

### `run` 常用参数

| 参数 | 默认 | 含义 |
|---|---|---|
| `--scene NAME` | 必填 | 场景名，或 `all`（步骤 2–5：dataloader / h2d / d2h / preprocess / launch / operator / dispatch / tokenize / agent。`speccpu` 暂不纳入，需单独 `--scene speccpu`） |
| `--spec-size` | `train` | SPEC 工作量：`test` / `train` / `ref`。`test` 只验证能跑、不给分；`train` 只用于 build/FDO 验证，SPEC 结果表里 ratio 是 `--`，不能当性能分；`ref` 才是可比的 SPEC 分（耗时数小时） |
| `--spec-suite` | `intspeed` | `intspeed`（整数速度，10 benchmark，1 copy）/ `fpspeed`（浮点速度，10 benchmark，1 copy）/ `intrate`（整数吞吐，10 benchmark，多 copies）/ `fprate`（浮点吞吐，13 benchmark，多 copies） |
| `--spec-root` | 自动 | 已安装的 SPEC 工作目录（含 `bin/runcpu` 和 `shrc`）。也可用环境变量 `SPEC_CPU2017_ROOT` / `SPEC`。没找到时跳过；显式给错则退出 2 |
| `--spec-iters` | `3` | runcpu 迭代次数；SPEC 需要 ≥3 次才算出比值 |
| `--spec-threads` | 配置默认 | OpenMP 线程数；显式传 `--threads=N`，JSON 记录 `spec_threads` 和实际 `spec_omp_threads` |
| `--spec-copies` | `1` | 仅 `*rate` 套件使用的 copies 数；`*speed` 会忽略 |
| `--spec-timeout` | 按 size | runcpu 超时秒数：`test` 1800 / `train` 7200 / `ref` 21600；也可用 `SPEC_TIMEOUT` |
| `--spec-no-build` | 关 | 给 runcpu 加 `--nobuild`，复用已编译 binary、跳过编译；`train`/`test` 可用；`ref` 是 reportable run，`nobuild` 会被 SPEC 记成 build error，不能这么跑 |
| `--cpu N` | `0` | 绑定逻辑 CPU；`-1` 不绑。请绑空闲物理核，避开 SMT 兄弟核上的其它进程。**`agent` 场景里 `--cpu` 是 worker 线程的起始核，`run.sh` 会绑 `cpu..cpu+n-1` 整个区间** |
| `--iters N` | `20` | **一次计时里内核循环轮数**，不是整次压测重复几遍。加大只会拉长这一次测量 |
| `--warmup N` | `1` | 计时前先跑 N 轮，不计入 JSON |
| `--n --c --h --w` | `8 64 128 128` | 工作量。预处理是 NHWC 形状；其它场景有各自解释，见下表。对比时必须一致 |
| `--backend` | `cpu` | CPU 场景忽略设备。插卡场景把 `cpu`/`auto` 当成自动选 CUDA、Ascend、PPU；也可显式 `cuda` / `gpu` / `ascend` / `npu` / `ppu`。**XPU 暂时停用**：`auto`/`gpu` 不再探测 `xpu-smi`，`--backend xpu` 直接报错；设 `HOST_CPU_BENCH_ENABLE_XPU=1` 可恢复（恢复后 `cuda`/`gpu` 会同时看 `nvidia-smi` 和 `xpu-smi`） |
| `--device N` | `-1` | 只用这一张卡，但仍必须空闲。默认挑第一张空闲卡 |
| `--out FILE` | 无 | 落盘 JSON，给 `report` / `compare` 用 |
| `--label NAME` | 主机名 | JSON 里的显示名，例如 `w24` / `xeon` |
| `--native` | 关 | 重编时加 `-march=native`，并把该事实写进 JSON 的 `build.native`。打开后比的是本机 ISA，不再是同一份标量代码 |
| `--allow-copy-fallback` | 关 | 没有真 Add kernel 时，允许 `launch`/`operator` 用异步 D2D 拷贝代替。JSON 记 `method=copy`，`compare` 不会把它和 `method=add` 混着打分 |
| `--busy-pct N` | `5` | 开跑前对绑定核采样约 1 秒，占用超过 N% 就告警 |
| `--fail-if-busy` | 关 | 闲核检查超限则退出码 3，不跑压测 |

一次 `run` 只产出 **一条**（或 `all` 时每个场景一条）成绩。要看抖动，把整条 `run` 再执行 3–5 次。

---

## 2. 场景

`kind=cpu`：不占卡，同一份 C 在 x86/ARM 上比。  
`kind=mt`：多核场景（agent），同样不占卡、跨 x86/ARM 比。  
`kind=copy` / `launch` / `operator`：必须有空闲卡。  
形状参数对每个场景含义不同，CLI 仍用 `--n --c --h --w`，默认 `8 64 128 128`。

已删除：`tokenizer_init`（冷启动，不在主集）；旧 `pipeline`（把 preprocess/H2D/launch/D2H 串行拼一遍，不代表真实算子）。  
旧行为（XPU/PPU 的 `launch`/`operator` 默认用 D2D 拷贝顶替 Add）也已取消：默认不产出不同量纲的数，需要旧口径请显式 `--allow-copy-fallback`，或看 `dispatch`。

### 2.1 `speccpu`（step=1，kind=spec）

**测什么：** SPEC CPU 2017 硬件基线。默认 `intspeed`（整数速度，单 copy；可用 OpenMP threads）。不与 Host 路径的 `rate_mbs` 合成总分。

**怎么测：** **只跑环境上已装好的 SPEC**，不安装、不用 ISO。你提供一个工作目录（含 `bin/runcpu` 和 `shrc`），脚本 `source shrc` 后直接 `runcpu`：

```bash
# 有工作目录就显式给（skill 会先问你工作目录）
./run.sh run --scene speccpu --spec-root /home/s30027115/cpu2017 --label w24 --out w24-spec.json
# 或用环境变量
export SPEC_CPU2017_ROOT=/home/s30027115/cpu2017
./run.sh run --scene speccpu --label w24 --out w24-spec.json
```

查找顺序：`--spec-root` → `SPEC_CPU2017_ROOT` / `SPEC` 环境变量 → `PATH` 上的 `runcpu` → 几个默认目录。都没有就 **skip，退出码 5**（`--allow-skip` 时退出 0）。显式给的 `--spec-root` 无效会直接报错退出 2，不会静默换成别的树。

先确认 SPEC 树存在，再做**编译依赖预检**：按套件+架构检查 `gcc`/`g++`/`gfortran`/`nasm`（`nasm` 仅在 x86_64 的 int 套件查）。缺依赖默认**退出码 6、不跑 runcpu**；`--allow-skip`（`--scene all` 会用）时记为 skip、退出 0。

执行等价于 `cd $SPEC && source ./shrc && runcpu --config=host_cpu_bench.cfg --action=run --tune=base --size=<size> --iterations=<iters> [--copies=N（仅 *rate）] <suite>`；脚本会从 `config/` 里的 `Example-gcc-linux-<arch>.cfg` 生成一份 `host_cpu_bench.cfg`（`reportable=1`、`ignore_errors=0`、`mean_anyway=0`，并给 `EXTRA_COPTIMIZE` 加 `-fcommon`）。

SPEC 只有 `ref` 是有效性能分：`test` 只验证能跑；`train` 是 FDO/build 验证，SPEC 对 train 的 ratio 输出为 `--`，不能当分数。要对比请用 `--spec-size ref`（整套 intspeed 往往数小时，默认超时 6h，可用 `--spec-timeout` 或 `SPEC_TIMEOUT` 调整）。

`--spec-timeout` 是**整次 `runcpu`** 的墙钟（含编译，除非 `--spec-no-build`），不是单 benchmark。超时仍会写 JSON，但 `skipped=1`、`spec_score=null`；报告会带 `spec_progress`（最后 phase/benchmark/iteration、started/completed，以及分阶段 `train=11/11 refspeed=11/19`）、`runcpu_seconds`、`spec_runcpu_rc`、`spec_cmd` 和 `spec_runcpu_log`，用于判断卡在哪一步。超时的分数不可用，`compare` 会忽略该 run；`--allow-skip` 只改退出码，不会把超时变成有效成绩。`train` 的 7200s 对 10 个 benchmark × 3 次迭代 + 编译可能偏紧，建议显式放宽或先 build 后加 `--spec-no-build`。

**只接受本次 runcpu 新生成的结果文件**：文件名必须匹配 `CPU2017.*.<suite>.<size>.txt` 且在本次运行后创建/更新；跑失败/超时不会回退到上一次的旧结果。一个 run 必须包含该套件全部 10 个 benchmark 且 ratio 全部有效，否则记为 skip，不给分。

**报什么：** `spec_score`（如 `SPECspeed2017_int_base`；没有 metric 时用各子项 ratio 的几何平均，metric 记 `geo_mean_ratio`）、各子项 `benchmarks[]`。`seconds` 是各 benchmark 运行时间之和（不含编译），`runcpu_seconds` 是整个 runcpu 墙钟（含编译），排查冷启动看后者。`kind=spec` 不进 CPU 几何平均。

**形状：** `--n --c --h --w` 对 SPEC 无意义。多核吞吐改 `--spec-suite intrate --spec-copies N`。

| suite | 类型 | 指标 | 并发 |
|---|---|---|---|
| `intspeed` | 整数速度 | `SPECspeed2017_int_base` | 1 copy，可用 threads |
| `fpspeed` | 浮点速度 | `SPECspeed2017_fp_base` | 1 copy，可用 threads |
| `intrate` | 整数吞吐 | `SPECrate2017_int_base` | 多 copies |
| `fprate` | 浮点吞吐 | `SPECrate2017_fp_base` | 多 copies |

- `speed`：1 copy，多核靠 `--spec-threads`；
- `rate`：多核靠 `--spec-copies`，每个 copy 通常是单线程；`--spec-copies` 默认 1，所以默认不是吞吐测试；
- `--spec-threads` 对 rate 是“每个 copy 的 OpenMP 线程数”，通常保持 1，避免和 copies 混淆。

### 2.2 `dataloader`（step=2，kind=cpu）

**测什么：** DataLoader **worker 在 CPU 上、且数据已在内存** 的那一段：解析 length-prefixed + varint 记录 → 变长 decode → pad 成 batch 的 `input_ids` + `attention_mask`。不读磁盘、不访问设备。

**怎么测：** 内存里预置 `n*c` 条变长样本（默认 8×64=512），`max_seq=h*w`（默认 16384）。每轮取 `n` 条做 decode+collate，共 `--iters` 轮。

**报什么：** `rate_mbs`（packed 输入字节 / 墙钟）、`units_s`（batches/s）。

**为什么容易 HostBound：** 训练里 GPU/NPU 等下一批是最常见的 Host 空转。真因可能是盘、解码、tokenize、collate、或多进程把 batch 拷回主进程。这里 **故意去掉磁盘**，只留下反序列化 + pad，用来比 CPU；若要测 SSD，不要用这个场景冒充。`cpu_util` 应接近 1，否则说明串了等待。

**形状：** `n` batch；`c` 样本池倍数；`max_seq=h*w`。

### 2.3 `h2d`（step=3，kind=copy）

**测什么：** Host→Device 真实拷贝。CUDA 走 `cudaMemcpy`，昇腾走 `aclrtMemcpy`，PPU 走 `hggcMemcpy`（XPU 暂停）。优先 pinned host 内存；申请不到再退回普通 `malloc`（接近 pin 池不够时的路径），JSON 用 `host_mem` 标出实际用的是 pinned 还是 pageable。PPU 已确认 `hggcMallocHost`/`hggcFreeHost`，可以 pinned。

**怎么测：** 默认一块 `n×c×h×w` fp32（约 33.5 MB）拷 `--iters` 次，每次同步。`nvidia-smi` / `npu-smi` / `ppu-smi` 找不到空闲卡则 **退出 4，不拷**。

**报什么：** `rate_mbs`（PCIe/DMA 吞吐）、`units_s`（copies/s）、`host_mem`（pinned/pageable，跨机必须一致）。`cpu_util` 往往会低于 1，这是在等拷贝引擎，不要当 CPU 算力。

**为什么容易 HostBound：** 训练/推理喂数走 PCIe。pageable 会先打进 pinned 再 DMA；小块吃启动延迟，大块吃总线。卡上已有推理时总线被分走，所以本工具要求空闲卡。

**形状：** 与 preprocess 相同，按 fp32 字节计。

### 2.4 `d2h`（step=3，kind=copy）

**测什么：** Device→Host 真实拷贝，同样必须空闲卡。先 seed 一次 H2D，再循环 D2H。

**报什么：** 同 `h2d`。

**为什么容易 HostBound：** 推理逐 token 回传 logits/id、训练频繁 `.item()` / 打日志 / 存 ckpt，都会把设备等在 D2H 上。默认测的是大块带宽；逐 token 那种小块延迟，把 `--n --c --h --w` 改小即可。

### 2.5 `preprocess`（step=4，kind=cpu）

**测什么：** Host 侧上卡前处理——`NHWC fp32` → `NCHW fp16`（标量 layout + 窄类型，不开 `-ffast-math`）。

**怎么测：** 生成一块 `n×h×w×c` 的 fp32，循环 `--iters` 次转换。默认约 33.5 MB 输入 × 20 轮。

**报什么：** `rate_mbs`（输入字节 / 墙钟）、`units_s`（samples/s）。checksum 必须两边一致。

**为什么容易 HostBound：** 视觉/多模态上卡前改布局、降精度。访存跨步大，和单核 SPEC 不是一回事。

**形状：** `n` batch，`c` 通道，`h` `w` 空间。

### 2.6 `launch`（step=4，kind=launch）

**测什么：** 同一颗「极小 Add」的下发时延（8 个 float），**必须是真 Add**。CUDA：内嵌 PTX 逐元素 `a+b`，1 次 `cuLaunchKernel`；昇腾：prepare 里调用一次 `aclnnAddGetWorkspaceSize` 并缓存 executor/workspace，同时 `aclSetAclOpExecutorRepeatable` 允许复用，计时内只调 `aclnnAdd`（1 次 host 调用）；PPU：默认没有 in-tree Add kernel，需要外挂 provider（`HOST_CPU_BENCH_ADD_LIB`）或显式 `--allow-copy-fallback`（`method=copy`，不可与 `add` 互比）。XPU 暂停。见 §2.12。

**怎么测：** 每个 `--iters` 内下发 64 次再 sync。默认 20×64=1280 次。看 **每次 launch 的墙钟**（`1e6/units_s` 微秒），不要和 GEMM 算力、也不要和 `rate_mbs` 总分混。下发和 sync 走同一个 stream；三个后端计时内都只做 1 次 host 下发。

**报什么：** `method`（`add`/`copy`，跨机必看）、`units_s`（launches/s）、每次 `us`。`bytes_in` 按实际读写的数组数计（add 3 路、copy 2 路），只作量纲参考。

**为什么容易 HostBound：** eager 下每个算子都是 Host 调 runtime。卡上已有推理时，测到的是排队而不是下发，所以无空闲卡直接拒绝。首次图编译是另一件事，已被放到 warmup。

**CANN 报 561103/561108 时：** 这是 opp/kernel 包布局问题（缺 `kernel/config/ascend910b/add.json`、`static_kernel/.../binary_info_config.json`），不是 aclnn 调用写错。先确认 `ASCEND_OPP_PATH` 指向完整的 `opp`，且 `opp_kernel` 与它同级；CANN 8.2.RC1/910B3 已实测 `aclSetAclOpExecutorRepeatable` + 缓存 executor 可用。

### 2.7 `operator`（step=4，kind=operator）

**测什么：** 完整执行一颗 Add：两块输入 H2D → 设备侧逐元素 Add → 结果 D2H。测的是「一次算子」的 Host+设备往返，**不是**把 dataloader/preprocess/H2D/launch 串行拼接。CUDA 为 PTX Add；昇腾为 `aclnnAdd`；PPU 同 `launch`：默认跳过，除非挂 provider 或显式 `--allow-copy-fallback`（`method=copy`）。XPU 暂停。

**怎么测：** 形状与 `h2d` 相同（默认约 33.5 MB × 2 输入）。每轮 roundtrip 一次并 sync。无空闲卡退出 4。

**报什么：** `method`、`host_mem`、`rate_mbs`（按两路输入字节计）、`units_s`（ops/s）。不要当 GEMM 算力。

**为什么容易 HostBound：** eager 一步包含拷贝和下发；整算子墙钟里 Host 和 DMA 都可见。首次 tiling/JIT 在 warmup。

### 2.8 `dispatch`（step=4，kind=launch）

**测什么：** CUDA/Ascend/PPU **完全同一原语**的下发地板：8 个 float 的异步 D2D 拷贝下发 64 次 + 1 次 sync。它不测 Add 算子，只回答「Host 每下发一次要多久」；因为三个后端走的是同一种「async copy + sync」结构，这个数可以跨后端直接比。XPU 暂停。

**怎么测：** 每个 `--iters` 内 64 次异步 D2D 拷贝，再 `device_sync()`；默认 20×64=1280 次。用各后端原生异步拷贝：CUDA `cudaMemcpyAsync`、昇腾 `aclrtMemcpyAsync`、PPU `hggcMemcpyAsync`。**没有异步拷贝符号就 skip**（不会用同步 memcpy 冒充）。

**报什么：** `units_s`（dispatches/s）、每次 `us`；`method` 固定为 `copy`。看下发开销用这个，不要看 `rate_mbs`（每次只搬 64 B）。

**为什么单独做：** 真 Add 下发在 PPU 上还没有 in-tree kernel（见 §2.12）；如果强行把 D2D 拷贝叫 `launch`，跨后端就是不同量纲。把「同一原语的下发地板」独立成 `dispatch`，三个平台就有一列可直接比的数据；真 Add 下发仍留在 `launch`，只在 method 相同时比。

### 2.8b `graph`（step=4，kind=launch，图模式下发）

**测什么：** 一张含 **64 个真 Add 节点**的图，capture/instantiate 放在 prepare/warmup，**计时内只做 graph launch + 一次 sync**。它回答的是“整图 replay 的 host 开销”，和 `launch` 的“每算子 runtime 下发”不是同一个量纲；两个场景各自比，不要混。

**三家实现：**

| 后端 | capture / replay API |
|---|---|
| CUDA | `cudaStreamBeginCapture` → 64×`cuLaunchKernel` → `cudaStreamEndCapture` → `cudaGraphInstantiateWithFlags` → `cudaGraphLaunch` |
| Ascend | `aclmdlRICaptureBegin` → 64×`aclnnAdd` → `aclmdlRICaptureEnd` → `aclmdlRIExecuteAsync` |
| PPU | `hggcStreamBeginCapture` → 64×provider Add → `hggcStreamEndCapture` → `hggcGraphInstantiate`/`hggcGraphInstantiateWithParams` → `hggcGraphLaunch` |

**怎么测：** 每个 `--iters` 做一次 graph replay，再 `device_sync()`；默认 20 次。`units` 按 `iters × 64` 个图内算子计，`graph_ops_s` 是摊到每个算子的下发/执行速率；`seconds/iters` 是每次 graph launch 的墙钟。

**报什么：** `method=add`、`graph_ops_s`、`seconds`；`rate_mbs=0`，`compare` 用 `1/seconds` 排序，并打印每次 graph 的 `us` 和每个算子的 `us`。只和另一份 `graph` 比。

**边界：**

- 图内是 64 个 Add 的微模型，不是完整大模型；真实 decode 图的节点更多，但 graph launch 的 host 成本近似常数，适合看“图模式下发地板”。
- Ascend 需要 `aclSetAclOpExecutorRepeatable`（CANN 8.2 已确认可用）；PPU 的 provider 由 `run.sh` 在 `launch`/`operator`/`graph` 场景自动检测并构建（`HOST_CPU_BENCH_ADD_LIB` 已设置时直接使用）。
- 没有对应 graph API 的后端会 **skip**，不会用 `launch` 的数字冒充。
- 图 capture 要求固定地址/形状；本场景的 buffer 是固定分配的。
- 已验证：Ascend 8.2.RC1 / 910B3（`aclmdlRICapture*` + `aclmdlRIExecuteAsync`）。CUDA / PPU 的 graph 分支已编译，但需要各自机器上跑一次 `--scene graph` 冒烟；PPU 若只有 `hggcGraphInstantiateWithParams`，代码传零初始化的参数块（默认 flags/无 error node）。PPU 这一步失败时会带 `rc` 和 `hggcGetErrorString`，先按 SDK 头里的 `hggcGraphInstantiateParams` 核对 `flags`/`uploadStream` 等字段再判断。

### 2.9 `tokenize`（step=5，kind=cpu）

**测什么：** **稳态** 在线分词，对应 serving / Agent 每轮对 prompt（含历史）的 encode。内置可复现 BPE（8192 merges），无 HuggingFace 文件。

**怎么测：** `n` 段文本，每段 `h*w` 字节，每轮对全部文档 encode，`--iters` 轮。merge 表在计时前建好。

**报什么：** `rate_mbs`（语料字节 / 墙钟）、`units_s`（tokens/s）。

**为什么放在第 5 步：** 预训练若已离线分词，热路径可以忽略；在线推理和 Agent 多轮则反复 tokenize。这里是单核稳态 encode；多核并发看 §2.10 `agent`。

**形状：** `n` 文档数；每文档字节 = `h*w`；`c` 未用。

### 2.10 `agent`（step=5，kind=mt）

**测什么：** **多核** CPU 能力，用「并发 serving / agent 对话」的微观模型。每个 worker 线程是一个会话，每轮做主机侧真实会做的事：① BPE encode 自己的 prompt（compute-bound）；② decode `c` 步，每步把**共享只读权重**整个流式读一遍（memory-bound，模拟逐 token 读全模型）；③ 把 K/V 写进**本会话**的 cache（无锁，真实 serving 里各会话 KV 独立）。所有会话并发读同一份权重，共享 L3/DRAM 带宽就是真实的多会话瓶颈——不是人为加的锁。

**怎么测：** 起 `n` 个 worker 线程，线程绑定到 `--cpu .. --cpu+n-1`（`--cpu -1` 不绑）。`c` = 每轮 decode 步数，`h*w` = prompt 字节数；权重 = `n*c*h*w` 个 float（默认 ~33.5MB，超过 L3 后就是 DRAM-bound 的 decode）。计时是整段 `pthread_create` → 全 join。`run.sh --scene agent` 会把进程绑到整个 `cpu..cpu+n-1` 区间；`--scene all` 时其它场景仍绑单核，`main` 在 `agent` 计时前扩一次 mask。每个 worker 的 `pthread_setaffinity_np` 失败会直接 skip 并打印错误，不会静默留在单核上。

**报什么：** `rate_mbs`（聚合权重流式读字节 / 墙钟，即聚合 decode 带宽）、`units_s`（tokens/s）。`cpu_util` >1 是正常（多核都在跑）。看扩展把 `--n` 从 1 扫到物理核数画 `rate_mbs` 曲线；`tokenize`（§2.9）是同工作量的单核 encode 参照。

**为什么容易 HostBound：** 并发 serving/Agent 时，每轮都重新 encode prompt（含历史）+ 逐 token decode，decode 又是吃内存带宽的活；核数不够或共享权重把带宽/缓存打满，所有会话一起变慢。这个场景把「单核 encode 快不快」和「多核 decode 带宽能不能线性扩展」分开测。

**形状：** `n` 会话数（线程）；`c` 每轮 decode 步数；`h*w` = prompt 字节数。

### 2.11 `torch`（step=4 的框架开销参照，可选）

`launch`/`operator` 用 C 直接调 runtime，测到的是**下发/往返的下限**，刻意不含 Python 解释器、框架 dispatch 和算子调度。`./run.sh torch` 用真实 PyTorch eager 补齐这块：

```bash
./run.sh torch --label w24 --out w24-torch.json
```

产出场景：`torch-cpu-op`（CPU 小算子 eager，us/op，kind=torch）、`torch-dev-op`（设备小算子 eager，kind=operator，`method=add`）、`torch-dev-h2d` / `torch-dev-d2h`（设备张量拷贝，kind=copy，`host_mem=pageable`）。有 `torch` 且设备后端（cuda/npu；XPU 暂停）可用就跑设备部分，否则只有 CPU 部分。这些也走 `report`/`compare`，但 `kind=torch` 不进任何总分，只做逐场景参照；`operator`/`copy` 因场景名不同（`torch-dev-*`）也不会和 C 场景的 `operator`/`h2d`/`d2h` 混，而且 torch 的拷贝源是 pageable，不要拿去和 C 的 pinned 拷贝横比。

### 2.12 四个设备后端的统一口径（对比前必读）

> **XPU 暂时停用**：下面涉及 XPU 的行保留作历史参考；当前只需按 **CUDA / Ascend / PPU** 执行。设 `HOST_CPU_BENCH_ENABLE_XPU=1` 可恢复 XPU 探测和 `--backend xpu`。

目标：**同一场景、同一工作量、同一原语、同一计量边界**。当前三个后端（CUDA / 昇腾 Ascend / PPU）按下面这张表执行；`method`、`host_mem` 会写进 JSON，`compare` 只给完全相同口径的行打分。

| 场景 | 统一口径 | 实现（XPU 暂时停用） |
|---|---|---|
| h2d / d2h | 一次 memcpy + 一次 wait；pinned 优先 | `cudaMemcpy` / `aclrtMemcpy` / `hggcMemcpy`（同步） |
| dispatch | 64 次 async D2D copy + 1 次 sync | `cudaMemcpyAsync` / `aclrtMemcpyAsync` / `hggcMemcpyAsync`，sync 落在同一 queue |
| launch | 64 次真 Add 下发 + 1 次 sync | CUDA PTX / 昇腾 `aclnnAdd` / PPU：provider 或 skip |
| operator | H2D A + H2D B + 真 Add + D2H C | 同上（加 pinned/pageable 标记） |

**代码里已经强制对齐的部分：**

1. **同一计量边界**：每次下发后的 sync 都落到下发用的同一个 stream/queue；`device_sync()` 拿不到 sync API 时不会假装完成（PPU「没有 sync 就返回 0」已删掉；XPU 缺 `xpu_wait`/`zeCommandListHostSynchronize` 也会直接拒绝，异步未 sync 直接报错）。
2. **不允许静默降级**：PPU 没有真 Add 时默认 **skip**，不再把 D2D 拷贝当成 `launch` 的 Add 数据。要看旧口径必须显式 `--allow-copy-fallback`，JSON 记 `method=copy`。
3. **昇腾同样规则**：`aclnnAdd` 不可用时默认 skip；`--allow-copy-fallback` 才退 D2D copy，日志和 `method` 都会标出来。
4. **主机内存类型可见**：`h2d`/`d2h`/`operator` 记录 `host_mem=pinned|pageable`。PPU 已确认 `hggcMallocHost(void**,size_t)` / `hggcFreeHost(void*)`；`hggcHostAlloc` 是 3 参数（fallback 传 `flags=0`），所以 PPU 可以是 pinned。申请不到 pinned 时退回 pageable，`compare` 会拒绝和 pinned 的行混比。
5. **同一入口 / 同一 idle 规则**：`--backend` 增加 `npu` 别名；`HOST_CPU_BENCH_ASSUME_IDLE` 对所有后端生效，但仅当只请求了一个后端时可用。
6. **compare 端兜底**：同一场景两边 `method`、`host_mem`、`build.native` 或 `checksum` 不同 → `points=null` + 点评，不产出误导性的 100 分。

**怎么在 PPU 上拿到真 Add（XPU 暂停，恢复后同一套 provider 也适用）：**

- **A. 外挂 provider（推荐，不用改本仓库）**：把平台 Add kernel 编成一个小 `.so`，实现 `device.h` 里的 `hb_add_setup` / `hb_add_enqueue` / `hb_add_sync`（可选 `hb_add_teardown`），然后：

  ```bash
  HOST_CPU_BENCH_ADD_LIB=/path/libhbadd_ppu.so \
    ./run.sh run --scene launch --backend ppu --label ppu --out ppu-launch.json
  ```

  provider 必须在 `hb_add_enqueue` 里只做「一次 `c=a+b` 的异步下发」并立刻返回；`hb_add_setup` 会拿到本进程的设备号、stream（XPU 恢复后还会给 Level Zero context/device）。PPU 直接用 `hggcSetDevice(env->device_id)` + `hggcLaunchKernel`；这样 CUDA/Ascend/PPU 的 host 侧结构完全一致，`method` 都是 `add`。

  仓库里已带 PPU 模板：[providers/ppu_hb_add.cu](providers/ppu_hb_add.cu) + [providers/build_ppu.sh](providers/build_ppu.sh)。`run.sh` 在 `launch`/`operator`/`graph` 场景会自动构建 provider，正常只需要：

  ```bash
  ./run.sh run --scene graph --backend ppu --cpu 0 --iters 20 --label ppu --out ppu-graph.json
  ```

  需要手动构建（CI/调试）时：

  ```bash
  bash providers/build_ppu.sh        # hgcc -O2 -arch=native -shared -fPIC ...
  HOST_CPU_BENCH_ADD_LIB=$PWD/providers/libhbadd_ppu.so \
    ./run.sh run --scene launch --backend ppu --cpu 0 --iters 20 --label ppu --out ppu-launch.json
  ```

  预期 JSON 里 `"method": "add"`，`h2d`/`operator` 的 `host_mem` 为 `pinned`（PPU SDK 已确认 `hggcMallocHost`）。
- **B. 在树内接各平台 kernel**：PPU 用 `hggcLaunchKernel` + 一个 `__global__ add`（`add.cu` 已验证）；XPU 恢复后再接 `xpu_launch_async` / Level Zero。需要对应 SDK 头文件和编译好的 kernel。接完以后同样记 `method=add`。

**还缺什么（要你提供）：** 见 §6 的清单。

**今天就能直接横比的数据**：`dispatch`（CUDA/Ascend/PPU 同一原语）；`h2d`/`d2h` 在 `host_mem` 相同时可比；`graph` 只和另一份 `graph` 比（64 节点图 replay）；`launch`/`operator` 只在 `method` 相同的两台机器之间比（CUDA↔昇腾 原生 Add，或两边挂同一套 provider）。

不单独做的项（刻意合并或排除）：

- **pinned 不足** → 同一场景内退回 pageable，`host_mem` 会标出；不是新场景名。
- **推理结果回传** → 字节走 `d2h`。
- **网络通信** → 集合通信看网卡/HCCL，不适合这套单核榜。

---

## 3. 结果里每个字段

`report` / `compare` / `glossary` 读的是同一套定义。JSON 在 `--out` 文件里。

### 成绩（用来排名）

| 字段 | 含义 | 怎么用 | 不要 |
|---|---|---|---|
| `rate_mbs` | `bytes_in / 1e6 / seconds` | 同场景同 shape 越大越好；相对分只看它 | 当成规格书带宽或 IPC×Hz |
| `seconds` | 计时窗口墙钟（含场景函数里的 malloc/填充；warmup 已排除） | 同工作量越小越好；冷启动看这个 | 不同 iters/shape 直接比秒数 |
| `runcpu_seconds` | 仅 speccpu：整个 runcpu 墙钟（含编译） | 排查编译耗时/冷启动 | 当 SPEC 成绩；成绩看 `spec_score` |
| `points` | `100 × 本机 rate / 本轮最高 rate` | 只在 `compare` 里出现。100 = 这一组里最快，不是绝对满分 | 换对比对象后拿旧分数当绝对能力 |
| `bytes_in` | 计时内处理的输入字节（所有 iters） | 核对两边工作量是否相同 | 当成 DRAM/PCIe 峰值 |
| `units_s` | 业务速率（samples / tokens / batches / launches / ops 每秒） | 和 `rate_mbs` 同一段墙钟，读起来更直观 | tokens/s 和 samples/s 混加 |
| `unit_name` | 上面那个单位的名字 | 和 `units_s` 一起看 | — |
| `checksum` | 防止循环被优化掉 | 两边必须相同，否则路径变了 | 当正确性测试集 |
| `method` | `launch`/`operator` 实际下发的是 `add` 还是 `copy` | 跨机比这两个场景时必须相同；不同则 `compare` 不给分 | 把 copy 当 Add 下发 |
| `host_mem` | 计时内主机内存是 `pinned` 还是 `pageable` | 比 `h2d`/`d2h`/`operator` 时必须相同 | pageable 的成绩当 pinned 用 |

`compare` 总分：对本机所有 `kind=cpu` 且 `cpu_util>=0.2` 的 `points` 做几何平均。  
`spec` / `copy` / `launch` / `operator` 以及 skip 掉的场景不进 CPU 总分。  
同一场景两边 `method` / `host_mem` / `checksum` 不同时，该场景 `points=null`，只显示原始速率。

### 门槛（成绩能不能当 CPU 分）

| 字段 | 含义 | 怎么用 |
|---|---|---|
| `kind` | `spec` / `cpu` / `mt` / `torch` / `copy` / `launch` / `operator` | 只有 `cpu` 进单核总分，`mt` 进多核总分 |
| `step` | 规划步骤 1–5 | 与上表对应 |
| `spec_score` | SPEC 套件分 | 只用于 `kind=spec`。只有 ref 有可比值；train 的 ratio 为 `--`，test 只验证，缺项/INVALID RUN 不给分 |
| `spec_threads` / `spec_omp_threads` | SPEC 线程 | 请求的 `--threads` 和结果中实际 OpenMP 线程数 |
| `device_check` | 空闲卡探测摘要 | 插卡场景必须 `ok=true`。失败则这些场景没跑，退出码 4 |
| `cpu_util` | 进程 CPU 时间 / 墙钟 | 接近 1 = 核在干活；`<0.2` 多半在等设备/IO，这行不当算力分 |
| `idle_check.busy_pct` | 开跑前 1 秒，绑定核非 idle 占比（user/system/irq，不含 iowait） | 默认阈值 5%，超了告警。核上已有别人时 `rate_mbs`/`ipc` 会偏 |
| `idle_check.warn` | 是否超过 `--busy-pct` | 真要空闲核：换 `--cpu`，或 `--fail-if-busy` |
| `build.native` | 该 JSON 是否由 `-march=native` 的二进制产出 | CPU 场景两边必须同为 true 或同为 false；不同则该场景 `points=null`（不再只告警） |
| `skipped` / `skip_reason` | 没跑 | 缺实现、method 不可比（如 PPU 没 provider）或形状非法；`reason` 里会写下一步怎么开 |
| `bind_cpu` | 绑的逻辑 CPU 编号 | 记录用，确认没绑到忙核 |

1% 闲核阈值过严（定时器、ksoftirqd 经常 >1%），所以默认 5%。

### 解释（不进分，用来回答「为什么」）

| 字段 | 含义 | 怎么用 | 不要 |
|---|---|---|---|
| `ipc` | instructions / cycles | 同场景、相近 ISA 可参考 stall 多少 | 跨 x86/ARM 当总分；preprocess 常见 0.3–0.8 |
| `miss_rate` | cache-misses / cache-references | 同场景更高 = 更多访问落到外层缓存/DRAM | 用绝对值当跨机标准线（L3 容量差很多） |
| `mhz` | `cycles / CPU时间 / 1e6`，实测频率 | 明显偏低且成绩差，先查降频 / governor | 用规格书 GHz 去乘 IPC |
| `pmu` | `ok` / `multiplexed` / `unavailable` | unavailable 仍可按 `rate_mbs` 打分 | multiplexed 时 IPC 精度下降 |
| `cycles` / `instructions` / `misses` / `refs` | 原始计数 | 解释用 | 跨 ISA 比 instruction 条数 |

计时：`CLOCK_MONOTONIC` 包住整个场景函数（含该次 run 内部的分配）。  
`--warmup` 在计时外。`--iters` 是计时内循环。有效计算建议 ≥0.5–1 秒；差几个百分点时同一条 `run` 重复 3–5 次看中位数。

### 3.1 `host_info`（CPU / 内存 / NUMA 硬件信息）

`run.sh`、`speccpu.py`、`torch_ops.py` 会把 [hostinfo.py](hostinfo.py) 采集的 `host_info` 写进 JSON 顶层；`report`/`compare` 会打印一行摘要：

```
host_info  w22  Kunpeng-920  sockets=4 cores/socket=48 threads/core=1  cpus=192  numa=4
           mem=943GiB  dimm=30x960.0GB DDR4@2666MT/s  gov=performance
```

字段：

- `cpu`：model/vendor/architecture/sockets/cores_per_socket/threads_per_core/logical_cpus/numa_nodes/cache_kb/max_mhz/min_mhz/isa_flags；
- `memory`：total/available/swap、hugepages、THP；`memory.dimms` 含 `dimm_count`、`total_gb`、`types`、`speeds_mts`（原始）、`configured_speeds_mts`（实际配置）、`channel_labels`、每条 DIMM 的 locator/size/type/speed/configured_speed/manufacturer/part/rank；
- `numa`：每个节点的 `cpulist`、`mem_total_kb`、`distance`；
- `cpu_clock`：governor、当前平均 MHz；
- `os`：内核、发行版、glibc、gcc。

`compare` 会对 CPU 型号、sockets/cores/threads、NUMA、内存总量、DIMM 总量/速度/类型、max MHz、governor 做差异告警；**这些是解释信息，不直接改分**（`build.native` 仍是硬门槛）。

`dmidecode` 需要 root；没有权限或没装时 `memory.dimms.source` 会说明原因，其余字段照常。`channel_labels` 依赖 DMI locator 里是否带 `CHANNEL x`，部分机器为空。单独采集：

```bash
python3 hostinfo.py --json                 # 查看
python3 hostinfo.py --augment report.json  # 给已有 JSON 补 host_info
```

---

## 4. 公平对比

比之前先保证：

1. 同一 `--scene`、同一 `--n --c --h --w`、同一 `--iters`。  
2. `--native` 两边同开或同关；JSON 的 `build.native` 必须一致。默认关 = 可移植 `-O3`，比的是同一份标量代码。  
3. 绑空闲物理核；看 `idle_check`。  
4. checksum 一致。  
5. **插卡场景**：`device_check.ok=true`；同一场景的 `method` 和 `host_mem` 必须一致；同一型号/同代卡，驱动与 SDK（CUDA/CANN/PPU）版本记下来一起比。  
6. **锁卡状态**：独占整卡，不开 MPS/MIG/虚拟化切分；时钟策略（nvidia-smi -lgc、npu-smi set -t ...）两边一致，PCIe 代数/宽度一致。  
7. 不要把 spec / copy / launch / operator / dispatch 和 `cpu` 场景合成一个「谁 CPU 更强」。  
8. `dataloader` 不是磁盘测试；磁盘带宽请另测。  
9. `launch`/`operator` 的 `method` 不同（add vs copy）时，`compare` 会直接 `points=null`；这不是 bug，是拒绝给出不同量纲的分数。

---

## 5. 加下一个场景

1. 在 `scenes/` 写 `scene_xxx()`，填 `bytes_in`、`units_done`、`unit_name`，设备场景再填 `method`/`host_mem`。  
2. 在 `src/registry.c` 的 `SCENES[]` 加一行。  
3. 新 `.c` 写入 `Makefile` 的 `SRC`。  
4. 在本 README 补「测什么 / 报什么 / 为什么 HostBound」。

H2D/D2H/launch/operator/dispatch 按 `backend=auto|ascend|cuda|ppu` 调真实拷贝和 Add（XPU 暂停，`HOST_CPU_BENCH_ENABLE_XPU=1` 恢复）；没有空闲卡就报错退出，不要用 CPU `memcpy` 冒充，也不要把 D2D 拷贝默认当成 Add 下发。

---

## 6. 跨后端对齐还缺的输入

下面这些不是代码能猜出来的，需要环境/厂商信息。补齐前，CUDA/Ascend/PPU 能直接横比的只有 `h2d`/`d2h`（host_mem 相同）和 `dispatch`。

| 后端 | 缺什么 | 用来做什么 |
|---|---|---|
| 通用 | 三台机器各自实际是哪种卡（CUDA 型号 / Ascend 型号 / PPU 型号）、驱动与 SDK 版本、卡数 | 固定对比口径，避免同后端不同代卡混比 |
| 通用 | 是否能独占整卡（无 MPS/MIG/vGPU）、是否允许把时钟锁到固定频率、PCIe 代数/宽度 | 减少设备侧抖动；否则 `h2d`/`dispatch` 的差异会被拓扑和频率污染 |
| XPU 昆仑芯 | **暂停**，暂不收集 | 恢复 XPU（`HOST_CPU_BENCH_ENABLE_XPU=1`）时再看 |
| XPU Intel | **暂停**，暂不收集 | 同上 |
| 昇腾 | 现场 CANN 版本里 `aclnnAdd` 是否可用（8.x 可能报 561103）；不可用时是否允许 copy 口径 | 决定 `method=add` 还是必须 `--allow-copy-fallback` |
| PPU | 已确认：`hggcMallocHost(void**,size_t)`、`hggcFreeHost(void*)`、`hggcHostAlloc(void**,size_t,unsigned)`、`hggcMemcpyAsync`、`hggcStreamCreate/Synchronize`、`hggcLaunchKernel`；编译命令 `hgcc -O2 -arch=native add.cu -o add` 已跑通。provider 源码在本仓库 [providers/ppu_hb_add.cu](providers/ppu_hb_add.cu)，`run.sh` 会自动构建 | 跑 `launch`/`operator`/`graph` 即可；需要手动时 `bash providers/build_ppu.sh` |
| 任意后端 | 如果不想在树内接 kernel：提供一个实现 `hb_add_setup`/`hb_add_enqueue`/`hb_add_sync` 的小 `.so`（见 §2.12 A） | 用同一套 host 侧结构在所有后端跑真 Add；PPU 推荐这条 |

补齐方式：把上表右列对应的 SDK 头文件/符号表/内核文件给到仓库维护者，或在目标机上直接编译 `device.h` 里的 provider 接口。


---

## 7. v2 场景（numpy / codec / torch / graph / pinned / pipeline）

新场景由 `compute_bench.py` / `link_sizes.py` 执行；先检查依赖：

```bash
./run.sh deps
```

终端为 TTY 时 `[WARN]` 显示黄色、`[ERROR]` 显示红色；可用 `HOST_CPU_BENCH_COLOR=1` 强制启用，`NO_COLOR=1` 禁用。

缺少 `python3` / `numpy` / `torch` 属于**必需依赖**：打印 `[ERROR]`，`deps` 返回非 0，`all-v2` 预检失败并退出；缺少 `ffmpeg` / `zstd` / `gzip` / `tar` 属于**可选依赖**：打印 `[WARN]`，仅对应 codec skipped，其它场景继续。不会自动安装。

| 场景 | 命令示例 | 说明 |
|---|---|---|
| numpy-compute | `./run.sh run --scene numpy-compute --cpu-range 64-95 --ops matmul,add,sum --iters 3 --out np.json` | NumPy 单核/多核纯计算 |
| codec | `./run.sh run --scene codec --codec base64 --size 64M --cpu-range 64-67 --out c.json` | base64 / gzip / zstd / tar.gz / tar.zst / video |
| torch-ops | `./run.sh run --scene torch-ops --backend npu --cpu-range 64-95 --out ops.json` | top20 算子，每个算子 2 个典型 shape |
| graph-layers | `./run.sh run --scene graph-layers --backend npu --graph-block transformer --out g.json` | transformer / cnn / mlp / attention 的不重复层 replay |
| pinned | `./run.sh run --scene pinned --backend npu --sizes 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M --out p.json` | pinned 分配/释放/H2D/D2H |
| pipeline | `./run.sh run --scene pipeline --backend npu --op add --size 32M --out p.json` | H2D → kernel → D2H 分阶段耗时 |
| h2d/d2h | `./run.sh run --scene h2d --sizes 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M --out link.json` | 多数据量 Host↔Device 链路 |

一键跑新场景（不含 SPEC；不再跑被平替的 single-size h2d/d2h、launch、dispatch、operator-add、graph-add）：

```bash
./run.sh all-v2 --backend ascend --cpu-range 0-31 --agent-range 0-95 \
  --link-range 0-3 --iters 20 --outdir bench-arm
./run.sh all-v2 --backend ppu --cpu-range 64-95 --agent-range 64-95 \
  --link-range 64-67 --outdir bench-ppu
# 先冒烟：
./run.sh all-v2 --quick --backend ascend --cpu-range 0-31 --outdir bench-smoke
```

`--cpu-range` 是显式闭区间，例如 `64-95`；新场景不再使用 `--cores 0/1`。`agent` 也直接用：

```bash
./run.sh run --scene agent --cpu-range 64-95 --iters 20 --out agent.json
```

worker 数 = 范围大小；旧 `--cpu` 只保留给 legacy C 场景。

设备侧需要 CANN/驱动；`h2d/d2h` 多 size 由 `link_sizes.py` 调 C 场景并对每个 size 单独记一条 run。`pinned`/`pipeline`/`torch-ops`/`graph-layers` 依赖 torch 及对应后端。
