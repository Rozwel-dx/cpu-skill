# Host CPU bench

给 **x86 / ARM 服务器** 对比推理/训练里容易把加速器饿死的 Host 路径。  
不把 IPC×频率当成绩；设备 GEMM 不作为本工具的总分。

规划分五步。第 1 步 **SPEC CPU 2017** 由 `./run.sh` 检测/安装后调用 `runcpu`；第 2–5 步在本仓库 C 二进制里。`./run.sh list` 会打印 `step` 与 `kind`。

| 步骤 | 用例 | kind | 说明 |
|---|---|---|---|
| 1 | `speccpu` | `spec` | 环境上已安装才跑（`source shrc && runcpu`）；没有就跳过 |
| 2 | `dataloader` | `cpu` | 内存态 decode + pad/collate |
| 3 | `h2d` / `d2h` | `copy` | 真实 Host↔设备拷贝 |
| 4 | `preprocess` | `cpu` | layout + 类型转换 |
| 4 | `launch` | `launch` | 极小 Add 的下发开销 |
| 4 | `operator` | `operator` | **完整算子**：H2D 输入 → 设备 Add → D2H。不是把其它场景串行拼一遍 |
| 5 | `tokenize` | `cpu` | 稳态分词（单核），serving / Agent 的 prompt encode |
| 5 | `agent` | `mt` | **多核 serving 微观模型**：encode + 内存受限 decode + 共享权重，看吞吐随核数扩展 |

插卡场景走真实 `cudaMemcpy` / `aclrtMemcpy` / `xpu_memcpy`（或 Level Zero）和 Add。  
**没有空闲卡就退出码 4**，不用 CPU `memcpy` 冒充。空闲 = 计算占用 <5%、无 compute 进程、已用显存 < 容量 10%。  
GPU：有 `nvidia-smi` 用 NVIDIA，否则 `xpu-smi`。NPU：`npu-smi`。

入口只有 `./run.sh`。

```bash
./run.sh run --scene all --backend auto --cpu 0 --iters 20 --label w24 --out w24-all.json
./run.sh run --scene dataloader --cpu 0 --iters 20 --label w24 --out w24-dl.json
./run.sh run --scene h2d --backend auto --cpu 0 --iters 20 --label w24 --out w24-h2d.json
./run.sh run --scene operator --backend auto --cpu 0 --iters 20 --label w24 --out w24-op.json
./run.sh run --scene tokenize --cpu 0 --iters 20 --label w24 --out w24-tok.json
./run.sh report w24-dl.json
./run.sh compare w24-dl.json xeon-dl.json
./run.sh glossary
./run.sh list
```

**分数只看完成速率**（`rate_mbs`，没有则用 `1/seconds`）。  
`ipc` / `miss_rate` / `mhz` / `cpu_util` 只解释，不进总分。  
**单核 CPU 总分**：`kind=cpu` 且 `cpu_util>=0.2` 的几何平均（dataloader / preprocess / tokenize）。  
**多核 CPU 总分**：`kind=mt` 且 `cpu_util>=1.0` 的几何平均（agent），**与单核分开**，不混一个数。  
`h2d`/`d2h`/`launch`/`operator` 各自对比，不和 CPU 合成一个分。**

`torch` 子命令额外测真实 torch eager 的小算子/拷贝，作为 `launch`/`operator` 里被刻意省略掉的框架开销参照（见 §2.10）。`

两边必须相同：`--scene`、`--n --c --h --w`、`--iters`。`--cpu` 用各自空闲物理核。  
`--native` 要么两边都开，要么都不开。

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
| `--scene NAME` | 必填 | 场景名，或 `all`（步骤 2–5：dataloader / h2d / d2h / preprocess / launch / operator / tokenize。`speccpu` 暂不纳入，需单独 `--scene speccpu`） |
| `--spec-size` | `train` | SPEC 工作量：`test` / `train` / `ref`。`train` 能出分（默认）；`test` 只验证能跑、不给分；`ref` 是官方发表分（耗时数小时） |
| `--spec-suite` | `intspeed` | `intspeed`（单核，默认）/ `fpspeed` / `intrate` / `fprate` |
| `--spec-root` | 自动 | 已安装的 SPEC 工作目录（含 `bin/runcpu` 和 `shrc`）。也可用环境变量 `SPEC_CPU2017_ROOT`。没找到时跳过 |
| `--spec-iters` | `3` | runcpu 迭代次数；SPEC 需要 ≥3 次才算出比值 |
| `--cpu N` | `0` | 绑定逻辑 CPU；`-1` 不绑。请绑空闲物理核，避开 SMT 兄弟核上的其它进程。**`agent` 场景里 `--cpu` 是 worker 线程的起始核** |
| `--iters N` | `20` | **一次计时里内核循环轮数**，不是整次压测重复几遍。加大只会拉长这一次测量 |
| `--warmup N` | `1` | 计时前先跑 N 轮，不计入 JSON |
| `--n --c --h --w` | `8 64 128 128` | 工作量。预处理是 NHWC 形状；其它场景有各自解释，见下表。对比时必须一致 |
| `--backend` | `cpu` | CPU 场景忽略设备。插卡场景把 `cpu`/`auto` 当成自动选 CUDA、XPU 或 Ascend；也可显式 `cuda` / `xpu` / `ascend`。`cuda`/`gpu` 会同时看 `nvidia-smi` 和 `xpu-smi` |
| `--device N` | `-1` | 只用这一张卡，但仍必须空闲。默认挑第一张空闲卡 |
| `--out FILE` | 无 | 落盘 JSON，给 `report` / `compare` 用 |
| `--label NAME` | 主机名 | JSON 里的显示名，例如 `w24` / `xeon` |
| `--native` | 关 | 重编时加 `-march=native`。打开后比的是本机 ISA，不再是同一份标量代码 |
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

### 2.1 `speccpu`（step=1，kind=spec）

**测什么：** SPEC CPU 2017 硬件基线。默认 `intspeed`（单拷贝，和本工具其它单核场景同一思路）。不与 Host 路径的 `rate_mbs` 合成总分。

**怎么测：** **只跑环境上已装好的 SPEC**，不安装、不用 ISO。你提供一个工作目录（含 `bin/runcpu` 和 `shrc`），脚本 `source shrc` 后直接 `runcpu`：

```bash
# 有工作目录就显式给（skill 会先问你工作目录）
./run.sh run --scene speccpu --spec-root /home/s30027115/cpu2017 --label w24 --out w24-spec.json
# 或用环境变量
export SPEC_CPU2017_ROOT=/home/s30027115/cpu2017
./run.sh run --scene speccpu --label w24 --out w24-spec.json
```

查找顺序：`--spec-root` → `SPEC_CPU2017_ROOT` / `SPEC` 环境变量 → `PATH` 上的 `runcpu` → 几个默认目录。都没有就 **skip，退出码 5**（`--scene all` 不含这一步，`--allow-skip` 时退出 0）。

开跑前先做**编译依赖预检**：按套件+架构检查 `gcc`/`g++`/`gfortran`/`nasm`（`nasm` 仅在 x86_64 的 int 套件查）。缺依赖会**直接退出码 6、不跑 runcpu**（否则会白等几百秒编译、再得到一份缺项的废分数）。

执行等价于 `cd $SPEC && source ./shrc && runcpu --config=host_cpu_bench.cfg --action=run --tune=base --size=<size> --iterations=<iters> --noreportable <suite>`；脚本会从 `config/` 里的 `Example-gcc-linux-<arch>.cfg` 生成一份 `host_cpu_bench.cfg`（`reportable=0`，非发表用）。

默认 `--spec-size train`、`--spec-iters 3`：**SPEC 需要 ≥3 次迭代、非 test 工作量才会算出比值**；`test` 只用来验证能编译能跑、不给分（score 会是 0.00）。正式发表分用 `--spec-size ref`（整套 intspeed 往往数小时）。

**报什么：** `spec_score`（如 `SPECspeed2017_int_base`，没有 metric 时用套件墙钟的倒数排名）、各子项 `benchmarks[]`。`kind=spec` 不进 CPU 几何平均。

**形状：** `--n --c --h --w` 对 SPEC 无意义。多核吞吐改 `--spec-suite intrate --spec-copies N`。

### 2.2 `dataloader`（step=2，kind=cpu）

**测什么：** DataLoader **worker 在 CPU 上、且数据已在内存** 的那一段：解析 length-prefixed + varint 记录 → 变长 decode → pad 成 batch 的 `input_ids` + `attention_mask`。不读磁盘、不访问设备。

**怎么测：** 内存里预置 `n*c` 条变长样本（默认 8×64=512），`max_seq=h*w`（默认 16384）。每轮取 `n` 条做 decode+collate，共 `--iters` 轮。

**报什么：** `rate_mbs`（packed 输入字节 / 墙钟）、`units_s`（batches/s）。

**为什么容易 HostBound：** 训练里 GPU/NPU 等下一批是最常见的 Host 空转。真因可能是盘、解码、tokenize、collate、或多进程把 batch 拷回主进程。这里 **故意去掉磁盘**，只留下反序列化 + pad，用来比 CPU；若要测 SSD，不要用这个场景冒充。`cpu_util` 应接近 1，否则说明串了等待。

**形状：** `n` batch；`c` 样本池倍数；`max_seq=h*w`。

### 2.3 `h2d`（step=3，kind=copy）

**测什么：** Host→Device 真实拷贝。CUDA 走 `cudaMemcpy`，昇腾走 `aclrtMemcpy`，XPU 走 `xpu_memcpy` 或 Level Zero `zeCommandListAppendMemoryCopy`，PPU 走 `hggcMemcpy`。优先 pinned host 内存；申请不到再退回普通 `malloc`（接近 pin 池不够时的路径）。

**怎么测：** 默认一块 `n×c×h×w` fp32（约 33.5 MB）拷 `--iters` 次，每次同步。`nvidia-smi` / `xpu-smi` / `npu-smi` 找不到空闲卡则 **退出 4，不拷**。

**报什么：** `rate_mbs`（PCIe/DMA 吞吐）、`units_s`（copies/s）。`cpu_util` 往往会低于 1，这是在等拷贝引擎，不要当 CPU 算力。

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

**测什么：** 同一颗「极小 Add」的下发时延（8 个 float）。CUDA：内嵌 PTX 逐元素 `a+b`；昇腾 CANN 9.1/9.2：`aclnnAddGetWorkspaceSize` + `aclnnAdd`；XPU 与 PPU：极小 D2D 拷贝（异步，见 §2.11）。prepare 里完成第一次 tiling，计时内每次仍走两段式。

**怎么测：** 每个 `--iters` 内下发 64 次再 sync。默认 20×64=1280 次。看 **每次 launch 的墙钟**（`1e6/units_s` 微秒），不要和 GEMM 算力、也不要和 `rate_mbs` 总分混。

**为什么容易 HostBound：** eager 下每个算子都是 Host 调 runtime。卡上已有推理时，测到的是排队而不是下发，所以无空闲卡直接拒绝。首次图编译是另一件事，已被放到 warmup。

### 2.7 `operator`（step=4，kind=operator）

**测什么：** 完整执行一颗 Add：两块输入 H2D → 设备侧逐元素 Add → 结果 D2H。测的是「一次算子」的 Host+设备往返，**不是**把 dataloader/preprocess/H2D/launch 串行拼接。CUDA 为按元素 PTX Add；昇腾为 `aclnnAdd`；XPU/PPU 用等长 D2D 拷贝作为占位（见 §2.11）。

**怎么测：** 形状与 `h2d` 相同（默认约 33.5 MB × 2 输入）。每轮 roundtrip 一次并 sync。无空闲卡退出 4。

**报什么：** `rate_mbs` 按两路输入字节计；`units_s` 为 ops/s。不要当 GEMM 算力。

**为什么容易 HostBound：** eager 一步包含拷贝和下发；整算子墙钟里 Host 和 DMA 都可见。首次 tiling/JIT 在 warmup。

### 2.8 `tokenize`（step=5，kind=cpu）

**测什么：** **稳态** 在线分词，对应 serving / Agent 每轮对 prompt（含历史）的 encode。内置可复现 BPE（8192 merges），无 HuggingFace 文件。

**怎么测：** `n` 段文本，每段 `h*w` 字节，每轮对全部文档 encode，`--iters` 轮。merge 表在计时前建好。

**报什么：** `rate_mbs`（语料字节 / 墙钟）、`units_s`（tokens/s）。

**为什么放在第 5 步：** 预训练若已离线分词，热路径可以忽略；在线推理和 Agent 多轮则反复 tokenize。这里是单核稳态 encode；多核并发看 §2.9 `agent`。

**形状：** `n` 文档数；每文档字节 = `h*w`；`c` 未用。

### 2.9 `agent`（step=5，kind=mt）

**测什么：** **多核** CPU 能力，用「并发 serving / agent 对话」的微观模型。每个 worker 线程是一个会话，每轮做主机侧真实会做的事：① BPE encode 自己的 prompt（compute-bound）；② decode `c` 步，每步把**共享只读权重**整个流式读一遍（memory-bound，模拟逐 token 读全模型）；③ 把 K/V 写进**本会话**的 cache（无锁，真实 serving 里各会话 KV 独立）。所有会话并发读同一份权重，共享 L3/DRAM 带宽就是真实的多会话瓶颈——不是人为加的锁。

**怎么测：** 起 `n` 个 worker 线程，线程绑定到 `--cpu .. --cpu+n-1`（`--cpu -1` 不绑）。`c` = 每轮 decode 步数，`h*w` = prompt 字节数；权重 = `n*c*h*w` 个 float（默认 ~33.5MB，超过 L3 后就是 DRAM-bound 的 decode）。计时是整段 `pthread_create` → 全 join。

**报什么：** `rate_mbs`（聚合权重流式读字节 / 墙钟，即聚合 decode 带宽）、`units_s`（tokens/s）。`cpu_util` >1 是正常（多核都在跑）。看扩展把 `--n` 从 1 扫到物理核数画 `rate_mbs` 曲线；`tokenize`（§2.8）是同工作量的单核 encode 参照。

**为什么容易 HostBound：** 并发 serving/Agent 时，每轮都重新 encode prompt（含历史）+ 逐 token decode，decode 又是吃内存带宽的活；核数不够或共享权重把带宽/缓存打满，所有会话一起变慢。这个场景把「单核 encode 快不快」和「多核 decode 带宽能不能线性扩展」分开测。

**形状：** `n` 会话数（线程）；`c` 每轮 decode 步数；`h*w` = prompt 字节数。

### 2.10 `torch`（step=4 的框架开销参照，可选）

`launch`/`operator` 用 C 直接调 runtime，测到的是**下发/往返的下限**，刻意不含 Python 解释器、框架 dispatch 和算子调度。`./run.sh torch` 用真实 PyTorch eager 补齐这块：

```bash
./run.sh torch --label w24 --out w24-torch.json
```

产出场景：`torch-cpu-op`（CPU 小算子 eager，us/op，kind=torch）、`torch-dev-op`（设备小算子 eager，kind=operator）、`torch-dev-h2d` / `torch-dev-d2h`（设备张量拷贝，kind=copy）。有 `torch` 且设备后端（cuda/xpu/npu）可用就跑设备部分，否则只有 CPU 部分。这些也走 `report`/`compare`，但 `kind=torch` 不进任何总分，只做逐场景参照；`operator`/`copy` 因场景名不同（`torch-dev-*`）也不会和 C 场景的 `operator`/`h2d`/`d2h` 混。

### 2.11 设备后端方法差异（对比前必读）

四个设备后端（CUDA / 昇腾 Ascend / XPU / PPU）在 **拷贝类场景（h2d/d2h）已经对齐**，但在 **launch / operator 上方法不同**，跨后端对比前必须知道差在哪。

**h2d / d2h（已对齐）**：四个后端都是「真实 memcpy，同步返回」——

| 后端 | 实际调用 |
|---|---|
| CUDA | `cudaMemcpy`（同步） |
| 昇腾 | `aclrtMemcpy`（同步） |
| XPU 昆仑芯 | `xpu_memcpy` + `xpu_wait` |
| XPU Intel | `zeCommandListAppendMemoryCopy` + `zeCommandListHostSynchronize` |
| PPU | `hggcMemcpy`（同步） |

> 唯一小差异是 XPU 是「异步 API + 立即 wait」，其余是「同步 API」，但都是「拷一次、等一次」，口径一致，可直接比。

**launch / operator（方法不同，不能直接比）**：

| 后端 | launch 做什么 | operator 做什么 |
|---|---|---|
| CUDA | **异步 PTX kernel 真做 `c=a+b`**（64 次排队 + 1 次 sync） | H2D → **PTX Add** → D2H |
| 昇腾 | **异步 `aclnnAdd` 真 Add**（64 次排队 + sync）；若 `aclnnAdd` 失败则回退 D2D copy | H2D → **aclnnAdd** → D2H（失败回退 D2D copy） |
| XPU | **异步 D2D copy**（`xpu_memcpy`，64 次排队 + sync） | H2D → **D2D copy** → D2H |
| PPU | **异步 D2D copy**（`hggcMemcpyAsync`，64 次排队 + sync） | H2D → **D2D copy** → D2H |

两个维度会造成差异：

1. **Add vs copy**：CUDA/昇腾做的是「真 Add 算子」，XPU/PPU 目前是「D2D 拷贝」替代（因为还没接入 XPU/PPU 的 kernel 下发 API——它们其实都有：XPU 有 `xpu_launch_async`、PPU 有 `hggcLaunchKernel`，只是需要一个平台编译好的 kernel 才能用）。所以 launch 的「一次下发」在 CUDA/昇腾是 kernel 下发，在 XPU/PPU 是拷贝下发，**量纲不同**。

2. **昇腾的条件回退**：昇腾在 `aclnnAdd` 报错（如 CANN 8.x 的 561103）时会**自动退到 D2D copy**。所以「两台昇腾」也可能一个走真 Add、一个走 copy，对比前要确认各自 `device_check` 里有没有走回退（看运行日志里的 `[warn] aclnnAdd ... falls back to D2D memcpy`）。

**结论**：跨后端比 launch/operator 时，**只有「同口径」的才能比**——即 CUDA↔昇腾（都是真 Add）可互比，XPU↔PPU（都是 D2D copy）可互比；CUDA 和 PPU 这两个场景不能直接比。要完全统一，需要给 XPU/PPU 接入各自平台的 Add kernel 下发（对应 CUDA 的 PTX、昇腾的 `aclnnAdd`；两者 runtime 都已有 `xpu_launch_async` / `hggcLaunchKernel`，缺的只是一段平台编译好的 Add kernel）。

不单独做的项（刻意合并或排除）：

- **pinned 不足** → `h2d` 在 pinned 申请失败时自动走 pageable，不是新场景名。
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
| `points` | `100 × 本机 rate / 本轮最高 rate` | 只在 `compare` 里出现。100 = 这一组里最快，不是绝对满分 | 换对比对象后拿旧分数当绝对能力 |
| `bytes_in` | 计时内处理的输入字节（所有 iters） | 核对两边工作量是否相同 | 当成 DRAM/PCIe 峰值 |
| `units_s` | 业务速率（samples / tokens / batches / inits 每秒） | 和 `rate_mbs` 同一段墙钟，读起来更直观 | tokens/s 和 samples/s 混加 |
| `unit_name` | 上面那个单位的名字 | 和 `units_s` 一起看 | — |
| `checksum` | 防止循环被优化掉 | 两边必须相同，否则路径变了 | 当正确性测试集 |

`compare` 总分：对本机所有 `kind=cpu` 且 `cpu_util>=0.2` 的 `points` 做几何平均。  
`spec` / `copy` / `launch` / `operator` 以及 skip 掉的场景不进 CPU 总分。

### 门槛（成绩能不能当 CPU 分）

| 字段 | 含义 | 怎么用 |
|---|---|---|
| `kind` | `spec` / `cpu` / `copy` / `launch` / `operator` | 只有 `cpu` 进总分 |
| `step` | 规划步骤 1–5 | 与上表对应 |
| `spec_score` | SPEC 套件分 | 只用于 `kind=spec`。train 已是有效分；ref 才是官方发表分 |
| `device_check` | 空闲卡探测摘要 | 插卡场景必须 `ok=true`。失败则这些场景没跑，退出码 4 |
| `cpu_util` | 进程 CPU 时间 / 墙钟 | 接近 1 = 核在干活；`<0.2` 多半在等设备/IO，这行不当算力分 |
| `idle_check.busy_pct` | 开跑前 1 秒，绑定核非 idle 占比（user/system/irq，不含 iowait） | 默认阈值 5%，超了告警。核上已有别人时 `rate_mbs`/`ipc` 会偏 |
| `idle_check.warn` | 是否超过 `--busy-pct` | 真要空闲核：换 `--cpu`，或 `--fail-if-busy` |
| `skipped` / `skip_reason` | 没跑 | 缺实现或形状非法。插卡场景现在都会 skip |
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

---

## 4. 公平对比

1. 同一 `--scene`、同一 `--n --c --h --w`、同一 `--iters`。  
2. `--native` 两边同开或同关。默认关 = 可移植 `-O3`，比的是同一份标量代码。  
3. 绑空闲物理核；看 `idle_check`。  
4. checksum 一致。  
5. 不要把 spec / copy / launch / operator 和 `cpu` 场景合成一个「谁 CPU 更强」。  
6. `dataloader` 不是磁盘测试；磁盘带宽请另测。

---

## 5. 加下一个场景

1. 在 `scenes/` 写 `scene_xxx()`，填 `bytes_in`、`units_done`、`unit_name`。  
2. 在 `src/registry.c` 的 `SCENES[]` 加一行。  
3. 新 `.c` 写入 `Makefile` 的 `SRC`。  
4. 在本 README 补「测什么 / 报什么 / 为什么 HostBound」。

H2D/D2H/launch/operator 按 `backend=auto|ascend|cuda|xpu` 调真实拷贝和 Add；没有空闲卡就报错退出，不要用 CPU `memcpy` 冒充。
