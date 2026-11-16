# Host CPU bench

给 **x86 / ARM 服务器** 对比「模型推理和训练在 Host 侧容易卡住设备」的那段路径。  
不测 NPU/GPU GEMM，不把 IPC×频率当成分数。

CPU 场景不占卡：`preprocess`、`tokenize`、`tokenizer_init`、`dataloader`。  
插卡场景：`h2d` / `d2h` / `launch` / `pipeline`，走真实 `cudaMemcpy` / `aclrtMemcpy` / `xpu_memcpy`（或 Level Zero copy）和下发。  
**没有空闲卡就报错（退出码 4），不执行这些场景**；不会用 CPU `memcpy` 冒充。空闲 = 计算占用 <5%、没有 compute 进程、已用显存 < 容量的 10%。显存剩余够用但卡上有推理，不算空闲。  
GPU 空闲检查：有 `nvidia-smi` 用 NVIDIA；没有则用 `xpu-smi`（昆仑芯 `-m` / Intel `discovery`）。NPU 仍用 `npu-smi`。

入口只有 `./run.sh`。

```bash
./run.sh run --scene preprocess --cpu 0 --iters 20 --label w24 --out w24.json
./run.sh run --scene tokenize --cpu 0 --iters 20 --label w24 --out w24-tok.json
./run.sh run --scene dataloader --cpu 0 --iters 20 --label w24 --out w24-dl.json
./run.sh run --scene tokenizer_init --cpu 0 --iters 20 --label w24 --out w24-init.json
./run.sh run --scene h2d --backend auto --cpu 0 --iters 20 --label w24 --out w24-h2d.json
./run.sh run --scene launch --backend auto --cpu 0 --iters 20 --label w24 --out w24-launch.json
./run.sh report w24.json
./run.sh compare w24.json xeon.json
./run.sh glossary
./run.sh list
```

**分数只看完成速率**（`rate_mbs`，没有则用 `1/seconds`）。  
`ipc` / `miss_rate` / `mhz` / `cpu_util` 只解释为什么快或慢，不进总分。  
总分只汇总 `kind=cpu` 且 `cpu_util>=0.2` 的场景（几何平均）。`tokenizer_init` 是 `startup`，只看秒数，不进总分。  
`h2d`/`d2h`/`launch`/`pipeline` 各自对比，不和 CPU 场景合成一个「谁 CPU 更强」。

两边必须相同：`--scene`、`--n --c --h --w`、`--iters`。`--cpu` 用各自空闲的一颗物理核。  
可选 `--native`（`-march=native`）：要么两边都加，要么都不加。

---

## 1. 子命令

| 子命令 | 做什么 |
|---|---|
| `run` | 编译、绑核、闲核检查、压测，可选把 JSON 落到 `--out` |
| `report` | 读 **一份** JSON：打印绝对值 + 指标含义 + 点评，**不打相对分** |
| `compare` | 两份及以上 JSON：每场景 0–100 分 + 总分 + 点评 |
| `glossary` | 只打印指标含义 |
| `list` | 列出场景名、`kind`、一句话说明 |
| `help` | 短帮助 |

### `run` 常用参数

| 参数 | 默认 | 含义 |
|---|---|---|
| `--scene NAME` | `preprocess` | 场景名，或 `all`（CPU 场景照跑；插卡场景无空闲卡则报错、不执行） |
| `--cpu N` | `0` | 绑定逻辑 CPU；`-1` 不绑。请绑空闲物理核，避开 SMT 兄弟核上的其它进程 |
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

`kind=cpu` 的可以不插卡、同一份 C 在 x86/ARM 上比。  
`kind=startup` 是一次性加载，不进总分。  
`kind=copy/launch/pipeline` 必须有空闲 CUDA 或 Ascend 卡。

形状参数对每个场景含义不同，但 CLI 仍用 `--n --c --h --w`，默认都是 `8 64 128 128`，方便直接对比。

### 2.1 `preprocess`（已实现，kind=cpu）

**测什么：** Host 侧最常见的上卡前处理——把 `NHWC fp32` 转成 `NCHW fp16`（标量 layout + 窄类型，不开 `-ffast-math`）。

**怎么测：** 生成一块 `n×h×w×c` 的 fp32，循环 `--iters` 次做转换。默认相当于 `8×128×128×64`，约 33.5 MB 输入 × 20 轮。

**报什么：** `rate_mbs`（输入字节 / 墙钟）、`units_s`（samples/s）。checksum 必须两边一致。

**为什么容易 HostBound：** 视觉/多模态推理和训练里，解码后的图往往还要改布局、降精度才能 H2D。这段在 CPU 上、在主线程或 worker 里，设备在等。访存跨步大，频率优势经常吃不满（Xeon 不一定能拉到 4 GHz），和「单核算力跑分」不是一回事。

**形状：** `n` batch，`c` 通道，`h` `w` 空间。

### 2.2 `tokenize`（已实现，kind=cpu）

**测什么：** **稳态** 在线分词。内置一份可复现的 BPE（8192 merges，无外置词表、无 HuggingFace），对内存里的固定语料反复 encode。

**怎么测：** `n` 段文本，每段 `h*w` 字节（默认 8 段 × 16384 字节），每轮对全部文档 encode，共 `--iters` 轮。先建 merge 表再进入循环；建表相对 encode 应很小。

**报什么：** `rate_mbs`（语料字节 / 墙钟）、`units_s`（tokens/s）。

**为什么容易 HostBound：** 预训练若在 DataLoader 里现场 tokenize，或推理 serving 每个请求都 encode，这是最典型的 CPU 热点之一。分支 + 查表，和 preprocess 的访存 transpose 不同，单核 IPC/SIMD 差距更容易露出来。它测的是 **每秒能分多少字**，不是加载 tokenizer。

**形状：** `n` 文档数；每文档字节 = `h*w`；`c` 未用。

### 2.3 `tokenizer_init`（已实现，kind=startup）

**测什么：** tokenizer **冷启动**：重建 piece 哈希表（约 `n*c*h` 条，默认 65536，夹在 4096–65536）+ BPE merge 表，再 encode 一段 4KB 探测文本。重复 `--iters` 次以便计时稳定。

**报什么：** 主要看 `seconds`（以及派生的 `rate_mbs`）。**不进入 CPU 总分。**

**为什么容易 HostBound：** 短任务、拉起 serving、每个实验进程 `from_pretrained` 时，读词表、建哈希、第一次 encode 会占掉数秒。稳态训练可以摊掉，所以单独成场景，避免和 `tokenize` 抢分。

**形状：** piece 数 ≈ `n*c*h`；`w` 未用。

### 2.4 `dataloader`（已实现，kind=cpu）

**测什么：** DataLoader **worker 在 CPU 上、且数据已在内存** 的那一段：解析 length-prefixed + varint 记录 → 变长 decode → pad 成 batch 的 `input_ids` + `attention_mask`。不读磁盘、不访问设备。

**怎么测：** 内存里预置 `n*c` 条变长样本（默认 8×64=512），`max_seq=h*w`（默认 16384）。每轮取 `n` 条做 decode+collate，共 `--iters` 轮。

**报什么：** `rate_mbs`（packed 输入字节 / 墙钟）、`units_s`（batches/s）。

**为什么容易 HostBound：** 训练里 GPU/NPU 等下一批是最常见的 Host 空转。真因可能是盘、解码、tokenize、collate、或多进程把 batch 拷回主进程。这里 **故意去掉磁盘**，只留下反序列化 + pad，用来比 CPU；若要测 SSD，不要用这个场景冒充。`cpu_util` 应接近 1，否则说明串了等待。

**形状：** `n` batch；`c` 样本池倍数；`max_seq=h*w`。

### 2.5 `h2d`（kind=copy）

**测什么：** Host→Device 真实拷贝。CUDA 走 `cudaMemcpy`，昇腾走 `aclrtMemcpy`，XPU 走 `xpu_memcpy` 或 Level Zero `zeCommandListAppendMemoryCopy`。优先 pinned host 内存；申请不到再退回普通 `malloc`（接近 pin 池不够时的路径）。

**怎么测：** 默认一块 `n×c×h×w` fp32（约 33.5 MB）拷 `--iters` 次，每次同步。`nvidia-smi` / `xpu-smi` / `npu-smi` 找不到空闲卡则 **退出 4，不拷**。

**报什么：** `rate_mbs`（PCIe/DMA 吞吐）、`units_s`（copies/s）。`cpu_util` 往往会低于 1，这是在等拷贝引擎，不要当 CPU 算力。

**为什么容易 HostBound：** 训练/推理喂数走 PCIe。pageable 会先打进 pinned 再 DMA；小块吃启动延迟，大块吃总线。卡上已有推理时总线被分走，所以本工具要求空闲卡。

**形状：** 与 preprocess 相同，按 fp32 字节计。

### 2.6 `d2h`（kind=copy）

**测什么：** Device→Host 真实拷贝，同样必须空闲卡。先 seed 一次 H2D，再循环 D2H。

**报什么：** 同 `h2d`。

**为什么容易 HostBound：** 推理逐 token 回传 logits/id、训练频繁 `.item()` / 打日志 / 存 ckpt，都会把设备等在 D2H 上。默认测的是大块带宽；逐 token 那种小块延迟，把 `--n --c --h --w` 改小即可。

### 2.7 `launch`（kind=launch）

**测什么：** 同一颗「极小 Add」下发时延。CUDA：内嵌 PTX 单线程 `a+b`；昇腾 CANN 9.1/9.2：`aclnnAddGetWorkspaceSize` + `aclnnAdd`（`libopapi_math.so`）；XPU：设备侧极小 D2D copy（`xpu_memcpy` / Level Zero）。prepare 里完成第一次 tiling，计时内每次仍走两段式（executor 用完即失效）。

**怎么测：** 每个 `--iters` 内下发 64 次再 sync。默认 20×64=1280 次。看 **每次 launch 的墙钟**（`1e6/units_s` 微秒），不要和 GEMM 算力、也不要和 `rate_mbs` 总分混。

**为什么容易 HostBound：** eager 下每个算子都是 Host 调 runtime。卡上已有推理时，测到的是排队而不是下发，所以无空闲卡直接拒绝。首次图编译是另一件事，已被放到 warmup。

### 2.8 `pipeline`（kind=pipeline）

**测什么：** 串行 `preprocess → H2D → launch → D2H`，看 Host 路径整段墙钟，不是单核分。

**报什么：** `rate_mbs` 按 preprocess 输入字节计。`cpu_util` 会因拷贝/下发变低。

**为什么容易 HostBound：** 真实 step 是这几段串起来的；只看预处理会漏掉拷贝和下发。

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
`tokenizer_init`、skip 掉的插卡场景都不进总分。

### 门槛（成绩能不能当 CPU 分）

| 字段 | 含义 | 怎么用 |
|---|---|---|
| `kind` | `cpu` / `startup` / `copy` / `launch` / `pipeline` | 只有 `cpu` 进总分 |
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
5. 不要把 `startup`、将来的 copy/launch 和 `cpu` 场景合成一个「谁 CPU 更强」。  
6. `dataloader` 不是磁盘测试；磁盘带宽请另测。

---

## 5. 加下一个场景

1. 在 `scenes/` 写 `scene_xxx()`，填 `bytes_in`、`units_done`、`unit_name`。  
2. 在 `src/registry.c` 的 `SCENES[]` 加一行。  
3. 新 `.c` 写入 `Makefile` 的 `SRC`。  
4. 在本 README 补「测什么 / 报什么 / 为什么 HostBound」。

H2D/D2H/launch 按 `backend=auto|ascend|cuda|xpu` 调 `aclrtMemcpy`/`cudaMemcpy`/`xpu_memcpy` 和下发；没有空闲卡就报错退出，不要用 CPU `memcpy` 冒充。
