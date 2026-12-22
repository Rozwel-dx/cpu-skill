# 场景设计说明

本文说明当前 v2 每个场景：

- 做了什么
- 为什么这么设计
- 包含哪些数据 / 指标
- 关键参数和注意事项

总入口：

```bash
./run.sh all-v2 --backend ascend --device 7 \
  --cpu-range 16-30 --agent-range 16-30 --link-range 0-3 \
  --iters 20 --outdir bench-arm
```

完整字段表见 [README.md](README.md)，指标解释见：

```bash
./run.sh glossary
```

---

## 1. speccpu

### 做了什么

调用已安装的 SPEC CPU 2017：

```bash
source shrc
runcpu --action=run --tune=base --size <size> --iterations <iters> <suite>
```

解析 10 个 benchmark 的 ratio 和整机 SPEC 分。

### 为什么这么设计

SPEC 是外部标准 benchmark，不能和本仓库的微基准混成一个总分。  
本工具只负责：

- 生成 reportable config；
- 跑 runcpu；
- 校验 suite/size/10 个 benchmark；
- 超时/INVALID RUN 正确处理。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `spec_score` | SPEC 套件分 |
| `spec_metric` | 例如 SPECspeed2017_int_base |
| `spec_suite` / `spec_size` | 套件和规模 |
| `benchmarks` | 每个 benchmark 的 ratio |
| `spec_reportable` | 是否 reportable |
| `runcpu_seconds` | 整次 runcpu 墙钟 |

### 四类 suite

| suite | 类型 | 指标 | 并发 |
|---|---|---|---|
| `intspeed` | 整数速度 | `SPECspeed2017_int_base` | 1 copy，可用 threads |
| `fpspeed` | 浮点速度 | `SPECspeed2017_fp_base` | 1 copy，可用 threads |
| `intrate` | 整数吞吐 | `SPECrate2017_int_base` | 多 copies |
| `fprate` | 浮点吞吐 | `SPECrate2017_fp_base` | 多 copies |

`intspeed` / `fpspeed` 是单任务速度，不是吞吐；`intrate` / `fprate` 才是吞吐。

- speed：1 copy，多核用 `--spec-threads`；
- rate：多核用 `--spec-copies`，每个 copy 通常是单线程；`--spec-copies` 默认 1；
- `--spec-threads` 对 rate 是每个 copy 的 OpenMP 线程数，通常保持 1。

### 注意

- `test` 只验证，不给分；
- `train` 是 FDO/build 验证，SPEC 结果表 ratio 为 `--`，不能当性能分；
- `ref` 才是可比的 SPEC 性能分；
- `--spec-no-build` 只适合 train/test，ref reportable 不适用；
- `--spec-threads N` 可显式控制 OpenMP 线程；JSON 记录 `spec_threads` 和 `spec_omp_threads`；
- `runcpu` 前会设置 `ulimit -s unlimited`/256MB 和 `OMP_STACKSIZE=256M`，避免 `627.cam4_s` 栈溢出；
- 不进 `all-v2`。

---

## 2. dataloader

### 做了什么

模拟训练/推理 dataloader 的 Host 侧：

```text
预生成 n*c 条 packed 记录
每条：u32 ntok + varint token + u32 CRC
每轮取 n 条
→ varint decode
→ CRC 校验
→ pad/collate 到 ids/mask
```

### 为什么这么设计

真实 dataloader 的瓶颈经常在：

- 反序列化；
- 变长 token 解码；
- padding/collate；
- Host 内存访问。

这个场景故意不测磁盘，避免把 IO 混进 CPU 分。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `rate_mbs` | packed 字节 / 秒 |
| `units_s` / `unit_name` | batches/s |
| `bytes_in` | packed_bytes × iters |
| `checksum` | ids/mask/CRC 校验和 |
| `ipc` / `miss_rate` / `mhz` / `cpu_util` | 解释项 |

### 参数

```bash
--n 8 --c 64 --h 128 --w 128
```

- `n` = batch 大小；
- `c` = 数据池倍数，池中有 `n*c` 条；
- `h*w` = 每条最大 token 数；
- `iters` = 计时内取多少轮 batch。

### 注意

- 工作集约 16.8MB，可能大部分命中缓存；
- `rate_mbs` 是“packed 解码吞吐”，不是 DRAM 带宽。

---

## 3. preprocess

### 做了什么

Host CPU 上做：

```text
NHWC fp32
→ NCHW fp16
```

即 layout 转换 + dtype cast。

### 为什么这么设计

模型前置预处理是典型的：

- 跨步读；
- 连续写；
- 访存型；
- 编译器向量化敏感。

单独拆出来，避免和 dataloader/tokenize 混在一起，方便定位 ARM 的 preprocess 异常。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `rate_mbs` | 输入字节 / 秒 |
| `units_s` / `unit_name` | samples/s |
| `bytes_in` | n*c*h*w*4 × iters（只计输入） |
| `checksum` | 输出首尾校验 |
| `ipc` / `miss_rate` / `mhz` / `cpu_util` | 解释项 |

### 注意

- 输出 fp16 字节没有计入 `bytes_in`；
- `rate_mbs` 不是总读写带宽；
- ARM 上 miss 高、IPC 低是重点排查对象。

---

## 4. tokenize

### 做了什么

对 `n` 个文档做稳态 BPE encode：

```text
每个文档 h*w 字节
→ BPE encode
→ 统计 token 数
```

### 为什么这么设计

tokenize 是 serving / Agent 的 prompt encode 路径，和 dataloader 的 decode 不是一回事。  
单独测单核 BPE，给 agent 的 encode 部分提供参照。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `rate_mbs` | 输入语料字节 / 秒 |
| `units_s` / `unit_name` | tokens/s |
| `bytes_in` | n*h*w × iters |
| `checksum` | token 首尾/数量校验 |
| `ipc` / `miss_rate` / `mhz` / `cpu_util` | 解释项 |

### 注意

- 纯 CPU、单线程；
- 语料很小，主要看计算效率，不是内存带宽。

---

## 5. agent

### 做了什么

多线程 serving / Agent 微观模型：

```text
每个 worker = 一个会话
每轮：
  BPE encode prompt
  decode c 步
    每步流式读共享权重
    写本会话 KV
```

### 为什么这么设计

真实 Agent serving 是：

- 多会话并发；
- 共享只读权重；
- memory-bound decode；
- 每会话独立 KV。

用 `n` 个 worker 模拟，可观察：

- 吞吐随核数扩展；
- 内存带宽/缓存压力；
- 绑核是否生效。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `rate_mbs` | 名义共享权重读字节 / 秒 |
| `units_s` / `unit_name` | tokens/s |
| `bytes_in` | n × iters × (weights_bytes×c + prompt_bytes) |
| `cpu_util` | 多线程是否真的在跑 |
| `ipc` / `miss_rate` / `mhz` | 解释项 |

### 参数

```bash
--cpu-range 16-30 --n 15 --c 64 --h 128 --w 128
```

- worker 数 = `--cpu-range` 大小；
- `c` = 每轮 decode 步数；
- 权重 = `n*c*h*w` 个 float，所有会话共享。

### 注意

- `rate_mbs` 是名义权重读取，不是 DRAM 实际带宽；
- 权重可能命中 L3；
- 两边 worker 数必须一致才公平。

---

## 6. numpy-compute

### 做了什么

用 NumPy 做纯 CPU 计算：

```text
matmul
add / mul / exp / tanh
sum / mean / max
```

### 为什么这么设计

大模型 Host 侧还有大量 NumPy/预处理计算。  
这个场景把“单核/多核纯计算”和“设备/拷贝”分开，便于看：

- BLAS 后端；
- 线程扩展；
- 向量化；
- 内存带宽。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `variant` | 算子名 |
| `rate_mbs` | 计算吞吐 |
| `units_s` / `unit_name` | elements/s 或 flops |
| `gflops` | matmul 专用 |
| `shape` | 矩阵/元素规模 |
| `cpu_util` | 线程是否有效 |

### 参数

```bash
--ops matmul,add,mul,exp,tanh,sum
--matrix 2048
--elements 16777216
--cpu-range 16-30
```

### 注意

- 线程数 = `--cpu-range` 大小；
- BLAS 后端不同会极大影响 matmul；
- checksum 对浮点/随机数据不稳定，compare 可能判 null，不能当性能不可比。

---

## 7. codec

### 做了什么

实际业务编解码：

| codec | 内容 |
|---|---|
| base64 | 编码/解码，可多进程分块 |
| gzip | 解压 |
| zstd | 解压，多线程 |
| tar.gz | 解包 + 解压 |
| tar.zst | 解包 + zstd |
| video | ffmpeg 解码/编码 |

### 为什么这么设计

大模型业务不只是矩阵计算，还会有：

- 视频编解码；
- Base64；
- 压缩包解压。

这些是典型 CPU 路径，和 GPU/NPU 无关，适合对比 ARM/x86 的通用计算。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `variant` | base64-encode / zstd-decode / video-encode 等 |
| `rate_mbs` | 处理字节 / 秒 |
| `size_bytes` | 输入数据量 |
| `threads` | 实际线程数 |
| `archive_bytes` | 压缩后大小 |
| `encoded/decoded_bytes` | base64 结果大小 |
| `cpu_util` | 进程 CPU 利用率 |

### 注意

- 不同 codec 的 rate 不能互相平均；
- base64 用进程池，线程数 = CPU 范围（上限 32）；
- video 需要 ffmpeg；
- checksum 随机，compare 可能 null。

---

## 8. h2d / d2h 多 size

### 做了什么

对每个 size：

```text
1K / 32K / 512K / 32M / 512M
```

执行一次 Host→Device 或 Device→Host 拷贝，并 sync。

### 为什么这么设计

单点 33.5MB 不能代表链路：

- 小 size 看延迟/调用开销；
- 中 size 看过渡；
- 大 size 看持续带宽。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `variant` | size 标签 |
| `size_bytes` | 单次拷贝字节 |
| `rate_mbs` | 拷贝带宽 |
| `units_s` / `unit_name` | copies/s |
| `seconds` | 总时间 |
| `host_mem` | pinned |
| `checksum` | 首字节校验 |

### 参数

```bash
--sizes 1K,4K,16K,64K,256K,1M,4M,16M,32M,64M,128M,256M,512M
--backend ascend|ppu
--device N
--cpu-range A-B
```

### 注意

- 必须用 `--sizes`，单 size 入口已移除；
- 不同 size 分开比较，不能平均；
- C 版使用同步 `cudaMemcpy` / `aclrtMemcpy` / `hggcMemcpy`，拷贝返回即完成，不再额外 `device_sync()`；
- 因此测到的是同步拷贝的完成延迟/带宽，不是异步队列峰值吞吐；
- PPU 512M 约 6.5GB/s，是已知大块短板；
- 这组 C 场景 checksum 一致，可比性最好。

---

## 9. pinned

### 做了什么

测 pinned / pageable 主机内存：

```text
alloc
free
h2d
d2h
```

### 为什么这么设计

pinned memory 是 H2D/D2H 的关键：

- 分配/释放有成本；
- pinned vs pageable 带宽差很多；
- 不能把 alloc 时间算进拷贝带宽。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `mode` | alloc / free / copy |
| `direction` | h2d / d2h |
| `size_bytes` | 数据量 |
| `seconds` | 单次操作时间 |
| `host_mem` | pinned / pageable |
| `is_pinned` | alloc 结果是否 pinned |
| `rate_mbs` | copy 吞吐 |

### 注意

- alloc/free 和 copy 必须分开；
- `free` 时间可能只是 allocator 缓存释放，不代表驱动真正归还；
- compare 里 pageable/pinned 必须分开。

---

## 10. pipeline（top20 完整往返）

### 做了什么

对 top20 每个算子、每个典型 shape：

```text
Host 输入准备
→ H2D 激活/索引
→ 设备算子
→ D2H 输出
→ sync
```

记录：

```text
h2d / kernel / d2h 三段 us + 总 us
```

### 为什么这么设计

`torch-ops` 只测设备内算子，不含 H2D/D2H。  
真实“单算子完整往返”必须包含：

```text
Host → Device → Host
```

`pipeline` 就是补这个口径。

### 为什么没有把 20 个算子串成一条链

- top20 的形状/类型不兼容：
  - conv2d 是 4D；
  - embedding 是索引；
  - SDPA 是 4D；
  - matmul 是 2D/3D；
- 强行串起来需要大量 reshape/cast，测到的是“拼接链”，不是单个算子；
- 模型级链路已经有 `graph-layers`，更适合看整块执行。

所以当前采用 **per-op 完整往返**：

```text
每个算子独立 H2D + op + D2H
```

### 权重是否每次 H2D

不。

- 权重/常量预加载到 device；
- 每轮只 H2D 激活/索引；
- 输出 D2H；
- 这样更接近“模型权重常驻、单层输入输出跨 Host”的情况。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `op_name` / `variant` | 算子 + shape |
| `stages` | h2d / kernel / d2h 的 us |
| `stage_total_us` | 三段合计 |
| `rate_mbs` | 输入字节 / 总时间 |
| `size_bytes` | 输入字节 |
| `host_mem` | pinned |
| `pipeline_mode` | per-op |

### 参数

```bash
--ops add,matmul,softmax   # 默认 top20
--op add                   # 只跑单个算子（可选）
```

### 注意

- `kernel` 段仍含 host 下发 + sync，不是纯 kernel；
- 小算子会被 H2D/D2H 和 sync 淹没；
- 不同 op/shape 不能平均。

---

## 11. torch-ops

### 做了什么

top20 算子、每个 6 个典型 shape（共 120 个 op/shape），**只在设备上执行**：

```text
输入已经在 device
→ host 下发
→ device 执行
→ sync
```

### 为什么这么设计

这是设备内算子成本，不含 H2D/D2H。  
用于回答：

- 算子 host 下发多快；
- kernel 多快；
- sync 占多少；
- 不同 op/shape 的差异。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `host_dispatch_us` | 每轮 N 次下发的轮内中位数，再多轮取中位数；min/max/mean/p95 另记 |
| `device_span_us` | 设备 event 跨度 |
| `sync_us` | 单次 sync 等待 |
| `e2e_us` | host_dispatch + sync |
| `host_dispatch_total_us` | N 次循环总下发 |
| `device_loop_span_us` | N 次循环设备跨度 |
| `sync_total_us` | N 次循环同步 |
| `e2e_total_us` | N 次循环总墙钟 |
| `op_name` / `shape` | 算子与形状 |

### 注意

- 不含 H2D/D2H；
- `host_dispatch_us` 是“轮内中位数 + 轮间中位数”，不是单次冷启动样本；不是 kernel 时间；
- 小算子 sync 占主导；
- `repeats` 默认 3；`host_dispatch_samples_us` 保留每轮的轮内中位数；`host_dispatch_round_mean_us`/`round_p95_us` 保留每轮均值/p95。
- checksum 随机，compare 可能 null。

### 11.1 small-ops（CPU 小 shape 场景）

top20 算子、每个 6 个小 shape（共 120 个 op/shape），**强制 CPU 单线程**，用于观察 Python/torch 调用和小 tensor 的 host 侧延迟。

```bash
./run.sh run --scene small-ops --backend cpu --cpu-range 16 --iters 50 --repeats 3 --out small-ops.json
```

- 不初始化 NPU/PPU，不占卡；ARM/x86 CPU 均可运行。
- 输入已经分配到 CPU，`host_dispatch_us` 包含 **Python/torch 调度 + CPU 小算子执行**。
- 计时仍采用：轮内对每次 `fn()` 的 CPU 时间取中位数，多轮再取中位数；记录 min/max/p95/mean。
- `bytes_in` / `rate_mbs` 来自各算子声明的逻辑字节数，和 `torch-ops` 不能直接混比。
- `measure_mode=cpu_sync`、`cpu_mode=true` 标识该场景不是设备下发。
- 小 shape 集合：matmul 32–512；add/mul/relu/gelu/sigmoid/tanh/dropout 1K–256K；softmax/layer_norm 1x128–32x2048；conv2d/pool/embedding/attention 等见 `SMALL_OP_SHAPES`。

---

## 12. graph-layers

### 做了什么

对四种不重复模型块做 graph capture + replay：

```text
transformer
cnn
mlp
attention
```

### 为什么这么设计

真实 serving 常用 CUDA/NPU graph，把每层 per-op dispatch 压成一次 replay。  
所以需要和 `torch-ops` 的 eager 路径分开。

计时方式：

- 先 capture 一次；
- 连续 enqueue N 次 replay，最后只 `sync()` 一次，测实际吞吐；
- 不再每次 replay 后 sync，避免把 host/runtime 同步开销算进每个 graph；
- JSON 额外记录 `per_graph_us`。

### 包含的数据

| 字段 | 含义 |
|---|---|
| `graph_block` | transformer / cnn / mlp / attention |
| `graph_mode` | npu-graph / cuda-graph / eager-fallback |
| `seconds` | replay 总时间 |
| `units_s` / `unit_name` | graphs/s |
| `batch_size` / `seq_len` / `dim` / `heads` | 形状 |
| `graph_hash`（如有） | 图拓扑标识 |

### 注意

- 只和同 block/shape 的 graph 比；
- `eager-fallback` 不是图模式；
- 空图不能当 graph 成绩；
- 不含 H2D/D2H。

---

## 13. 已移除的旧场景

以下已从 CLI 和 C registry 移除：

```text
launch
graph
operator
dispatch
```

替代关系：

| 旧场景 | 新场景 |
|---|---|
| `launch` | `torch-ops`（设备内下发/kernel/sync） |
| `operator` | `pipeline`（top20 完整 H2D+op+D2H） |
| `graph` | `graph-layers` |
| `dispatch` | `pipeline` / `torch-ops` 的下发阶段 |

`h2d` / `d2h` 的 C 实现保留，但只通过 `--sizes` 多 size 包装器使用。

---

## 14. 数据完整性建议

- 每个场景重复 3–5 次取中位数；
- 对比双方 CPU 核数、NUMA、worker 数一致；
- PPU 用 `CUDA_VISIBLE_DEVICES=物理号` 时，`--device` 写 0；
- Python 场景 checksum 随机，不要用 `points=null` 判断性能不可比；
- `pinned` 的 alloc/free 和 copy 分开看；
- `pipeline` 的 stage 仍是 host+sync 粗粒度，纯 kernel 用 `torch-ops` 的 `device_span_us` 或 profiler。
