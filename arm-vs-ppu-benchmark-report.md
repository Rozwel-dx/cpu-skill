# ARM Kunpeng 950 vs PPU ZW-M890P 全场景对比报告

> 测试日期：2026-12-07  
> 代码版本：`8e1cee1`（host_cpu_bench v2，`all-v2` 场景集）  
> 范围：除 SPEC CPU 2017 外的全部场景  
> 原始数据：`bench-arm-final.log`、`bench-ppu-final.log`、`compare1.txt`、`compare2.txt`

---

## 0. 阅读说明

全文统一使用：

```text
ARM = x × PPU
x > 1：ARM 更快
x < 1：ARM 更慢
```

- CPU、h2d/d2h、graph、codec、numpy 使用吞吐/速率计算；
- torch-ops 原始数据是延迟，已换算成速度比：`PPU_time / ARM_time`；
- 本文不直接采用 `compare1/2` 的 points，因为 Python 场景 checksum 随机，gate 会把大量场景判为不可比；详见第 9 节。

---

## 1. 测试环境

| 项 | ARM | PPU |
|---|---|---|
| 主机 | 195.121.9.25 | localhost.localdomain |
| CPU | Kunpeng 950 7592C @ 2.3GHz | Hygon C86-4G (OPN:7490) |
| 架构 | aarch64 | x86_64 |
| sockets | 2 | 2 |
| cores/socket | 96 | 64 |
| threads/core | 2 | 2 |
| 逻辑 CPU | 384 | 256 |
| NUMA | 4 | 8 |
| L3 | 约 546MB | 16MB |
| 内存 | 2304GB DDR5-5600 | 1536GB DDR5-4400 |
| OS | openEuler 24.03 LTS-SP3 | Alibaba Cloud Linux V3 |
| gcc | 12.3.1 | 13.3.0 |
| build.native | false | false |
| Python | 3.11.6 | 3.12.3 |
| numpy | 1.24.3 | 2.3.5 |
| torch | 2.10.0 + torch_npu | 2.13.0 PPU（CUDA 兼容层） |
| 设备 | Ascend950DT，NPU7 | ZW-M890P，物理 PPU2 → 逻辑 0 |

### 参数

| 项 | ARM | PPU |
|---|---|---|
| CPU 范围 | 16-30（15 个逻辑核） | 64-79（16 个逻辑核） |
| agent | 15 worker | 16 worker |
| link CPU 范围 | 0-3 | 64-67 |
| C iters | 20 | 20 |
| 设备 | NPU7 | 物理 PPU2，逻辑 0 |
| numpy | 2048 / 16M，3 iter | 同 |
| codec | 128M | 同 |
| torch-ops | top20，3 iter | 同 |
| graph | 4 block，3 iter | 同 |
| pinned | 5 size，20 iter | 同 |
| pipeline | add，32M | 同 |

> **注意：ARM 是 15 个逻辑核，PPU 是 16 个。** agent 的总量不能直接横比，必须看每 worker；numpy/codec 也少了约 6% 线程。

---

## 2. CPU 场景

| 场景 | ARM | PPU | **ARM = x × PPU** |
|---|---:|---:|---:|
| dataloader | 13,863.2 MB/s | 13,061.8 MB/s | **1.061×** |
| preprocess | 1,057.9 MB/s | 1,980.9 MB/s | **0.534×** |
| tokenize | 219.5 MB/s | 183.7 MB/s | **1.195×** |
| agent 总量 | 56,692.8 MB/s（15 worker） | 51,393.7 MB/s（16 worker） | **1.103×** |
| agent 每 worker | 3,779.5 MB/s | 3,212.1 MB/s | **1.177×** |
| **CPU 总分** | 81.1 | 92.4 | **0.878×** |

### 解读

- **dataloader：ARM 1.061× 略快**  
  ARM IPC 3.898 vs PPU 3.426。
- **preprocess：ARM 只有 PPU 的 0.534×，即 PPU 快 1.87×**  
  ARM IPC 0.807、miss 57.8%；PPU IPC 2.113、miss 0。  
  这是 ARM 最大的 CPU 短板。
- **tokenize：ARM 1.195× 更快**  
  ARM IPC 4.875 vs PPU 3.651。
- **agent：每 worker ARM 1.177× 更快**  
  agent 总量受 15 vs 16 worker 影响；按每 worker 算 ARM 更强。
- **CPU 总分：ARM 0.878× PPU**，PPU 约 1.14×，主要由 preprocess 拉开。

---

## 3. NumPy 纯计算

| 算子 | ARM | PPU | **ARM = x × PPU** |
|---|---:|---:|---:|
| matmul | 996.7 MB/s | 4,019.9 MB/s | **0.248×** |
| add | 18,144.7 | 15,482.9 | **1.172×** |
| mul | 18,836.1 | 15,207.3 | **1.239×** |
| exp | 2,379.7 | 2,509.4 | **0.948×** |
| tanh | 2,799.8 | 2,565.5 | **1.091×** |
| sum | 11,222.3 | 13,709.0 | **0.819×** |

### 解读

- **matmul：ARM 只有 PPU 的 0.248×，PPU 快约 4.03×**  
  差异远大于 15 vs 16 线程，需检查 BLAS 后端/向量化；建议在 ARM 上执行 `numpy.show_config()`。
- add / mul / tanh：ARM 更快，约 **1.09–1.24×**。
- exp 基本持平，ARM **0.948×**。
- sum：ARM **0.819×**。

---

## 4. codec

| codec | ARM | PPU | **ARM = x × PPU** |
|---|---:|---:|---:|
| base64-encode | 339.1 MB/s | 430.4 MB/s | **0.788×** |
| base64-decode | 444.0 | 738.6 | **0.601×** |
| gzip-decode | 333.2 | 163.0 | **2.045×** |
| zstd-decode | 5,121.1 | 3,468.6 | **1.476×** |
| tar.gz-decode | 301.6 | 159.3 | **1.893×** |
| video-decode | 22.6 | 32.3 | **0.699×** |
| video-encode | 7.76 | 10.46 | **0.742×** |

### 解读

- **ARM 强在压缩/解压**：
  - gzip **2.045×**
  - zstd **1.476×**
  - tar.gz **1.893×**
- **PPU 强在 base64 和视频**：
  - base64 decode ARM 只有 **0.601×**
  - video decode/encode 约 **0.70–0.74×**

---

## 5. h2d 多 size

| size | ARM | PPU | **ARM = x × PPU** |
|---|---:|---:|---:|
| 1K | 28.3 MB/s | 104.6 | **0.271×** |
| 32K | 1,652.2 | 2,949.2 | **0.560×** |
| 512K | 2,118.7 | 17,275.6 | **0.123×** |
| 32M | 30,557.9 | 20,092.7 | **1.521×** |
| 512M | 24,139.0 | 9,062.4 | **2.664×** |

---

## 6. d2h 多 size

| size | ARM | PPU | **ARM = x × PPU** |
|---|---:|---:|---:|
| 1K | 3.8 MB/s | 103.8 | **0.037×** |
| 32K | 1,507.3 | 3,076.3 | **0.490×** |
| 512K | 2,035.6 | 18,695.1 | **0.109×** |
| 32M | 29,153.4 | 19,536.6 | **1.492×** |
| 512M | 22,769.3 | 8,865.2 | **2.568×** |

### 交叉曲线

- **1K–512K：PPU 强很多**，ARM 只有 **0.037–0.560×**；
- **32M/512M：ARM 强**，约 **1.49–2.66×**；
- PPU 512M 只有 **约 9GB/s**，是明确短板；
- 这组 C 场景 checksum 一致、method/host_mem 相同，**可比性最好**。

---

## 7. graph-layers

| block | ARM | PPU | **ARM = x × PPU** |
|---|---:|---:|---:|
| attention | 1,851.9 | 5,103.4 | **0.363×** |
| cnn | 1,769.6 | 5,027.7 | **0.352×** |
| mlp | 1,642.5 | 5,403.9 | **0.304×** |
| transformer | 1,672.6 | 2,794.2 | **0.598×** |

单位：graphs/s。

### 解读

- ARM 是 PPU 的 **0.304–0.598 倍**；
- 即 **PPU 快 1.67–3.29×**；
- PPU 四个 block 都是 `cuda-graph`，不是 eager fallback；
- ARM 是 `npu-graph`。

---

## 8. torch-ops 代表项

> 数据来自 `compare2`，为 `iters=1` 子集；最终 `all-v2` 是 `iters=3`。以下倍数用于方向，不是最终正式数值。

| 算子 | ARM 时间 | PPU 时间 | **ARM 速度 = x × PPU** |
|---|---:|---:|---:|
| matmul 1024 | 0.4607 ms | 0.2819 ms | **0.612×** |
| matmul 2048 | 2.432 ms | 0.7089 ms | **0.291×** |
| add 4M | 1.104 ms | 0.3739 ms | **0.339×** |
| add 16M | 0.6114 ms | 0.6022 ms | **0.985×** |
| softmax 32×4096 | 0.1906 ms | 0.0733 ms | **0.385×** |
| layer_norm 32×4096 | 0.2811 ms | 0.1172 ms | **0.417×** |
| conv2d 1×3×224×224 | 0.4307 ms | 0.4172 ms | **0.969×** |
| conv2d 1×64×56×56 | 0.2784 ms | 0.2176 ms | **0.782×** |
| max_pool2d | 0.2571 ms | 0.0838 ms | **0.326×** |
| avg_pool2d | 0.2907 ms | 0.0611 ms | **0.210×** |
| dropout 4M | 0.6360 ms | 0.1341 ms | **0.211×** |
| cat 2048 | 0.6355 ms | 0.1497 ms | **0.236×** |
| SDPA 1×8×512×64 | 0.3676 ms | 0.2546 ms | **0.693×** |
| transpose 2048 | 0.0452 ms | 0.0293 ms | **0.649×** |
| index_select 100k×64 | 0.6621 ms | 0.2805 ms | **0.424×** |
| embedding 32×1024 | 0.3245 ms | 0.2785 ms | **0.858×** |

### 解读

- **torch-ops 基本是 PPU 全面领先**；
- ARM 只有 `add 16M`、`conv2d 3×224` 基本打平，约 **0.97–0.99×**；
- 其它大多在 **0.21–0.86×**，即 PPU 快 **1.2–4.8×**。

---

## 9. pinned / pipeline

### pinned

**不建议使用本次 pinned 数据下结论。**

- `compare` 把 pageable 和 pinned 合并成同一个 key，显示 `host_mem=pageable+pinned`；
- Python pinned 的 h2d/d2h 是异步拷贝，出现 **556GB/s、100GB/s** 这类不可能结果，说明计时/同步不完整；
- 真正可信的是 C 的 `h2d/d2h` 多 size，不是 pinned 里的 h2d/d2h。

### pipeline

```text
ARM = 9.60 × PPU（速率）
```

但这个数**不建议用**：

- checksum 不同；
- PPU 13.5ms vs ARM 1.4ms，和 32M add 的预期不符；
- 计时/同步还有问题。

---

## 10. `compare1/2` 为什么不直接可用

`compare1/2` 里大量 `points=None`，原因是：

1. **Python 场景 checksum 随机**
   - codec 用 `os.urandom`；
   - numpy / torch 用随机数组；
   - graph 用随机权重；
   - 两边 checksum 必然不同，`compare` 判“执行路径/工作量不一致”。

2. **agent 没有配对**
   - ARM `n=15`，PPU `n=16`；
   - work key 不同，`compare` 把它们当成两个独立场景；
   - 所以 MT 100/100 是假象。

3. **pinned 合并了 pageable 和 pinned**
   - work key 没有区分 `host_mem` 的 pageable/pinned 组合。

4. **pipeline checksum 随机**
   - points 为 null。

因此：

- **CPU 总分 92.4 vs 81.1 可以参考**（C 场景 checksum 一致）；
- **codec/numpy/torch/graph/pinned/pipeline 的 points 不能参考**；
- 本文的倍数表是基于原始 `rate_mbs` / `seconds` 手工重算的。

---

## 11. 优势 / 劣势

### ARM / Kunpeng 950

**优势**

- dataloader、tokenize 单核更强；
- agent 每 worker 强约 18%；
- gzip / zstd / tar.gz 解压明显更快；
- h2d/d2h **32M/512M 大块**更强；
- L3 546MB、DDR5-5600、2.3TB 内存。

**劣势**

- preprocess 慢 1.87×，miss 57.8%，是最大短板；
- numpy matmul 慢 4×，需要查 BLAS/向量化；
- 小/中块 h2d/d2h 明显弱于 PPU；
- graph-layers 慢 1.67–3.29×；
- 多数 torch 设备算子慢于 PPU；
- 本次只开了 15 个逻辑核，与 PPU 16 不完全对齐。

### PPU / Hygon + ZW-M890P

**优势**

- CPU 总分 92.4 vs 81.1，约 1.14×；
- preprocess 快 1.87×；
- numpy matmul 快 4.03×；
- base64、视频编解码更快；
- h2d/d2h **1K–512K 小/中块**强很多；
- graph-layers 快 1.67–3.29×；
- 多数 torch 设备算子更快；
- PPU torch 通过 CUDA 兼容层已经跑通。

**劣势**

- dataloader、tokenize 略慢；
- agent 每 worker 慢约 18%；
- gzip/zstd/tar.gz 解压慢；
- h2d/d2h **32M/512M 大块**明显弱，512M 只有约 9GB/s；
- pinned/pipeline 计时还有问题；
- compare checksum gate 把大量 Python 场景判成不可比。

---

## 12. 最终结论

1. **没有单方面赢家。**
   - PPU 赢 CPU 总分、preprocess、numpy matmul、base64/video、小中块拷贝、graph、多数 torch 算子；
   - ARM 赢 dataloader/tokenize、agent 每 worker、gzip/zstd/tar、大块 h2d/d2h。

2. **CPU 总分 PPU 1.14× ARM**，但主要是 preprocess 1.87× 拉开的；如果 ARM 修好 preprocess，差距会大幅缩小。

3. **agent 不能看 100/100**：ARM 15 worker vs PPU 16 worker，没有配对；按每 worker 算 ARM 反而快 18%。

4. **设备侧是交叉曲线：**
   - PPU 小/中块强；
   - ARM 大块强；
   - PPU 512M 9GB/s 是明确短板。

5. **`compare1/2` 的 points=None 不是性能差**，是 checksum gate 对随机 Python 场景不适用。

---

## 13. 建议

1. **严格对齐 CPU 核数**
   - ARM 改为 `--cpu-range 16-31`（16 逻辑核）；
   - agent 两边都 16 worker。

2. **修 compare 的 checksum 门槛**
   - Python/floating 场景不应把随机 checksum 当硬门槛；
   - 或固定输入/种子，让 checksum 可复现。

3. **pinned 分开 pageable/pinned**
   - work key 加入 `host_mem`；
   - 修同步，避免异步拷贝被计成 0 时间。

4. **pipeline 单独查 PPU 13.5ms**
   - 先确认是同步问题还是设备算子本身慢。

5. **每场景重复 3–5 次取中位数**，当前是单次。

6. **torch-ops 正式对比用最终 `all-v2` 的 iters=3 数据**，本文部分代表项来自 `iters=1` 子集。

---

## 附录：一句话版

> **PPU 在 CPU 单核总分、preprocess、numpy matmul、base64/video、小中块拷贝、graph 和多数 torch 算子上领先；ARM 在 dataloader/tokenize、agent 每 worker、压缩解压和大块 H2D/D2H 上领先。当前 compare 的很多 null 是 checksum 门槛造成的，不是真实“不可比”。**


---

## 14. 新增：torch 算子分步计时

`compute_bench.py` 的 `torch-ops` 现在每个算子/每个 shape 额外记录：

| 字段 | 含义 |
|---|---|
| `host_dispatch_us` | 单次调用从 host 发起到 API 返回的时间 |
| `device_span_us` | 用 `torch.cuda.Event` / `torch.npu.Event` 测的单次设备时间跨度 |
| `sync_us` | 单次调用后 `synchronize()` 的等待时间 |
| `e2e_us` | 单次 `host_dispatch_us + sync_us` |
| `host_dispatch_total_us` | N 次循环的总下发时间 |
| `device_loop_span_us` | N 次循环的设备事件跨度 |
| `sync_total_us` | N 次循环后的同步等待 |
| `e2e_total_us` | N 次循环的总墙钟 |

`report` / `compare` 会为 torch 场景额外打印：

```text
steps(us): dispatch=...  device_span=...  sync=...  e2e=...
```

### 示例（ARM NPU7，iters=3）

| 算子 | dispatch | device_span | sync | e2e |
|---|---:|---:|---:|---:|
| add 4M | 166.8 us | 399.4 us | 438.6 us | 605.4 us |
| add 16M | 28.5 us | 5.2 us | 368.4 us | 396.8 us |
| matmul 1024 | 65.7 us | 5.4 us | 471.2 us | 536.9 us |
| matmul 2048 | 71.2 us | 5.7 us | 557.7 us | 628.9 us |

说明：

- `sync_us` 在很小算子上会占主导，这是正常现象；
- `device_span_us` 是事件跨度，可能包含 host 下发间隙，不是绝对纯 kernel 时间；要更纯的 kernel 时间用 `torch.profiler`；
- 单次 `host_dispatch_us` 第一次可能受冷启动影响，N 次循环的 `host_dispatch_total_us / iters` 更稳。

### 复现

```bash
./run.sh run --scene torch-ops --backend npu --device 7 \
  --ops add,matmul --iters 3 --cpu-range 16-30 \
  --out torch-steps.json
```

PPU：

```bash
CUDA_VISIBLE_DEVICES=2 ./run.sh run --scene torch-ops --backend ppu --device 0 \
  --ops add,matmul --iters 3 --cpu-range 64-79 \
  --out torch-steps-ppu.json
```
