# Host CPU bench

对比 **x86 / ARM** 上 host 路径的 CPU 能力。第一版只实现 `preprocess`；`h2d` / `d2h` / `launch` / `dataloader` / `pipeline` 已占位，按同一接口加即可。

**分数只看** `rate_mbs`（以及 `seconds`）。`ipc` / `miss_rate` / `mhz` / `cpu_util` 只解释，不要乘进总分。

## 两台机器用同一条命令

把整个 `host_cpu_bench/` 拷到 Linux 上（需要 `gcc`、`make`；可选 `numactl`）。不要拷 Windows 编译产物。

```bash
cd host_cpu_bench
chmod +x run.sh
# 默认绑 CPU0，shape 8x64x128x128，20 次
./run.sh --scene preprocess --cpu 0 --iters 20
```

两边必须相同：`--scene`、`--n --c --h --w`、`--iters`、`--cpu` 用各自空闲的一颗**物理核**。然后只对比输出里的：

```
result scene=preprocess ... seconds=... rate_mbs=... ipc=... miss_rate=... mhz=... cpu_util=...
```

| 字段 | 用途 |
|---|---|
| `rate_mbs` / `seconds` | **排名成绩**（输入 payload MB/s） |
| `samples_s` | 按 batch 计的样本速率 |
| `ipc` `miss_rate` | 算力 stall vs 访存 stall |
| `mhz` | 实测频率（cycles / CPU 时间），不是规格书 |
| `cpu_util` | `<0.2` 说明在等设备/IO，不能当 CPU 算力分 |
| `pmu=unavailable` | 内核禁止计数，成绩仍可用，只是没有 IPC |

可选 `./run.sh --native`：加上 `-march=native`，让各自 ISA（AVX/NEON）发挥作用。跨机对比时要么两边都加，要么都不加。

```bash
./run.sh --list
./run.sh --scene all          # 已实现的会出成绩，占位场景 skipped=1
```

## 加下一个场景（不用改 main）

1. 在 `scenes/` 写 `scene_xxx()`，填 `scene_result`（`bytes_in`、`units_done`、`unit_name`）。
2. 在 `src/registry.c` 的 `SCENES[]` 加一行。
3. 在 `Makefile` 的 `SRC` 里加上该 `.c`（若是新文件）。

H2D/D2H/launch 按 `backend=ascend|cuda` 调各自 memcpy/launch；缺后端就 `skipped=1`，不要用 CPU `memcpy` 冒充 H2D。
