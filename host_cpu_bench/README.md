# Host CPU bench

入口只有 `./run.sh`，用子命令区分功能。

```bash
./run.sh run --scene preprocess --cpu 0 --iters 20 --label w24 --out w24.json
# 压测前采样绑定核占用，默认 >5% 告警；更严用 --busy-pct 1，超限退出加 --fail-if-busy
./run.sh report w24.json                 # 读一份：指标详解 + 绝对值 + 点评（不打相对分）
./run.sh compare w24.json xeon.json      # 两台及以上：0–100 分 + 其余指标点评
./run.sh glossary                        # 只看指标含义
./run.sh list
```

**分数只看** `rate_mbs`（以及 `seconds`）。`ipc` / `miss_rate` / `mhz` / `cpu_util` 只解释，不进总分。

两边必须相同：`--scene`、`--n --c --h --w`、`--iters`；`--cpu` 用各自空闲的一颗物理核。可选 `--native`（`-march=native`），要么两边都加，要么都不加。

## 加下一个场景（不用改入口）

1. 在 `scenes/` 写 `scene_xxx()`，填 `scene_result`（`bytes_in`、`units_done`、`unit_name`）。
2. 在 `src/registry.c` 的 `SCENES[]` 加一行。
3. 新 `.c` 写入 `Makefile` 的 `SRC`。

H2D/D2H/launch 按 `backend=ascend|cuda` 调各自 memcpy/launch；缺后端就 `skipped=1`，不要用 CPU `memcpy` 冒充 H2D。
