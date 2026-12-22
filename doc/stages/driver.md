# Stage: `driver.sh` — Pipeline orchestration

## Role

按固定阶段顺序运行管道，管理 status 目录、迭代决策和日志。

```text
input → [preprocess → forward → assess] → output → report
```

## Usage

```bash
bash driver.sh --data-dir <dir> [--trial-budget <N>] [--magnitude-method <method>]
```

`<dir>/config.jl` 必须存在。`driver.sh` 导出 `DATA_DIR`，创建
`status/`，并将 `input.jl` 生成的 `status_0.h5` 移入该目录。
`--trial-budget <N>` 设置每轮 Cartesian trial 数上限；省略时使用完整搜索空间。
`--magnitude-method <method>` 导出 `FM_MAGNITUDE_METHOD`，覆盖 `output.jl`
震级估计方法（`rms_median`/`rms_mean`/`lsq_median`/`lsq_global`）。

如果 `<dir>/Project.toml` 存在，driver 会优先使用该数据目录的 Julia 环境；
否则使用仓库根环境。这允许不同事例声明自己的 SAC、Green's function 等依赖。

## Loop contract

- `preprocess.jl` 在最新 status 中生成 trials。
- forward 写 `/intermediates`，`assess.jl` 写 `/misfits` 和 `.decision.txt`。
- `.decision.txt` 为空表示收敛；非空表示继续下一轮。
- 当前 assess 第一轮即收敛；多迭代策略待重新设计。

## Backend selection

`FM_FORWARD_EXE` 可指定 CPU-only 或 CUDA build。`FM_FORWARD_BACKEND`、
`FM_CUDA_BATCH_TRIALS` 由 forward 解析，详见 `doc/stages/forward.md`。
`FM_ASSESS_MODULES` 透传给 `assess.jl` 用于选择性重算指定模块，详见
`doc/stages/assess.md`。
`FM_JULIA_THREADS` 控制传给 Julia 阶段的 `--threads`（默认 `auto`）。

## Outputs

- `database.h5`、`status/status_0.h5`、`output.h5`
- `result.toml`、`report.md`、`.decision.txt`
- `driver.log` 及各 Julia stage 日志（含 `assess.log`）
