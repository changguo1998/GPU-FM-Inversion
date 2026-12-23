# Stage: `driver.sh` — Pipeline orchestration

## Role

按固定阶段顺序运行管道，管理 status 目录、迭代决策和日志。

```text
input → [preprocess → (forward | assess [stream]) | (forward → assess [cached])] → output → report
```

## Usage

```bash
bash driver.sh --data-dir <dir> [--run-dir <dir>] [--skip-input] \
    [--mode stream|cached] [--save-level compact|full] [--top-k <K>] \
    [--trial-budget <N>] [--magnitude-method <method>]
```

`<dir>/config.jl` 必须存在（除非 `--skip-input`）。`driver.sh` 导出 `DATA_DIR`
与 `RUN_DIR`（默认等于 `DATA_DIR`），支持多轮重算共用只读 `database.h5` 而隔离
各轮 `status/` 与输出。

- `--mode stream`（默认）：通过 `FMSTRM01` 二进制管道将 `forward --stream-stdout` 直接接入 `assess.jl --stream-stdin`，不落盘 `intermediates_{N}.h5`。
- `--mode cached`：保留两步执行并原子写入 `status/intermediates_{N}.h5` 便于离线检查或重复调参重算。
- `--save-level compact|full`（默认 `compact`）与 `--top-k <K>`（默认 `100`）透传给 `assess.jl`。
- `--trial-budget <N>` 设置每轮 Cartesian trial 数上限；省略时使用完整搜索空间。
- `--magnitude-method <method>` 导出 `FM_MAGNITUDE_METHOD`，覆盖 `output.jl` 震级估计方法。

如果 `<dir>/Project.toml` 存在，driver 会优先使用该数据目录的 Julia 环境；
否则使用仓库根环境。这允许不同事例声明自己的 SAC、Green's function 等依赖。

## Loop contract

- `preprocess.jl` 读取 `strategy_{N}.h5` 并原子写入紧凑 `plan_{N}.h5`。
- `forward`（stream 或 cached）产生中间量，`assess.jl` 原子写入 `assess_{N}.h5` 与 `.decision.txt`。
- `.decision.txt` 为空表示收敛；非空表示继续下一轮。
- 当前 assess 第一轮即收敛；多迭代策略待重新设计。

## Backend selection

`FM_FORWARD_EXE` 可指定 CPU-only 或 CUDA build。`FM_FORWARD_BACKEND`、
`FM_FORWARD_PRECISION`、`FM_CUDA_BATCH_TRIALS` 由 forward 解析，详见 `doc/stages/forward.md`。
`FM_ASSESS_MODULES`、`FM_ASSESS_CHUNK_TRIALS` 透传给 `assess.jl`，详见 `doc/stages/assess.md`。
`FM_JULIA_THREADS` 控制传给 Julia 阶段的 `--threads`（默认 `auto`）。

## Outputs

- `<DATA_DIR>/database.h5`、`<DATA_DIR>/status/strategy_0.h5`（静态输入）
- `<RUN_DIR>/status/plan_0.h5`、`<RUN_DIR>/status/assess_0.h5`（及 cached 模式下的 `intermediates_0.h5`）
- `<RUN_DIR>/output.h5`、`result.toml`、`report.md`、`.decision.txt`
- `<RUN_DIR>/driver.log` 及各 Julia stage 日志（含 `assess.log`）
