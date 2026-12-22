# Stage: `scripts/assess.jl` — Misfit Extraction, Composition, Convergence

## Role

Runs once per iteration (preprocess → forward → **assess**). Reads the raw
intermediates from `status_N.h5:/intermediates/`, transforms them into misfit
matrices (Level 1 extractors), aggregates composed modules (Level 2 composers),
and writes channel/native-entry objective values to `status_N.h5:/misfits/`.
Aggregation is a separate channel → station → trial summation under `/aggregate/`.
Also emits the iteration convergence decision consumed by `driver.sh`.

## Usage

```bash
julia scripts/assess.jl [--modules Mod1,Mod2,...] <database.h5> <status_N.h5>
```

When `DATA_DIR` is set in the environment, `assess.log` is written via
`StageLog` and an empty `.decision.txt` is written into it (converged). Exit
code 0 on success.

Optional `--modules` (or env `FM_ASSESS_MODULES`, CLI takes precedence) selects
a subset of `/config/misfit_modules` to evaluate and aggregate without rerunning
`forward`. Existing `/misfits` is replaced on write so no stale datasets remain.

Optional environment variable `FM_ASSESS_CHUNK_TRIALS` controls the trial chunk
size for multithreaded DSL evaluation (positive integer, default `16384`).

## Inputs

| File | Used for |
|---------------|------------------------------------------------------------------------|
| `database.h5` | `/config` (module list + params), `/station`, `/{Module}/station_idx` |
| `status_N.h5` | `/intermediates/{key}/` (read), `/trials` (count), `/misfits/` (write) |

## Processing

1. **Read context**: config modules, stations, trial count.

1. **Level 1 — extract (non-DSL)**: for each non-DSL non-composed module, map its
   `(operator, output)` to an extractor in `Aggregate.EXTRACTORS`:

   | (operator, output) | Extraction |
   |-----------------------|------------------------------------------------------------|
   | `(:Xcorr, :cc_max)` | `1 .− cc_max` (normalized-CC misfit) |
   | `(:Xcorr, :best_lag)` | `best_lag · dt` (per-entry station `dt`, seconds) |

   Intermediate fields are loaded lazily by `(key, field)` in their raw HDF5
   `(N_trials, N_entries)` layout (unused datasets are never read), checked
   against `N_trials` and expected entry count, and reused across objectives
   within one shared read-only HDF5 handle pair. Legacy non-DSL extractors
   transpose via a multithreaded L1-tiled helper.

1. **DSL objectives**：从 `/config/objectives` 恢复表达式树；按完整波形签名
   （`phase`/`channel`/`band`/`trim`/`filter_order`/`max_lag_periods`）解析
   基础模块，支持跨震相、跨频带自由组合（如 P `0.5–2.0 Hz` + S `0.1–0.5 Hz`）。
   先在主线程对齐 channel、按需加载所需中间量字段、按基础模块本地频带索引
   `local_band_idx` 预计算观测原语和合成 `RMSOp` 样本数（固定单频带或单
   `freq_idx` 运行以 `[N_entries × 1]` 列广播，不展开拷贝），再按
   `FM_ASSESS_CHUNK_TRIALS`（默认 `16384`）分块多线程并行调用
   `Misfit.evaluate_pipeline`（含子树 CSE 去重缓存）并用 L1 分块 gather 转置
   写入输出矩阵。`lagCC` 按逐entry台站 `dt` 换算；基础运算逐元素执行，派生
   `energy`/`rms` 按 trial 跨 entry 归约。部分非有限值（如零合成能量/零振幅）
   记 warning 并交由分层求和跳过；若某目标全部结果均非有限则报错退出。
   所有中间量与观测缓存都在进入聚合前释放。

1. **Legacy compose (Level 2 non-DSL)**：在 DSL 目标求值完成后，按 `bases`
   拓扑执行 `Aggregate.COMPOSERS`（如 `StdDev`），可直接消费 Level 1 或 DSL
   基础目标。

1. **Hierarchical sum**: sum phase-indexed values within each physical channel, add
   channel-indexed values, sum channels within each station, add native
   station-indexed values, then sum stations into one value per trial. No mean,
   min-max normalization, or objective weighting is applied. Signed Lag contributes
   its absolute value; raw `/misfits/Lag*` remains signed. Individual non-finite
   entries are skipped; trials with zero finite contributions receive `total = Inf`.

1. **Write `/misfits/`, `/misfit_index/`, `/aggregate/`**: written in a single
   `r+` HDF5 transaction (replacing previous groups, idempotent).

   - `/misfits/`: one dataset per module, shape `[N_entries × N_trials]`.
   - `/misfit_index/{ModuleName}`: channel IDs, station indices, and whether
     rows are phase- or channel-indexed, without reducing the trial axis.
   - `/aggregate/`: channel- and station-level decompositions plus final `total`.

1. **Convergence decision**: current implementation converges on the first
   iteration (writes an empty `.decision.txt`). The multi-iteration strategy
   is pending redesign; see `doc/roadmap.md`.

## Outputs

### `status_N.h5:/misfits/{ModuleName}`

| Dataset | Type | Shape | Description |
|------------------------------------------|---------|--------------------------|----------------------------|
| `XcorrP/S`, `LagP/S`, `Psr`, `PolarityP` | Float64 | `[N_entries × N_trials]` | per-objective value matrix |

### `{DATA_DIR}/.decision.txt`

Empty file = converged (driver exits the loop). Non-empty = continue.

### `status_N.h5:/aggregate`

`channel/{phase_sum,direct_sum,total}` contains the channel-level decomposition;
`station/{channel_sum,direct_sum,total}` contains the station-level decomposition;
`total` contains the final sum per trial.

## Notes

- Intermediate fields are loaded lazily by `(key, field)` and kept in raw
  `(N_trials, N_entries)` layout until L1-tiled chunk gather into
  `[N_entries × N_trials]` (safe even when `N_trials == N_entries`).
- `evaluate_pipeline` memoizes identical subtrees (CSE) per invocation, avoiding
  duplicate computation of shared expressions such as `p_synthetic_signed`.
- `LagCC` uses per-entry station `dt` from `/station/dt` via `/{Module}/station_idx`.
- DSL observation lookup indexes `/{base}/obs/{freq_idx}/obs` per trial; single-band
  runs broadcast `[N_entries × 1]` columns without materializing `[N_entries × N_trials]`.
- Logs timing breakdown (`total`, `eval`, `aggregate`, `write`, `threads`) and
  writes `assess.log` via `StageLog` when `DATA_DIR` is set.
- 当前基线注册 XcorrP/S、LagP/S、Psr、PolarityP。Lag 保留方向符号。
- assess does NOT modify `/strategy` or `/trials`.
- Baseline (2026-12-21): hierarchical-sum best trial = (loc_idx=2, 0, 0, 10 km),
  iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s, misfit ≈ 2.06253e-3
  (`0.0020625275112775465`); moment tensor matches true `(30, 60, 90, 0, 0)`.
