# Stage: `scripts/assess.jl` — Misfit Extraction, Composition, Convergence

## Role

Runs once per iteration (preprocess → forward → **assess**). Consumes raw
intermediates either from `stdin` (`--stream-stdin`, `FMSTRM01` binary pipe) or
chunk-by-chunk from `intermediates_N.h5`, runs DSL/extractor/composer evaluation
and hierarchical aggregation inside each chunk with reusable buffers, tracks
Top-K candidates deterministically, and atomically writes immutable `assess_N.h5`.
Default `--save-level compact` stores only 1D `/aggregate/total` and `/top_k/*`
(keeping peak RAM low on 100M-trial events); `--save-level full` additionally
streams full `/misfits/*` and `/aggregate/{channel,station}/*` matrices directly
to disk.

## Usage

```bash
# Cached mode
julia scripts/assess.jl [--modules M1,M2,...] [--save-level compact|full] \
    [--top-k K] <database.h5> <plan_N.h5> <intermediates_N.h5> <assess_N.h5>

# Stream pipe mode (used by driver.sh --mode stream)
forward --stream-stdout <database.h5> <plan_N.h5> | \
    julia scripts/assess.jl --stream-stdin [--modules M1,M2,...] \
        [--save-level compact|full] [--top-k K] <database.h5> <plan_N.h5> <assess_N.h5>
```

When `RUN_DIR` (or `DATA_DIR`) is set, `assess.log` is written via `StageLog`
and an empty `.decision.txt` is written into it (converged). Exit code 0 on success.

Optional `--modules` (or env `FM_ASSESS_MODULES`, CLI takes precedence) selects
a subset of `/config/misfit_modules`; in stream mode, unused streamed groups are
still drained cleanly to prevent `EPIPE`. Optional `--save-level` (or
`FM_ASSESS_SAVE_LEVEL`, default `compact`), `--top-k` (or `FM_ASSESS_TOP_K`,
default `100`), and `FM_ASSESS_CHUNK_TRIALS` (default `16384`) control
persistence and chunk size.

## Inputs

| File | Used for |
|---|---|
| `database.h5` | `/config` (module list + params), `/station`, `/{intermediate_key}/{channel_id,station_idx,obs}` |
| `plan_N.h5` | virtual `/plan` (`N_trials`, `iteration`, O(1) `decode_freq_idx`) |
| `intermediates_N.h5` or `stdin` | `cc_max`, `best_lag`, optional `syn_energy`/`amp_scale`/`sign_scale` |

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

1. **Write immutable `assess_N.h5`**: atomically committed via `.tmp.<pid>` → `rename`.

   - Always writes `/meta`, `/misfit_index`, `/aggregate/channel/{channel_id,station_idx}`, `/aggregate/total`, and `/top_k/{trial_idx,total,station_total,misfits/*,intermediates/*/{cc_max,best_lag}}`.
   - With `--save-level full`, streams `/misfits/*` and `/aggregate/{channel,station}/*` chunk-by-chunk directly to the temp file during the loop.

1. **Convergence decision**: current implementation converges on the first
   iteration (writes an empty `.decision.txt`). The multi-iteration strategy
   is pending redesign; see `doc/roadmap.md`.

## Outputs

### `assess_N.h5:/top_k` (always persisted)

Sorted deterministically by `(total, trial_idx)` ascending; contains `trial_idx`,
`total`, `station_total`, `misfits/{ModuleName}`, and `intermediates/{key}/{cc_max::Float32,best_lag::Int32}`.

### `assess_N.h5:/misfits/{ModuleName}` (only `--save-level full`)

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `XcorrP/S`, `LagP/S`, `Psr`, `PolarityP` | Float64 | `[N_entries × N_trials]` | per-objective value matrix |

### `{RUN_DIR}/.decision.txt`

Empty file = converged (driver exits the loop). Non-empty = continue.

### `assess_N.h5:/aggregate`

`total` (`Float64[N_trials]`) is always persisted. In `--save-level full`,
`channel/{phase_sum,direct_sum,total}` and `station/{channel_sum,direct_sum,total}`
are also streamed.

## Notes

- Stream mode pre-allocates reusable `(n_mt, n_phases)` buffers per group matching
  C++ row-major `[n_phases × n_mt]` with zero transpose, and validates `FMSTRM01`
  preamble, `CMBO` frame headers, and `ENDS` sentinel without reading past `ENDS`.
- Truncated or corrupted streams fail loudly without leaving target or `.tmp.*` files.
- `evaluate_pipeline` memoizes identical subtrees (CSE) per invocation.
- `LagCC` uses per-entry station `dt` from `/station/dt` via `/{key}/station_idx`.
- Logs timing breakdown (`total`, `eval`, `aggregate`, `write`, `threads`) and
  writes `assess.log` via `StageLog` when `RUN_DIR` (or `DATA_DIR`) is set.
- Baseline (2026-12-23): hierarchical-sum best trial = (loc_idx=2, 0, 0, 10 km),
  iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s, misfit ≈ 3.62316e-3
  (`0.0036231623414367305`); moment tensor matches true `(30, 60, 90, 0, 0)`.
