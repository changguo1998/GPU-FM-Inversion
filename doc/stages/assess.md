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
julia scripts/assess.jl <database.h5> <status_N.h5>
```

When `DATA_DIR` is set in the environment, an empty `.decision.txt` is written
into it (converged). Exit code 0 on success.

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

   Intermediate groups are cached by canonical key across objectives. Every matrix
   read from `/intermediates/{key}` is checked against `N_trials` (and expected entry
   count) and transposed unconditionally from C-order `(N_trials, N_entries)` to
   `[N_entries × N_trials]`.

1. **DSL objectives**：从 `/config/objectives` 恢复表达式树；根据 `bases`
   对齐 channel，按 trial 的 `freq_idx` 读取 `/{base}/obs/{freq_idx}/obs`
   （单频带以 `[N_entries × 1]` 列广播，不展开拷贝），并用逐entry台站 `dt`
   换算 `lagCC`。基础运算逐元素执行；派生 `energy`/`rms` 按 trial 跨 entry 归约。
   部分非有限值（如零合成能量/零振幅）记 warning 并交由分层求和跳过；
   若某目标全部结果均非有限则报错退出。

1. **Legacy compose (Level 2 non-DSL)**：在 DSL 目标求值完成后，按 `bases`
   拓扑执行 `Aggregate.COMPOSERS`（如 `StdDev`），可直接消费 Level 1 或 DSL
   基础目标。

1. **Write `/misfits/`**: one dataset per module, shape `[N_entries × N_trials]`,
   replacing any previous value (idempotent).

1. **Persist indices**: `/misfit_index/{ModuleName}` records channel IDs, station
   indices, and whether rows are phase- or channel-indexed, without reducing the
   trial axis.

1. **Hierarchical sum**: sum phase-indexed values within each physical channel, add
   channel-indexed values, sum channels within each station, add native
   station-indexed values, then sum stations into one value per trial. No mean,
   min-max normalization, or objective weighting is applied. Signed Lag contributes
   its absolute value; raw `/misfits/Lag*` remains signed. Individual non-finite
   entries are skipped; trials with zero finite contributions receive `total = Inf`.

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

- Intermediates are cached per canonical key and transposed unconditionally from
  C-order `(N_trials, N_entries)` to `[N_entries × N_trials]` (safe even when
  `N_trials == N_entries`).
- `LagCC` uses per-entry station `dt` from `/station/dt` via `/{Module}/station_idx`.
- DSL observation lookup indexes `/{base}/obs/{freq_idx}/obs` per trial; single-band
  runs broadcast `[N_entries × 1]` columns without materializing `[N_entries × N_trials]`.
- 当前基线注册 XcorrP/S、LagP/S、Psr、PolarityP。Lag 保留方向符号。
- assess does NOT modify `/strategy` or `/trials`.
- Baseline (2026-12-21): hierarchical-sum best trial = (loc_idx=2, 0, 0, 10 km),
  iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s, misfit ≈ 2.06253e-3
  (`0.0020625275112775465`); moment tensor matches true `(30, 60, 90, 0, 0)`.
