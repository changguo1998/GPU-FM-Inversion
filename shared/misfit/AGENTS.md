# AGENTS.md — Misfit module (`shared/misfit/`)

## Role

Per-module preprocessing for misfit computation. Each module is a template
included inside a dynamically-created Config inner module at pipeline init.
Provides single-trace `preprocess()` and batch `process()` functions.

Active objectives: Xcorr P/S, signed Lag P/S, PSR and normalized polarity. PSR and polarity reuse XCorr windows/reductions; their legacy standalone preprocessing templates remain compatibility code, not the active path. CAP cancelled.

## Files

| File | Module | Role |
|----------------------------|------------|-----------------------------------------------------------------------------------------------|
| `src/Misfit.jl` | Misfit | Package entry, wraps Xcorr/Polarity/Psr as sub-modules |
| `src/Expressions.jl` | Misfit | 目标函数表达式节点与 Julia 基础运算构图 |
| `src/Operators.jl` | Misfit | 六个目标函数算子的 CPU 参考实现 |
| `src/PipelineEvaluator.jl` | Misfit | 从 forward 原语矩阵通用解释表达式；基础运算逐元素，派生 `energy`/`rms` 按 trial 跨 entry 归约 |
| `src/Expression.jl` | Expression | 通用组合目标的编译标记 |
| `src/Xcorr.jl` | XCorr | Cross-correlation misfit - bandpass + trim + outputs() |
| `src/Psr.jl` | Psr | Legacy PSR plugin compatibility code |

## 目标函数算子

- `maxCC` / `lagCC`：最大 signed 归一化互相关及对应采样点 lag。
- `energy`：波形采样值平方和。
- `ampScale`：半峰峰值，`(maximum(x) - minimum(x)) / 2`。
- `signScale`：`x[min(argmin(x), argmax(x))]` 的符号。
- `rms`：均方根振幅，`sqrt(energy(x) / length(x))`。

六个算子对数值输入立即计算；对 `input(:name)` 或波形数据源节点返回
`CallNode`。`observed(P/S; band, window, channel, filter_order)` 和 `synthetic(...)`
创建波形数据源（`band` 支持单频带 `(lo, hi)` 或候选频带列表 `[(lo1, hi1), ...]`，
单元素列表归一化为 `NTuple{2, Float64}`；可用 `waveform_bands(node)` 读取）。表达式支持 `+`、`-`、`*`、`/`、`^`、`abs2`、`abs`、`log`、`log10` 和
`sign`。`evaluate(expr, inputs)` 使用输入名到数值的字典执行表达式。
`encode_expression` / `decode_expression` 在表达式节点与递归字典之间转换，供
HDF5 `/config/objectives` 持久化（单频带存 `[2]` 向量，多频带存 `[K × 2]` 矩阵）。

编译器将根 `maxCC`/`lagCC` 目标注册为 XCorr 基础计算，其余合法表达式编译为通用 `Expression`。数值版 `maxCC`/`lagCC` 的 lag 单位为采样点；波形 DSL 的 `maxlag` 单位为主频周期数，管道内 `lagCC` 求值为秒。

## `process()` return format

All modules return a `Dict` mirroring the HDF5 schema for direct writing
to `database.h5`. The caller (`input.jl` or a generic Dict→HDF5 writer)
iterates the Dict and writes each key path to the corresponding HDF5 group/dataset.

### XCorr

```
Dict(
    "channel_id"      => String[N_entries],
    "station_idx"     => Int32[N_entries],
    "obs" => Dict(
        freq_idx => Dict(
            "obs"       => Float64[N_entries, nt_win],   # filtered + trimmed obs window
            "obs_norm2" => Float64[N_entries],           # ‖obs‖² per entry
        ),
    ),
    "synamp_lag"      => Dict(location_idx => Dict(freq_idx => Float64[N_entries, 6, 6, L])),
    "dot_obs_gf_lag"  => Dict(freq_idx => Float64[N_entries, 6, L]),
    "gf" => Dict(                                           # (debug) trimmed GF at lag=0
        location_idx => Dict(freq_idx => Dict("gf" => Float64[N_entries, 6, nt_win])),
    ),
)
```

`nt_win` = `pre_n + post_n + 1` — the fixed obs window length (`pre_periods`/`post_periods`
wavelengths scaled by `1/band_high`). `L = 2 * max_lag_n + 1` is the per-lag count;
`synamp_lag[l] = gf[win-l]ᵀ·gf[win-l]` (6×6) and `dot_obs_gf_lag[l] = obsᵀ·gf[win-l]`
(6-vector) are per-lag reductions consumed by the forward kernel at runtime. The
`gf` trimmed-window key is debug-only (leftover from development, to be removed).

### Polarity

```
Dict(
    "channel_id"  => String[N_entries],
    "station_idx" => Int32[N_entries],
    "obs" => Dict(
        1 => Dict(
            "obs"       => Float64[N_entries],   # polarity values (1.0, -1.0, NaN)
        ),
    ),
    "gf" => Dict(
        depth => Dict(
            1 => Dict(
                "gf"     => Float64[N_entries, 6, N_pol],   # GF in polarity window
            ),
        ),
    ),
)
```

Polarity uses band index 1 (no frequency filtering). `N_pol` is the minimum
polarity window length across all entries; longer windows are trimmed.

### PSR

```
Dict(
    "channel_id"  => String[N_entries],
    "station_idx" => Int32[N_entries],
    "obs"   => Dict(freq_idx => Dict("obs_psr" => Float64[N_entries])),
    "amp_P" => Dict(depth => Dict(freq_idx => Float64[N_entries, 6, 6])),
    "amp_S" => Dict(depth => Dict(freq_idx => Float64[N_entries, 6, 6])),
)
```

`obs_psr` = `log10(rms_P / rms_S)` amplitude ratio per entry; `amp_P`/`amp_S` are the
GFᵀ·GF Gram matrices within the P/S windows per depth. PSR is freq-dependent
(`is_freq_dependent() = true`), one entry per station with both P and S picks.

### Empty entry

When no valid entries exist (missing GF data or no matching phase type), each
module returns its own Dict shape with zero-length arrays. Example (XCorr):

```
Dict(
    "channel_id"  => String[],
    "station_idx" => Int32[],
    "obs" => Dict(freq_idx => Dict("obs" => zeros(0, 0), "obs_norm2" => Float64[])),
    "synamp_lag"      => Dict(loc => Dict(freq_idx => zeros(Float64, 0, 6, 6, 0)) for loc in location_indices),
    "dot_obs_gf_lag"  => Dict(freq_idx => zeros(Float64, 0, 6, 0)),
    "gf"  => Dict(loc => Dict(freq_idx => Dict("gf" => zeros(Float64, 0, 6, 0))) for loc in location_indices),
)
```

## Pre-allocation strategy

All modules use a two-pass approach:

1. **Pass 1** — iterate all entries, check GF availability, collect intermediate
   data in `Vector{Vector}` / `Vector{Matrix}` lists. Track `nt_win` (XCorr) or
   `N_pol` (Polarity) per entry.
1. **Pre-allocate** — allocate `Matrix{Float64}(N_entries, N_samples)` for obs,
   `Array{Float64, 3}(N_entries, 6, N_samples)` for GF per depth, etc.
1. **Pass 2** — copy from intermediate lists into pre-allocated arrays.

This eliminates the O(N²) repeated-array-concatenation that existed in the
original Polarity implementation, while keeping the code readable with
intermediate storage that is garbage-collected after Pass 2.

## Data conventions

- All angles in degrees, all arrays Float64 unless noted.
- `obs_polarity` Int8: `-128` = missing/NaN, `-1/0/1` = observed polarity.
- Phase key format: `{network}.{station}.{channel}.{phase_type}`.
- Station index is 1-based (Julia convention), stored as Int32.
