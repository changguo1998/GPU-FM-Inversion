# Stage: `forward` (C++) — Raw Intermediate Computation

## Role

Runs once per iteration (preprocess → **forward** → assess). Reads the compact
virtual `/plan` from `plan_N.h5` and the deduplicated preprocessed data from
`database.h5`, applies Gaussian STF `±3σ` convolution on the fly in
`DataCache::load_combo`, runs the misfit kernels per `(location, freq, duration)`
combo, and either streams `FMSTRM01` binary frames to `stdout` (`--stream-stdout`,
default in `driver.sh`) or atomically writes compact immutable `intermediates_N.h5`.
Final misfit values are produced by `assess.jl` — this stage never writes `/misfits`.

## Usage

```bash
forward/build/forward [--backend auto|cpu|cuda] [--precision fp64|fp32] \
    [--cuda-batch-trials N] [--stream-stdout] <database.h5> <plan_N.h5> [<intermediates_N.h5>]
```

环境变量 `FM_FORWARD_BACKEND`、`FM_FORWARD_PRECISION`、`FM_CUDA_BATCH_TRIALS`
提供相同默认值（默认 `auto` / `fp64`），CLI 优先。
`driver.sh` 可用 `FM_FORWARD_EXE` 选择 binary。Exit code 0 on success。

### Backend 选择

| 请求 | CUDA 可用 | 结果 |
| `cpu` | 任意 | OpenMP CPU |
| `cuda` | 是 | CUDA |
| `cuda` | 否/未编译 | 失败 |
| `auto` | 是 | CUDA |
| `auto` | 无 device/未编译 | OpenMP CPU |
| `auto` | 其他 CUDA 初始化错误 | 失败，不回退 |

CPU-only build 不启用 CUDA language、不链接 cudart。CUDA build 仍可强制 `cpu`。
`--cuda-batch-trials` 仅在最终选择 CUDA 时合法。

## Inputs

| File | Access | Used for |
|---|---|---|
| `database.h5` | read-only | `/paraspace` axis values, `/config/{Module}`, `/{intermediate_key}/{obs,gf}`, `/station` |
| `plan_N.h5` | read-only | compact virtual `/plan` (8 axis vectors + `N_trials` + `iteration`) |
| `intermediates_N.h5` | write (cached mode) | atomic `.tmp.<pid>` → rename output; omitted with `--stream-stdout` |

### Lag half-width is derived per group and per band from config

For each independent XCorr intermediate group `g` and each local band `k`:
`maxlag[g, k] = round(max_lag_periods[g] / band_high_freq[g, k] / dt[g])`, with

- `max_lag_periods[g]` from group `g`'s validated config
- `band_high_freq[g, k]` = `/paraspace/frequency[band_high[g, k] - 1]`
- `dt[g]` from `/station/dt` (uniform within group `g`; distinct groups are independent)

and then clamped per-combo to `(window_len − 1) ÷ 2` inside `DataCache`.

## XCorr kernel math

For phase `p` and trial `t` (MT `m = sdr_to_mt(strike, dip, rake, iso, clvd)`):

```
dot_lag[c]   = Σ_t obs[t+lag]·gf[t,c]                 (obs shifted +lag, zero-padded in window)
synamp_lag   = Σ_t gf[t−lag,a]·gf[t−lag,b]            (GF shifted −lag, same-shift normalization)
cc_norm[lag] = (mᵀ·dot_lag) / sqrt(obs_n2 · mᵀ·synamp_lag·m)
best_lag     = argmax_lag cc_norm[lag] − maxlag       (Int32, samples, relative shift)
cc_max       = max_lag cc_norm[lag]                     (signed Float64)
```

每个 `(phase, trial)` work item 在 lag 循环前预计算 `mᵀAm` 的 21 个上三角系数，lag 内只读取紧凑的 21 元上三角 `synamp`，并用有符号平方分值 `(cc_syn/‖obs‖)·|cc_syn/‖obs‖ / syn_norm²` 比较大小，仅在循环结束后计算 1 次 `sqrt`；CPU OpenMP 路径采用 8-trial SIMD 分块（余数回退 `*_work_item`）。CPU 和 CUDA 调用同一份 work-item 公式。

`DataCache` 按独立 XCorr group 各自管理单 combo 流式复用：`prepare()` 按唯一本地频带索引 `local_band(freq_idx)` 仅读并缓存一次 `obs`/`obs_norm2`，并对全部 `(local_f, location_idx, duration_idx)` 的 GF 数据集做元数据形状预检；`load_combo()` 对固定频带模块跨 `freq_idx` 命中同一 `(local_f, location_idx, duration_idx)` 时直接复用缓存，未命中时用正向前缀和（`lag ≥ 0`）与反向后缀和（`lag < 0`）以 `O(N + maxlag)` 计算 `synamp`（纯加法零抵消），`cc` 按 `(phase, lag)` OpenMP 无分支归约。

可选归一化 FP32 路径（`--precision fp32` / `FM_FORWARD_PRECISION=fp32`）在 host
侧以 FP64 按震相对 `synamp`/`cc`/`gf` 做最大值归一化（`O(1)` 量级）后转为 `float`，
防止大/小振幅波形溢出或下溢；`energy` 与 `amp_scale` 输出乘回 FP64 尺度因子，
HDF5 schema 仍保持 `Float64`。CPU OpenMP FP32 与 GPU FP32 采用相同的逐 lag 归一化
比较公式，并使用无分支 16-trial SIMD（`-2.0f` 哨兵初值、无 `libm` `fminf`/`fmaxf`
调用的 clamp、无分支 waveform min/max 掩码，以及 C++ `-fno-math-errno` 生成向量
`sqrtps`/`divps`），与 GPU FP32 在 `~1e-6` 容差内一致；CUDA FP32 保留 `(trial, phase)`
二维网格、共享内存分块（lag tile=32，sample tile=64）、`fmaf` 与 `rsqrtf`，消费级
GPU 上可避开 1:64 的 FP64 算力瓶颈。

The per-lag `synamp` uses the **same shift direction as the dot products**
(GF shifted by −lag), so the normalization obeys Cauchy–Schwarz and `cc ≤ 1`.
Both quantities are recomputed by C++ from P+S windowed obs/GF per combo after
online `±3σ` Gaussian STF convolution on the padded GF (`N_samples + 2*stf_pad`).

`duration_idx` selects a Gaussian STF σ from `/paraspace/duration` and is
convolved on the fly inside `DataCache::load_combo`, eliminating the `duration_idx`
axis from `database.h5`.

## Outputs

### `FMSTRM01` binary pipe (`--stream-stdout`)

When `--stream-stdout` is passed, all diagnostic messages are routed to `stderr`,
`SIGPIPE` is ignored, and `stdout` carries little-endian frames:

1. **Preamble**: `FMSTRM01` (8B) + `version=1` (`UInt32`) + `iteration` (`Int32`)
   - `N_trials` (`Int64`) + `n_mt` (`UInt64`) + `n_combos` (`UInt32`)
   - `n_groups` (`UInt32`) + `flags` (`bit0=need_psr`, `bit1=need_waveform_scale`)
   - per group `(key_len::UInt32, key, n_phases::UInt32, lag_type::UInt8)`.
1. **Per-combo frame** (`ci = 0..n_combos-1`): `CMBO` (`0x434D424F`)
   - `combo_idx` (`UInt32`) + `trial_offset` (`UInt64`) + `trial_count` (`UInt64`)
   - per group row-major `[n_phases × n_mt]` buffers (`cc_max` `Float32`, adaptive
     `best_lag` `Int8/Int16/Int32`, optional `syn_energy` `Float64`, optional
     `amp_scale` `Float64` + `sign_scale` `Int8`).
1. **End sentinel**: `ENDS` (`0x454E4453`) + `reserved=0` (`UInt32`)
   - `total_trials_sent` (`UInt64`).

### `intermediates_N.h5:/intermediates/{intermediate_key}/` (cached mode)

Grouped by `/config/{Module}/intermediate_key` (legacy default
`{Operator}{Phase}[_{channel}]`, e.g. `XcorrP`, `XcorrS`). Written atomically via
PID-suffixed `.tmp.<pid>` → `rename` with an RAII cleanup guard; no in-file
backup/temp groups are used.

| Dataset | Type | Shape (HDF5) | Description |
|---|---|---|---|
| `cc_max` | Float32 | `[N_phases × N_trials]` | max normalized CC per (phase, trial) |
| `best_lag` | Int8/Int16/Int32 | `[N_phases × N_trials]` | adaptive per group by `max_eff_maxlag` (≤127 / ≤32767 / else) |
| `syn_energy` | Float64 | `[N_phases × N_trials]` | center-lag synthetic energy; conditional on PSR/energy/rms |
| `amp_scale` | Float64 | `[N_phases × N_trials]` | half peak-to-peak synthetic amplitude; conditional on waveform scale |
| `sign_scale` | Int8 | `[N_phases × N_trials]` | sign of earlier extremum; conditional on waveform scale |

Storage is C-order `[N_phases × N_trials]`; `HDF5.jl` reads it as
`(N_trials, N_phases)` (reversed dims) — account for this in consumers.

## Known behavior notes

- `H5Lexists` probes of optional groups (`/XcorrP/...`) are silenced with
  `H5E_BEGIN_TRY`; forward produces no `HDF5-DIAG` noise on stderr.
- `Expression.primitives` 含 `energy`/`rms` 时输出中心 lag 能量；含
  `amp_scale`/`sign_scale` 时保留并计算 XCorr P/S 窗口波形，在 `XcorrP` 和 `XcorrS` 均输出
  `amp_scale`/`sign_scale`。组合目标不恢复独立预处理路径。
- `main.cpp` builds one shared `[n_mt × 6]` MT table from `/plan` and iterates
  `(location_idx, freq_idx, duration_idx)` combos in deterministic order; cached
  mode streams each combo directly via `Hdf5Dataset2D` (`H5D_FILL_TIME_NEVER`).
- 遗留独立 `Polarity` / `PSR` kernel 与对应冗余缓冲已移除；非组合模块仅接受 `Xcorr`。
- Active XCorr modules sharing the **same** `intermediate_key` must use
  identical band, trim, max-lag, dt and window length. Distinct groups (e.g.,
  P at `0.5–2.0 Hz` vs S at `0.1–0.5 Hz`, or multiple bands on the same phase)
  are completely independent.

## CUDA memory and batching

CUDA allocates maximum-combo `cc/synamp/obs_norm2` buffers once, then calls
`cudaMemGetInfo`. Safety margin is `max(256 MiB, total_memory/20)`. Per trial:

```
6*sizeof(Float64) + N_phases*sizeof(Float64) + N_phases*sizeof(Int32)
```

When active, PSR adds one Float64 energy per phase/trial; normalized polarity
adds one Float64 amplitude and one Int8 sign per phase/trial. Static retained
GF buffers are allocated before batch capacity is planned.

Automatic capacity is available bytes divided by this cost, capped by the
largest combo trial count and `INT_MAX/N_phases`; explicit `--cuda-batch-trials`
is an additional upper bound. MT and outputs reuse one maximum-batch allocation.
Each combo uses the default stream in strict order: reductions H2D once, then
per batch MT H2D (skipped when reusing a single-batch shared MT grid) → kernel
→ synchronize → pitched outputs D2H (`cudaMemcpy2D`). Outputs stream either to
`stdout` (`FMSTRM01`) or directly into the temp HDF5 file via `Hdf5Dataset2D`
before one atomic rename.

CUDA launcher uses 128 threads/block. RTX 5060 Ti 构建下 kernel 使用 96
registers/thread，无 local-memory spill；64/128/256 实测接近，128 为当前默认值。

Logs include requested/selected backend, GPU name, batch capacity, CUDA
context/allocation/H2D/kernel/D2H milliseconds, evaluation time and total time.

2026-09-18 reference measurement, synthetic 455,544 trials, RTX 5060 Ti,
thread-local quadratic coefficients enabled: OpenMP 16-thread evaluation/forward
total = 3,206.6/3,738.8 ms; CUDA (128 threads/block) kernel/evaluation/forward
total = 1,705.2/1,865.8/2,474.9 ms. These are observations, not acceptance
thresholds.

## Build and verification

```bash
# CPU-only
cmake -S forward -B forward/build-cpu -DFM_ENABLE_CUDA=OFF
cmake --build forward/build-cpu -j8

# CUDA; architecture is explicit and not hardcoded in source
CUDACXX=/path/to/nvcc cmake -S forward -B forward/build-cuda \
    -DFM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build forward/build-cuda -j8

FM_FORWARD_EXE="$PWD/forward/build-cuda/forward" FM_TEST_CUDA=1 \
    julia --project=. tests/stages/forward_test.jl
./forward/build-cuda/xcorr_cuda_test
```

## What It Does NOT Do

- Does NOT write `/misfits` (assess.jl).
- Does NOT resolve trials to physical values beyond SDR→MT conversion
  (angles are resolved from `/paraspace` before the kernel).
- Does NOT apply weights or make convergence decisions.
