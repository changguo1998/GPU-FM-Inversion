# Stage: `forward` (C++) — Raw Intermediate Computation

## Role

Runs once per iteration (preprocess → **forward** → assess). Reads the trial
set from `status_N.h5` and the preprocessed reductions from `database.h5`,
runs the misfit kernels per (freq, location, duration) combo, and writes RAW INTERMEDIATE
PRODUCTS to `status_N.h5:/intermediates/`. Final misfit values (extract /
compose) are produced by `assess.jl` — this stage never writes `/misfits`.

## Usage

```bash
forward/build/forward [--backend auto|cpu|cuda] [--precision fp64|fp32] \
    [--cuda-batch-trials N] <database.h5> <status_N.h5>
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
|---------------|------------|----------------------------------------------------------------------------------|
| `database.h5` | read-only | `/paraspace` axis values, `/config/{Module}`, `/{ModuleName}/obs|gf`, `/station` |
| `status_N.h5` | read-write | `/trials` (read), `/intermediates/*` (write) |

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
Both quantities are recomputed by C++ from P+S windowed obs/GF per combo — the stored
`dot_obs_gf_lag` reduction covers only depth index 1, so per-depth evaluation
cannot consume it.

Verified (2026-09-18): independent Julia reference recomputation matches OpenMP
and CUDA P+S `cc_max` to ≤1e-9 and `best_lag` exactly. Tests cover shuffled
multi-combo trials and auto/1/7/8 batch capacities.

`duration_idx` selects a Gaussian STF σ from `/paraspace/duration`. `input.jl`
precomputes each duration variant; forward includes it in the cache key and
does no runtime convolution.

## Outputs

### `status_N.h5:/intermediates/{intermediate_key}/`

Grouped by `/config/{Module}/intermediate_key` (legacy default
`{Operator}{Phase}[_{channel}]`, e.g. `XcorrP`, `XcorrS`). Distinct groups are
computed independently across phases, bands, trims, maxlags, and window lengths;
module instances sharing one key are deduplicated and validated for matching
config. Commit sequence is
`/intermediates.__tmp__` → validate/flush → backup old final → promote → flush →
remove backup. Startup validates final and recovers a valid backup when needed;
orphan temporary groups are removed. Failed preflight or compute never changes final.

| Dataset | Type | Shape (HDF5) | Description |
|--------------|---------|-------------------------|--------------------------------------------------------|
| `cc_max` | Float64 | `[N_phases × N_trials]` | max normalized CC per (phase, trial) |
| `best_lag` | Int32 | `[N_phases × N_trials]` | best-lag offset in samples (∈ [−maxlag, maxlag]) |
| `syn_energy` | Float64 | `[N_phases × N_trials]` | center-lag synthetic energy; conditional on PSR |
| `amp_scale` | Float64 | `[N_phases × N_trials]` | half peak-to-peak synthetic amplitude; written to both `XcorrP` and `XcorrS`, conditional on waveform scale |
| `sign_scale` | Int8 | `[N_phases × N_trials]` | sign of earlier extremum; written to both `XcorrP` and `XcorrS`, conditional on waveform scale |

Storage is C-order `[N_phases × N_trials]`; `HDF5.jl` reads it as
`(N_trials, N_phases)` (reversed dims) — account for this in consumers.

## Known behavior notes

- `H5Lexists` probes of optional groups (`/XcorrP/...`) are silenced with
  `H5E_BEGIN_TRY`; forward produces no `HDF5-DIAG` noise on stderr.
- `Expression.primitives` 含 `energy`/`rms` 时输出中心 lag 能量；含
  `amp_scale`/`sign_scale` 时保留并计算 XCorr P/S 窗口波形，在 `XcorrP` 和 `XcorrS` 均输出
  `amp_scale`/`sign_scale`。组合目标不恢复独立预处理路径。
- 单次扫描 `/trials` 按 `(freq_idx, location_idx, duration_idx)` 分组；当全部 combo 均为连续区间时，通过 `Hdf5Dataset2D`（`H5D_FILL_TIME_NEVER`）逐 combo 执行 hyperslab 列切片流式写入 `/intermediates.__tmp__`，并用 RAII 守卫确保中途异常时先关句柄再删除临时组；仅乱序/非连续输入回退全量缓冲 scatter。
- 共享/惰性 MT：全部 combo 共享相同 `(strike, dip, rake, iso, clvd)` 序列时仅转换一次 `[n_mt × 6]` 并复用（CUDA 单批可跳过重复 MT H2D）；异构网格按 combo 惰性转换。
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
→ synchronize → pitched outputs D2H (`cudaMemcpy2D`). When all combos are
contiguous, outputs stream directly into `/intermediates.__tmp__` before one
transactional promotion; shuffled inputs buffer on host before commit.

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
