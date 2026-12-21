# Module: Misfit Kernels (OpenMP CPU / CUDA)

## Description

Kernels live in `forward/src/kernels/`, all functions in namespace `fm`.
XCorr, center-lag energy and waveform amplitude/sign primitives are active on
OpenMP and CUDA. PSR and normalized polarity semantics are evaluated by Julia.

## Used By

- `main.cpp` — launched per `(freq_idx, location_idx, duration_idx)` combo

## XCorr shared formula and launchers

`xcorr_work_item(...)` is the only XCorr mathematical implementation and is
compiled for host/device. Launchers only map work-items:

```cpp
namespace fm {
void xcorr_work_item(..., int n_phases, int n_trials, int cc_pp, int maxlag, int index);
void launch_xcorr_openmp(...);
void launch_xcorr_cuda(...); // implemented only in xcorr_kernel.cu
} // namespace fm
```

CUDA uses 128 threads/block and one thread per `(phase, trial)`. Both builds use
FP contraction disabled (`-ffp-contract=off`, `--fmad=false`); no fast-math.

## XCorr Kernel

**Kernel outputs (intermediate products — NOT final misfit):**

```
cc_syn[k]   = Σᵢ m[i] · CC[phase][k][i]        // weighted CC sum
syn_norm²   = mᵀ · synamp · m                   // 6×6 quadratic form
cc_norm[k]  = cc_syn[k] / √(obs_norm² · syn_norm²)
best_lag    = argmaxₖ(cc_norm[k]) − maxlag     // → best_lag_out (Int32, samples)
cc_max      = maxₖ(cc_norm[k])                  // signed → cc_max_out
syn_energy  = mᵀ · synamp[k=0] · m              // optional PSR primitive
```

每个 work item 在 lag 循环前预计算 21 个唯一的上三角系数
`(i == j ? 1 : 2) · m[i] · m[j]`；每个 lag 只读取对称 Gram 矩阵的上三角。
系数保持为线程局部数据，不新增 HDF5 数据集或 CUDA 全局显存缓冲区。

The final misfit is derived in Julia assess: `misfit = 1.0 − cc_max`; AbsShift
is derived from `best_lag · dt`. The kernel does **not** output a `misfit` array.

**Verification invariant:** `mᵀ·synamp·m = ‖GF·m‖²` (Gram matrix identity). Tests must verify this for random `m` vectors.

**Inputs/outputs:**

```cpp
mt           // [N_trials × 6] ROW-major: mt[trial * 6 + comp]  (2026-08-10 fixed: was mistakenly column-major)
cc_data      // [N_phases · cc_pp × 6] column-major
synamp_data  // [N_phases × 36] column-major: synamp_data[phase + (i*6+j) * N_phases]
obs_norm2    // [N_phases]
cc_max_out   // [N_phases × N_trials] column-major: cc_max_out[phase + trial * N_phases]
best_lag_out // [N_phases × N_trials] Int32 column-major (relative shift, samples)
energy_out   // optional [N_phases × N_trials] center-lag energy
```

## Waveform scale kernel

`waveform_scale_work_item` forms `Gm` sample by sample, then returns
`amp_scale=(maximum-minimum)/2` and `sign_scale`, the sign of whichever global
minimum/maximum occurs first. One work item handles one `(phase, trial)` pair;
OpenMP and CUDA call the same implementation. Both `XcorrP` and `XcorrS`
outputs are written when waveform scaling is active.

Legacy standalone Polarity (`polarity_kernel.h`) and PSR (`psr_kernel.h`) kernel
headers have been removed from `forward/src/kernels/`; active PSR and polarity
objectives are evaluated by Julia `assess.jl` from the shared XCorr intermediates.

## Launch Strategy (per combo in main.cpp)

XCorr reductions are uploaded once per combo. Single-pass grouping detects
contiguous `(freq_idx, location_idx, duration_idx)` ranges in `/trials` and
passes a zero-copy slice of `mt_xcorr_host` directly to CPU/CUDA; shuffled
inputs fall back to a reusable gather scratch buffer. CUDA packs trials into
reusable batch buffers and scatters returned columns to the full host output:

```cpp
fm::launch_xcorr_openmp(...);
cuda_executor.evaluate(...); // handles one or more batches
```

The CUDA path uses one default stream and synchronizes every batch before D2H.
No generic backend fallback exists: CUDA runtime errors fail the stage and do
not retry on CPU.

## Testing Strategy

- CPU and CUDA P+S outputs match independent Julia reference (`cc_max` ≤1e-9,
  `best_lag` exact)
- Verify linear decomposition identity: `‖GF·m‖² = mᵀ·synamp·m` (Gram matrix identity)
- Boundary: exact/near tie, signed all-negative correlation, zero norm,
  degenerate synthetic norm, maxlag clamp, NaN/Inf preflight rejection
- CUDA: auto/1/prime/residual batches, shuffled multi-combo trials, injected
  first/middle-batch failure, idempotence and compute-sanitizer memcheck
- Waveform scale: earlier-extremum tie, zero waveform, multiple phases/trials
- PSR: hand-calculated natural-log RMS ratios and degenerate zero energy
- CUDA parity: `cc_max`, signed lag, energy, amplitude and sign
