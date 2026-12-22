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

CUDA FP64 uses 128 threads/block and one thread per `(phase, trial)`. Both
builds use FP contraction disabled (`-ffp-contract=off`, `--fmad=false`); no
fast-math.

Opt-in normalized FP32 kernels (`kernels/fp32_norm.h`, `xcorr_kernel_f32.cu`,
`waveform_kernel_f32.cu`) normalize `synamp`/`cc`/`gf` per phase in FP64 into
`O(1)` `float` arrays and rescale `energy`/`amp_scale` back to `double`.
CPU OpenMP FP32 aligns with GPU FP32's per-lag normalized comparison formula
using branchless 16-trial SIMD (`best_cc = -2.0f` sentinel, branchless clamp
without `libm` `fminf`/`fmaxf` calls, branchless waveform min/max masks, and
C++ `-fno-math-errno` for packed `sqrtps`/`divps`, without `std::fmaf`),
matching GPU FP32 within `~1e-6`. CUDA FP32 kernels retain 2D `(trial, phase)`
grids, shared-memory tiling (`32` lags for XCorr, `64` samples for waveform),
explicit `fmaf`, and `rsqrtf` with `XCORR_F32_MIN_SYN_NORM2 = 1e-12f`.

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
`(i == j ? 1 : 2) · m[i] · m[j]`；`synamp` 仅存储 21 个上三角元素。lag 扫描内
通过 `score = (scaled · |scaled|) / syn_norm²`（`scaled = cc_syn / √obs_norm²`）
规避逐 lag `sqrt`，循环结束后仅计算 1 次 `sqrt` 得出 `cc_max`。OpenMP launcher
采用 8-trial SIMD 分块并按 `(phase, block)` 静态并行，尾部回退 `*_work_item`。
系数保持为线程局部数据，不新增 HDF5 数据集或 CUDA 全局显存缓冲区。

The final misfit is derived in Julia assess: `misfit = 1.0 − cc_max`; AbsShift
is derived from `best_lag · dt`. The kernel does **not** output a `misfit` array.

**Verification invariant:** `mᵀ·synamp·m = ‖GF·m‖²` (Gram matrix identity). Tests must verify this for random `m` vectors.

**Inputs/outputs (all row-major C-order):**

```cpp
mt           // [N_trials × 6]: mt[trial * 6 + comp]
cc_data      // [N_phases × cc_pp × 6]: cc_data[(phase * cc_pp + lag) * 6 + comp]
synamp_data  // [N_phases × cc_pp × 21]: synamp_data[(phase * cc_pp + lag) * 21 + coeff]
obs_norm2    // [N_phases]
cc_max_out   // [N_phases × N_trials]: cc_max_out[phase * N_trials + trial]
best_lag_out // [N_phases × N_trials] Int32 (relative shift, samples)
energy_out   // optional [N_phases × N_trials] center-lag energy
```

## Waveform scale kernel

`waveform_scale_work_item` forms `Gm` sample by sample from row-major
`gf[N_phases × n_samples × 6]`, then returns `amp_scale=(maximum-minimum)/2`
and `sign_scale`, the sign of whichever global minimum/maximum occurs first.
One work item handles one `(phase, trial)` pair; OpenMP (`launch_waveform_openmp`)
uses 8-trial SIMD blocking matching the work item bit-for-bit, and CUDA calls
the same work item. Outputs are written for every active XCorr intermediate
group (`active_groups`, keyed by `intermediate_key`) when waveform scaling is
active.

Legacy standalone Polarity (`polarity_kernel.h`) and PSR (`psr_kernel.h`) kernel
headers have been removed from `forward/src/kernels/`; active PSR and polarity
objectives are evaluated by Julia `assess.jl` from the shared XCorr intermediates.

## Launch Strategy (per combo in main.cpp)

Single-pass grouping detects contiguous `(freq_idx, location_idx, duration_idx)`
ranges in `/trials`. When every combo shares the same MT index sequence, one
`[n_mt × 6]` buffer is converted once and reused across combos (CUDA skips
repeated MT H2D for single-batch combos); otherwise MT is built lazily per
combo. Row-major `[N_phases × n_sub]` outputs match HDF5 C-order directly:
contiguous runs stream straight into `/intermediates.__tmp__` via
`Hdf5Dataset2D` hyperslab writes, while shuffled inputs scatter into full host
arrays. CUDA uses `cudaMemcpy2D` to write multi-batch slices with exact trial
pitch:

```cpp
fm::launch_xcorr_openmp(...);
cuda_executor.evaluate(...); // handles one or more batches, optional shared MT reuse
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
