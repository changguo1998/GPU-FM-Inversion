# Module: Signal (Waveform Preprocessing)

**Location**: `shared/signal/` (Julia package `Signal`)

> **当前状态**: 当配置 `Config.sample_rate()` 时，`input.jl` 先调用 `Signal.resample_waveform()` 抗混叠重采样至目标 `dt`；随后使用 `Signal.preprocess_waveform!()`（Layer 0 共享预处理：demean/detrend/taper/bandpass per band），算子专属窗与 reductions 由 `shared/misfit/` 各算子计算（见 `shared/misfit/AGENTS.md`）。

## Purpose

Optionally resample, filter, trim, and preprocess observed waveforms and Green's functions for each frequency band and misfit module.

## Used By

- `input.jl` (first run only — writes to `database.h5`)

## Operations

### 0. Resampling (Optional)

- `Signal.resample_waveform(x, src_dt, target_dt)` supports both vectors and column-wise matrices.
- Uses `DSP.resample` polyphase anti-aliasing filtering with endpoint-line detrend/restore to prevent DC/ramp edge ringing.
- Applies an `rtol = 1e-6` identity fast-path (handling SAC Float32 `delta` truncation cleanly) and rational rate approximation capped at numerator/denominator `<= 1000`.
- Invoked by `input.jl` when `Config.sample_rate()` is set, before persisting `/channel`, `/gf`, and `/station/dt`.

### 1. Bandpass Filtering

- Butterworth filter (order from config, default 4)
- Zero-phase (forward-backward) to preserve alignment
- One filter per frequency band

### 2. Time-Window Trimming

- Window defined as wavelength-multiplier factors in config
- Converted to seconds: `window_seconds = window_factor / band_high`
- Relative to P or S arrival time
- Applied to both observed and Green's function waveforms

### 3. Per-Module Preprocessing

| Module | Operation | Output | Status |
|----------|---------------------------------------------------------|----------------------------------------------------|---------------------------|
| XCorr | Layer 0 bandpass + fixed obs window; per-lag reductions | `obs`, `obs_norm2`, `synamp_lag`, `dot_obs_gf_lag` | active |
| Polarity | Reuse XCorr P/S windows | `amp_scale`, `sign_scale` in forward (P and S) | active composed objective |
| PSR | Reuse XCorr P/S windows and energies | `obs_norm2`, `syn_energy` | active composed objective |
| AbsShift | Spatial component decomposition | `obs[3×N]`, `gf[3×N×6]` | **deferred** |
| RelShift | Spatial component concatenation | `obs[3×N]`, `gf[3×N×6]` | **deferred** |
| CAP | Cut-and-paste waveform fitting | `obs[3×N]`, `gf[3×N×6]` | **cancelled** |

Persistent preprocessing belongs to `input.jl` and `database.h5`; trial-dependent
XCorr/energy/amplitude/sign reductions belong to forward and run on OpenMP or CUDA.

## Testing Strategy

- Resampling: verify identity/Float32-`delta` fast-path, down/up-sampling accuracy, anti-aliasing stopband rejection, DC/ramp preservation, and matrix column parity
- Filter round-trip: filter known signal, verify frequency content
- Trim accuracy: verify correct sample indices for given window
- Synamp identity: `m'·synamp·m = ‖GF·m‖²` for random m vectors
- PSR: verify natural-log RMS ratios against known P/S energies
