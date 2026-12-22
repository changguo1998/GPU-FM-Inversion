# forward — C++ forward stage (OpenMP CPU / CUDA)

## Role

Consumes `database.h5` (preprocessed obs + per-location/per-duration Green's functions +
`/paraspace`) and `status_{N}.h5:/trials`; recomputes each misfit kernel per
trial and writes **intermediate products** to `status_{N}.h5:/intermediates/`
(never final misfits — Julia `assess.jl` owns semantics). Stateless per run.

## Layout

```
forward/
  CMakeLists.txt          (exports compile_commands.json)
  src/
    main.cpp              entry: load, compute, write
    data_cache.{h,cpp}    HDF5 data layout, window/lag clamps
    hdf5_io.{h,cpp}       HDF5 helpers
    mt_utils.{h,cpp}      SDR -> MT (NED)
    kernels/              shared XCorr work-item + OpenMP/CUDA launchers
    backends/             CUDA runtime, reusable buffers, batch planner
    validation.*          preflight and checked size arithmetic
    intermediates_transaction.*  atomic HDF5 replacement/recovery
  build/forward           binary (CMake build dir)
```

## Conventions

- C-order arrays: `cc_max[N_phases × N_trials]`; HDF5.jl reads as
  `(N_trials, N_phases)`.
- PSR adds center-lag `syn_energy = mᵀGᵀGm`; waveform scaling adds
  `amp_scale=(max-min)/2` and the sign of the earlier min/max extremum on both
  `XcorrP` and `XcorrS`.
- Legacy standalone Polarity/PSR kernels and redundant buffers (`mt_pol_*`,
  `syn_sign`, `dot_value`, `Trial` vector) are removed; only base `Xcorr`
  operators are accepted.
- Single-pass combo grouping detects contiguous `(freq_idx, location_idx, duration_idx)`
  ranges in `/trials`. When all combos are contiguous, `main.cpp` streams each
  combo directly into `/intermediates.__tmp__` via `Hdf5Dataset2D` hyperslab
  column writes (`H5D_FILL_TIME_NEVER`) with an RAII temp-group cleanup guard;
  shuffled inputs fall back to full buffered scatter.
- Shared/lazy MT evaluation: when every combo shares the exact same MT index
  sequence, `main.cpp` converts one `[n_mt × 6]` buffer once and CUDA skips
  repeated MT H2D uploads; heterogeneous grids convert lazily per combo.
- `DataCache` manages one independent XCorr intermediate group (`prepare`
  caches `obs` and `obs_norm2` once per unique local band index `local_band(freq_idx)`
  and validates GF metadata without loading payloads; `load_combo` reuses the
  cached active entry when fixed-band modules see repeated `(local_f, loc, dur)`
  and computes `synamp` via O(N+maxlag) prefix/suffix sums with OpenMP).
- Row-major layouts: `cc[N_phases × cc_pp × 6]`, upper-triangular
  `synamp[N_phases × cc_pp × 21]`, `gf[N_phases × n_samples × 6]`, and
  trial-fastest outputs `[N_phases × N_trials]`. XCorr avoids per-lag `sqrt` via
  signed squared score comparison; OpenMP launchers use 8-trial SIMD blocking;
  CUDA writes back pitched slices via `cudaMemcpy2D`.
- Optional normalized FP32 compute path (`--precision fp64|fp32` or
  `FM_FORWARD_PRECISION`, default `fp64`): host normalizes `cc`/`synamp`/`gf`
  per phase in FP64 into `O(1)` FP32 arrays (`kernels/fp32_norm.h`) and
  rescales `energy`/`amp_scale` back to FP64. CPU OpenMP FP32 aligns with GPU
  FP32's per-lag normalized comparison formula using branchless 16-trial SIMD
  (`best_cc = -2.0f` sentinel, branchless clamp without `libm` `fminf`/`fmaxf`
  calls, branchless waveform min/max masks, and C++ `-fno-math-errno` for
  packed `sqrtps`/`divps`), matching GPU FP32 within `~1e-6` while CUDA kernels
  (`*_kernel_f32.cu`) keep 2D `(trial, phase)` grids, shared-memory tiling
  (`32` lags / `64` samples), `fmaf`, and `rsqrtf`; HDF5 outputs remain `Float64`.
- Per-group, per-band `maxlag` derived from each group's config (`max_lag_periods / band_high / dt`),
  clamped to `(window_len-1)/2` in `DataCache`; distinct intermediate groups are
  completely independent across phase, band, trim, window length, dt, and maxlag.
  `CudaXcorrExecutor::evaluate` accepts per-group `n_phases <= max_phases` so one
  GPU executor serves all groups.
- station indices 0-based internally, 1-based in HDF5.
- cache key is `(freq_idx, location_idx, duration_idx)`; `location_idx` selects 3D hypocenter GF and `duration_idx` selects precomputed Gaussian STF σ.
- MT conversion applies Zhu & Ben-Zion (2013) `sdr_to_mt(s, d, r, iso, clvd)` with `iso ∈ [-1, 1]`, `clvd ∈ [-0.5, 0.5]`.
- `/intermediates` uses temporary + backup groups for atomic replacement and
  startup recovery. A failed preflight/kernel/write preserves the previous final group.
- CUDA reuses maximum-combo input buffers and maximum-batch MT/output buffers for
  the whole run. Default stream is deliberately synchronous; no async pipeline.

## Build / verify

```bash
cmake -S forward -B forward/build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build forward/build -j8
./forward/build/forward <database.h5> <status_N.h5>

CUDACXX=/path/to/nvcc cmake -S forward -B forward/build-cuda \
    -DFM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build forward/build-cuda -j8
./forward/build-cuda/forward --backend cuda --precision fp32 \
    --cuda-batch-trials 10000 <database.h5> <status_N.h5>
```

CLI `--backend` overrides `FM_FORWARD_BACKEND`; `--precision` overrides
`FM_FORWARD_PRECISION` (`fp64` default, `fp32` opt-in); `--cuda-batch-trials`
overrides `FM_CUDA_BATCH_TRIALS`. `auto` selects CUDA when available, falls
back only for not-compiled/no-device, and propagates other initialization errors.

Exact-match contract vs Julia reference is covered by
`tests/stages/forward_test.jl` (independent P+S Julia recomputation, ≤1e-9).
Set `FM_TEST_CUDA=1` for CUDA parity and `FM_TEST_SANITIZER=1` for memcheck.
