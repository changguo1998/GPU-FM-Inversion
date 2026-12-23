# forward — C++ forward stage (OpenMP CPU / CUDA)

## Role

Consumes `database.h5` (deduplicated preprocessed `obs` + padded, no-STF Green's functions +
`/paraspace`) and `plan_{N}.h5` (compact 8-axis virtual `/plan`), applies Gaussian STF
`±3σ` convolution on the fly in `DataCache::load_combo`, runs XCorr/waveform kernels, and
either streams `FMSTRM01` binary frames to `stdout` (`--stream-stdout`) or atomically writes
immutable `intermediates_{N}.h5` via `.tmp.<pid>` → rename. Stateless per run.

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
  build/forward           binary (CMake build dir)
```

## Conventions

- C-order arrays: `cc_max[N_phases × N_trials]` (`Float32`); HDF5.jl reads as
  `(N_trials, N_phases)`. `best_lag` is adaptive per group (`Int8` if `max_eff_maxlag <= 127`,
  `Int16` if `<= 32767`, else `Int32`). `syn_energy`/`amp_scale` remain `Float64`, `sign_scale` `Int8`.
- PSR adds center-lag `syn_energy = mᵀGᵀGm`; waveform scaling adds
  `amp_scale=(max-min)/2` and the sign of the earlier min/max extremum on both
  `XcorrP` and `XcorrS`.
- Virtual `/plan` decoding: `main.cpp` builds one shared `[n_mt × 6]` MT table and loops
  `(location, freq, duration)` combos deterministically without materializing `/trials`.
- Online Gaussian STF convolution: `DataCache::load_combo` reads padded GF
  `/{key}/gf/{loc}/{band}/gf` (`N_samples + 2*stf_pad`), applies `±3σ` Gaussian convolution for
  `duration_idx`, slices the central window, and computes per-lag `cc` and `O(N + maxlag)` `synamp`
  via OpenMP prefix/suffix sums.
- `--stream-stdout` (`FMSTRM01` binary pipe protocol): routes all diagnostic logs to `stderr`,
  ignores `SIGPIPE`, writes little-endian preamble + per-combo `CMBO` frames (`cc_max` `Float32`,
  adaptive `best_lag`, optional `syn_energy`/`amp_scale`/`sign_scale`) + `ENDS` sentinel.
- Cached mode atomically writes `intermediates_{N}.h5` via PID-suffixed temp file and `rename`
  using `Hdf5Dataset2D` (`H5D_FILL_TIME_NEVER`) column-slice writes; no in-file backup/temp groups.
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
- cache key is `(freq_idx, location_idx, duration_idx)`; `location_idx` selects 3D hypocenter GF and `duration_idx` selects Gaussian STF σ applied on the fly.
- MT conversion applies Zhu & Ben-Zion (2013) `sdr_to_mt(s, d, r, iso, clvd)` with `iso ∈ [-1, 1]`, `clvd ∈ [-0.5, 0.5]`.
- Cached mode writes immutable `intermediates_{N}.h5` via `.tmp.<pid>` → rename with RAII cleanup guard. A failed preflight/kernel/write leaves no target or temp file.
- CUDA reuses maximum-combo input buffers and maximum-batch MT/output buffers for
  the whole run. Default stream is deliberately synchronous; no async pipeline.

## Build / verify

```bash
cmake -S forward -B forward/build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build forward/build -j8
./forward/build/forward [--stream-stdout] <database.h5> <plan_N.h5> [<intermediates_N.h5>]

CUDACXX=/path/to/nvcc cmake -S forward -B forward/build-cuda \
    -DFM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build forward/build-cuda -j8
./forward/build-cuda/forward --backend cuda --precision fp32 \
    --cuda-batch-trials 10000 <database.h5> <plan_N.h5> <intermediates_N.h5>
```

CLI `--backend` overrides `FM_FORWARD_BACKEND`; `--precision` overrides
`FM_FORWARD_PRECISION` (`fp64` default, `fp32` opt-in); `--cuda-batch-trials`
overrides `FM_CUDA_BATCH_TRIALS`. `auto` selects CUDA when available, falls
back only for not-compiled/no-device, and propagates other initialization errors.

Exact-match contract vs Julia reference is covered by
`tests/stages/forward_test.jl` (independent P+S Julia recomputation, ≤1e-9).
Set `FM_TEST_CUDA=1` for CUDA parity and `FM_TEST_SANITIZER=1` for memcheck.
