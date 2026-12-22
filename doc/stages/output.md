# Stage: `scripts/output.jl` — Output Compilation

## Role

Runs once after the assess loop converges. Reads `/trials`, `/aggregate/total`,
and best-trial hyperslab slices from `status_N.h5` plus `database.h5` metadata,
selects the best trial from `/aggregate/total`, resolves it to physical values
via `/paraspace`, and writes the final `solution` / `uncertainty` / `per_phase` /
`per_station_summary` / `summary` groups to `output.h5` and a compact
machine-readable `result.toml` report.

## Usage

```bash
DATA_DIR=<dir> julia scripts/output.jl [--magnitude-method <method>] [--gf-moment <N·m>]
```

Files located via `ENV["DATA_DIR"]` (exported by driver.sh): `database.h5`,
`status/status_N.h5` (latest), writes `output.h5` and `result.toml`.

Magnitude settings precedence: CLI (`--magnitude-method` / `--gf-moment`) >
environment (`FM_MAGNITUDE_METHOD` / `FM_GF_MOMENT`) > `database.h5:/config` >
defaults (`"rms_median"`, `1.0` N·m).

## Best-trial selection

1. Read `/aggregate/total`, produced by assess through channel → station → trial sums.
1. `best_idx = argmin(total)` (errors if `best_idx` has non-finite aggregate misfit).
   Physical values are resolved exclusively through `/paraspace` and the trial
   index vectors.
1. Read only the best-trial slices via HDF5 hyperslabs on reused read handles:
   `/misfits/*[:, best_idx]`, `/aggregate/station/total[:, best_idx]`, and
   `/intermediates/{key}/{cc_max,best_lag}[best_idx, :]`.

## Outputs (`output.h5`)

| Group | Contents |
|------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| `/solution` | strike, dip, rake, iso, clvd, latitude, longitude, depth, location_idx, scalar_moment (M0, N·m), magnitude (Mw), magnitude_method, origin_time, origin_time_shift, duration (Gaussian σ in s), freq_idx/duration_idx, moment_tensor [6] (unit-norm), misfit |
| `/uncertainty` | strike/dip/rake/iso/clvd std over the best neighborhood (misfit ≤ 1.05×best), latitude/longitude/depth_range [min,max], magnitude_std, origin_time_std, freq_test_misfit_curve (NaN, unimplemented) |
| `/per_phase` | phase_id, station_id, phase_type, misfit_per_module [N_modules × N_phases], selected, cross_correlation, time_shift (signed `best_lag * dt` s at best trial) |
| `/per_station_summary` | station_id, n_phases, mean_cross_correlation, misfit_per_module, hierarchical misfit_total |
| `/summary` | total_iterations, total_trials, convergence_reason |

## Text output (`result.toml`)

The same compact result is written as standard TOML text at
`DATA_DIR/result.toml`. It contains `solution`, `uncertainty`, `summary`,
`per_phase`, and `per_station_summary`. The phase misfit matrix is serialized
as an array of row arrays, with its module names in `misfit_modules`.
Waveforms, Green's functions, and other large intermediate arrays are omitted.

`scripts/report.jl` consumes this file and writes the human-readable
`DATA_DIR/report.md`; see `doc/stages/report.md`.

## Simplifications / TODO (see `doc/roadmap.md`)

- `freq_test_misfit_curve` is `NaN` (not implemented).
- `convergence_reason` is fixed to `"single iteration"`.
- `per_station_summary.misfit_per_module` preserves summed module contributions at the best trial.

## Notes

- HDF5.jl reads the C++ C-order `cc_max` as `[N_trials × N_phases]`; the
  per-phase cross-correlation column is fetched via hyperslab `[best_idx, :]`
  without loading the full intermediate or misfit matrices.
- XCorr base modules (and their canonical intermediate keys) are discovered
  dynamically from `/misfits` (plus bases referenced by active composed modules)
  using `/config/{m}/intermediate_key` (legacy fallback `{operator}{phase}[_{channel}]`).
  When multiple active bands share the same phase, `/per_phase/phase_id` adds
  `@{intermediate_key}` to disambiguate rows.
- Neighborhood uncertainty uses `thr = best + 0.05 * abs(best)` over finite
  trials, returns `0.0` for single-trial neighborhoods, and computes circular
  `strike_std` across the `0°/360°` wrap relative to `best.strike`.
- Native station-level objectives (without `/misfit_index/{m}/channel_id`) map
  onto `/per_phase` rows by `/station/id`. `mean_cross_correlation` skips
  non-finite phase correlations (`NaN` if a station has phases but none finite).
- Post-inversion magnitude estimation keeps `moment_tensor` unit-norm
  (`MT.scalar_moment == 1.0`) and computes lag-aligned phase energies and inner
  products from `obs` and unit-MT `gf` at the best trial (matching
  `forward/src/data_cache.cpp` lag sign `obs[t + lag] ↔ syn[t]`). Supported
  estimators in `MT.estimate_magnitude`: `rms_median`, `rms_mean`, `lsq_median`,
  `lsq_global`.
- Logs total runtime as `output: timing ms: total=...`.
- Baseline (2026-12-21): 2,429,568 trials, best = `(lat=0.0, lon=0.0, depth=10.0 km, loc_idx=2), iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s`, misfit ≈ `2.06253e-3`；moment tensor 与真值 `(30, 60, 90, 0, 0)` 相同。
