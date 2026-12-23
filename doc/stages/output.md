# Stage: `scripts/output.jl` — Output Compilation

## Role

Runs once after the assess loop converges. Reads virtual `/plan` from `plan_N.h5`,
`/aggregate/total` and `/top_k/*` slices from `assess_N.h5`, plus `database.h5`
metadata, selects the best trial, decodes it and its 5% neighborhood via
`Search.decode_trial`, applies online Gaussian STF convolution on padded GF for
`M0`/`Mw`, and atomically writes `output.h5` and `result.toml`.

## Usage

```bash
DATA_DIR=<dir> [RUN_DIR=<run>] julia scripts/output.jl \
    [--plan <plan_N.h5>] [--assess <assess_N.h5>] \
    [--magnitude-method <method>] [--gf-moment <N·m>]
```

Files located via `ENV["DATA_DIR"]` (`database.h5`) and `ENV["RUN_DIR"]`
(defaults to `DATA_DIR`; latest `status/plan_N.h5` and `status/assess_N.h5`,
writes `output.h5` and `result.toml`).

Magnitude settings precedence: CLI (`--magnitude-method` / `--gf-moment`) >
environment (`FM_MAGNITUDE_METHOD` / `FM_GF_MOMENT`) > `database.h5:/config` >
defaults (`"rms_median"`, `1.0` N·m).

## Best-trial selection

1. Read `/aggregate/total` and `/top_k/*` from `assess_N.h5`.
1. Take the best trial from `/top_k/trial_idx[1]` (matching `argmin(total)`; errors if non-finite).
   Decode physical values via `Search.decode_trial(plan, idx)` and `/paraspace`.
1. Read best-trial slices directly from `/top_k/misfits/*`, `/top_k/station_total`,
   and `/top_k/intermediates/{key}/{cc_max,best_lag}`.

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

- `assess_N.h5:/top_k/intermediates/{key}/*` stores best-trial `cc_max` (`Float32`)
  and `best_lag` (`Int32`) slices in `(N_phases, K)` order; `output.jl` reads only
  column 1 without requiring `intermediates_N.h5`.
- `summary/total_trials` is stored as `Int64`.
- Baseline (2026-12-23): 2,429,568 trials, best = `(lat=0.0, lon=0.0, depth=10.0 km, loc_idx=2), iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s`, misfit ≈ `3.62316e-3`；moment tensor 与真值 `(30, 60, 90, 0, 0)` 相同。
