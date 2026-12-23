# AGENTS.md — Search module (`shared/search/src/`)

## Role

Define search-space axes and generate trial parameter combinations from
`IO.Strategy`. Used by `scripts/input.jl` and `scripts/preprocess.jl`.

The previous Grid-based assess refinement strategy is archived under
`archive/assess-refinement-v1/` and is not part of the active module.

## Exports

| Function | Used by | Role |
| `plan_from_strategy(strategy::IO.Strategy)` | `preprocess.jl` | Convert full 8-axis `IO.Strategy` into compact virtual `IO.TrialPlan` |
| `default_grid()` | legacy / tests | Return the canonical full-space 5° SDR grid (`IO.DEFAULT_GRID`) |
| `is_periodic_strike(strikes)` | `preprocess.jl` | Return `true` when sorted strike values cover the full 360° circle |
| `budgeted_plan(strategy, budget; strike_periodic=true)` | `preprocess.jl` | Select a deterministic coarse axis plan within a budget |
| `plan_n_trials(plan)` | `preprocess.jl`, `assess.jl`, `output.jl` | Total Cartesian trial count (`Int64`) |
| `decode_trial(plan, idx)` / `decode_freq_idx(plan, idx)` | `assess.jl`, `output.jl`, `extract_waveform_comparison.jl` | O(1) mixed-radix decoding of 1-based global trial index |

## Virtual trial nesting order

Mixed-radix ordering nests `location × freq × duration × strike × dip × rake × iso × clvd`
(`location` outermost, `clvd` innermost), grouping each `(location, freq, duration)`
forward-cache combo contiguously without materializing a trial table.

## Axis expansion

`expand_axis(var0, dvar, n)` returns `n` values `var0 + i*dvar` for
`i = 0:n-1`. If `n ≤ 0`, it returns `[var0]`.
