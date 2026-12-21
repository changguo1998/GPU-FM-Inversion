# AGENTS.md — Search module (`shared/search/src/`)

## Role

Define search-space axes and generate trial parameter combinations from
`IO.Strategy`. Used by `scripts/input.jl` and `scripts/preprocess.jl`.

The previous Grid-based assess refinement strategy is archived under
`archive/assess-refinement-v1/` and is not part of the active module.

## Exports

| Function | Used by | Role |
| `generate_trials(strategy::IO.Strategy)` | `preprocess.jl` | Cartesian product of all 8 index axes in `strategy` (`location → freq → duration → strike → dip → rake → iso → clvd`) |
| `default_grid()` | legacy / tests | Return the canonical full-space 5° SDR grid (`IO.DEFAULT_GRID`) |
| `is_periodic_strike(strikes)` | `preprocess.jl` | Return `true` when sorted strike values cover the full 360° circle |
| `budgeted_plan(strategy, budget; strike_periodic=true)` | `preprocess.jl` | Select a deterministic coarse trial set within a budget |
| `generate_trials(plan::SearchPlan)` | search planning | Materialize selected global indices as `IO.TrialSet` |

## Trial nesting order

`generate_trials` nests `location → freq → duration → strike → dip → rake → iso → clvd`
(`location` outermost, `clvd` innermost), grouping each `(location, freq, duration)`
forward-cache combo contiguously.

## Axis expansion

`expand_axis(var0, dvar, n)` returns `n` values `var0 + i*dvar` for
`i = 0:n-1`. If `n ≤ 0`, it returns `[var0]`.
