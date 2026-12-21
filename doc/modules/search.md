# Module: Search

**Location**: `shared/search/` (Julia package `Search`)

Search defines parameter axes and expands an `IO.Strategy` into the Cartesian
product consumed by `scripts/preprocess.jl`. The previous Grid-based assess
refinement strategy has been archived under `archive/assess-refinement-v1/`
and is no longer active.

## Input

`IO.Strategy` carries 1-based global index vectors for all 8 search axes plus the
iteration number:

- `strike_indices`, `dip_indices`, `rake_indices`
- `iso_indices`, `clvd_indices`
- `location_indices`
- `freq_indices`
- `duration_indices`
- `iteration`

## Output

`generate_trials(strategy)` returns `IO.TrialSet` with 1-based parameter-space
indices. Trial order is
`location × freq × duration × strike × dip × rake × iso × clvd` (`location`
outermost, `clvd` innermost), keeping each `(location, freq, duration)`
forward-cache combo contiguous.

Empty index vectors on any axis default to index `1`.

## Budget-constrained planning

`budgeted_plan(strategy, budget)` returns a `SearchPlan` without changing the
fixed parameter space. It starts from boundary samples on ordered axes and two
opposite samples on periodic strike, then greedily bisects the axis with the
largest normalized resolution improvement. A refinement is accepted only when
the resulting Cartesian product remains within `budget`.

`generate_trials(plan)` materializes the selected global indices. The preprocess
stage now uses this path; without `FM_TRIAL_BUDGET` it passes the full Cartesian
product count and therefore retains full-search behavior.
