# Stage: `scripts/preprocess.jl` — Trial Generation

## Role

Runs once per iteration in the main pipeline loop (preprocess → forward/assess).
Reads the current strategy from `<RUN_DIR>/status/strategy_N.h5` (falling back
to `<DATA_DIR>/status/strategy_N.h5`), plans a deterministic subset of per-axis
**indices** within the configured budget, and atomically writes the compact
virtual `/plan` (8 `Int32` axis vectors + `Int64 N_trials` + `Int32 iteration`)
into `<RUN_DIR>/status/plan_N.h5`. No materialized trial table is ever written;
downstream stages decode any 1-based global trial index in O(1) via mixed-radix
order `location × freq × duration × strike × dip × rake × iso × clvd`.

## Usage

```bash
DATA_DIR=/path/to/data RUN_DIR=/path/to/run julia scripts/preprocess.jl
```

No CLI arguments. `RUN_DIR` defaults to `DATA_DIR` when unset:

| File | Path | Access |
|---|---|---|
| latest strategy | `<RUN_DIR>/status/strategy_N.h5` (fallback `<DATA_DIR>/status/`) | Read (`/strategy`) |
| output plan | `<RUN_DIR>/status/plan_N.h5` | Atomic Write (`/plan`) |

`FM_TRIAL_BUDGET` optionally limits the number of trials. When unset, the full
Cartesian-product count is used, preserving existing full-search behavior. The
driver exposes this as `--trial-budget <N>`.

## Inputs

### `strategy_N.h5` → `/strategy`

| Dataset | Type | Shape | Description |
|--------------------|---------|--------|-------------------------------------|
| `strike_indices` | Int32 | `[n]` | Strike indices to search |
| `dip_indices` | Int32 | `[n]` | Dip indices to search |
| `rake_indices` | Int32 | `[n]` | Rake indices to search |
| `iso_indices` | Int32 | `[n]` | ISO indices to search |
| `clvd_indices` | Int32 | `[n]` | CLVD indices to search |
| `location_indices` | Int32 | `[n]` | 3D location indices to search |
| `freq_indices` | Int32 | `[n]` | Freq band indices to search |
| `duration_indices` | Int32 | `[n]` | STF duration indices to search |
| `iteration` | Int32 | scalar | Iteration number |

When `database.h5` is present in `DATA_DIR`, `preprocess.jl` reads
`/paraspace/strike` for the selected `strike_indices` and checks
`Search.is_periodic_strike(...)` so partial strike arcs are sampled as ordered
axes (with both endpoints) rather than wrapped modulo 360°; otherwise it
defaults to `strike_periodic = true`.

## Outputs

### `plan_N.h5` → `/plan`

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `strike_indices` | Int32 | `[n_s]` | Selected strike indices into `/paraspace/strike` (1-based) |
| `dip_indices` | Int32 | `[n_d]` | Selected dip indices into `/paraspace/dip` (1-based) |
| `rake_indices` | Int32 | `[n_r]` | Selected rake indices into `/paraspace/rake` (1-based) |
| `iso_indices` | Int32 | `[n_i]` | Selected ISO indices into `/paraspace/iso` (1-based) |
| `clvd_indices` | Int32 | `[n_c]` | Selected CLVD indices into `/paraspace/clvd` (1-based) |
| `location_indices` | Int32 | `[n_loc]` | Selected 3D location indices into `/paraspace/{latitude,longitude,depth}` (1-based) |
| `freq_indices` | Int32 | `[n_f]` | Selected frequency band indices (1-based) |
| `duration_indices` | Int32 | `[n_dur]` | Selected STF duration indices (1-based) |
| `N_trials` | Int64 | scalar | Cartesian product trial count |
| `iteration` | Int32 | scalar | Iteration number |

## Responsibilities

1. **Find latest strategy file**: scan `RUN_DIR/status/` (fallback `DATA_DIR/status/`) for highest `N` in `strategy_N.h5`.
1. **Read strategy**: load `/strategy` group via `IO.read_strategy()`.
1. **Build compact plan**: call `Search.budgeted_plan(strategy, budget)` when budgeted or `Search.plan_from_strategy(strategy)` for full grid.
1. **Write immutable plan**: atomically write `/plan` to `<RUN_DIR>/status/plan_N.h5` via `IO.write_plan()`.

## Script Style

Flat, straight-line script — no `main()` wrapper. Runs top-down when executed.

- Shared modules via `using IO, Search, StageLog`
- Logger prefix: `"preprocess"`
- Log file: `{DATA_DIR}/preprocess.log`

## Dependencies

- `IO.jl` — `read_strategy`, `write_plan`, `find_latest_strategy`
- `Search.jl` — `budgeted_plan`, `plan_from_strategy`, `plan_n_trials`
- `StageLog.jl` — `setup_logger!`

## What It Does NOT Do

- Does NOT modify `strategy_N.h5`.
- Does NOT read or write intermediates or misfits.
- Does NOT write `database.h5` (only optionally reads `/paraspace/strike` for periodicity detection).
- Does NOT compute misfits or apply weights.
- Does NOT materialize a per-trial table (`plan_N.h5` stores only compact axis vectors).

## Design Notes

- `plan_N.h5` replaces the former materialized trial table so even 100M+ trials take only a few KB on disk and decode in O(1).
- Stage scripts take no CLI arguments; `driver.sh` exports `DATA_DIR` and `RUN_DIR`.
- All indices (`iso_indices`, `clvd_indices`, `location_indices`, `freq_indices`, `duration_indices`, `station_idx`) are 1-based. See Index Convention in `doc/schema.md`.

### 1-based index convention
