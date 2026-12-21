# Stage: `scripts/preprocess.jl` — Trial Generation

## Role

Runs once per iteration in the main pipeline loop (preprocess → forward → assess).
Reads the current strategy from `status_N.h5`, plans a deterministic set of trial
parameters within the configured budget, and generates their Cartesian product of per-axis **indices**
(strike × dip × rake × iso × clvd × location × freq × duration — all 1-based indices into `/paraspace`),
and writes them into `/trials` in the same `status_N.h5`. The forward stage
then reads `/trials` and resolves physical values from `/paraspace`.

Trials carry **indices only** — physical values (angles in deg, depth in km)
are not stored per trial; they live exclusively in `database.h5:/paraspace`
and are resolved on demand (forward MT conversion, output best-trial reporting).

## Usage

```bash
DATA_DIR=/path/to/data julia scripts/preprocess.jl
```

No CLI arguments. Files are located via `ENV["DATA_DIR"]` (exported by driver.sh):

| File | Path (relative to `DATA_DIR`) | Access |
|---------------|-------------------------------|---------------------------------------|
| latest status | `status/status_N.h5` | Read (`/strategy`), Write (`/trials`) |

`FM_TRIAL_BUDGET` optionally limits the number of trials. When unset, the full
Cartesian-product count is used, preserving existing full-search behavior. The
driver exposes this as `--trial-budget <N>`.

## Inputs

### `status_N.h5` → `/strategy`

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

### `status_N.h5` → `/trials`

| Dataset | Type | Shape | Description |
|----------------|-------|--------------|------------------------------------------------------|
| `strike_idx` | Int32 | `[N_trials]` | Strike axis index into `/paraspace/strike` (1-based) |
| `dip_idx` | Int32 | `[N_trials]` | Dip axis index into `/paraspace/dip` (1-based) |
| `rake_idx` | Int32 | `[N_trials]` | Rake axis index into `/paraspace/rake` (1-based) |
| `iso_idx` | Int32 | `[N_trials]` | ISO index into `/paraspace/iso` (1-based) |
| `clvd_idx` | Int32 | `[N_trials]` | CLVD index into `/paraspace/clvd` (1-based) |
| `location_idx` | Int32 | `[N_trials]` | 3D location index into `/paraspace/{latitude,longitude,depth}` (1-based) |
| `freq_idx` | Int32 | `[N_trials]` | Frequency band index (1-based) |
| `duration_idx` | Int32 | `[N_trials]` | STF duration index (1-based) |
| `N_trials` | Int32 | scalar | Trial count |

## Responsibilities

1. **Find latest status file**: scan `status/` directory for highest `N` in
   `status_N.h5`. The file already exists from either `input.jl` (iteration 0)
   or the previous `assess.jl` (iteration N+1).
1. **Read strategy**: load `/strategy` group via `IO.read_strategy()`.
1. **Plan and generate trials**: call `Search.budgeted_plan(strategy, budget)`
   followed by `Search.generate_trials(plan)`. The planner preserves global
   1-based indices while selecting a deterministic coarse-to-fine subset.
1. **Write trials**: replace `/trials` group via `IO.write_trials()`.

## Script Style

Flat, straight-line script — no `main()` wrapper. Runs top-down when executed.

- Shared modules via `using IO, Search, StageLog`
- Logger prefix: `"preprocess"`
- Log file: `{DATA_DIR}/preprocess.log`

## Dependencies

- `IO.jl` — read_strategy, write_trials, find_latest_status
- `Search.jl` — budgeted_plan, generate_trials
- `StageLog.jl` — setup_logger!

## What It Does NOT Do

- Does NOT modify `/strategy` (assess.jl writes the next strategy).
- Does NOT read or write `/intermediates` or `/misfits`（forward/assess 分别负责）。
- Does NOT write `database.h5` (only optionally reads `/paraspace/strike` for periodicity detection).
- Does NOT compute misfits or apply weights.
- Does NOT prompt the operator (assess.jl handles interaction).
- Does NOT create `status_N.h5` — the file must already exist with `/strategy`;
  current single-iteration flow receives `status_0.h5` from `input.jl`.

## Design Notes (from review)

- Legacy `GridStrategy`/`Grid.TrialSet` duplicates were removed (2026-08-07): `Search.generate_trials`
  consumes the full `IO.Strategy` and returns `IO.TrialSet` directly — no conversion step.
- Trials are all-indices: `TrialSet` carries `strike_idx/dip_idx/rake_idx/iso_idx/clvd_idx/location_idx/freq_idx/duration_idx`; physical values stay in `/paraspace`.
- Stage scripts take no CLI arguments; driver.sh exports `DATA_DIR` to locate data files.
- All indices (`iso_indices`, `clvd_indices`, `location_indices`, `freq_indices`, `duration_indices`, `station_idx`,
  trial axis indices) are 1-based. See Index Convention in `doc/schema.md`.

### 1-based index convention
