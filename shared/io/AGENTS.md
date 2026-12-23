# IO Module — HDF5 I/O, Type Structs, Geophysics Utilities

## Types

| Struct | Export | Fields | Notes |
|---------------|-------------|------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| `EventInfo` | Yes | `longitude`, `latitude`, `depth`, `magnitude`, `origintime` | Event location and magnitude |
| `StationInfo` | Yes | `id`, `network`, `station`, `channel`, `latitude`, `longitude`, `elevation`, `dt`, `begin_time` | Station metadata |
| `ModuleData` | Yes | `obs`, `obs_norm2`, `gf`, `stf_pad`, `channel_id`, `station_idx` | Deduplicated per-group preprocessing output (no STF axis) |
| `PhasePick` | Yes | `station_id`, `P_time`, `S_time`, `P_polarity` | Phase arrival picks |
| `Strategy` | No | `strike_indices`, `dip_indices`, `rake_indices`, `iso_indices`, `clvd_indices`, `location_indices`, `freq_indices`, `duration_indices`, `iteration` | Full 8-axis index-only search strategy pointing into `/paraspace` |
| `TrialPlan` | Yes | 8 `Int32` axis vectors + `iteration::Int32` + `N_trials::Int64` | Compact virtual Cartesian trial plan (replaces materialized trial tables) |
| `ConfigError` | No (Config) | `func`, `msg` | Config interface error |

`ModuleData` stores per-band observation data (`obs`, `obs_norm2`) and padded,
duration-free per-location/per-band GF data (`gf`, `stf_pad`) keyed by 1-based
`Int` `location_idx`. Legacy `synamp`, `synamp_lag`, `dot_obs_gf_lag`, `amp_P`,
`amp_S`, `obs_psr`, and standalone Polarity fields are removed.

## Key Functions

### Database Writing

- `atomic_h5write(f, path)` — writes into PID-suffixed `.tmp.<pid>` and atomically renames into `path`
- `write_database(h5file, config, event, station, channel_data, gf_data, module_data::Dict{String, ModuleData}; paraspace=nothing)` — creates immutable `database.h5` with deduplicated `/{intermediate_key}/` groups
- `write_strategy(h5file, strategy)` — writes `/strategy` to immutable `strategy_0.h5`
- `write_plan(h5file, plan)` — writes `/plan` to immutable `plan_{N}.h5`
- `write_misfits(h5file, modname, data)` — writes per-module misfit matrix to `/misfits`
- `write_paraspace(h5file, paraspace)` — writes `/paraspace` group
- `write_output(h5file, solution, uncertainty, per_phase, per_station_summary, summary)` — writes immutable `output.h5`

### Database Reading

- `read_config(h5file) -> Dict` — recursive read of `/config`
- `read_event(h5file) -> EventInfo`
- `read_stations(h5file) -> Vector{StationInfo}`
- `read_phase_picks(h5file) -> Vector{PhasePick}` — reads the raw-input `/phase_picks` group
- `read_waveform(h5file, phase_id) -> Vector{Float64}` — reads raw-input `/waveforms/{phase_id}`
- `read_strategy(h5file) -> Strategy`
- `read_plan(h5file) -> TrialPlan`
- `read_misfits(h5file) -> Dict{Symbol, Matrix{Float64}}` — reads all misfit matrices from `/misfits`
- `read_greens(h5file, phase_id, location_idx) -> Matrix{Float64}` — reads raw GF at `/gf/{location_idx}/{channel_id}` (group names are 1-based indices into `/paraspace/{latitude,longitude,depth}`)
- `read_paraspace(h5file) -> Dict{String, Any}` — reads `/paraspace`

### Utilities

- `parse_time_iso(t_str) -> Float64` — ISO 8601 to seconds since epoch
- `haversine_distance(lat1, lon1, lat2, lon2) -> Float64` — great-circle distance (km)
- `compute_azimuth(lat1, lon1, lat2, lon2) -> Float64` — azimuth (degrees, 0 = N)
- `extract_station(phase_id) -> String` — station key from phase identifier
- `extract_phase_type(phase_id) -> String` — phase type ("P" or "S") from phase identifier
- `find_latest_strategy(dirs...)` / `find_latest_file(dir, prefix)` — discovers latest immutable `strategy_*.h5`, `plan_*.h5`, `assess_*.h5`

## HDF5 Schema

See `doc/schema.md` for the full schema specification.

Key points:

- Per-group data is written once to `/{intermediate_key}/` — shared by alias modules (e.g. `LagP` shares `XcorrP`)
- `/{intermediate_key}/obs/{band}/` contains `obs` and `obs_norm2`
- `/{intermediate_key}/gf/{location_idx}/{band}/` contains padded `gf` and `stf_pad` (no duration axis)
- Metadata (`channel_id`, `station_idx`) is written at the group root
