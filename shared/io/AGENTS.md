# IO Module — HDF5 I/O, Type Structs, Geophysics Utilities

## Types

| Struct | Export | Fields | Notes |
|---------------|-------------|------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| `EventInfo` | Yes | `longitude`, `latitude`, `depth`, `magnitude`, `origintime` | Event location and magnitude |
| `StationInfo` | Yes | `id`, `network`, `station`, `channel`, `latitude`, `longitude`, `elevation`, `dt`, `begin_time` | Station metadata |
| `ModuleData` | Yes | `obs`, `obs_norm2`, `gf`, `synamp`, `synamp_lag`, `dot_obs_gf_lag`, `amp_P`, `amp_S`, `obs_psr`, `channel_id`, `station_idx` | Unified per-module preprocessing output |
| `PhasePick` | Yes | `station_id`, `P_time`, `S_time`, `P_polarity` | Phase arrival picks |
| `TrialSet` | Yes | `strike_idx`, `dip_idx`, `rake_idx`, `iso_idx`, `clvd_idx`, `location_idx`, `freq_idx`, `duration_idx` | Search trial generation output (indices only; physical values live in `/paraspace`) |
| `Strategy` | No | `strike_indices`, `dip_indices`, `rake_indices`, `iso_indices`, `clvd_indices`, `location_indices`, `freq_indices`, `duration_indices`, `iteration` | Full 8-axis index-only search strategy pointing into `/paraspace` |
| `ConfigError` | No (Config) | `func`, `msg` | Config interface error |

`ModuleData` replaced the earlier `XCorrObs`, `XCorrGF`, `PolarityGF` structs.
It stores per-band observation data and per-location/per-band/per-duration GF data keyed by 1-based `Int` `location_idx`, with
per-operator reduction fields populated depending on module type:

- `obs_norm2`, `synamp_lag`, `dot_obs_gf_lag` — XCorr (per-lag reductions)
- `synamp` — legacy single-window Gram matrix (XCorr, pre per-lag refactor)
- `amp_P`, `amp_S`, `obs_psr` — legacy standalone PSR fields; active PSR reuses XCorr `obs_norm2` and forward `syn_energy`
- `gf` — trimmed GF waveforms (debug-only, XCorr)

## Key Functions

### Database Writing

- `write_database(h5file, config, event, station, channel_data, gf_data, module_data::Dict{String, ModuleData}; paraspace=nothing)` — creates `database.h5` from scratch; writes `/paraspace`, `/config`, `/event`, `/station`, `/channel`, `/gf`, and per-module groups `/{ModuleName}/` with obs and gf data
- `write_strategy(h5file, strategy)` — writes `/strategy` to `status_N.h5`
- `write_trials(h5file, trials)` — writes `/trials` to `status_N.h5`
- `write_misfits(h5file, modname, data)` — writes per-module misfit matrix to `/misfits`
- `write_paraspace(h5file, paraspace)` — writes `/paraspace` group
- `write_output(h5file, solution, uncertainty, per_phase, per_station_summary, summary)` — writes final `output.h5`

### Database Reading

- `read_config(h5file) -> Dict` — recursive read of `/config`
- `read_event(h5file) -> EventInfo`
- `read_stations(h5file) -> Vector{StationInfo}`
- `read_phase_picks(h5file) -> Vector{PhasePick}` — reads the raw-input `/phase_picks` group
- `read_waveform(h5file, phase_id) -> Vector{Float64}` — reads raw-input `/waveforms/{phase_id}`
- `read_trials(h5file) -> TrialSet`
- `read_strategy(h5file) -> Strategy`
- `read_misfits(h5file) -> Dict{Symbol, Matrix{Float64}}` — reads all misfit matrices from `/misfits`
- `read_greens(h5file, phase_id, location_idx) -> Matrix{Float64}` — reads raw GF at `/gf/{location_idx}/{channel_id}` (group names are 1-based indices into `/paraspace/{latitude,longitude,depth}`)
- `read_paraspace(h5file) -> Dict{String, Any}` — reads `/paraspace`

### Utilities

- `parse_time_iso(t_str) -> Float64` — ISO 8601 to seconds since epoch
- `haversine_distance(lat1, lon1, lat2, lon2) -> Float64` — great-circle distance (km)
- `compute_azimuth(lat1, lon1, lat2, lon2) -> Float64` — azimuth (degrees, 0 = N)
- `extract_station(phase_id) -> String` — station key from phase identifier
- `extract_phase_type(phase_id) -> String` — phase type ("P" or "S") from phase identifier
- `find_latest_status(status_dir) -> (filepath, iteration)` — finds highest `status_N.h5`

## HDF5 Schema

See `doc/schema.md` for the full schema specification.

Key points:

- Per-module data is written to `/{ModuleName}/` — group name matches the module instance name from `misfit_modules`
- `/{ModuleName}/obs/{band}/` contains preprocessed observation data
- `/{ModuleName}/gf/{location_idx}/{band}/{duration}/` contains preprocessed Green's functions
- Metadata (`channel_id`, `station_idx`) is written at the module group root
