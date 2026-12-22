# Data Interface: HDF5 Schema

## Dimension Symbols

| Symbol | Description | Typical Value |
|----------------------|--------------------------------------------------|-----------------|
| `N_stations` | Unique physical stations (no channel dimension) | 6–30 |
| `N_channels` | Unique (station, channel) pairs | 10–90 |
| `N_phases_P` | P-phase entries (one per station per channel) | 10–90 |
| `N_phases_S` | S-phase entries (one per station per channel) | 10–90 |
| `N_phases` | Total phase entries = N_phases_P + N_phases_S | 20–180 |
| `N_locations` | 3D source location candidates `(lat, lon, depth)` | configurable |
| `N_isos` | ISO component candidates (ζ ∈ [-1, 1]) | configurable |
| `N_clvds` | CLVD component candidates (χ ∈ [-0.5, 0.5]) | configurable |
| `N_depths` | Depth levels (legacy alias of `N_locations`) | 10–40 |
| `N_bands` | Frequency band combinations | configurable |
| `N_durations` | Gaussian STF duration candidates (σ) | configurable |
| `N_modules` | Active misfit modules (counted by instance) | 2–3 |
| `N_samples_raw` | Raw waveform samples per channel before trimming | input-dependent |
| `N_samples` | Trimmed waveform samples per phase | 200–20000 |
| `N_polarity_samples` | Polarity window samples | 50–200 |

All datasets use `Float64` unless noted. Scalars stored as scalar datasets.

Phase key convention: `{network}.{station}.{channel}.{phase_type}`.
Channel ID convention: `{station_id}.{channel}` (e.g. `NET.ST1.Z`).

### Index Convention

All array/vector indices throughout the schema are **1-based** (Julia convention).
Values correspond directly to Julia array indexing. Zero is not a valid index.

| Field | Group | Description |
|--------------------|------------------------|---------------------------------------------------------|
| `iso_indices` | `/strategy` | ISO indices to search (1..N_isos) |
| `clvd_indices` | `/strategy` | CLVD indices to search (1..N_clvds) |
| `location_indices` | `/strategy` | 3D location indices to search (1..N_locations) |
| `freq_indices` | `/strategy` | Frequency band indices to search (1..N_bands) |
| `duration_indices` | `/strategy` | STF duration indices to search (1..N_durations) |
| `band_low` | `/config/{ModuleName}` | Low-cut index into `/paraspace/frequency` (per-module) |
| `band_high` | `/config/{ModuleName}` | High-cut index into `/paraspace/frequency` (per-module) |
| `station_idx` | `/{ModuleName}` | Station table index (1..N_stations) |
| `iso_idx` | `/trials` | ISO index per trial (1..N_isos) |
| `clvd_idx` | `/trials` | CLVD index per trial (1..N_clvds) |
| `location_idx` | `/trials` | 3D location index per trial (1..N_locations) |
| `freq_idx` | `/trials` | Frequency band index per trial (1..N_bands) |
| `duration_idx` | `/trials` | STF duration index per trial (1..N_durations) |

This applies to all HDF5 files (`database.h5`, `status_N.h5`, `output.h5`).

______________________________________________________________________

## `database.h5` — Static Data (Written by input.jl)

### `/paraspace`

Expanded float arrays for all parameter-space dimensions. Values are the actual
parameter values (not indices). Downstream stages reference these via integer
indices stored in `/strategy` and `/trials` in `status_{N}.h5`.

| Dataset | Type | Shape | Description |
|-------------|---------|-----------------|-----------------------------------------------------------------------------------|
| `strike` | Float64 | `[N_strike]` | All strike values from grid expansion (deg) |
| `dip` | Float64 | `[N_dip]` | All dip values from grid expansion (deg) |
| `rake` | Float64 | `[N_rake]` | All rake values from grid expansion (deg) |
| `iso` | Float64 | `[N_isos]` | Zhu & Ben-Zion (2013) ISO candidates ζ ∈ [-1, 1] |
| `clvd` | Float64 | `[N_clvds]` | Zhu & Ben-Zion (2013) CLVD candidates χ ∈ [-0.5, 0.5] |
| `latitude` | Float64 | `[N_locations]` | Hypocenter latitude per location (deg) |
| `longitude` | Float64 | `[N_locations]` | Hypocenter longitude per location (deg) |
| `depth` | Float64 | `[N_locations]` | Hypocenter depth per location (km) |
| `frequency` | Float64 | `[N_freq]` | Discrete frequency values (Hz). Low/high cuts of each band index into this array. |
| `duration` | Float64 | `[N_durations]` | Gaussian STF σ candidates (s) |

Dimension sizes are determined by the initial grid configuration. `/strategy`
in `status_{N}.h5` provides integer indices into these arrays.

### `/config`

Algorithm metadata and module-specific parameters. Physical parameter values live in
`/paraspace`; search-axis indices live in `/strategy` and `/trials`. Module metadata
may contain integer references such as `band_low` and `band_high`.

| Dataset | Type | Shape | Description |
|------------------|--------|---------------|----------------------------------------------------------------|
| `misfit_modules` | String | `[N_modules]` | Active objectives (baseline: XcorrP/S, LagP/S, Psr, PolarityP) |
| `sample_rate` | Float64 | scalar | Optional target inversion sampling rate in Hz (present when `Config.sample_rate()` is set) |
| `gf_moment` | Float64 | scalar | Reference scalar moment M_ref (N·m) for unit-norm GFs (default `1.0`) |
| `magnitude_method` | String | scalar | Magnitude estimator (`"rms_median"`/`"rms_mean"`/`"lsq_median"`/`"lsq_global"`) |
Per-module settings in sub-groups, named after each module instance as listed
in `misfit_modules`. Present only when the module is active:

- **`/config/{ModuleName}/`**: XCorr and Lag base instances have
  `max_lag_periods`, `filter_order`, `trim`, `band_low`, `band_high`. Expression
  objectives carry `bases` and `primitives` instead of preprocessing parameters.

Each module group also carries misfit-decomposition metadata (see
`doc/misfit-decomposition.md`):

| Dataset | Type | Shape | Description |
|---------------|--------|--------|------------------------------------------------------------------------------------------------------------|
| `operator` | String | scalar | Pipeline operator name (`"Xcorr"`/`"Expression"`/legacy composer) |
| `output` | String | scalar | Selected output field (`"cc_max"`/`"best_lag"`/...) |
| `is_composed` | Int8 | scalar | 0=Level 1 base, 1=Level 2 composed |
| `phase` | String | scalar | Phase type (`"P"`/`"S"`) — Level 1 only |
| `channel` | String | scalar | Channel filter (`""`=none, `"Z"`/`"N"`/`"E"`) - Level 1 only |
| `intermediate_key` | String | scalar | Canonical `/intermediates/{key}` group name (Level 1 only; legacy default `{operator}{phase}[_{channel}]`) |
| `bases` | String | `[k]` | Base misfit names — Level 2 only |
| `primitives` | String | `[k]` | DSL primitive requirements (`max_cc`/`lag_cc`/`energy`/`rms`/`amp_scale`/`sign_scale`) — `Expression` only |

DSL 目标函数注册后写入 `/config/objectives/{ObjectiveName}/`。表达式以递归节点组存储：

| Dataset/group | Type | Description |
| `kind` | String | `"input"`、`"waveform"`、`"literal"` 或 `"call"` |
| `name` | String | 输入节点名称，仅 `input` 节点存在 |
| `role` / `phase` | String | `observed`/`synthetic` 与 `P`/`S`，仅 `waveform` 节点存在 |
| `band` / `window` | Float64 | 单频带为 `[2]` 向量；多频带候选为 `[K × 2]` 矩阵（`window` 为 `[2]`），仅 `waveform` 节点存在 |
| `channel` / `filter_order` | String / Int | 通道过滤与滤波器阶数，仅 `waveform` 节点存在 |
| `value` | Number | 常量值，仅 `literal` 节点存在 |
| `op` | String | 算子名称，仅 `call` 节点存在 |
| `args/{1..N}` | Group | 按位置编号的子表达式 |
| `kwargs/{name}` | scalar | 算子关键字参数，例如 `maxlag` |

DSL 编译器将根 XCorr/lag 目标降低为基础计算，将其余合法组合降低为通用 `Expression`；`misfit_modules` 和每模块配置是编译产物，供后续阶段直接使用。

| Dataset | Type | Shape | Description |
|-------------|-------|-------------|------------------------------------------------------|
| `band_low` | Int32 | `[N_bands]` | Low-cut indices into `/paraspace/frequency` (XCorr) |
| `band_high` | Int32 | `[N_bands]` | High-cut indices into `/paraspace/frequency` (XCorr) |

### `/event`

| Dataset | Type | Shape | Description |
|--------------|---------|--------|------------------------|
| `longitude` | Float64 | scalar | Event longitude (deg) |
| `latitude` | Float64 | scalar | Event latitude (deg) |
| `depth` | Float64 | scalar | Event depth (km) |
| `magnitude` | Float64 | scalar | Event magnitude |
| `origintime` | String | scalar | Origin time (ISO 8601) |

### `/station`

Flat arrays indexed by `N_stations` (one row per unique **physical station**,
without channel dimension).

| Dataset | Type | Shape | Description |
|--------------|---------|----------------|---------------------------------------|
| `id` | String | `[N_stations]` | Station identifier (`NET.ST1`) |
| `network` | String | `[N_stations]` | Network code |
| `station` | String | `[N_stations]` | Station name |
| `latitude` | Float64 | `[N_stations]` | Station latitude (deg) |
| `longitude` | Float64 | `[N_stations]` | Station longitude (deg) |
| `elevation` | Float64 | `[N_stations]` | Station elevation (m) |
| `dt` | Float64 | `[N_stations]` | Sampling interval (s); equal to `1 / Config.sample_rate()` when configured |
| `begin_time` | String | `[N_stations]` | Recording start time (ISO 8601) |
| `distance` | Float64 | `[N_stations]` | Epicentral distance (km) |
| `azimuth` | Float64 | `[N_stations]` | Event-to-station azimuth (deg) |
| `P_time` | String | `[N_stations]` | P-wave arrival time (ISO 8601) |
| `S_time` | String | `[N_stations]` | S-wave arrival time (ISO 8601) |
| `P_polarity` | Int8 | `[N_stations]` | P-wave first-motion polarity (1/-1/0) |

### `/channel`

One dataset per channel-station pair. Dataset name: `{station_id}.{channel}`
(e.g. `NET.ST1.Z`). Shape `[N_samples_raw]`. Stored at the target inversion sampling interval
when `Config.sample_rate()` is configured.

### `/gf`

Green's functions, grouped by **location index**. One dataset per channel-station
pair per 3D source location. Stored at the target inversion sampling interval when
`Config.sample_rate()` is configured.

Location group names are **1-based indices into `/paraspace/{latitude,longitude,depth}`** (matching
`/trials/location_idx`), so distinct epicenters sharing the same depth never collide.

```
/gf/{location_idx}/{station_id}.{channel}    Float64[N_samples_raw × 6]   GF matrix (time × MT components)
```

### `/{ModuleName}` — Per-Misfit-Module Data

Each active misfit module instance gets its own group, named after the module
instance as listed in `misfit_modules`. Level 1 XCorr/Lag instances own data
groups; composed `Expression` objectives only reference their bases and primitive requirements.

The internal structure follows a general schema:

**Per-group metadata (group root):**

| Dataset | Type | Shape | Description |
|---------------|--------|---------------|----------------------------------------|
| `channel_id` | String | `[N_entries]` | Channel identifier per entry |
| `station_idx` | Int32 | `[N_entries]` | Index into `/station` tables (1-based) |

**`/{ModuleName}/obs/{band}/`**

Observation data per frequency band. `band` is the 1-indexed band number.

| Dataset | Type | Shape | Description |
|-------------|---------|--------------------------|-----------------------------------------------------------|
| `obs` | Float64 | `[N_entries, N_samples]` | Preprocessed observed data (XCorr: fixed obs window) |
| `obs_norm2` | Float64 | `[N_entries]` | Energy of each trace (XCorr modules only) |
| `obs_psr` | Float64 | `[N_entries]` | `log10(rms_P / rms_S)` amplitude ratio (PSR modules only) |

**`/{ModuleName}/gf/{idx}/{band}/{duration_idx}/`**

Green's function data per depth, frequency band, and STF duration index.

| Dataset | Type | Shape | Description |
|----------|---------|-----------------------------|--------------------------------------------------------------------------------------|
| `gf` | Float64 | `[N_entries, 6, N_samples]` | Preprocessed Green's functions |
| `amp_P` | Float64 | `[N_entries, 6, 6]` | GFᵀ·GF within P window (PSR only) |
| `amp_S` | Float64 | `[N_entries, 6, 6]` | GFᵀ·GF within S window (PSR only) |
| `synamp` | Float64 | `[N_entries, 6, 6]` | Single-window GF auto-correlation — legacy (pre per-lag refactor), no longer written |

The exact shape dimensions depend on the module type:

- For XCorr instances: `N_entries = N_phases_{P,S}` (number of phase entries)
- For Polarity: `N_entries = N_channels` (number of channels)
- For PSR: `N_entries = N_stations` (one entry per station with both P and S picks)

Location group names follow `/gf/{location_idx}` (1-based index into
`/paraspace/{latitude,longitude,depth}`), consistent with `/trials/location_idx`.

XCorr reductions also carry the duration level:

```
/{ModuleName}/synamp_lag/{location_idx}/{band}/{duration_idx}
/{ModuleName}/dot_obs_gf_lag/{band}/{duration_idx}
```

The Layer 0 `/preprocess` and `/gf_preprocessed` debug persistence is not part
of the current schema.

> Active PSR and polarity are Expression objectives over XCorr data. Legacy
> standalone `obs_psr`/`amp_P`/`amp_S` and Polarity preprocessing fields are not used.

______________________________________________________________________

## `status_{N}.h5` — Per-Iteration Workflow File

One file per iteration, built incrementally by pipeline stages.

### `/strategy`

Current-iteration search grid definition. All 8 axes are stored uniformly as
1-based integer index subsets pointing into `/paraspace/{strike,dip,rake,iso,clvd,latitude/longitude/depth,frequency,duration}`,
plus the iteration counter.

| Dataset | Type | Shape | Description |
|--------------------|---------|--------|--------------------------------------------------------|
| `strike_indices` | Int32 | `[n]` | Indices into `/paraspace/strike` |
| `dip_indices` | Int32 | `[n]` | Indices into `/paraspace/dip` |
| `rake_indices` | Int32 | `[n]` | Indices into `/paraspace/rake` |
| `iso_indices` | Int32 | `[n]` | Indices into `/paraspace/iso` |
| `clvd_indices` | Int32 | `[n]` | Indices into `/paraspace/clvd` |
| `location_indices` | Int32 | `[n]` | Indices into `/paraspace/{latitude,longitude,depth}` |
| `freq_indices` | Int32 | `[n]` | Indices into `/paraspace/frequency` bands (1..N_bands) |
| `duration_indices` | Int32 | `[n]` | Indices into `/paraspace/duration` (1..N_durations) |
| `iteration` | Int32 | scalar | Iteration number |

`Config.mt_grid()` supplies SDR + `iso` + `clvd` axes (omitted keys fall back
to the 5° pure-DC defaults matching `IO.DEFAULT_GRID` / `Search.default_grid()`).
`IO.read_strategy` retains backward-compatible fallback for legacy files using
`nstrike`/`ndip`/`nrake` (or `strike0/dstrike/nstrike`...) and `depth_indices`.
Current `assess.jl` converges after the first iteration and does not write
`status_{N+1}.h5`.

### `/trials`

| Dataset | Type | Shape | Description |
|----------------|-------|--------------|------------------------------------------------------|
| `strike_idx` | Int32 | `[N_trials]` | Strike axis index into `/paraspace/strike` (1-based) |
| `dip_idx` | Int32 | `[N_trials]` | Dip axis index into `/paraspace/dip` (1-based) |
| `rake_idx` | Int32 | `[N_trials]` | Rake axis index into `/paraspace/rake` (1-based) |
| `iso_idx` | Int32 | `[N_trials]` | ISO index into `/paraspace/iso` (1-based) |
| `clvd_idx` | Int32 | `[N_trials]` | CLVD index into `/paraspace/clvd` (1-based) |
| `location_idx` | Int32 | `[N_trials]` | 3D location index into `/paraspace/{latitude,longitude,depth}` (1-based) |
| `freq_idx` | Int32 | `[N_trials]` | Frequency band index |
| `duration_idx` | Int32 | `[N_trials]` | STF duration index into `/paraspace/duration` |
| `N_trials` | Int32 | scalar | Trial count |

Trials carry **indices only** — physical values (strike/dip/rake/depth/duration)
are not stored per trial. They live exclusively in the `/paraspace`
axis arrays and are resolved on demand (forward MT conversion, `output.jl`
best-trial/uncertainty).

### `/intermediates`

Raw kernel intermediate products (written by C++ forward, consumed by
Julia `assess.jl`). Grouped by `/config/{Module}/intermediate_key` (legacy
default `{Operator}{Phase}[_{channel}]`, e.g. `XcorrP`, `XcorrS`; distinct
groups are evaluated independently across phases, bands, windows, and maxlags).
Multiple misfit instances sharing the exact same configuration share one group.

| Group | Dataset | Type | Shape | Description |
|--------------|--------------|---------|-------------------------|-------------------------------------------------|
| `Xcorr{P,S}` | `cc_max` | Float64 | `[N_phases × N_trials]` | signed max normalized CC value |
| `Xcorr{P,S}` | `best_lag` | Int32 | `[N_phases × N_trials]` | best-lag offset (samples, relative to maxlag) |
| `Xcorr{P,S}` | `syn_energy` | Float64 | `[N_phases × N_trials]` | center-lag `mᵀGᵀGm`; written when PSR is active |
| `Xcorr{P,S}` | `amp_scale` | Float64 | `[N_phases × N_trials]` | half peak-to-peak synthetic amplitude |
| `Xcorr{P,S}` | `sign_scale` | Int8 | `[N_phases × N_trials]` | sign of the earlier min/max extremum |

`assess.jl` transforms these into final misfits via Output extractors
(Level 1) and Composers (Level 2). See `doc/misfit-decomposition.md`.

### `/misfits`

Raw per-module channel/native-entry misfits (unweighted, unaggregated). One dataset per
module instance. `/misfit_index/{ModuleName}` records `channel_id`, 1-based
`station_idx`, and aggregation `level` (`phase` or `channel`) for channel-indexed
matrices, including composed DSL objectives.

### `/aggregate`

Aggregation uses sums only. Channel-indexed objective values are aligned by physical
channel and summed once; channel totals are summed within each station; native
station-indexed objective values are then added; station totals are summed into the
final trial misfit. Signed Lag remains raw under `/misfits` but contributes its
absolute value to aggregation.

| Dataset | Type | Shape | Description |
|-----------------------|---------|---------------------------|---------------------------------------------|
| `channel/channel_id` | String | `[N_channels]` | Union of physical channel IDs |
| `channel/station_idx` | Int32 | `[N_channels]` | Channel row → `/station` row |
| `channel/phase_sum` | Float64 | `[N_channels x N_trials]` | Sum of phase-indexed objectives per channel |
| `channel/direct_sum` | Float64 | `[N_channels x N_trials]` | Sum of channel-indexed objectives |
| `channel/total` | Float64 | `[N_channels x N_trials]` | Phase sum + direct channel sum |
| `station/channel_sum` | Float64 | `[N_stations x N_trials]` | Sum of channel totals by station |
| `station/direct_sum` | Float64 | `[N_stations x N_trials]` | Sum of native station objectives |
| `station/total` | Float64 | `[N_stations x N_trials]` | Channel sum + direct station sum |
| `total` | Float64 | `[N_trials]` | Sum of all station totals |

______________________________________________________________________

## `output.h5` — Final Results

(Unchanged — see previous schema version.)

### `/solution`

| Dataset | Type | Shape | Description |
|-----------------|---------|--------|------------------------------------------------------------|
| `strike` | Float64 | scalar | Best-fit strike (deg) |
| `dip` | Float64 | scalar | Best-fit dip (deg) |
| `rake` | Float64 | scalar | Best-fit rake (deg) |
| `iso` | Float64 | scalar | Best-fit ISO ζ (dimensionless) |
| `clvd` | Float64 | scalar | Best-fit CLVD χ (dimensionless) |
| `latitude` | Float64 | scalar | Best-fit latitude (deg) |
| `longitude` | Float64 | scalar | Best-fit longitude (deg) |
| `depth` | Float64 | scalar | Best-fit depth (km) |
| `location_idx` | Float64 | scalar | Best-fit 1-based index into `/paraspace/{latitude,longitude,depth}` |
| `scalar_moment` | Float64 | scalar | Estimated scalar seismic moment M0 (N·m) at best trial |
| `magnitude` | Float64 | scalar | Estimated moment magnitude Mw (Hanks & Kanamori 1979) |
| `magnitude_method` | String | scalar | Estimator used (`rms_median`/`rms_mean`/`lsq_median`/`lsq_global`) |
| `origin_time` | String | scalar | Derived origin time ISO 8601 (`event.origintime + origin_time_shift`) |
| `origin_time_shift` | Float64 | scalar | Derived mean signed phase shift (s) at best trial |
| `duration` | Float64 | scalar | Best-fit Gaussian STF σ (s) |
| `duration_idx` | Float64 | scalar | Best-fit index into `/paraspace/duration` |
| `moment_tensor` | Float64 | `[6]` | [Mxx, Myy, Mzz, Mxy, Mxz, Myz] |
| `misfit` | Float64 | scalar | Hierarchical sum across objectives, channels, and stations |

### `/uncertainty`

| Dataset | Type | Shape | Description |
|--------------------------|---------|--------------------------------|-------------------------|
| `strike_std` | Float64 | scalar | Strike uncertainty |
| `dip_std` | Float64 | scalar | Dip uncertainty |
| `rake_std` | Float64 | scalar | Rake uncertainty |
| `iso_std` | Float64 | scalar | ISO uncertainty |
| `clvd_std` | Float64 | scalar | CLVD uncertainty |
| `latitude_range` | Float64 | `[2]` | Latitude bounds [min, max] |
| `longitude_range` | Float64 | `[2]` | Longitude bounds [min, max] |
| `depth_range` | Float64 | `[2]` | Depth bounds [min, max] |
| `magnitude_std` | Float64 | scalar | Sample std of per-phase Mw estimates at best trial |
| `origin_time_std` | Float64 | scalar | Std of signed phase shifts at best trial (s) |
| `freq_test_misfit_curve` | Float64 | `[N_bands, N_freq_test_mechs]` | Misfit vs frequency |

### `/per_phase`

Phase-level misfit breakdown for the best trial.

| Dataset | Type | Shape | Description |
|---------------------|---------|--------------------------|-----------------------------------|
| `phase_id` | String | `[N_phases]` | Phase identifiers (when multiple active bands share a phase, suffixed with `@{intermediate_key}`) |
| `station_id` | String | `[N_phases]` | Station identifiers |
| `phase_type` | String | `[N_phases]` | "P" or "S" |
| `misfit_per_module` | Float64 | `[N_modules x N_phases]` | Final misfit per module per phase |
| `selected` | Int32 | `[N_phases]` | Phase selected in final solution |
| `cross_correlation` | Float64 | `[N_phases]` | Best XCorr per phase |
| `time_shift` | Float64 | `[N_phases]` | Signed phase time shift `best_lag * dt` (s) at best trial |

### `/per_station_summary`

| Dataset | Type | Shape | Description |
|--------------------------|---------|----------------------------|----------------------------------------------------------|
| `station_id` | String | `[N_stations]` | Station identifiers |
| `n_phases` | Int32 | `[N_stations]` | Number of phases per station |
| `mean_cross_correlation` | Float64 | `[N_stations]` | Mean XCorr across station phases |
| `misfit_per_module` | Float64 | `[N_modules x N_stations]` | Summed module contribution per station at the best trial |
| `misfit_total` | Float64 | `[N_stations]` | Aggregate misfit per station |

### `/summary`

| Dataset | Type | Shape | Description |
|----------------------|--------|--------|------------------------|
| `total_iterations` | Int32 | scalar | Total iterations |
| `total_trials` | Int32 | scalar | Total trials evaluated |
| `convergence_reason` | String | scalar | Why pipeline stopped |
