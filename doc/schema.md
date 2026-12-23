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
|---|---|---|
| `strike_indices` | `/strategy`, `/plan` | Strike indices into `/paraspace/strike` |
| `dip_indices` | `/strategy`, `/plan` | Dip indices into `/paraspace/dip` |
| `rake_indices` | `/strategy`, `/plan` | Rake indices into `/paraspace/rake` |
| `iso_indices` | `/strategy`, `/plan` | ISO indices into `/paraspace/iso` |
| `clvd_indices` | `/strategy`, `/plan` | CLVD indices into `/paraspace/clvd` |
| `location_indices` | `/strategy`, `/plan` | 3D location indices into `/paraspace/{latitude,longitude,depth}` |
| `freq_indices` | `/strategy`, `/plan` | Frequency band indices (1..N_bands) |
| `duration_indices` | `/strategy`, `/plan` | STF duration indices (1..N_durations) |
| `band_low` | `/config/{ModuleName}` | Low-cut index into `/paraspace/frequency` (per-module) |
| `band_high` | `/config/{ModuleName}` | High-cut index into `/paraspace/frequency` (per-module) |
| `station_idx` | `/{intermediate_key}` | Station table index (1..N_stations) |
| `trial_idx` | `/top_k` | Global 1-based virtual trial index decoded via `/plan` |

All stage HDF5 files are immutable after atomic `.tmp.<pid>` → rename write:

- `<DATA_DIR>/database.h5` (static, `input.jl`)
- `<DATA_DIR>/status/strategy_0.h5` (static, `input.jl`)
- `<RUN_DIR>/status/plan_{N}.h5` (`preprocess.jl`)
- `<RUN_DIR>/status/intermediates_{N}.h5` (optional, `forward` in `--mode cached`)
- `<RUN_DIR>/status/assess_{N}.h5` (`assess.jl`)
- `<RUN_DIR>/output.h5` (`output.jl`)

______________________________________________________________________

## `database.h5` — Static Data (Written by input.jl)

### `/paraspace`

Expanded float arrays for all parameter-space dimensions. Values are the actual
parameter values (not indices). Downstream stages reference these via integer
indices stored in `/strategy` (`strategy_0.h5`) and `/plan` (`plan_{N}.h5`).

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
in `strategy_0.h5` and `/plan` in `plan_{N}.h5` provide integer indices into these arrays.

### `/config`

Algorithm metadata and module-specific parameters. Physical parameter values live in
`/paraspace`; search-axis indices live in `/strategy` and `/plan`. Module metadata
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
`/plan/location_indices`), so distinct epicenters sharing the same depth never collide.

```
/gf/{location_idx}/{station_id}.{channel}    Float64[N_samples_raw × 6]   GF matrix (time × MT components)
```

### `/{intermediate_key}` — Deduplicated Preprocessed Data

Preprocessed waveform groups are stored **once** per canonical
`/config/{ModuleName}/intermediate_key` (e.g. `/XcorrP`, `/XcorrS`). Alias
modules sharing the same waveform signature (such as `LagP` sharing `XcorrP`) do
NOT duplicate this group in `database.h5`.

**Per-group metadata (group root):**

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `channel_id` | String | `[N_entries]` | Channel identifier per entry |
| `station_idx` | Int32 | `[N_entries]` | Index into `/station` tables (1-based) |

**`/{intermediate_key}/obs/{band}/`**

Observation data per local frequency band (`1..K`).

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `obs` | Float64 | `[N_entries, N_samples]` | Preprocessed observed data (fixed obs window) |
| `obs_norm2` | Float64 | `[N_entries]` | Squared energy `‖obs‖²` of each trace |

**`/{intermediate_key}/gf/{location_idx}/{band}/`**

Preprocessed Green's function data per location and local frequency band — **no
`duration_idx` axis**. Each trace keeps symmetric `±stf_pad` boundary samples
(`stf_pad = round(Int, 3 * max_sigma / dt)`) for online Gaussian STF convolution
in `forward` and `output.jl`.

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `gf` | Float64 | `[N_entries, 6, N_samples + 2*stf_pad]` | Preprocessed padded Green's functions |
| `stf_pad` | Int32 | scalar | Symmetric zero-padded boundary half-width (samples) |

Legacy `synamp`, `synamp_lag`, `dot_obs_gf_lag`, `amp_P`, `amp_S`, `obs_psr`, and
standalone Polarity groups are removed.

______________________________________________________________________

## `strategy_0.h5` — Initial Search Strategy (`<DATA_DIR>/status/strategy_0.h5`)

Written once by `input.jl`.

### `/strategy`

All 8 search axes stored uniformly as 1-based `Int32` index vectors pointing into
`/paraspace/{strike,dip,rake,iso,clvd,latitude/longitude/depth,frequency,duration}`,
plus the iteration counter.

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `strike_indices` | Int32 | `[n]` | Indices into `/paraspace/strike` |
| `dip_indices` | Int32 | `[n]` | Indices into `/paraspace/dip` |
| `rake_indices` | Int32 | `[n]` | Indices into `/paraspace/rake` |
| `iso_indices` | Int32 | `[n]` | Indices into `/paraspace/iso` |
| `clvd_indices` | Int32 | `[n]` | Indices into `/paraspace/clvd` |
| `location_indices` | Int32 | `[n]` | Indices into `/paraspace/{latitude,longitude,depth}` |
| `freq_indices` | Int32 | `[n]` | Indices into `/paraspace/frequency` bands (1..N_bands) |
| `duration_indices` | Int32 | `[n]` | Indices into `/paraspace/duration` (1..N_durations) |
| `iteration` | Int32 | scalar | Iteration number |

______________________________________________________________________

## `plan_{N}.h5` — Compact Virtual Trial Plan (`<RUN_DIR>/status/plan_{N}.h5`)

Written atomically by `preprocess.jl`. Replaces materialized `/trials` tables:
any 1-based `trial_idx ∈ 1..N_trials` decodes in O(1) via mixed-radix order
`location × freq × duration × strike × dip × rake × iso × clvd` (`location`
outermost, `clvd` innermost).

### `/plan`

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `strike_indices` | Int32 | `[n_s]` | Selected strike indices (1-based) |
| `dip_indices` | Int32 | `[n_d]` | Selected dip indices (1-based) |
| `rake_indices` | Int32 | `[n_r]` | Selected rake indices (1-based) |
| `iso_indices` | Int32 | `[n_i]` | Selected ISO indices (1-based) |
| `clvd_indices` | Int32 | `[n_c]` | Selected CLVD indices (1-based) |
| `location_indices` | Int32 | `[n_loc]` | Selected 3D location indices (1-based) |
| `freq_indices` | Int32 | `[n_f]` | Selected frequency band indices (1-based) |
| `duration_indices` | Int32 | `[n_dur]` | Selected STF duration indices (1-based) |
| `N_trials` | Int64 | scalar | Cartesian product count |
| `iteration` | Int32 | scalar | Iteration number |

______________________________________________________________________

## `intermediates_{N}.h5` — Optional Cached Intermediates (`--mode cached`)

Written atomically by C++ `forward` only in `--mode cached` (in default `--mode stream`,
frames flow directly over the `FMSTRM01` binary pipe into `assess.jl` with no
intermediate disk file).

### `/meta`

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `N_trials` | Int64 | scalar | Total trial count |
| `iteration` | Int32 | scalar | Iteration number |

### `/intermediates/{intermediate_key}`

Grouped by `/config/{Module}/intermediate_key`. Stored C-order
`[N_phases × N_trials]` (read by `HDF5.jl` as `(N_trials, N_phases)`).

| Dataset | Type | Shape (HDF5) | Description |
|---|---|---|---|
| `cc_max` | Float32 | `[N_phases × N_trials]` | Signed max normalized CC value |
| `best_lag` | Int8/Int16/Int32 | `[N_phases × N_trials]` | Adaptive per group by `max_eff_maxlag` (≤127 / ≤32767 / else) |
| `syn_energy` | Float64 | `[N_phases × N_trials]` | Center-lag `mᵀGᵀGm`; written when PSR/energy/rms active |
| `amp_scale` | Float64 | `[N_phases × N_trials]` | Half peak-to-peak synthetic amplitude; written when waveform scale active |
| `sign_scale` | Int8 | `[N_phases × N_trials]` | Sign of the earlier min/max extremum; written when waveform scale active |

______________________________________________________________________

## `assess_{N}.h5` — Misfit Assessment & Top-K Results (`<RUN_DIR>/status/assess_{N}.h5`)

Written atomically by `scripts/assess.jl`.

### `/meta`

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `iteration` | Int32 | scalar | Iteration number |
| `N_trials` | Int64 | scalar | Total trial count |
| `save_level` | String | scalar | `"compact"` (default) or `"full"` |
| `top_k` | Int32 | scalar | Persisted Top-K count (`min(requested, N_trials)`) |
| `modules` | String | `[N_modules]` | Evaluated module names (sorted) |

### `/misfit_index/{ModuleName}`

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `channel_id` | String | `[N_entries]` | Channel identifier per row |
| `station_idx` | Int32 | `[N_entries]` | 1-based station index per row |
| `level` | String | scalar | `"phase"` or `"channel"` |

### `/aggregate`

Always persisted:

- `channel/channel_id` (`String[N_channels]`)
- `channel/station_idx` (`Int32[N_channels]`)
- `total` (`Float64[N_trials]`): hierarchical sum per trial

Additionally persisted in `--save-level full`:

- `channel/{phase_sum,direct_sum,total}` (`Float64[N_channels × N_trials]`)
- `station/{channel_sum,direct_sum,total}` (`Float64[N_stations × N_trials]`)

### `/top_k`

Sorted deterministically by `(total, trial_idx)` ascending (always persisted).

| Dataset | Type | Shape | Description |
|---|---|---|---|
| `trial_idx` | Int64 | `[K]` | 1-based virtual trial indices |
| `total` | Float64 | `[K]` | Aggregate misfit values |
| `station_total` | Float64 | `[N_stations × K]` | Station-level totals for Top-K trials |
| `misfits/{ModuleName}` | Float64 | `[N_entries × K]` | Per-module misfit slices for Top-K trials |
| `intermediates/{key}/cc_max` | Float32 | `[N_phases × K]` | Signed max CC slices for Top-K trials |
| `intermediates/{key}/best_lag` | Int32 | `[N_phases × K]` | Best-lag slices for Top-K trials |

### `/misfits` (only `--save-level full`)

Streamed per-chunk datasets `/misfits/{ModuleName}` (`Float64[N_entries × N_trials]`).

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
| `total_trials` | Int64 | scalar | Total trials evaluated |
| `convergence_reason` | String | scalar | Why pipeline stopped |
