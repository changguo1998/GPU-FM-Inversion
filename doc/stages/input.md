# Stage: `scripts/input.jl` — Data Ingestion & Initialization

## Role

Runs once at the start of the pipeline (before the main loop). Reads `config.jl`, locates external data (waveforms, station metadata, phase picks, Green's functions) via `Config.load_*()` interface, preprocesses all data into `database.h5` using `shared/signal/` for filtering/trimming and `shared/io/` for HDF5 I/O, and writes the initial strategy into `status_0.h5`.

## 执行流程

```
1. 引导配置
   └─ include(config.jl) → Config.@objective 注册目标函数
   └─ Config.compile_objectives!() → XCorr/Lag 基础实例 + 通用 Expression 目标
   └─ Config.misfit_modules() (auto), freq_bands(), locations() (or depths()), mt_grid(), durations()
   └─ Optional Config.sample_rate() (Hz; default nothing = native station dt, strictly > 2 * max(freq_bands))
   └─ Optional Config.gf_moment() (default 1.0 N·m), Config.magnitude_method() (default "rms_median")
   └─ Config.phase_fields()/polarity_fields() 定义震相→字段映射
   └─ 插件可声明 phase_type="P"/"S", 通过 Config.phase_type() 查询

   2. 读外部数据
   └─ Config.load_event() + load_phase_picks() + load_stations()
   └─ 生成 phase_list: 从震相文件提取, 缺失的震相/台站直接跳过
   └─ phase_types 从 phase_list 动态提取, 不硬编码 ("P", "S")

3. 构建 /station 表 (6 行物理台站)
   └─ 按 station.id 去重, 保持原始顺序
   └─ 扁平数组: id, network, lat/lon, dt, distance, azimuth, P/S_time, P_polarity
   └─ channel 信息由 /{ModuleName}/channel_id 的 .Z/.N/.E 后缀隐式携带, 不单独存储

4. 加载原始波形 → /channel
   └─ Config.load_waveform(pid) 逐相位, 若设 Config.sample_rate() 则经 Signal.resample_waveform 重采样至目标 dt, 去重后存 channel_data{ch_id → Float64[N]}

5. 加载格林函数 → /gf
   └─ Config.load_gf() 逐 3D 位置×通道, 校验 dt_gf 并经 Signal.resample_waveform 重采样至目标 dt, 存 gf_data{location_idx → ch_id → Float64[N×6]}
   └─ 写库组名用 1-based location_idx (/gf/{location_idx}, 对应 /paraspace/{latitude,longitude,depth}
      与 /trials/location_idx), 同深度不同震中不会冲突

6. 预处理波形 (Layer 0 共享预处理 + 算子 process)
   ├─ Layer 0: 对每个 (freq_band, filter_order) 与 duration 候选, GF 逐分量卷积 Gaussian STF，
   │    再与 obs 一起执行 Signal.preprocess_waveform!(...; order=filter_order)
   ├─ 算子 process(): 按模块独立过滤 channel（如有）与多频带公共窗，输出 obs/obs_norm2 + per-lag
   │    synamp_lag[loc][local_band][duration] + dot_obs_gf_lag[local_band][duration]
   └─ 各深度独立预处理 GF；Expression 复用 XCorr 窗口，不产生独立预处理数据


7. 组装字典
   ├─ paraspace: strike/dip/rake 展开, iso, clvd, latitude/longitude/depth, frequency, duration
   ├─ 频带选择由各模块 band_low()/band_high() (/config 内索引) 完成
   ├─ event_dict: 坐标/震级/发震时刻
   └─ db_config: misfit_modules, sample_rate (optional), gf_moment, magnitude_method,
                  {ModuleName}/{params}  ← 按模块名分组的配置, 不含任何索引

8. 写入 database.h5
   └─ 组装 module_data::Dict{String, IO.ModuleData}
   └─ 遍历 misfit_modules (Level 1), result_to_moduledata(r) 映射各 reductions
   └─ IO.write_database(db_path, db_config, event, station, channel, gf,
                         module_data; paraspace = paraspace)
   └─ 每个模块的 channel_id + station_idx 由 ModuleData 携带, 自动写入

9. 写入 status_0.h5
   └─ IO.Strategy(strike_indices=[1..n_strikes], dip_indices=[1..n_dips],
                   rake_indices=[1..n_rakes], iso_indices=[1..n_isos],
                   clvd_indices=[1..n_clvds], location_indices=[1..n_locations],
                   freq_indices=[1..n_search_bands], duration_indices=[1..n_durations],
                   iteration=0)
   └─ IO.write_strategy(status0_path, strategy)
```

### 关键设计

- **三层分离**: `/paraspace` 存值, `/config` 存参数(无索引), `/strategy` 存索引
- **频率**: `Config.freq_bands()` 提供 (low,high) 对 → unique 排序 → `/paraspace/frequency`；模块经 `band_low`/`band_high` (`/config`) 选带，`freq_indices` (`/strategy`) 定义迭代搜索范围
- **各深度 GF 独立预处理**: 不再复用第一个深度
- **config 无索引**: `band_low`/`band_high`/`freq_indices` 为整数索引，分别存于 `/config` 与 `/strategy`

当前 XCorr P+S 数据接入、Layer 0 预处理和 duration 变体预计算已完成；PSR/极性共享这些波形窗。
`database.h5` 和 `status_0.h5` 是后续阶段的接口契约。

## Inputs

| Source | Description |
|-------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `config.jl` | Bootstrap configuration: frequency bands, depth range, initial grid params, module settings, paths to external data (waveforms, station metadata, Green's functions) |

## Outputs

| Source | Description |
|---------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `database.h5` | All preprocessed data: GF at all depths, filtered waveform variants, per-module preprocessing, algorithm config (`/config`, including DSL objectives and compiled operator settings), expanded float arrays (`/paraspace`) |
| `status_0.h5` | Initial strategy (`/strategy`) — integer indices referencing `/paraspace`. No trials yet. |

## 三层分离设计

| 位置 | 存什么 | 示例 |
|--------------|--------------------------------------------------------|--------------------------------------------------------------------------------|
| `/paraspace` | 展开的浮点值 (`Float64[N]`) | `strike[72]`, `dip[19]`, `rake[37]`, `iso[2]`, `clvd[2]`, `latitude[4]`, `longitude[4]`, `depth[4]`, `frequency[2]`, `duration[3]` |
| `/config` | 算法参数和元数据，可含模块参数引用，不含物理浮点参数值 | `misfit_modules`, `sample_rate` (optional), `gf_moment`, `magnitude_method`, `{ModuleName}/{trim, max_lag_periods, band_low, band_high, intermediate_key}` |
| `/strategy` | 整数索引 (`Int32[N]`) 指向 `/paraspace` | `strike_indices`, `dip_indices`, `rake_indices`, `iso_indices`, `clvd_indices`, `location_indices`, `freq_indices`, `duration_indices`, `iteration` |

关于频率：`Config.freq_bands()` 定义允许的频带池 `[(low, high), ...]`，`input.jl` 提取所有唯一边界、排序后写入 `/paraspace/frequency`。Level 1 频带相关模块通过 `band_low()`/`band_high()` 指向该数组（固定单频带模块长度为 `1`，候选频带搜索模块长度为 `K > 1`，所有 `K > 1` 模块必须共享相同的 `K`）。`/strategy/freq_indices` 保存 `1:n_search_bands`，其中 `n_search_bands = max(length(band_low))`（全部为固定单频带模块时为 `1`）。

## Responsibilities

1. **Preprocess raw data**: optionally resample obs waveforms and Green's functions to `1 / Config.sample_rate()`, then filter waveforms to frequency bands, trim XCorr windows and store them in `database.h5`
1. **Load Green's functions**: read external GF files, store by phase × depth in `database.h5`
1. **Write algorithm config**: load `config.jl`, write `db_config` (module list, module params, and module parameter references) into `database.h5` — **no physical parameter values**
1. **Write expanded parameter space**: resolve `Config.mt_grid()` via `Config.resolve_mt_grid()` (`strike`/`dip`/`rake`/`iso`/`clvd`), build `frequency` from unique band edges, store all axes as `/paraspace` in `database.h5`
1. **Write initial strategy**: build 9-field index-only `IO.Strategy` (`1:n` for each axis, `iteration=0`) → `/strategy` in `status_0.h5`
1. **Write phase metadata**: write `channel_id` + `station_idx` into each `/{ModuleName}` group in `database.h5` (carried by `ModuleData`)
1. **Create file skeleton**: `status_0.h5` is created with `/strategy` populated.
1. **Per-depth GF preprocessing**: each trial depth independently filters and windows its own Green's functions during XCorr preprocessing.

## Script Style

Flat, straight-line script — no `main()` wrapper. Runs top-down when `include`d or executed.

Tooling functions (time parsing, distance/azimuth computation, phase ID extraction) live in `shared/io/` (module `IO`) and are called as `IO.parse_time_iso`, `IO.haversine_distance`, etc.

- Julia (`HDF5.jl`, `DSP.jl` via `shared/signal/`, `Dates.jl`).
- Butterworth bandpass filter (DSP.jl, zero-phase forward-backward)
- Time-window trimming
- Green's function loader

## What It Does NOT Do

- Does NOT generate trials (`preprocess.jl` owns this).
- Does NOT compute intermediates or misfits (forward/assess own these).
- Does NOT apply weights or make strategy decisions (`assess.jl` owns these).
- Does NOT run more than once per pipeline invocation
