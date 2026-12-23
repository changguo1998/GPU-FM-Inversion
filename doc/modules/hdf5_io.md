# Module: IO (HDF5 I/O)

**Location**: `shared/io/` (Julia package `IO`)

## Role

提供阶段间共享的类型、HDF5 读写和地理工具。完整数据契约见
`doc/schema.md`；C++ forward 通过 `forward/src/hdf5_io.*` 独立读写同一 schema。

## Types

| Type | Purpose |
|---------------|------------------------------------------------------|
| `EventInfo` | 震源位置、震级和发震时刻 |
| `StationInfo` | 台站、通道、坐标、采样间隔和开始时刻 |
| `PhasePick` | P/S 到时与 P 初动极性 |
| `ModuleData` | 每个去重 `intermediate_key` 组的 obs/padded-GF 与 phase 元数据（无 STF 轴） |
| `Strategy` | 8 轴搜索索引（指向 `/paraspace`） |
| `TrialPlan` | 紧凑虚拟笛卡尔积计划（8 `Int32` 轴向量 + `Int64 N_trials` + `Int32 iteration`） |

## Main interfaces

- Pipeline database: `write_database`, `read_config`, `read_event`, `read_stations`,
  `read_greens`. Raw-input readers `read_phase_picks` and `read_waveform` consume
  the corresponding `/phase_picks` and `/waveforms` groups from an input HDF5 file.
- Search state: `write_strategy`, `read_strategy`, `write_plan`, `read_plan`.
- Atomic I/O: `atomic_h5write` (PID temp file + rename).
- Results: `write_misfits`, `read_misfits`, `write_output`.
- Parameter space: `write_paraspace`, `read_paraspace`.
- Utilities: `h5create_group`, `h5exists`, `find_latest_strategy`, `find_latest_file`,
  `parse_time_iso`, `haversine_distance`, `compute_azimuth`.

## Current data flow

1. `input.jl` 原子写 `database.h5` 和初始 `status/strategy_0.h5`。
1. `preprocess.jl` 原子写 `status/plan_N.h5`。
1. C++ forward 流式输出 `FMSTRM01`（或 cached 模式原子写 `intermediates_N.h5`）。
1. `assess.jl` 原子写 `assess_N.h5` 和收敛决策。
1. `output.jl` 汇总为 `output.h5` 和 `result.toml`。

## Conventions

- HDF5 和 Julia 索引为 1-based；C++ 读取后仅在内部转为 0-based。
- 参数值存于 `/paraspace`，搜索索引存于 `/strategy` 和 `/plan`。
- 所有阶段文件写入后不可变（`.tmp.<pid>` → rename）。
