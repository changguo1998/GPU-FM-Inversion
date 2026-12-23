# Design: 震源机制反演管道

## Overview

Julia 数据接入 + 预处理（去重无 STF 裁窗）、不可变分阶段 HDF5 数据交换、C++ OpenMP/CUDA forward 在线 STF 卷积与流式 `FMSTRM01` 二进制管道、流式分块 `assess.jl` 与 Top-K 分级持久化。XCorr、signed lag、PSR 和归一化极性的单迭代全管道已贯通，目标值按 channel → station → trial 逐级求和。Search 预算约束初始采样规划已接入 preprocess；待开发多迭代区域裁剪。

## Project Layout

```
scripts/        Flat stage scripts (input/preprocess/assess/output/report — 全部实现)
shared/         Julia packages by function (not stage)
  io/           (IO)       HDF5 I/O abstractions
  mt/           (MT)       SDR ↔ MT conversion
  search/       (Search)   Parameter-space definition + trial generation
  signal/       (Signal)   Waveform preprocessing (filtering, trimming)
  config/       (Config)   Pipeline configuration interface
  misfit/       (Misfit)   目标函数 DSL、数学原语与编译目标
  aggregate/    (Aggregate) Output extractor + composer 注册表
  stage_log/    (StageLog)  Per-stage logging
forward/        C++ forward stage (OpenMP CPU / CUDA) — kernel 产出中间产物
config_sample.jl   Template pipeline configuration
```

## Pipeline

```
input.jl (once) → loop: [preprocess → (forward | assess [stream]) | (forward → assess [cached])] → output → report
```

| Stage | Role | Status |
|---|---|---|
| `input.jl` | 数据接入 → `database.h5`；初始 strategy → `status/strategy_0.h5` | 已完成 |
| `preprocess.jl` | 从 strategy 生成紧凑虚拟 `/plan` → `<RUN_DIR>/status/plan_{N}.h5` | 已完成 |
| forward (C++ OpenMP/CUDA) | 在线 STF `±3σ` 卷积与 kernel 计算，`--stream-stdout`（`FMSTRM01`）或写入 `intermediates_{N}.h5` | 已完成 |
| `assess.jl` | 流式分块 DSL 求值 + 分层求和；默认 `compact`（`total` + Top-K），可选 `--save-level full` → `assess_{N}.h5` | 已完成 |
| `output.jl` | 读取 `plan_{N}.h5` + `assess_{N}.h5:/top_k/*`，在线 STF 卷积估计 `M0`/`Mw` → `output.h5` | 已完成 |
| `report.jl` | 读取 `result.toml` → 人工可读 `report.md` | 已完成 |
| 编排层 (`driver.sh`) | 支持 `--mode stream\|cached`（默认 `stream`）、`--skip-input`、`--run-dir`、`--save-level`、`--top-k` | 已完成 |

## Data Files

| File | Lifetime | Contents |
|---|---|---|
| `<DATA_DIR>/database.h5` | Static | 原始/重采样波形与格林函数、去重 `/{intermediate_key}/` 观测与带填充无 STF 格林函数、`/paraspace`、`/config` |
| `<DATA_DIR>/status/strategy_0.h5` | Static | 初始 `/strategy`（8 轴整数索引指向 `/paraspace`） |
| `<RUN_DIR>/status/plan_{N}.h5` | Immutable per run | 紧凑虚拟 `/plan`（8 轴 `Int32` 向量 + `Int64 N_trials` + `Int32 iteration`） |
| `<RUN_DIR>/status/intermediates_{N}.h5` | Optional (`--mode cached`) | 紧凑 kernel 中间产物（`cc_max::Float32`、自适应 `best_lag::Int8/16/32`、按需 `syn_energy`/`amp_scale`/`sign_scale`） |
| `<RUN_DIR>/status/assess_{N}.h5` | Immutable per run | 1D `/aggregate/total`、`/top_k/*`（默认 `compact`）及可选流式全量矩阵（`--save-level full`） |
| `<RUN_DIR>/output.h5` | Final | 最佳拟合参数、不确定性、逐阶段/台站分解 |
| `<RUN_DIR>/result.toml` | Final | 供程序消费的紧凑文本结果 |
| `<RUN_DIR>/report.md` | Final | 由 `result.toml` 生成的人工可读报告 |
| `config.jl` | Bootstrap | 失配模块列表、频带、深度、初始网格参数、数据接口实现 |

## HDF5 三层分离：值 / 索引 / 参数

| 文件 | 组 | 职责 | 示例 |
|---|---|---|---|
| `database.h5` | `/paraspace` | **存值**：展开的浮点数组 | `strike[72]`, `dip[19]`, `rake[37]`, `iso[2]`, `clvd[2]`, `latitude[4]`, `longitude[4]`, `depth[4]`, `frequency[2]`, `duration[3]` |
| `database.h5` | `/config` | **参数**：模块设置和算法元数据；可含模块参数引用，不存物理参数值 | `misfit_modules`, `{ModuleName}/trim`, `band_low/high`, `intermediate_key` |
| `strategy_0.h5` / `plan_{N}.h5` | `/strategy` / `/plan` | **网格定义**：全部 8 轴整数索引指向 `/paraspace`（虚拟笛卡尔积 O(1) 混合基解码） | `strike_indices`, `dip_indices`, `rake_indices`, `iso_indices`, `clvd_indices`, `location_indices`, `freq_indices`, `duration_indices`, `iteration` |

规则：`/paraspace` 只存物理浮点值；`/strategy` 与 `/plan` 存搜索轴索引（不物化千万级试次表）；`/config` 存算法参数及模块参数引用。`freq_indices` 保存 `1..n_search_bands`（固定单频带模块锁定本地频带 `1`，候选频带搜索模块随 `freq_idx` 切换 `1..K`），各模块经 `/config/{ModuleName}/{band_low,band_high}` 指向 `/paraspace/frequency`；`input.jl` 按 `intermediate_key` 去重存储预处理组，`forward` 独立建组计算并通过 `FMSTRM01` 二进制管道或 `intermediates_{N}.h5` 交给 `assess.jl`；`location_indices` 选 3D 震源位置 `(lat, lon, depth)`；`iso_indices`/`clvd_indices` 选 Zhu & Ben-Zion (2013) 非双力偶分量；发震时刻与标量地震矩/矩震级（`M0`/`Mw`）在 `output.jl` 中基于最优试次派生，不做网格搜索。

## Key Design Rules

1. **所有频带变体在 input.jl 中预计算** — 可选 `Config.sample_rate()` 在入库前统一将观测波形与格林函数重采样至 `1 / sample_rate` 并写入 `database.h5`，后续阶段无运行时重采样或滤波。
1. **格林函数外部预计算** — 由 `input.jl` 加载，管道内不计算。
1. **配置通过 `config.jl` 引导** — 仅 `input.jl` 读取，全部写入 `database.h5`，后续阶段从 HDF5 读取。
1. **HDF5 schema 是阶段间接口契约** — schema 变更需协调的阶段更新。
1. **Flat scripts** — 阶段脚本顶层直列执行，无 `main()` 包装；私有辅助函数扁平化深层嵌套（自包含、从属主流程）。
1. **`/strategy` 仅含网格定义** — 无迭代状态字段（weights, best-fit, convergence）；状态由各阶段自行管理。
1. **forward 无状态** — 读 `database.h5` + `plan_{N}.h5`，在线卷积 Gaussian STF 并输出紧凑中间产物到 stdout（`FMSTRM01`）或 `intermediates_{N}.h5`；无权重/聚合/策略/输出变换。
1. **forward 双后端同公式** — OpenMP 与 CUDA 共用 XCorr 二次型及 waveform-scale work-item；CPU-only 构建不需要 CUDA，CUDA 构建运行时支持 `auto/cpu/cuda`。
1. **不可变原子写入** — 所有阶段 HDF5 文件均写入 `.tmp.<pid>` 后原子 rename，绝不原地 `r+` 修改；多轮重算经 `--skip-input --run-dir` 隔离。
1. **三层分离** — `/paraspace` 存值，`/config` 存参数，`/strategy` 存索引。
1. **Misfit 三层分解** — Misfit = Operator × Phase × Output；C++ kernel 产出中间产物，Julia extractor/composer 产出最终 misfit。详见 `doc/misfit-decomposition.md`。

## Misfit 分解（摘要）

Misfit = **Operator × Phase × Output**，完整设计见 `doc/misfit-decomposition.md`。

- **Level 1（Base）**：XCorr 波形窗产出 `cc_max`、signed `best_lag`，并按需产出 `syn_energy`、`amp_scale`、`sign_scale`。
- **Level 2（Composed）**：`Expression` 根据持久化 DSL 从基础 XCorr 中间量求值；StdDev 等通用 composer 消费基础 misfit。

**C++/Julia 边界**：C++ 只重计算 → `/intermediates/`；Julia 做语义解释 → `/misfits/`。

`shared/misfit/` 提供表达式节点、六个数学原语和管道求值器。根 `maxCC`/`lagCC` 目标形成 XCorr 基础计算；其他表达式编译为 `Expression`，记录依赖的基础波形与原语。

Config DSL（当前 XCorr P+S）：

```julia
p_obs = observed(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
p_syn = synthetic(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
Config.@objective XcorrP = 1 - maxCC(p_obs, p_syn; maxlag = 3)
```

`input.jl` 将表达式编译为基础 XCorr 计算和通用 `Expression` 依赖：`observed`/`synthetic` 的 `band` 支持单个 `(lo, hi)` 或候选频带列表 `[(lo1, hi1), ...]`，不同的 `(phase, band, window, channel, filter_order, maxlag)` 签名映射到独立的 `/intermediates/{intermediate_key}` 分组。forward 按原语需求产出中间量，assess 解释完整表达式。

多实例/多输出扩展见 `doc/misfit-decomposition.md`。

## Dimension Symbols

| Symbol | Description | Typical Value |
|--------------|--------------------------------------------------------|---------------|
| `N_stations` | Unique physical stations | 10–30 |
| `N_channels` | Unique (station, channel) pairs | 30–90 |
| `N_phases` | Phase entries (channel + wave type: P/S) | 20–180 |
| `N_depths` | Depth levels for Greens | 10–40 |
| `N_bands` | Frequency band combinations | configurable |
| `N_modules` | Active misfit module instances (Operator×Phase×Output) | 2–6 |
| `N_trials` | Trials per iteration | 10–100000 |
