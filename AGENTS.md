# AGENTS.md — Focal Mechanism Inversion (从头开发)

## Project identity

震源机制反演管道。Julia 数据接入 + 预处理（Layer 0 共享预处理 + 算子 reductions），HDF5 数据交换，C++ OpenMP/CUDA forward。目标函数 DSL 已支持现有数学原语的通用组合编译；XCorr、signed lag、PSR、归一化极性已完成**单迭代全管道贯通**；Search 已实现预算约束初始采样规划，多迭代区域裁剪待开发。

## Project layout

```
scripts/        Flat stage scripts (input/preprocess/assess/output/report — 全部已实现)
shared/         Julia packages by function (io, mt, search, signal, aggregate, misfit, config, stage_log)
config_sample.jl   Template pipeline configuration
```

## Per-module reference

| Module | AGENTS.md | Role |
|-----------|------------------------------|-----------------------------------------------|
| IO | `shared/io/AGENTS.md` | HDF5 I/O, type structs, geophysics utilities |
| MT | `shared/mt/AGENTS.md` | SDR ↔ MT conversion |
| Search | `shared/search/AGENTS.md` | Parameter-space definition + trial generation |
| Signal | `shared/signal/AGENTS.md` | Waveform preprocessing |
| Aggregate | `shared/aggregate/AGENTS.md` | Misfit aggregation, uncertainty |
| Config | `shared/config/AGENTS.md` | Pipeline configuration interface |
| StageLog | `shared/stage_log/AGENTS.md` | Per-stage logging |

## 开发路线 (Development approach)

围绕事例数据（`examples/synthetic`）维护 XCorr 验收基线，并以目标函数 DSL 组合
`maxCC`/`lagCC`/`energy`/`rms`/`ampScale`/`signScale`。

- 当前所有开发决策以 `examples/synthetic` 为准：改动必须保持 XCorr 全流程在该事例上端到端可跑，best 结果可复现。
  - **当前验收基线（2026-12-23）**：候选 `locations = [(0,0,5), (0,0,10), (0,0,15), (0.05,0.05,10)]`、`Config.mt_grid()`（5° SDR，`iso = [0.0, 0.2]`，`clvd = [0.0, 0.2]`）、σ = `[0.1, 0.2, 0.3] s`，2,429,568 trials；分层求和 best = **(lat=0.0, lon=0.0, depth=10.0 km, loc_idx=2), iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s, misfit ≈ 3.62316e-3**（`0.0036231623414367305`；由 `forward`/`output.jl` 在线填充边界 Gaussian STF 卷积与 `Float32` `cc_max` 更新自 `2.06253e-3`，有限 20 s 波形上 `detrend!`/`taper!`/`filtfilt` 与 STF 卷积不可交换，已核验在线卷积与全波形后卷积机器精度一致，最大 `PolarityP ≈ 1.13e-3 < 2.0e-3`）。moment tensor 与真值 `(30,60,90,0,0)` 完全相同；P/S 全部 best lag = 0。
  - **历史警告**：2026-08-10 前所有 e2e 的 best #29522 (65,90,85, 0.15518) 均由 XCorr kernel 的 **MT 布局 bug**（kernel 列主读 `mt[trial + c*N]`、main 行主写 `mt[trial*6+c]`）产生，已作废。该 bug 与 trial 规模耦合（n_sub=1 时行列主等价掩盖），在 strike 72 网格（n_sub=50616）暴露为"misfit 错乱"；修复后 71/72 网格结果完全一致。
- 基线 config 注册 XcorrP/S、LagP/S、Psr、PolarityP。XCorr/Lag 是基础计算目标；其余表达式编译为 `Expression`，从共享中间量通用求值。`forward` 按 `/config/{Module}/intermediate_key` 独立计算各震相/频带组；`assess` 支持跨震相/跨频带组合与 `--modules` 选择性重算，并将目标值按 channel → station → trial 逐级求和（signed Lag 仅在汇总时取绝对值）。

## 当前阶段

已完成：`input.jl` 数据接入与去重无 STF 裁窗预处理、目标函数 DSL、虚拟 `/plan`（8 轴紧凑索引）、预算约束初始采样规划、OpenMP/CUDA `forward`（在线 Gaussian STF `±3σ` 卷积、紧凑 `Float32 cc_max` 与自适应 `Int8/Int16/Int32 best_lag`、显存复用、分批、preflight、`FMSTRM01` 二进制管道输出）、流式分块 `assess.jl`（默认 `compact` Top-K 分级持久化 / 可选 `--save-level full`、`--stream-stdin`）、`output.jl`、`report.jl`、`driver.sh`（默认 `--mode stream`、可选 `--mode cached`、`--skip-input` / `--run-dir` 多轮运行目录隔离）。待开发：多迭代区域裁剪。

```
scripts/input.jl  (一次) → database.h5 + status/strategy_0.h5
```

后续阶段（preprocess → forward [| stream] assess → output → report）均已实现，全部 HDF5 文件均采用 PID 临时文件 + 原子 rename 的不可变写入；接口契约见 `doc/schema.md`。

## HDF5 files

| File | Lifetime | Contents |
|---|---|---|
| `<DATA_DIR>/database.h5` | Static | Greens at all locations, deduplicated `/{intermediate_key}/` preprocessed obs & padded GF (no STF axis), `/paraspace`, `/config`, `/event`, `/station` |
| `<DATA_DIR>/status/strategy_0.h5` | Static | Initial 8-axis search strategy (`/strategy`) |
| `<RUN_DIR>/status/plan_{N}.h5` | Immutable per run | Compact virtual `/plan` (8 `Int32` axis vectors + `Int64 N_trials` + `Int32 iteration`) |
| `<RUN_DIR>/status/intermediates_{N}.h5` | Optional (`--mode cached`) | Compact intermediates (`cc_max::Float32`, adaptive `best_lag::Int8/16/32`, optional `syn_energy`, `amp_scale`, `sign_scale`) |
| `<RUN_DIR>/status/assess_{N}.h5` | Immutable per run | 1D `/aggregate/total`, `/top_k/*` (incl. `cc_max`/`best_lag`/misfits/`station_total`), optional streaming full matrices (`--save-level full`) |
| `<RUN_DIR>/output.h5` | Final | Best-fit parameters, uncertainties, per-phase/station breakdown |

### `/paraspace`

Stores expanded float arrays for parameter-space dimensions:
strike/dip/rake/iso/clvd (from `Config.mt_grid()`), latitude/longitude/depth (3D location), frequency, duration（Gaussian STF σ，秒）。
Per-module band selection uses `band_low`/`band_high` in `/config/{ModuleName}/` pointing into
`/paraspace/frequency`. Integer indices live in `/config` (module params) and `/strategy` (search dimensions).
See `doc/schema.md` for details.

## Domain concepts

- **Moment tensor**: 6 components in NED: `[Mxx, Myy, Mzz, Mxy, Mxz, Myz]`
- **Source params**: strike \[0,360), dip [0,90], rake [-90,90] (degrees), Zhu & Ben-Zion (2013) `iso` (ζ ∈ [-1,1]), `clvd` (χ ∈ [-0.5,0.5]), 3D location `(lat, lon, depth)`
- **Origin time**: derived post-inversion in `output.jl` from best-trial signed phase lags (`mean(best_lag * dt)`), no grid search
- **Magnitude (M0/Mw)**: derived post-inversion in `output.jl` from best-trial lag-aligned `obs`/`gf` energies and inner products via `MT.estimate_magnitude` (`rms_median`/`rms_mean`/`lsq_median`/`lsq_global`) scaled by `Config.gf_moment()` (N·m, default `1.0`). `solution/moment_tensor` stays unit-norm.
- **Green's functions**: 6-component waveforms per station, pre-computed externally, keyed by 1-based `location_idx`
- **Misfit modules**: XcorrP/S、LagP/S、Psr、PolarityP active。PSR = `abs2(Δlog(rms(S)/rms(P)))`；PolarityP = 归一化 signed amplitude 的 L1 差。RelShift = Aggregate.StdDev composer（基线 config 未注册）。CAP — cancelled.
- **Trial**: one combination of variable params (SDR, depth, frequency, STF duration)
- **Phase** = station + channel + wave type (P/S) — channels subsumed by phases
- **Phase key**: `{network}.{station}.{channel}.{phase_type}` (e.g. `IU.COLA.00.P`)

## Coding assumptions

These conventions apply across the entire project.

### Architecture

1. All frequency-band variants (and optional target-rate resampling via `Config.sample_rate()`) precomputed upfront by `input.jl` — no runtime resampling or filtering.
1. Green's functions pre-computed externally — loaded by `input.jl`, never computed by pipeline.
1. Config bootstrapped via `config.jl` (Julia script implementing `Config` module interface) — only `input.jl` reads it. All config written to `database.h5`; subsequent stages read from HDF5.
1. HDF5 schema is the API contract between stages — schema changes require coordinated stage updates.
1. **Flat scripts**: stage scripts execute as straight-line top-level code with no `main()` wrapper. Private helper functions are allowed to flatten deep nesting; they must be self-contained (no leaked state) and stay subordinate to the top-level flow.
1. **Shared packages**: utility code lives in `shared/` Julia packages imported via `using`. Each package has own `Project.toml`.

### Formatting

1. **4-space indent**: all languages. Julia (`.JuliaFormatter.toml` `indent=4`). No tabs.
1. **Space around operators**: spaces on both sides of `=`, `==`, `<`, `>`, `+`, `-`, `*`, etc.
1. **Compact style**: no unnecessary line breaks. Short blocks stay on fewer lines where readable.
1. **Short docstrings**: every exported/public function gets 1-3 line docstring.

### Data conventions

1. All angles in degrees in HDF5 and Julia.
1. All HDF5 datasets `Float64` unless noted. Scalars stored as scalar datasets.

### Workflow

1. **Format before stage or commit**: run `bash format.sh` on all changed files before staging (parallel, covers Julia/Markdown). Use `bash format.sh --check` for dry-run.
1. **Docs follow code**: update or create relevant `doc/` and per-module `AGENTS.md` in same change as code modification, before staging. Stale docs treated as technical debt — no separate "docs PR" later.
1. **Logical commit grouping**: split work into focused, independently-reviewable commits. Each commit message uses conventional prefix: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `build:`.
1. **Parallelize independent work**: fan out independent tasks across available compute budget. Constraint: shared resources (HDF5 file locks, mutable state) serialize where necessary.
1. **Caveman communication by default**: use compressed, article-free, fragment-style responses for all tool-assisted development interactions. Full prose reserved for commit messages, user-facing documentation, and cases where compression creates ambiguity.

### Versioning

1. No CI configured. Tests run manually.
1. No formal semantic versioning — package versions are `0.1.0` placeholders.
