# Design: Misfit 三层分解（Operator × Phase × Output）

> **当前状态**：XCorr/lag 作为基础计算；PSR、极性及其他合法 DSL 组合
> 编译为通用 `Expression`，在 XCorr 基础中间量上运行。

## 1. 动机

旧模块采用扁平命名（`XcorrP`、`XcorrS`、`PolarityP`），算子、震相、输出三者耦合：
kernel 只输出单一 misfit 值，`best_lag`（时间偏移）被丢弃；组合关系（如
`RelShift = StdDev(三分量 AbsShift)`）无法表达；`use_misfit!` 收裸 Symbol 无校验。

设计目标：

1. **三层正交分解**：Misfit = Operator × Phase × Output，独立组合。
1. **kernel 产出中间产物**：一次计算保留所有字段（cc_max + best_lag），不丢信息。
1. **Julia 做语义解释**：extractor 从中间产物取值变换；composer 聚合基础 misfit。
1. **输出字段编译期安全**：`output = Xcorr.CC_MAX`，注册时校验 `output ∈ operator.outputs()`。

非目标：不引入 ccall 共享库（边界仍为 HDF5）；不在 forward 内解释目标函数语义。

## 2. 概念模型

```
Misfit = Operator × Phase × Output

  Level 1（Base）:    Operator（C++ kernel）× Phase（P/S）× Output → extractor 变换为 misfit
  Level 2（Composed）: Expression 或 Aggregate Operator × Base 集合 × Output（纯 Julia）
```

同一 (Operator, Phase) 派生多个 Base misfit，共享一次 kernel 运行，各取不同字段。
Composer 按 station 对齐各 base misfit，跨分量聚合（如 StdDev → relative_offset）。

## 3. 架构（B+C 混合）

```
C++ forward (kernel 重计算) ──HDF5──▶ /intermediates/  ──HDF5──▶ Julia assess (语义解释) ──▶ /misfits/
```

**C++ 只做重计算，Julia 做语义解释。** 边界为 HDF5 文件交换。中间产物数据量适中
（典型 100 phases × 100k trials × 2 字段 ≈ 160MB），I/O 可接受。

## 4. 数据流

```
database.h5 (obs, gf, synamp, obs_norm2, ...)
   ▼
C++ forward：按 (operator, phase, channel) 去重跑 kernel → /intermediates/
   XcorrP/S:  cc_max, best_lag, syn_energy, amp_scale, sign_scale
   ▼
Julia assess：
   Output Extractor:  cc_max → 1.0-cc_max；best_lag → best_lag*dt
   Expression:        解释持久化 DSL 表达式 → /misfits/
   Composer:          std(shift_Z, shift_N, shift_E) per station → /misfits/
```

## 5. /intermediates schema（status\_{N}.h5）

按 `/config/{Module}/intermediate_key` 去重存储——共享完全相同配置（算子、震相、
通道、频带、窗长、滤波阶数、maxlag）的实例共用一份；不同频带或不同 P/S 配置各自独立。
组名默认 `{Operator}{Phase}[_{channel}]`（如 `XcorrP`、`XcorrS_N`）；同 `(operator, phase, channel)`
存在多种配置时，按各自首个注册模块名命名（如 `XcorrP_lo`、`XcorrP_hi`）。

| 组 | 字段 | 类型 | 形状 | 含义 |
|--------------|--------------|---------|-------------------------|------------------------------------------------|
| `Xcorr{P,S}` | `cc_max` | Float64 | `[N_phases × N_trials]` | 最大归一化 CC 值 |
| `Xcorr{P,S}` | `best_lag` | Int32 | `[N_phases × N_trials]` | 相对 maxlag 偏移（采样点；extractor ×dt 转秒） |
| `Xcorr{P,S}` | `syn_energy` | Float64 | `[N_phases × N_trials]` | 中心 lag 二次型能量（PSR 按需） |
| `Xcorr{P,S}` | `amp_scale` | Float64 | `[N_phases × N_trials]` | 半峰峰值（极性/波形尺度按需，P/S 均输出） |
| `Xcorr{P,S}` | `sign_scale` | Int8 | `[N_phases × N_trials]` | 较早 min/max 极值的符号（P/S 均输出） |

kernel 同时记录 signed CC 最大值的 `best_k`，输出 `cc_max_out` 与
`best_lag_out = best_k - maxlag`（不再写 `1.0 - cc_max`）。性能开销可忽略。

## 6. /config 元数据（database.h5）

`/config/{ModuleName}/`：`operator`（`"Xcorr"`/`"Expression"`/`"StdDev"`）、
`phase`（P/S，Level 1）、`output`、`channel`（Level 1 可选）、`intermediate_key`（Level 1）、
`bases`（Level 2）、`primitives`（Expression 所需数学原语）、`is_composed`（0/1）。

## 7. Legacy Extractor 与 Composer 注册表

```julia
# shared/aggregate/src/extractors.jl（按 (operator, output) 查找变换）
EXTRACTORS[(:Xcorr, :cc_max)]   = (intermediate, ctx) -> 1.0 .- intermediate["cc_max"]
EXTRACTORS[(:Xcorr, :best_lag)] = (intermediate, ctx) -> Float64.(intermediate["best_lag"]) .* ctx.dt
# ctx 携带标量或逐 entry 的 dt（读自 database.h5:/station/dt）

# shared/aggregate/src/composers.jl（组合算子按 operator 注册，返回 Dict{Symbol,Matrix}）
COMPOSERS[:std_dev] = function (base_misfits, base_station_idx, ctx)
    # 按 station 收集各分量值，std/mean → (:relative_offset, :mean)
end
```

组合算子的 `outputs()`（如 `StdDev.outputs() = [:relative_offset, :mean]`）声明其可用聚合字段。

### channel 子选择（Level 1 可选维度）

三分量实例按 `channel` 过滤 phase 条目（`use_misfit!(:AbsShiftS_N, ..., channel = "N")`）；
未指定时处理该 phase_type 全 channels。P 波通常单分量（Z）无需过滤。

## 8. assess.jl 流程

```
1. 读 `intermediates_N.h5:/intermediates/` 或 `FMSTRM01` 二进制管道（`--stream-stdin`）  2. 读 `database.h5:/config/{Module}/`（operator/phase/output/bases/is_composed）
3. 读 `database.h5:/station`, `/{intermediate_key}/station_idx`
4. Level 1 实例: misfit = EXTRACTORS[(operator, output)](intermediate, ctx) → 分块求值（`--save-level full` 时写入 `/misfits/{name}`）
5. DSL Expression：对齐 bases 后，把中间量代入表达式树 → 分块求值
6. Legacy Level 2（拓扑排序）: misfit = COMPOSERS[operator](...)
7. 分块分层汇总：同 channel 的 phase 目标求和 → 加 channel 目标 → 同 station channels 求和 → 加 station 目标 → stations 求和，维护 Top-K 并写入 `assess_N.h5`
```

## 9. use_misfit! 后端接口（shared/config）

新用户配置通过 `Config.@objective` 声明目标函数。`use_misfit!` 作为 DSL 编译产物的
注册接口，同时保留旧配置兼容性。

```julia
# Level 1
Config.use_misfit!(:XcorrS, operator = Misfit.Xcorr, phase = "S",
                   output = Misfit.Xcorr.CC_MAX, channel = nothing)
# Level 2
Config.use_misfit!(:RelShift, operator = Aggregate.StdDev,
                   bases = [:AbsShiftP_Z, :AbsShiftS_N, :AbsShiftS_E],
                   output = Aggregate.StdDev.RELATIVE_OFFSET)
```

`use_misfit!` 注册时校验 `output ∈ operator.outputs()`；Level 1 实例 @eval 建实例 module
（使 `Config.{name}.trim() = ...` 覆盖生效）；Level 2 不建 module。参数覆盖沿用
`Config.{Instance}.trim() = [...]` 模式。

## 10. 兼容性

- `use_misfit!` 为 breaking change（`from::Symbol` → `operator::Module`），sample config 同步更新。
- C++ forward 必须按 (operator, phase, channel) 去重 kernel，避免同一计算重复跑。
- Level 2 依赖拓扑排序防循环；`best_lag` 在 CPU/CUDA 共享
  work-item 中均为 Int32。
