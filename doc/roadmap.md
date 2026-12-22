# Roadmap - 震源机制反演管道

项目当前围绕 `examples/synthetic` 的多目标单轮全流程开发。

## 已完成

| 范围 | 实现 |
|--------------|------------------------------------------------------------------------------------------------|
| 数据与预处理 | `input.jl`、Layer 0 共享预处理、XCorr P/S reductions、Gaussian STF duration 候选 |
| 目标函数 DSL | 六个数学原语、表达式序列化、基础 XCorr 编译、通用 Expression 编译与 assess 求值；支持多频带 `band` 配置（固定多频带与候选频带搜索）及 `intermediate_key` 映射 |
| 搜索空间 | strike/dip/rake/iso/clvd/location/frequency/duration 全参数索引化（3D 震源点与非 DC）、8 轴笛卡尔积与预算约束初始采样规划 |
| Forward | OpenMP CPU/CUDA 共用 XCorr/能量/振幅/符号公式；按 `intermediate_key` 独立分组计算多频带与 P/S 震相；Zhu & Ben-Zion (2013) 非 DC 矩张量；CUDA 显存复用、分批、preflight 与 HDF5 事务提交 |
| Assess | DSL 通用表达式求值、XCorr、signed lag、PSR、归一化极性、跨震相/跨频带组合、`--modules` / `FM_ASSESS_MODULES` 选择性重算、composer 框架与单轮收敛决策 |
| 输出 | `output.h5`（含 3D 位置、ISO/CLVD、派生发震时刻、标量地震矩 `M0` 与矩震级 `Mw` 估计及逐震相时移）、机器可读 `result.toml`、人工可读 `report.md` |
| 编排 | `driver.sh` 贯通 input → preprocess → forward → assess → output → report |
| 验证 | package/stage 测试、CPU/GPU parity、CUDA e2e、compute-sanitizer 与失败恢复 |

## 当前验收基线

- 2,429,568 trials，候选 `locations = [(0,0,5), (0,0,10), (0,0,15), (0.05,0.05,10)]`、`isos = [0.0, 0.2]`、`clvds = [0.0, 0.2]`、STF σ = `[0.1, 0.2, 0.3] s`。
- 分层求和 best = `(lat=0.0, lon=0.0, depth=10.0 km, location_idx=2), iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s`，misfit ≈ `2.06253e-3`。
- moment tensor 与真值 `(30, 60, 90, 0, 0)` 完全相同；P/S best lag 均为 0。
- CPU/GPU `cc_max` 差异 ≤ `1e-9`，`best_lag` 完全一致。

## 待开发

1. **多迭代处理**：设计基于 misfit 的区域保留、裁剪与下一轮调度。

## 长期文档

| 文档 | 内容 |
|--------------------------------|-----------------------------------------|
| `doc/design.md` | 管道总体设计与阶段边界 |
| `doc/schema.md` | HDF5 schema 契约 |
| `doc/misfit-decomposition.md` | Operator × Phase × Output 分解 |
| `doc/stages/forward.md` | CPU/CUDA forward 后端、分批、错误与性能 |
| `doc/modules/misfit_kernel.md` | XCorr kernel 公式与测试契约 |
