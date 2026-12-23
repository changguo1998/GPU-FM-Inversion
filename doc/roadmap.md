# Roadmap - 震源机制反演管道

项目当前围绕 `examples/synthetic` 的多目标单轮全流程开发。

## 已完成

| 范围 | 实现 |
|--------------|------------------------------------------------------------------------------------------------|
| 数据与预处理 | `input.jl`、去重 `/{intermediate_key}/` 预处理组、无 STF 轴且带 `±stf_pad` 填充边界的格林函数、不可变 `database.h5` + `status/strategy_0.h5` |
| 目标函数 DSL | 六个数学原语、表达式序列化、基础 XCorr 编译、通用 Expression 编译与 assess 求值；支持多频带 `band` 配置及 `intermediate_key` 映射 |
| 搜索空间 | 虚拟 `/plan`（8 轴紧凑 `Int32` 索引 + `Int64 N_trials` + O(1) 混合基解码）、预算约束初始采样规划、不可变 `plan_{N}.h5` |
| Forward | OpenMP CPU/CUDA 在线 Gaussian STF `±3σ` 卷积、紧凑 `Float32 cc_max` 与自适应 `Int8/Int16/Int32 best_lag`、显存复用、分批、preflight、`FMSTRM01` 二进制管道输出或原子写入 `intermediates_{N}.h5` |
| Assess | 流式分块求值与分层求和、`--stream-stdin` 零落盘消费、默认 `compact` Top-K 分级持久化 / 可选 `--save-level full` 流式全量矩阵、`--modules` 选择性重算、单轮收敛决策 |
| 输出 | 读取 `plan_{N}.h5` + `assess_{N}.h5:/top_k/*`，在线 STF 卷积估计 `M0`/`Mw`，产出 `output.h5`、`result.toml`、`report.md` |
| 编排 | `driver.sh` 默认 `--mode stream`（`forward \| assess` 管道融合）、可选 `--mode cached`、`--skip-input`、`--run-dir` 多轮运行目录隔离 |
| 验证 | package/stage 测试、stream vs cached 逐位一致性、CPU/GPU parity、CUDA e2e、`compute-sanitizer` 与失败恢复 |

## 当前验收基线

- 2,429,568 trials，候选 `locations = [(0,0,5), (0,0,10), (0,0,15), (0.05,0.05,10)]`、`isos = [0.0, 0.2]`、`clvds = [0.0, 0.2]`、STF σ = `[0.1, 0.2, 0.3] s`。
- 分层求和 best = `(lat=0.0, lon=0.0, depth=10.0 km, location_idx=2), iso=0.0, clvd=0.0, σ=0.2 s, origin_time_shift=0.0 s`，misfit ≈ `3.62316e-3`（`0.0036231623414367305`，2026-12-23 在线 STF 卷积 + `Float32 cc_max`）。
- moment tensor 与真值 `(30, 60, 90, 0, 0)` 完全相同；P/S best lag 均为 0；最大 `PolarityP ≈ 1.13e-3 < 2.0e-3`。
- stream 管道模式与 cached 模式逐位一致。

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
