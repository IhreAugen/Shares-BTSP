# 证明、数值和样本外证据

[研究计划](../RESEARCH_PLAN.md) · [结果](RESULTS.md) · [复算](../REPLAY.md)

| 层次 | 已有证据 | 结论边界 |
|---|---|---|
| 固定矩概率界 | [有理证书核验](../reproduce/fcf_bootstrap_v0_2/05_verification.json)及[七点可行分布](../reproduce/joint_tail_024574/verification.json) | 针对给定矩、阈值及支持集。求解器状态单独记录 |
| 分块重抽的矩集合 | [六矩覆盖实验](../reproduce/joint_bootstrap_024574/coverage.json)及[条件界](../reproduce/joint_factor_024574/verification.json) | 条件界的正确性和集合实际覆盖率是两项独立问题 |
| 收益信号 | [时间核查](../reproduce/multiscale_flow_024574/check_clock.json)、[独立线性代数复核](../reproduce/multiscale_flow_024574/dual_check.json) | 训练只使用已兑现收益。历史样本已反复研究，无法逐条复原数据首次发布时间 |
| 领先关系 | [初筛](../reproduce/multiscale_flow_024574/mixed_lead_stock.json)、[重抽复核](../reproduce/multiscale_flow_024574/exact_boot_stock.json) | 三个候选在直接重算损失比并校正后均未通过。初筛的 `confirmed` 字段仅适用于一阶近似 |
| 大波动后方向 | [重叠分组](../reproduce/multiscale_flow_024574/event_clusters.csv)、[组间换号](../reproduce/multiscale_flow_024574/checks/episode_comparisons.csv) | 27 个起点只有 11 段，按组换号还要求可交换性 |
| 选股 | [原组和新增组](../results/stock_5d.csv) | 样本为现存股票，共用市场日期。未模拟交易限制、换手与成本 |

## 已知限制

- 原 v0.1 的源码和 CSV 没有取得，v0.2 保留独立数据重建和已展示结果的对比。[执行记录](../reproduce/fcf_bootstrap_v0_2/errors.md)
- 173 个预报日对应完整的 ETF 份额历史。成交压力有一处明显异常，20 日连续窗口使 20 个起点不可用。153 日版重新训练了全部对照。两个表中的数值不能直接相减来衡量流量贡献。
- [12 月 11 日兑现记录](../reproduce/multiscale_flow_024574/locked_result.json)来自前一轮使用 12 月 10 日数据的预报，生成时 12 月 11 日已经开盘。12 月 12 日生成的新预报独立保存。当前仓库未追加后续市场数据。
- 4,000 次分块抽样检验已生成的样本外成绩，没有在每次抽样中重训全部模型。多重校正按问题分组。稳健性、阈值及事后分组都属于探索。
