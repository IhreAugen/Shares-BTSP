# 结果与原始记录

[首页](../README.md) · [证据范围](PROOF_STATUS.md) · [历程](../HISTORY.md)

## 单日跌幅至少 2%

同一段 49 日收益，不同约束下的最坏概率。各行允许的矩和估计误差不同。

| 条件 | 结果 | 复查 |
|---|---:|---|
| 固定二阶矩信息 | 上界 11.6265% | [v0.2 结果表](../reproduce/fcf_bootstrap_v0_2/03_bounds_v02.csv) |
| 固定至四阶 | 上界 2.4997% | [证书](../reproduce/fcf_bootstrap_v0_2/03_details_certificates.json) |
| 再固定两个超额亏损矩 | 0.96492415% 至 0.96492432% 附近 | [可行分布和上界核验](../reproduce/joint_tail_024574/verification.json) |
| 六矩同时允许分块估计误差 | 上界 3.0310% | [联合区间](../reproduce/joint_bootstrap_024574/joint_ranges.csv) |
| 加入下行组合并重新联合估计 | 上界约 2.6900% | [核验值](../reproduce/indicator_constraints_024574/verification.json) |
| 基金、目标 ETF 与跟踪噪声联合 | 2.89884% 至 2.89887% 附近 | [核验值](../reproduce/joint_factor_024574/verification.json) |

## 五日收益预报

[基金汇总 CSV](../results/fund_5d.csv)按可用输入分两套日期。`units` 使用目标 ETF 份额的变化，`strict` 使用成交方向估计的买卖压力。买卖压力的异常记录使后者少了 20 个起点。每列内部用相同训练日期比较。

| 模型 | 173 次的收益相关 | 153 次的收益相关 | 30 只股票平均 Rank IC |
|---|---:|---:|---:|
| 六档时滞 | −0.068 | 0.025 | −0.0040 |
| 原五项价格特征 | 0.320 | 0.342 | 0.0145 |
| Qlib 六项 | 0.243 | 0.362 | 0.0116 |
| 多尺度强弱与波动率 | 0.366 | 0.384 | −0.0028 |
| 再加流量 | 0.391 | 0.376 | −0.0058 |
| 再加三阶交叉项 | −0.075 | 0.109 | −0.0078 |
| 再加四阶交叉项 | −0.214 | 0.165 | −0.0069 |
| 另算严格四阶矩阵 | 0.074 | 0.304 | −0.0084 |

[173 次逐日估计](../reproduce/multiscale_flow_024574/fund_units_5_predictions.csv) · [153 次逐日估计](../reproduce/multiscale_flow_024574/fund_strict_5_predictions.csv) · [配对差值](../reproduce/multiscale_flow_024574/supplement_effects.csv) · [各期限及样本分段](../reproduce/multiscale_flow_024574/subsamples.csv)

## 选股与领先关系

[选股汇总 CSV](../results/stock_5d.csv)中 `stock` 是 30 只股票，`external` 是新增 10 只。`ic` 是每日预测和实际排名相关系数的均值，`spread_bp` 是前 20% 减后 20%，`excess_bp` 是前 20% 减全组等权。后两者单位为基点。重叠五日区间的收益不直接年化。

原组完整模型平均 Rank IC 的 95% 分块区间为 [−0.0308, 0.0172]。前六名比后六名平均少 9.82 个基点。新增组平均 Rank IC 为 −0.0166。

[行业与股票的独立日期对照](../reproduce/multiscale_flow_024574/pair_dates_summary.json) · [候选压力测试](../reproduce/multiscale_flow_024574/candidate_stress.csv) · [原组直接重抽](../reproduce/multiscale_flow_024574/exact_boot_stock.json) · [新增组直接重抽](../reproduce/multiscale_flow_024574/exact_boot_external.json)
