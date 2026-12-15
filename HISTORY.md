# 研究历程

记录按实验推进顺序排列。同一天的几项工作分开保存，方便检查每次加了什么假设。

| 时间 | 问题与研究记录 | 证据和实现 |
|---|---|---|
| 2026-11-24 | [01 · 从净值重建 v0.2](research/2026-11-24-moment-audit.md) · 核验二阶与四阶概率界、端点及全域非负性 | [代码与证书](reproduce/fcf_bootstrap_v0_2/) |
| 2026-11-25 | [02 · 加入超额亏损](research/2026-11-25-tail-bounds.md) · 固定六矩时上界降至 1% 以下 | [七点分布与对偶](reproduce/joint_tail_024574/) |
| 2026-11-25 | [03 · 六矩一起估计](research/2026-11-25-block-bootstrap.md) · 误差将上界推回 3% 左右 | [覆盖率与收盘核对](reproduce/joint_bootstrap_024574/) |
| 2026-12-11 | [04 · 下行约束与噪声](research/2026-12-11-tracking-constraints.md) · 区分恒等式、估计量与额外假设 | [矩约束与诊断](reproduce/indicator_constraints_024574/) |
| 2026-12-11 | [05 · 基金与 ETF 联合矩](research/2026-12-11-joint-moments.md) · 检验跟踪噪声能否排除高风险分布 | [上下证书与滚动检验](reproduce/joint_factor_024574/) |
| 2026-12-11 | [06 · 从尾部风险转向预报](research/2026-12-11-sector-signals.md) · 检验同期联动与跨期预测 | [基金与选股实验](reproduce/lagged_signals_024574/) |
| 2026-12-11 | [07 · 时滞矩阵与公开因子](research/2026-12-11-lagged-psd.md) · 检查双向六档时滞 | [冻结预报及比较](reproduce/delay_psd_024574/) |
| 2026-12-12 | [08 · 多尺度强弱、波动和资金流](research/2026-12-12-multiscale.md) · 检验高阶交叉项的增量 | [原始快照与复算](reproduce/multiscale_flow_024574/) |

## 2026-12-15 入库

对照八个交付包处理重复文件，保留各轮独立入口和原分组。新增[快速核验与串行重放](reproduce/verify_all.py)、[结果索引](docs/RESULTS.md)和[证据说明](docs/PROOF_STATUS.md)。未追加行情，也未按事后表现修改模型。
