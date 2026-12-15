# 024574 多尺度半正定矩与资金流

先读 [研究笔记](024574_多尺度混合矩与资金流_2026-12-12.md) 和 [五日对照图](024574_多尺度与资金流五日对照_20261212.png)。本目录保留研究结果、输入快照和上一轮必要的对照文件。没有改写旧工程。

## 从原始文件复算

在本目录使用 Python 3.13.8，依赖版本见 `requirements.txt`。使用 `python3 -B reproduce.py` 在临时空目录中串行离线重建。需要保留重算产物时，将下面的输出位置换成尚不存在的目录。

```sh
python3 -B reproduce.py --out ../fcf_replay
```

脚本不会下载行情，也不会覆写现有输出目录。无中文字体时可以加 `--no-plot`。不要用 `python -O` 禁用校验。示例环境为 macOS、NumPy 2.4.6、SciPy 1.17.1、Matplotlib 3.10.9，图使用 Hiragino Sans GB。数值库线程上限设为 1，每次只启动一个任务。实测 23 个程序共 108.326 秒，最高子进程驻留内存约 404 MiB。没有测量瓦数。不同系统上的浮点尾数、压缩格式或字体可能导致字节检查失败，程序将报告差异，不会修改存档指纹。

- `checks/fingerprints.json` 保存 259 个输入文件和 169 个生成文件的 SHA-256。`checks/replay_result.json` 及 `checks/replay.log` 为本次在临时空目录重建的实测结果。旧版结果文件只用于校验、对照和兑现记录。重建时没有把任何已算的数组拷进去。
- 最后追加的整段行情检查单独使用 `python3 -B checks/episodes.py`。若已按上面的命令保留了输出，在新目录新建 `checks` 并放入该文件，即可从重建的 `simple_fund_signals.csv`、`aligned.npz` 生成三张附表。该检查与主程序 169 个指纹分开，取 5、10、20 日间隔合并事件，交换整组方向得分，以 1.25、1.5、2 倍过去波动作敏感性检查。不同门槛没有用来重选主模型。
- `freeze.py` 仅核验已锁定的预测和其依赖。`acquire.py`、`fetch_units.py`、`fetch.py` 为来源说明与可选的历史采集代码，离线复算不会运行。`forecast.py`、`projections.py`、`evaluate.py`、`edges.py`、`reference_extras.py` 沿用旧代码，主程序只导入其中所需函数。不要在原包内把旧脚本作为独立生产入口运行。

## 复查路线

| 想核对的问题 | 入口 | 主要证据 |
|---|---|---|
| 数据是否按时可用 | `prepare.py`、`assemble.py`、`fund_shares.py` | `data_audit.json`、`locked_result.json`、`flow_exclusions.csv`、`szse_units.csv`、`szse_audit.json` |
| 原方案与补充实验怎样区分 | `study_plan.json`、`cleaning.json`、`additional_plan.json` | 原始压力版事先固定，份额、严格四阶及事后检查单列 |
| 单日领先关系 | `regimes.py`、`pair_specific.py`、`placebo.py`、`edge_holdout.py` | `regime_edges.csv`、`pair_dates.csv`、`placebo_by_lag.csv`、`edge_oos.csv` |
| 核心预报 | `moments.py` 的 `features`、`decide_windows`、`build_blocks`、`gram_predict` | `fund_strict_5_predictions.csv`、`fund_units_5_predictions.csv`、`stock_strict_5.npz`、各组 `*_clock.csv` |
| 行业和资金流的增量 | `restricted.py`、`sector_increment.py`、`rank_flow.py`、`fourth.py` | `sector_inputs.csv`、`sector_increment.csv`、`fourth_gram.csv`、`fund_influence.csv` |
| 逐对加入混合矩 | `mixed_edges.py`、`stress_edges.py`、`case_audit.py` | `mixed_edges_stock.csv` 是初筛，`exact_boot_stock.csv` 和 `exact_boot_external.csv` 是复核，`candidate_stress.csv` 记录异常行情影响 |
| 评分、不重叠收益、分块区间 | `scoring.py`、`supplement_scores.py`、`event_windows.py` | `model_metrics.csv`、`paired_effects.csv`、`simultaneous.csv`、`subsamples.csv`、`supplement_*.csv`、`event_*.csv` |
| 复核算法 | `verify_clock.py`、`verify_solve.py`、`verify_stats.py` | `check_clock.json`、`dual_check.json`、`statistics_check.json`、`control_replication.json` |
| 下一次如何兑现 | `prospective_20261211.json` | 2026-12-12 19:58 北京时间生成，按输入日期 12-11 命名。待实际总收益走完后以该文件原值评分 |

`strict` 为 20 天完整成交压力版，`units` 为 ETF 场内份额变化版，`reference` 为不加资金流筛选的原预报，`partial` 允许各窗口至少 80% 的有效记录，`same_day` 只做当日流量敏感性检查。`stock` 是原组 30 只，`external` 是另外 10 只，两个股票池按各自可用日期评分。

`lag` 为上轮六档时滞，`prior` 为原五项，`qlib` 为六个公开价格特征，`buckets` 为上轮分段均值。`rv` 是各尺度强弱和波动，`linear` 再加流量，`mix3` 加两两乘积，`mix4` 再加三者乘积。`fourth` 用二次提升限制整个矩阵最高四阶。`no_flow` 包含价格和波动的乘积。`_home` 表示移除行业列。`rank_` 表示资金流使用训练窗内的经验排名。`original_` 在共同测试日起算时保留旧训练日期。

收益和均方根误差以百分点计，选股组合差以基点计。`actual` 是从信号日收盘到未来第 h 日的总收益，`delayed` 把两端都后移一日。`scored=1` 才进入对应基金评分，统一截止 2026-12-10。逐日预报中 12-11 的已知结果用于核验先前保存的预报，与原评分隔离。排名数据在 `rank_stock_5.csv` 等表中。所有 `npz` 均可用 `numpy.load(path, allow_pickle=False)` 打开。`fit`、`first`、`last` 是交易日历下标，−1 表示没有预报，`*_clock.csv` 保存每次训练的原始行号。

## 已知问题与处理

- 历史数据为当前幸存股票的回溯快照。停牌与流量缺失不作价格填充。主检验按整组共同日期，单对日期只作对照。行业指数可能包含被检验的股票。资金流是股票或 ETF 的信号，未用基金自身未公布的申赎。完整流量窗口删日可能偏向平静时期。
- 比率的一阶近似在 2024 年秋季的大误差附近低估了不确定性。`mixed_edges_*.csv` 中 `confirmed` 仅代表近似筛选，不能作为结论。逐次重算相对和绝对损失的整组检验都没有留下通过项。`exact_boot` 指每次直接重算统计量，仍是有限次 bootstrap，不表示总体覆盖率精确。
- 用到的输入见 `raw`、`raw_new`、`raw_units` 和三个来源清单。留存的 `fetch_errors.jsonl` 是上一轮指数抓取时的暂时报错，原数据已通过指纹检查。没有将早期试探页面作为结果输入。
- `run_errors.jsonl` 逐项记录本轮开发和诊断失败。系统未授予降低进程优先级的操作，随后仍用普通优先级、数值库单线程。混合矩汇总的整数类型已修正，修正前后的两张表指纹一致。份额表头按字典读取。阶段性样本的部分重抽没有有效日期，现标成未定义并显式记录有效重抽数，未用零替代。独立核验程序已统一原始净值文件的日期格式。`episodes` 那条非零退出来自后续文本筛选命令误用字段顺序，三张表已成功生成并按列名复读。
- 研究没有对每次重抽重新训练全部历史模型，未包含样本选择、结构突变及策略选择的全部不确定性。筛过多种变体，分组校正无法把已看过的行情变成新数据。当前只作可复核的历史预测比较。
