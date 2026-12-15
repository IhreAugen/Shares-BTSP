# 文献、公开因子与数据

以下是原实验使用的概念与数据入口。各次抓取的日期、请求路径和哈希以项目快照为准。

| 方法 | 研究中的用途 |
|---|---|
| [Bertsimas and Popescu, 2005](https://web.mit.edu/~dbertsim/www/papers/ioana/Optimal-inequalities-in-probability-theory-A-convex-optimization-approach-SIAM15.pdf) | 给定矩时的最坏概率和支配事件指示函数的对偶证书 |
| [微软 Qlib Alpha158](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py) | 5 日和 20 日各取 ROC、MA、STD，以相同的训练窗和岭回归比较 |
| [French 的先前收益排序](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2_daily.html) | 移植中期动量特征，近似取 250 日至 20 日前的价格变化 |
| [101 Formulaic Alphas](https://arxiv.org/abs/1601.00991) | 第 101 号使用未复权开高低收，计算 $(C-O)/(H-L+0.001)$ |

[下行矩与跟踪误差](../research/2026-12-11-tracking-constraints.md)及[联合矩实验](../research/2026-12-11-joint-moments.md)保留随机分解、假设和文献链接。

## 数据来源

- [嘉实 024574](https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode=024574&SiteID=1)与[嘉实 159221](https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode=159221&SiteID=1)的单位和累计净值，含分红处理见[数据审计](../reproduce/multiscale_flow_024574/data_audit.json)。
- 沪深 300 全收益、10 个行业全收益指数和东方财富股票日线见[历史快照清单](../reproduce/multiscale_flow_024574/manifest.jsonl)。个股跨日收益用后复权价格。
- [买卖压力的口径](https://finance.sina.com.cn/temp/guest4377.shtml)与[新增快照](../reproduce/multiscale_flow_024574/sources_new.jsonl)，异常值保留在[剔除表](../reproduce/multiscale_flow_024574/flow_exclusions.csv)。
- [深交所 ETF 份额](https://www.szse.cn/market/fund/volume/etf/index.html)与[份额清单](../reproduce/multiscale_flow_024574/sources_units.jsonl)。两种流量都只使用前一交易日及更早的记录，基金自身的申购赎回未直接观测。
