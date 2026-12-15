# 如何复算

在仓库根目录运行。以下步骤使用归档日期对应的行情，不访问实时数据。

## 快速核对

```sh
python3 -B -S reproduce/verify_all.py
```

只需 Python 标准库。逐文件比对 [723 个文件的 SHA-256](archive/files.json)，从已兑现的逐日基金预报重算命中次数、相关和均方根误差，核对股票排名统计。严格四阶选股结果取独立的补充统计表，完整模式会重建原始数组。快速检查覆盖 18 行基金和 26 行股票摘要。

## 完整重放

原环境为 macOS 和 Python 3.13.8。建议使用单独的虚拟环境。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B reproduce/verify_all.py --full
```

无图形字体时追加 `--no-plot`。需要保留中间产物时追加 `--out replay-output`，目标目录必须尚未存在。省略输出目录时在临时副本中运行，退出后自动清理。所有阶段串行执行，数值库线程上限为 1。勿使用 `python -O`，历史脚本依赖断言。

1. 前五轮执行已有的有理证书、可行分布和统计复核器。它们读取保存的候选证书，不重新搜索全部 SDP 最优解。各轮从头拟合的命令见[对应记录](HISTORY.md)末尾，在独立副本中操作。
2. 走势、时滞与多尺度三轮分别运行各自的 `reproduce.py`。最后一轮在空目录重建，检查原始日期、未来收益和 169 个输出指纹。跳图时只比对非图形结果。
3. 重算三张整段行情表，逐个比对省略的 63 份数组。不同 BLAS、压缩库或字体可能使字节不同，若检查失败请先保存日志，再比较出错项的数值。

[总入口](reproduce/verify_all.py) · [本次运行日志](logs/2026-12-15/) · [最新一轮逐项状态](logs/2026-12-15/replay_result.json) · [历史错误与修复](reproduce/multiscale_flow_024574/run_errors.jsonl)

## 本次整理遇到的问题

快速检查初版尝试在主排名表查找 `fourth_ic`，触发 `KeyError`。严格四阶是后来增加的版本，改为读取 `supplement_metrics.csv` 的对应行。修订后重新执行了快速和完整检查。原研究计算代码保持原样。
