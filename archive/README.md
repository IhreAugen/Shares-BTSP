# 归档说明

数据来自 8 个历史交付包。[来源](sources.json)记录原 ZIP 文件名、成员数量和 SHA-256。ZIP 原件留在本地，Git 保留可直接审阅的文件。

- [文件清单](files.json)按仓库路径记录 723 个交付文件的实际 SHA-256。相同相对路径的重复成员在写入前逐字节核对。末轮目录从 `024574_multiscale` 统一命名为 `multiscale_flow_024574`，其余目录沿用实验名，便于历史脚本跨目录导入。
- [派生数组](derived-arrays.json)列出未直接提交的 63 个 NPY/NPZ 文件，共 100,070,908 字节。运行[完整重放](../REPLAY.md)可生成并核验，原始净值、市场快照、覆盖检验、逐日评分和失败记录均保留。
- 入库时清理了 `fcf_bootstrap_v0_2/errors.md` 的历史会话标识和 `multiscale_flow_024574/run_errors.jsonl` 的本机绝对路径。原实验包内 `checks/archive.sha256` 描述当时的完整原包，含被省略的派生文件。核对本仓库使用本目录 `files.json`。
- `research/` 为按日期命名的阅读副本，图链指回对应实验。`results/` 的两张汇总表从多尺度实验的 `supplement_points.csv` 和 `event_subsets.csv` 提取，`reproduce/` 保存各轮代码和证据。原目录里的历史 README 描述该轮交付时的运行环境。
- 原始数据保留来源和抓取清单。本仓库设为私有，未添加第三方数据的再分发许可。
