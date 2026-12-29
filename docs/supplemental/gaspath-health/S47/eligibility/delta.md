# S47 独立复现前的数据增量核查

## 范围

仅查两个授权库的 ClickHouse 目录和有效数据分块。取上一轮盘点开始前的北京时间 2026 年 12 月 30 日 03:06 为起点，在 04:28:40 核对。用此前归档的 [历史库行数](archive.csv) 和 [附加流行数](additional.csv) 为基准。未读取测点值或逐行时间序列，未重新分窗、拟合或评分。

## 判断

检查 17 张表，历史与附加来源合计 6 张已知数据表的行数绝对变化量之和为 0。未发现新的非空测量表。各表行数与有效数据分块行数一致，起点以来修改的有效数据分块数为 0。

程序返回 `review`。有一张表的元数据时间发生变化，经核对为实时处理进度表。该表 0 行，0 个有效数据分块，无测点列和采集时标列，含数据集标识、处理水位及更新时间。保留程序的复核提示。此变动不构成新采集证据。

可新增纳入独立复现的运行段和机组均为 0。相对全部既定对照的独立效应量和配对区间均不可估计，未检验原 3% 标准。此次目录核对不证明所有测点值从未回填，也不排除授权范围以外另有数据。

## 复核记录

沿用 [资格核查](README.md) 的环境变量与认证方式。从个人实验目录运行 `python reports/s47_codex/eligibility/delta.py 1798571160`。参数为核查起点的 Unix 秒。程序只读系统表，输出表数、变动计数和核查时间。退出码 2 表示有变化需核查，不能自动放行。目录是实时状态，后续执行观察到的变动可能不同。下列为本次实际返回值。

```json
{
  "absolute_row_change": 0,
  "catalog_tables": 17,
  "changed_metadata": 1,
  "empty_progress_changes": 1,
  "inconsistent_row_counts": 0,
  "known_tables": 6,
  "missing_sources": 0,
  "new_measurement_tables": 0,
  "observed_epoch": 1798576120,
  "other_nonempty_sources": 0,
  "recent_active_parts": 0,
  "since_epoch": 1798571160,
  "status": "review",
  "unknown_counts": 0,
  "unstable_catalog": 0
}
```

在收到新增机组或采集批次的依据后，只针对变更来源核对身份、质量定义、完整段时间边界和使用史。先冻结合格样本清单，再按既有方案比较。保留 S47 同机组结果的适用范围。
