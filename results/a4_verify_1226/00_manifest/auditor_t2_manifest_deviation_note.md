# auditor_t2 manifest 偏差说明（已修正）

2026-12-26 · auditor

## 问题
integrator（t3）核验发现 `00_manifest/auditor_t2_manifest_sha256.csv` 中
`10_离线干预与统计/auditor_t2/交付报告_auditor_t2.md` 一行哈希与现存文件不符：
- manifest 旧记录：9171 字节，sha256=0f77c1b862d9c178f9da0d22ea4f47202d8be5de28620f079307af2b33934694
- 现存文件实测：9171 字节，sha256=6049014d49bbed004dea686cd30935630da00bfecdb51094407d45a13c01e61a
其余 59/60 件哈希全过。

## 根因
`finalize.py` 旧版先对交付目录逐文件哈希生成 manifest，**之后**才重写 `交付报告_auditor_t2.md`。
报告末行嵌入 manifest 文件计数（`（N 文件）`）：上一轮报告为「47 文件」版本，本轮重写为「60 文件」版本，
两者恰为同字节长度（9171，"47"→"60" 均 2 字符），故 manifest 记到了重写前的旧稿哈希，而磁盘为最终稿。
属 seal 顺序缺陷（先封清单后改报告），非证据篡改。

## 裁定与修正
现存文件（6049014d…，末行「60 文件」，含 R 全 4 集持平裁定）为**最终稿**。
1. 修正 `finalize.py`：改为先写报告、再对全部交付文件哈希生成 manifest（报告行与磁盘最终稿一致）。
2. 重跑 finalize，更新 manifest 该行为 6049014d49bbed004dea686cd30935630da00bfecdb51094407d45a13c01e61a。
3. 全量复验：60/60 行逐文件重哈希，**0 不符**（bytes+sha256 全过）。

原始证据未改动；仅修正清单自洽性。integrator 可据此复验并追加 Gitee 提交。
