# P0-A DS02标签bug修复+缓存修订+独立验证（2026-12-18）

总方案§3.1。修复代码已提交本地repo `D:/Development/paper/code` main **88ce187**；服务器活代码与G6运行中输入未触碰。

## 核心结论

- Bug：build_labels把argmax位置（0基）当循环号与1基cyc比较→t_s_row落在退化起点前一循环首行→4台测试机组444健康窗误标（u11=210/u14=28/u15=114/u20=92）；t_s_official碰巧正确掩盖了错误。
- 修复v2：首个hs==0原始行号定位，真实循环号另存；全健康/起始已退化/状态回跳/循环内翻转/循环边界/非二值hs单列标志；机组行不连续拒绝；t_thr同改真实循环号。
- 缓存v2键=sha256(文件哈希+机组拆分+窗长+步长+标签版本+代码版本)；绝不读写旧labels_{ds}.csv；服务器12个旧缓存文件chmod 444内容不变；151个读取者登记（code/runs/cache 117、pilot/repo/runs/cache 34）。
- 验收全过（本地+服务器双端独立实现）：训练1715/验证427逐窗0变化；测试33692窗，全段23257/晚段11629（旧23701/11851）；逐机组u11=11057/u14=2611/u15=7223/u20=12801；35834行逐列逐行含行序与复核windows.csv一致；官方表9/9；h5 sha256=47971a68…两端一致。
- 单测16/16（0/1/非连续循环、四类特殊情况、缓存键、旧缓存只读）；全量回归56 passed 2 skipped（HF离线模式；缺数据预期跳过）。
- G6保护：运行中进程正常，旧缓存md5不变；G6分数按核定标签重评分（复核已做）。G6区域核定异常数INTERP 914/EXTRAP 1390（t7已附补记）。

## 文件

- `P0A_修复与验证报告_2026-12-18.md` — 主报告（诊断/修复/单测/独立验证/缓存登记/移交）。
- `verify_report.json` / `server_cache_report.json` — 本地/服务器验收。
- `label_mapping.csv` / `label_mapping_server.csv` — 新旧标签逐机组映射。
- `relabel_windows.csv` — 444误标窗清单。
- `g6_region_relabel.csv` — G6区域新旧标签计数。
- `cache_readers_registration.json` — 151个缓存读取者。
- `cache_v2/` — v2缓存CSV+meta（键e76374c1f3dbbf73，code_version=88ce187+src哈希）。
- `pytest_full.log` / `pytest_smoke.log` — 测试日志。
- `scripts/verify_p0a.py` / `scripts/p0a_server_cache.py` — 独立验证与服务器登记脚本。

## 服务器对应位置

`/root/autodl-tmp/code/runs/cache_v2_p0a/`（v2缓存、独立计算CSV、映射、误标清单、读取者登记、验收报告、staged_ncmapss.py/staged_labels.py修复模块副本）。旧缓存：`code/runs/cache/`与`pilot/repo/runs/cache/`（只读保留）。

## 移交

- P1-A新训练用88ce187+v2缓存（显式传window_len=60/stride=60，新缓存目录）。
- integrator：推送88ce187到Gitee；**服务器活代码须G6收尾后才更新v2**。
- P0-C：labels_DS04/DS07.csv同为旧算法产物，同型off-by-one风险待逐窗核定。