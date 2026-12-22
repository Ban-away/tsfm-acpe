# T35 CPU同协议工况回归(OLS)+PCA各13项（2026-12-22）

仅CPU不调GPU不重训。13项=8 N-CMAPSS非DS02（DS01/03/04/05/06/07/08a/08c，T21 noncross）+5 AGTF30（ALL/HPC/HPT/HPTLPT/LPCHPC，T19 unit_holdout）。seed42确定性基线。DS02排除。

## 协议
同Chronos/CNN-AE臂：健康训练统计（float64总体std+1e-6先划分后拟合）、不跨航班noncross、独立验证P99（linear严格>）、p1a_eval共同评价。
- OLS（p1a_ols口径**量纲修正版**）：逐通道对逐点工况(4+截距)lstsq拟合raw；评分**标准化残差(raw-pred)/sx**窗均平方通道max。
- PCA（p1a_pca口径不变）：840维标准化展平窗n_components=10 svd_solver=full重构MSE通道max。

## 量纲修复
旧版n直接减raw pred量纲错误→修复resid=(n-(pred-mx)/sx)²≡(raw-pred)/sx（数值等价差8.9e-16）。修复在拟合前完成，无错误版OLS产物。PCA不变。DS02 OLS/MAD由用户独立修（T36纳入），本任务不动DS02。

## 校验
13项拟合前断言全过：窗数==核定值、strict哈希==full42、test units/wt/y/yl==full42 npz。AGTF30 float32（HPTLPT哈希ecc3146696✓）。0失败。

## 结果（comp5 OLS/PCA）
DS01 .6577/.8289、DS03 .6785/.8412、DS04 .6496/.6970、DS05 .6660/.7725、DS06 .6702/.7820、DS07 .6925/.7855、DS08a .6487/.7557、DS08c .6523/.7888、ALL .8081/.8921、HPC .7318/.8749、HPT .8000/.9262、HPTLPT .8484/.9026、LPCHPC .7863/.8103。PCA普遍>OLS。详见报告。

## 文件
- `T35_报告_20261222.md`、`scripts/t35_baselines.py`+`p1a_eval.py`
- `raw_scores/`（26 npz）、`per_seed/`（26 json+26 p1a_eval）、`configs/`（26）、`summary/t35_summary.json`、`manifest.json`
- Gitee：experiment-minimal-verify分支归档。