# S27　复核方法

[实验报告](README.md)　[主试验](protocol.md)　[追加取样](transfer.md)　[理论依据](sources.md)

## 运行条件

原始数据留在授权工作区。需要 S21 的长段与重放位置、S23 和 S24 的实发功率样本及预测、S26 的对齐样本与历史输出，还需要 S10 至 S26 所用的依赖代码、本地 Chronos-2 权重和原环境。仓库仅提供脚本和汇总量，无法脱离受控样本重建本机的数值结果。图形可用本目录 CSV 单独重绘。

本轮两张 V100 分工完成，主试验每个分支三个种子，另加两种结构对照共六份权重。原结果已完成，以下指令记录从空白的 S27 工作区计算的顺序。在同一版本内重启前核对方案摘要和依赖版本，避免覆写已锁定的摘要。缓存签名只覆盖脚本内指定的依赖，不能替代完整的环境与数据版本管理。若改变样本或基座，应使用新版本目录。

~~~bash
set -eo pipefail
umask 077
source code/sec_v4/env.sh
d=reports/s27_codex
r=runs/s27_codex
l=logs/s27_codex
mkdir -p "$d" "$r" "$l"
export PYTHONPATH=$PWD/$d:$PWD/reports/s26_codex:$PWD/reports/s21_codex:$PWD/reports/s24_codex:$PWD/reports/s23_codex:$PWD/reports/s22_codex:$PWD/reports/s10_codex:$PYTHONPATH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -e "$r/plan.sha256" ]; then sha256sum "$d/protocol.md" > "$r/plan.sha256"; fi
sha256sum -c "$r/plan.sha256"
for task in encode fit stress; do bash "$d/queue27.sh" "$task"; done
"$tp" "$d/eval27.py"
"$tp" "$d/long27.py"
if [ ! -e "$r/transfer.sha256" ]; then sha256sum "$d/transfer.md" > "$r/transfer.sha256"; fi
sha256sum -c "$r/transfer.sha256"
bash "$d/queue27.sh" transfer
"$tp" "$d/test27.py"
bash "$d/queue27.sh" robust
"$tp" "$d/compare27.py"
bash "$d/queue27.sh" pool
"$tp" "$d/burden27.py"
~~~

制图在含中文字体的本地目录中执行 `python figure27.py` 和 `python structure27.py`。输出分别为 results 和 structure 两组 PNG 与矢量 PDF。

## 实现与防错

- [提取](encode27.py)按窗口交替分卡，以两次独立前向提取块末隐藏状态及预测宽度。分位距取块内分位数预测的均值之差，不能解释为块平均值的严格预测区间。[缓存复核 0](cache0.csv) 和 [缓存复核 1](cache1.csv) 记录原输出误差、遮蔽响应变化后的误差和末层重建误差。
- [训练](fit27.py)用 42、123、789 三个种子。按运行段均匀抽样，每步 160 个端点，随机取两个读出块之一，优化 520 步。AdamW 学习率 0.001，权重衰减 0.01，梯度范数上界为 1。三次输出尺度取算术平均后再校准。尺度分支的输入变换为 asinh(r/0.15)、A、A²/4 和 A 大于 1 的指示量，其中 A 为 log(1+|r|/0.08)。0.15 和 0.08 的单位为 ℃，是数值设计参数。轻量网络使用历史及负荷特征，不读取基座状态和预测宽度，但仍使用基座产生的温差残差。[训练清单](train.csv) 和 [分种子结果](seeds.csv) 分开保存。
- [扰动重算](stress27.py)逐支重算尺度。[评价](eval27.py)的 single 指局部判据，joint 指联合判据中的局部识别，persistent 要求两次读出在同一测点同向超限。match1 和 match3 仅用于按所有后期端点回顾性对齐背景。原功率尺度以 96 秒功率幅度同时换算两次读出，只能用于事后整窗评分。校准期逐段剔除后的背景变化见 [敏感性表](sensitivity.csv)。
- [变负荷窗口复核](transfer27.py)排除所有相交片段。[统计](test27.py)严格检查触发的有符号测点集合。[另一种定位口径](grid_equivalent.csv)便于与主重放比较。[跨日对照](long27.py)单独用拟合期段首参照残差的绝对值中位数给出 1.181 ℃ 尺度下限。
- [稳健修正](robust27.py)仅改变尺度分支的七支变换。在七支中位数两侧以 2.5 倍的 sqrt((1.4826 MAD)²+0.08²) 限幅，再减七支均值。[核查程序](compare27.py)按共同评分端点的原奇偶位置复原分卡顺序。初次调试中修正了功率尺度广播、限幅分支索引和分卡结果拼接，以最终通过检查的文件为准。
- [追加等权与固定状态对照](pool27.py)分别在两卡训练。等权版本保留目标状态投影和 12 维修正。固定版本进一步替换尺度分支输入，使用拟合样本和八支测点共同平均的两组块末状态。固定后的有效自由度会下降，名义参数量相同。两者各训练三个种子，从原缓存读取状态，未重训预测基座。
- [同等报警负担](burden27.py)中 budget 为 −1 表示冻结校准门限。正值为样本内背景报警比例，对相邻可达工作点线性插值。区间按给定工作点重抽样，未重估门限。不能用于宣称未来时段可实现该报警率。
- [核查表](checks.csv)中的 weights 检查主试验 12 份权重，追加的 6 份单列在工作区子目录。抽取每第 131 个片段，共 273 个，从测量矩阵重新构造模型输入并检查单支、全截面及前史已有偏置。全部试验另按已验证的线性关系直接重算残差和尺度。[不变性](invariance.csv)检验是在固定前史、已实现功率和选片结果下进行的，不能覆盖故障通过控制回路改变功率的情况。
