# t20 MUSE 重型燃机气路部件退化 —— 数据就位登记与执行准备

> 登记：2026-12-18 22:24（runner）；数据由用户下载上传，runner 未执行下载。
> 执行时机：待 P1-A 协议就绪后（captain 序列：G6收尾→P0-A→P1-A→t15/t16/t17/t19/t20/t18→t9→t11）。

## 数据就位（字节核验 OK，captain 确认）

服务器路径：`/root/autodl-tmp/data/MUSE_HeavyGT_GasPath/`

| 文件 | 字节 | 类型 |
|---|---|---|
| 0-CF.xlsx | 30252 | 仿真：压气机 fouling |
| 1-TF.xlsx | 30087 | 仿真：涡轮 fouling |
| 2-TE.xlsx | 30505 | 仿真：涡轮 erosion |
| 3-CFTF.xlsx | 30094 | 仿真：复合 CF+TF |
| 4-CFTE.xlsx | 30561 | 仿真：复合 CF+TE |
| 5-Real unit operating data.xlsx | 25513063 | 真实运行数据（24.33MB） |

来源：Figshare DOI 10.6084/m9.figshare.25808416.v1，CC BY 4.0；本地归类 second/MUSE_重型燃机气路部件退化（含 README 用途边界）。

## 执行前检查清单（captain 指定，t20 启动时逐项落实）

1. 工作簿时间戳/机组号/负荷/重复点/健康参照/采样连续性核查。
2. 真实与仿真**单独登记**，不混排。
3. 稳态网格按**负荷+退化强度分层**物理响应：同负荷残差方向/排序/跨负荷误报。
4. **不报连续告警延迟**，除非连续轨迹+故障确认。
5. 用途边界：稳态分层物理响应补充（§5.2 次选），非独立盲测。

## 代码约束

- 服务器活代码在 G6 收尾前**不更新 v2**（captain 指令）；当前 live=ablation-main-20261217 @ 3650898，runner md5 ad435e8f。
- P1-A 新训练用 88ce187 + v2 缓存（显式 window_len=60/stride=60 写新缓存目录），G6 收尾后切换。
