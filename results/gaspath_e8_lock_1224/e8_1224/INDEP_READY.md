# 独立验证预备就绪状态（HOLD —— 锁定条件满足前绝不发车）

日期：2026-12-24。执行：runner（t2 收尾阶段，按 captain 指示预备）。依据任务书§4/§5。

## HOLD 硬门控
`indep_launch.py` / `indep_prep.py` / `indep_joint.py` 均在入口检查
`/root/autodl-tmp/e8_1224/LOCK_RELEASED`。**该文件不存在时立即退出，不触碰任何独立子集。**
LOCK_RELEASED 仅在§4 六条锁定条件全部满足且 captain 明确授权后写入，内容须含
`all_lock_conditions_met=true` 与 `captain_authorized=true`。当前 `lock_released=False`。

## 就绪脚本（已上传 /root/autodl-tmp/e8_1224）
- `indep_precheck.py`：只读就绪核查（已运行）。9 子集 h5 齐全并枚举 dev/test 机组；
  结果 `indep_precheck.json`。当前 0/9 ready（缺 labels/dyn/Yseq）。
- `indep_prep.py`：数据基础制备（HOLD 门控）。复用已验证的 prep.py(窗口)/dynamic.py(meta)/
  prep_yseq.py(Yseq+strict-stats) 逐位逻辑，产出 {f}.npz/.meta.npz/.Yseq.npy/.e8stats.npz/
  .order.npy/.indep_counts.json。**前置：role_pilot 航班级 labels json**；缺则 exit(2) 报前置，绝不补造标签。
- `indep_launch.py`：5 卡队列调度（HOLD 门控）。队列=9 子集×2 方案×3 种子=54 任务；
  queue 锁+每 tag .claim 互斥+校验输出跳过禁重复；每卡一任务。original=e8_train.py（8100 步预算），
  current=indep_joint.py。单一正式配置，不按独立结果改模型/输入/阈值。
- `indep_joint.py`：当前方案（joint 'both' 臂）封装，复用 joint_1224 family 参数化管线
  cache.py→feat.py chronos→joint.py（head-only 冻结 Chronos 特征，8ep BS384，与 E1/E2 外接同预算）。

## 9 子集机组（indep_precheck.json 实测）
DS01 dev6/test4；DS03 dev9/test6；DS05 dev6/test4；DS06 dev6/test4；DS08a dev9/test6；
DS08c dev6/test4；HPT/LPCHPC/ALL 各 dev42/test18。

## 解锁后执行顺序（前置→制备→发车）
1. 生成 9 子集航班级 labels（role_pilot label-builder；当前缺，为唯一数据前置）。
2. `indep_prep.py {f}` 制备数据基础（含 Yseq/meta/stats/order）。
3. 当前方案需 joint_1224 可访问 dyn npz/meta/order（../dyn_1360226、../verify_4330039 order 路径耦合，
   解锁时按 joint_1224 相对路径就位）；original 方案 e8_train.py 直接读 e8_1224 制备产物。
4. captain 写 LOCK_RELEASED → `indep_launch.py` 发车；逐子集保存配置/命令/环境/日志/权重/逐点残差/指标/SHA256。

## 现状结论
框架就绪、HOLD 生效、0/9 可发车（缺 labels 前置）。GPU0/2/4 空闲为 HOLD 门槛自然态（E2 无需补训，见下）。
未对任何独立子集执行训练/验证/标签生成。

## E2 训练预算对齐核查结论（无需补训）
- 当前方案 joint_1224/joint.py：head-only 冻结 Chronos 缓存特征，8ep BS384，lr3e-3/wd1e-3/clip1.0，best-val，全量健康训练窗。
- 外接参照 stage5_1224/full.py：同范式同预算 8ep BS384，同 lr/wd/clip，best-val，全量训练窗，同种子 42/123/789。
- E2 核心比较对（joint vs 外接）训练预算逐条一致 → 公平，**无需补训**。
- E8 原方案为全编码器微调（8100 步预算，E8_PROTOCOL.md 预注册），与 head-only 属不同架构范式；
  其轮数差异是架构性的，非协议不公平。E8 在相同数据/评估协议下确立原方案基线，满足任务书 E8/§2 归因要求。
- 强行令 E8=8ep head-only 或 joint=全微调都会改变各自方案定义，故不做跨架构补训。GPU 空闲为 HOLD 自然态。
