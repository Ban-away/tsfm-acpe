# -*- coding: utf-8 -*-
"""Codex13:39三项纠正（保留原始证据,不动在训/排队,不新增GPU,不擅自放行T19）。"""
import os, json, glob, time, subprocess
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
# ③T17授权标签纠正：CODEX_RELEASED误标→USER_AUTHORIZED_RESERVE（用户13:30 mandate非Codex签发）
T17 = f"{BASE}/T17_loo"
cr = f"{T17}/CODEX_RELEASED"
if os.path.exists(cr):
    d = json.load(open(cr))
    d["released_by"] = "USER_AUTHORIZED_RESERVE: 用户13:30永久mandate GPU不空转自主决策启动储备（非Codex放行）"
    d["authorization_scope"] = "T17 LOO DS02留一5折full×3种子42/123/456=15,统计/P99排除留出机,test[11,14,15,20]单列,noncross+strict+p1a300"
    d["codex_release"] = False
    json.dump(d, open(f"{T17}/USER_AUTHORIZED_RESERVE", "w"), ensure_ascii=False, indent=1)
    os.rename(cr, f"{T17}/CODEX_RELEASED.mislabeled.bak")   # 保留误标原件
    print("③T17标签纠正: CODEX_RELEASED→USER_AUTHORIZED_RESERVE（误标原件.bak保留）")
# T17失败留痕核（schedule exit1 OOM保留不覆盖）
sched = f"{T17}/logs/schedule.log"
fails = [l for l in open(sched).read().split("\n") if "exit=1" in l] if os.path.exists(sched) else []
print(f"  T17失败留痕exit1共{len(fails)}条（OOM GPU映射bug,保留不覆盖）")
# ②T19恢复rules隔离标not_independent_calibration（共用orig.val_scores+单一thr非独立）
T19 = f"{BASE}/T19_unit_holdout/channel_recovery"
iso_count = 0
for f in glob.glob(f"{T19}/*_recovery.json"):
    d = json.load(open(f))
    if d.get("status") == "weights_missing":
        continue
    d["rules_calibration_status"] = "not_independent_calibration"
    d["rules_isolation_note"] = "三规则(max/top3/all_channel)共用orig.val_scores+单一cfg.threshold_p99,未生成验证通道误差,非独立标定;隔离勿作原分数或独立标定;原结果及权重保留"
    d["reproduce_allclose"] = d.get("reproduce_allclose", False)
    d["review_plan"] = "同一次验证+测试推理,按规则分别用各自val_channel_scores标定各自P99阈值(非共用orig thr);未另获授权不新增GPU"
    json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
    iso_count += 1
print(f"②T19恢复rules隔离标not_independent_calibration共{iso_count}份（原结果权重保留）")
# HPC full真实状态
hpc = f"{T19}/t19_HPC_full_s42_recovery.json"
if os.path.exists(hpc):
    d = json.load(open(hpc))
    print(f"  HPC full状态: status={d.get('status','ok')} bitwise={d.get('reproduce_bitwise')} allclose={d.get('reproduce_allclose')}")
# ①诊断重复launch证据归属+隔离标记（不重跑）
T25 = f"{BASE}/DS04_456_diag"
dup = {"issue": "diag_DS04_full_s456重复launch: 12:32:09 GPU2(PID138627首进程) + 12:34:10 GPU3(PID138980第二次)共享输出",
       "first_process_last_ckpt_tmp_FileNotFoundError": True, "exit0_12:49:20仅第二次": True,
       "mark": "重复尝试+共享文件风险", "evidence_attribution": "按PID/时间/批次/哈希核归属,无法证明的检查点/批记录隔离待核(不重跑)",
       "attempted_persistence_fix": "attempted仅内存致重启重复→改持久化启动记录文件",
       "waiter_scope_fix": "恢复formal_active+formal_all_terminal校验+原一次限制(captain12:30督促填GPU2/3致scope改,须恢复)",
       "empty_card_mutex_evidence": "12:32-12:49诊断时round6至13:13在训,核空卡互斥",
       "isolated_at": time.strftime("%F %T")}
os.makedirs(f"{T25}/summary", exist_ok=True)
json.dump(dup, open(f"{T25}/summary/diag_duplicate_launch_isolation.json", "w"), ensure_ascii=False, indent=1)
# attempted持久化文件
json.dump({"diag_DS04_full_s456": "attempted_duplicate_isolated", "diag_DS04_no_s456": "done", "diag_G4_repr_s42": "done"},
          open(f"{BASE}/t25_t26_attempted_persistent.json", "w"), ensure_ascii=False, indent=1)
print("①诊断重复launch隔离标记+attempted持久化文件已写（不重跑）")
# 诊断等待器进程确认
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
diag_alive = [l.split()[1] for l in ps.split("\n") if "t25_t26_idle_waiter_v2" in l and "grep" not in l]
print(f"  诊断等待器进程: {diag_alive if diag_alive else '空（已退出）'}")
print("CORRECTIONS_1339_DONE")
