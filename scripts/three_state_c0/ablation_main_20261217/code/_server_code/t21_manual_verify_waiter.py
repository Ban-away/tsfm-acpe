# -*- coding: utf-8 -*-
"""CNN-AE人工兜底核验等待器（captain决策:live旧调度器启动CNN-AE后手动核）。
等CNN-AE终态→核退出码/样本数(1710/427/33428)/清单条目/key_check;全9项终态→verify_noncross固定清单验收。
结果写manual_verify_result.json+log。不动在训进程。"""
import os, sys, json, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
OD = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
S = "/root/autodl-tmp/code/scripts/three_state_c0"
PY = "/root/miniconda3/bin/python"
TAGS = ["nc_DS04_full_s42", "nc_DS04_no_s42", "nc_DS07_full_s42", "nc_DS07_no_s42",
        "nc_DS02_full_s42", "nc_DS02_no_s42", "nc_DS02_cnnae_s42", "t19_HPTLPT_full_s42", "t19_HPTLPT_no_s42"]
def terminal(tag):
    return os.path.exists(f"{OD}/per_seed/{tag}.json") or os.path.exists(f"{OD}/per_seed/{tag}.FAILED.json")
def log(m):
    line = f"{time.strftime('%F %T')} {m}"
    print(line, flush=True)
    with open(f"{OD}/logs/manual_verify.log", "a") as f:
        f.write(line + "\n")
cnnae_verified = False
while True:
    # CNN-AE人工核验
    ct = "nc_DS02_cnnae_s42"
    if not cnnae_verified and terminal(ct):
        res = {"tag": ct}
        if os.path.exists(f"{OD}/per_seed/{ct}.FAILED.json"):
            res["exit"] = "FAILED"; res["failed"] = json.load(open(f"{OD}/per_seed/{ct}.FAILED.json"))
            log(f"CNN-AE FAILED: {res['failed']}")
        else:
            ps = json.load(open(f"{OD}/per_seed/{ct}.json"))
            cfg = json.load(open(f"{OD}/configs/{ct}.json"))
            res["converged"] = ps.get("converged")
            res["sample_counts"] = (cfg.get("train_windows"), cfg.get("val_windows"), cfg.get("test_windows"))
            res["sample_match"] = res["sample_counts"] == (1710, 427, 33428)
            m = json.load(open(f"{OD}/first42_expected.json"))
            res["manifest_entry"] = ct in m.get("items", {})
            res["key_check"] = cfg.get("key_check")
            res["composite5"] = ps.get("composite5")
            log(f"CNN-AE核验: converged={res['converged']} samples={res['sample_counts']} match={res['sample_match']} manifest={res['manifest_entry']} composite5={res['composite5']}")
        json.dump(res, open(f"{OD}/summary/cnnae_manual_verify.json", "w"), ensure_ascii=False, indent=1)
        cnnae_verified = True
    # 全9项终态→verify_noncross
    if all(terminal(t) for t in TAGS):
        log("全9项终态,运行verify_noncross固定清单验收")
        vrc = subprocess.call([PY, f"{S}/verify_noncross.py", OD],
                              stdout=open(f"{OD}/logs/verify_noncross_final.log", "w"), stderr=subprocess.STDOUT)
        vout = open(f"{OD}/logs/verify_noncross_final.log").read()
        log(f"verify_noncross_exit={vrc}\n{vout}")
        json.dump({"all_terminal": True, "verify_noncross_exit": vrc, "verify_output": vout,
                   "cnnae_verified": cnnae_verified}, open(f"{OD}/summary/manual_verify_result.json", "w"), ensure_ascii=False, indent=1)
        break
    time.sleep(120)
log("MANUAL_VERIFY_WAITER_DONE")
