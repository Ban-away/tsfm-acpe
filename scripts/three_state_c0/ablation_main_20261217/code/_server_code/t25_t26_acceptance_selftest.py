# -*- coding: utf-8 -*-
"""Codex11:37③诊断验收负例自测+获准tag只读核对（rc/outer_exit/摘要一致,异常分支）。"""
import os, sys, json, tempfile
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
def _valid_json(p):
    try:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return False
        d = json.load(open(p)); return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False
def summary_valid(d, tag):
    sp = f"{d}/per_seed/{tag}_diag_summary.json"; op = f"{d}/per_seed/{tag}.outer_exit.json"
    if not _valid_json(sp):
        return False
    s = json.load(open(sp)); sr = s.get("stop_reason")
    if sr == "non_finite_or_divergence":
        if not _valid_json(op):
            return False
        o = json.load(open(op))
        if o.get("stop_reason") != sr or o.get("outer_exit_code") != 3:
            return False
        if not s.get("first_anomaly_saved"):
            return False
        ap = f"{d}/diag_batches/{tag}_first_anomaly.json"
        if not _valid_json(ap):
            return False
        a = json.load(open(ap))
        if not (isinstance(a.get("ep"), int) and isinstance(a.get("batch"), int) and a.get("record")):
            return False
        return True
    if sr == "max_diag_ep_reached_no_anomaly":
        if _valid_json(op):
            o = json.load(open(op))
            if o.get("stop_reason") != sr or o.get("outer_exit_code") != 0:
                return False
        return True
    return False
def mk_anomaly(td, tag, outer_rc=3, anomaly_json=True, sr="non_finite_or_divergence", saved=True):
    os.makedirs(f"{td}/per_seed", exist_ok=True); os.makedirs(f"{td}/diag_batches", exist_ok=True)
    json.dump({"stop_reason": sr, "first_anomaly_saved": saved}, open(f"{td}/per_seed/{tag}_diag_summary.json", "w"))
    json.dump({"stop_reason": sr, "outer_exit_code": outer_rc}, open(f"{td}/per_seed/{tag}.outer_exit.json", "w"))
    if anomaly_json:
        json.dump({"ep": 38, "batch": 5, "record": {"loss": "nan"}}, open(f"{td}/diag_batches/{tag}_first_anomaly.json", "w"))
results = []
tag = "diag_DS04_full_s456"
# 异常完整证据valid
td = tempfile.mkdtemp(); mk_anomaly(td, tag)
results.append(("anomaly_full_evidence_valid", summary_valid(td, tag), "异常rc3+outer+首异常JSON批次轮次留证→valid"))
# 缺outer_exit→invalid
td = tempfile.mkdtemp(); mk_anomaly(td, tag); os.remove(f"{td}/per_seed/{tag}.outer_exit.json")
results.append(("anomaly_missing_outer_invalid", not summary_valid(td, tag), "缺outer_exit→待复核"))
# 未知stop_reason→invalid
td = tempfile.mkdtemp(); mk_anomaly(td, tag, sr="unknown_reason")
results.append(("unknown_stop_reason_invalid", not summary_valid(td, tag), "未知stop_reason→待复核"))
# 首异常JSON不可解析→invalid
td = tempfile.mkdtemp(); mk_anomaly(td, tag, anomaly_json=False)
results.append(("anomaly_json_unparseable_invalid", not summary_valid(td, tag), "首异常JSON缺/不可解析→待复核"))
# rc不符（异常但rc0）→invalid
td = tempfile.mkdtemp(); mk_anomaly(td, tag, outer_rc=0)
results.append(("anomaly_rc_mismatch_invalid", not summary_valid(td, tag), "异常但outer_rc0≠3→待复核"))
# 正常rc0 valid
td = tempfile.mkdtemp(); mk_anomaly(td, tag, outer_rc=0, sr="max_diag_ep_reached_no_anomaly", anomaly_json=False)
results.append(("normal_rc0_valid", summary_valid(td, tag), "正常至50轮rc0→valid"))
# 正常但rc3→invalid
td = tempfile.mkdtemp(); mk_anomaly(td, tag, outer_rc=3, sr="max_diag_ep_reached_no_anomaly", anomaly_json=False)
results.append(("normal_rc3_invalid", not summary_valid(td, tag), "正常但rc3≠0→待复核"))
# ③获准tag只读核对实际产物
print("=== 获准tag只读核对（rc/outer_exit/摘要）===")
approved = [("DS04_456_diag", "diag_DS04_full_s456"), ("DS04_456_diag", "diag_DS04_no_s456"), ("G4_repr_diag", "diag_G4_repr_s42")]
for dirname, t in approved:
    d = f"{BASE}/{dirname}"
    sp = f"{d}/per_seed/{t}_diag_summary.json"; op = f"{d}/per_seed/{t}.outer_exit.json"
    if _valid_json(sp):
        s = json.load(open(sp)); o = json.load(open(op)) if _valid_json(op) else {}
        valid = summary_valid(d, t)
        print(f"  {t}: stop_reason={s.get('stop_reason')} outer_rc={o.get('outer_exit_code')} valid={valid}")
    else:
        print(f"  {t}: 摘要未产出（诊断待空闲门控,尚未发车）")
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("DIAG_ACCEPTANCE_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
