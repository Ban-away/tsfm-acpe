# -*- coding: utf-8 -*-
"""诊断t25/t26完整证据gather：版本/起止时间/首异常批次轮次留证或未复现/独立产物路径/校验/零干扰。"""
import os, json, glob
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
for dirname, tags in [("DS04_456_diag", ["diag_DS04_full_s456", "diag_DS04_no_s456"]), ("G4_repr_diag", ["diag_G4_repr_s42"])]:
    d = f"{BASE}/{dirname}"
    for tag in tags:
        sp = f"{d}/per_seed/{tag}_diag_summary.json"
        print(f"=== {tag} ===")
        if os.path.exists(sp):
            s = json.load(open(sp))
            print(f"  version={s.get('version','')[:12]} p0_sha={s.get('p0_ncm_sha','')[:12]} script_sha={s.get('script_sha','')[:12]}")
            print(f"  stop_ep={s.get('stop_ep')} stop_reason={s.get('stop_reason')} first_anomaly_saved={s.get('first_anomaly_saved')} diag_seconds={s.get('diag_seconds')}")
            print(f"  train/val={s.get('train_windows')}/{s.get('val_windows')} stats_hash={s.get('stats_hash','')[:12]}")
            op = f"{d}/per_seed/{tag}.outer_exit.json"
            if os.path.exists(op):
                print(f"  outer_exit={json.load(open(op))}")
            ap = f"{d}/diag_batches/{tag}_first_anomaly.json"
            if os.path.exists(ap):
                a = json.load(open(ap))
                rec = a.get("record", {})
                print(f"  首异常: ep={a.get('ep')} batch={a.get('batch')} phase={rec.get('phase')} loss={rec.get('loss')} kl={rec.get('kl')} repr_after={rec.get('repr_h_after_absmax')}")
                print(f"  prev_batch存在={a.get('prev_batch') is not None} rng_torch/cuda/numpy/python={'rng_cuda' in a}")
            else:
                print("  首异常JSON: 无（未复现）")
            print(f"  产物: summary={os.path.exists(sp)} outer={os.path.exists(op)} batches={len(glob.glob(f'{d}/diag_batches/{tag}_ep*.json'))}")
        else:
            print("  摘要未产出")
print("DIAG_EVIDENCE_DONE")
