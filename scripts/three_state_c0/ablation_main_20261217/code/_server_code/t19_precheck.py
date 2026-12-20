# -*- coding: utf-8 -*-
"""T19 §8.1 AGTF30五变体预检（CPU只读）：HDF5键/通道物理对齐vs DS02/航班航程/hs onset/dev-test分区/W31W32/LPT方向。"""
import h5py, numpy as np, os, json
D = "/root/autodl-tmp/data/AGTF30"
VARIANTS = {"HPTLPT": "AGTF30_HPTLPT.h5", "HPT": "AGTF30_HPT.h5", "LPCHPC": "AGTF30_LPCHPC.h5",
            "HPC": "AGTF30_HPC.h5", "ALL": "AGTF30_ALL.h5"}
REF_S = ['T24','T30','T48','T50','P15','P2','P21','P24','Ps30','P40','P50','Nf','Nc','Wf']
REF_W = ['alt','Mach','TRA','T2']
def names(f, k):
    if k not in f:
        return None
    return [x.decode() if isinstance(x, bytes) else str(x) for x in f[k][:]]
report = {}
for v, fn in VARIANTS.items():
    p = os.path.join(D, fn)
    with h5py.File(p, "r") as f:
        keys = list(f.keys())
        s = names(f, "X_s_var"); w = names(f, "W_var"); av = names(f, "A_var"); tv = names(f, "T_var")
        rec = {"keys": keys, "X_s_var": s, "W_var": w, "A_var": av, "T_var": tv,
               "sensors_match_DS02": s == REF_S, "W_match_DS02": w == REF_W,
               "has_W31_W32": bool(s and ("W31" in s or "W32" in s))}
        for sp in ["dev", "test"]:
            ak = f"A_{sp}"
            if ak in f:
                A = f[ak]
                us = sorted(np.unique(A[:, 0]).astype(int).tolist())
                rec[f"{sp}_shape"] = list(A.shape); rec[f"{sp}_units"] = us; rec[f"{sp}_n_units"] = len(us)
        # units结构化字段（family/Fc航程类/onset/eol）
        if "units" in f:
            u = f["units"][:]
            flds = u.dtype.names
            rec["units_fields"] = list(flds)
            if "family" in flds:
                fam = [x.decode() if isinstance(x, bytes) else str(x) for x in u["family"]]
                rec["family_counts"] = {x: fam.count(x) for x in set(fam)}
            if "Fc" in flds:
                rec["Fc_values"] = sorted(set(u["Fc"].tolist()))
            if "split" in flds:
                spv = [x.decode() if isinstance(x, bytes) else str(x) for x in u["split"]]
                rec["split_counts"] = {x: spv.count(x) for x in set(spv)}
        # hs onset样本（dev前3台首个hs==0行）
        if "A_dev" in f:
            A = f["A_dev"][:]
            onsets = {}
            for u0 in sorted(np.unique(A[:, 0]).astype(int).tolist())[:3]:
                m = A[:, 0] == u0; hs = A[m, 3]
                z = np.flatnonzero(hs == 0)
                onsets[int(u0)] = int(z[0]) if len(z) else -1
            rec["hs_onset_sample"] = onsets
        report[v] = rec
    print(f"{v}: sensors_match={rec['sensors_match_DS02']} W_match={rec['W_match_DS02']} "
          f"dev_n={rec.get('dev_n_units')} test_n={rec.get('test_n_units')} W31W32={rec['has_W31_W32']} "
          f"Fc={rec.get('Fc_values')} family={rec.get('family_counts')}")
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t19_precheck.json", "w"), ensure_ascii=False, indent=1)
print("T19_PRECHECK_DONE")
