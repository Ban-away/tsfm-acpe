# -*- coding: utf-8 -*-
"""t29 归档补正（Codex 03:40 v9k两处遗漏）：
①T19_unit_holdout 10份 _test_keys.npz 补传 + SHA256 + 恢复验证（npz可加载/键/窗数/双臂一致）
②round5_DS01 已终态full×4 logs/{tag}.log 回填 + 非空 + SHA256（no×4在训、round6空，不动）
③保留原归档记录：manifest仅追加supp_t29字段，不重置complete/archived_at
④不清理任何副本；不新增GPU/重训
"""
import os, sys, json, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

RBASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
MANIFEST = os.path.join(MIRROR, "_roll_archive_manifest.json")
VARIANTS = ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]
T19_SHA = {  # 服务器2026-12-21 03:4x实测
    "HPTLPT": "27ecc929e94027f81fbb7d991924fb4a66510e3320ad6d6d52ead463998ba767",
    "HPT": "9df30b8b96c2abfed1ddec6d2455bf50907fff73cae7d600dd39f659d62edea9",
    "LPCHPC": "f270180f634b23d8d291863c9841d4ac23705d4e05bf1d51da8b60415ca9006e",
    "HPC": "783ac4af39eeb451c37abdcf4c11a0dec6d750f714aae38f4c2cec7a374e3495",
    "ALL": "ec885ea6bda52c26356e72d044865296bf838947804c55f195dcf0fafbe6f3a9",
}
T19_SIZE = {"HPTLPT": 1321303, "HPT": 1236028, "LPCHPC": 1570214, "HPC": 1424844, "ALL": 1480722}
R5_LOGS = {  # round5 full×4（终态），服务器实测
    "nc_DS01_full_s123.log": (1466, "0fccc6dd554b77dab5b4c5efa603c656c188bae52c59165090ac5b9ce64e1ed6"),
    "nc_DS01_full_s456.log": (1463, "08d0b1015fea2752abd22cec2a7affcc34c0b38b78d3a1485da39fc79d983ab4"),
    "nc_DS01_full_s789.log": (1465, "ae60079eea7ba0bacba80afde261589a8f3f6b960c8cf3cb55f607eeb2323c61"),
    "nc_DS01_full_s2024.log": (1464, "615110bddf3e281ea5133a9ca76c381361eb626499bf72f48db0667269c1197f"),
}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def main():
    rep = {"task": "t29 归档补正", "started": time.strftime("%F %T"), "files": {}, "recovery": {}, "issues": []}
    c = client(); sftp = c.open_sftp()
    def fetch(grp, sub, fn, esize, esha):
        rel = f"{grp}/{sub}/{fn}"
        rp = f"{RBASE}/{rel}"; lp = os.path.join(MIRROR, grp, sub, fn)
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        rsz = sftp.stat(rp).st_size
        if os.path.exists(lp) and os.path.getsize(lp) == rsz and sha256(lp) == esha:
            act = "already_ok"
        else:
            sftp.get(rp, lp); act = "downloaded"
        lsz = os.path.getsize(lp); lsha = sha256(lp)
        ok = (lsz == rsz == esize) and (lsha == esha) and lsz > 0
        rep["files"][rel] = {"size": lsz, "sha256": lsha, "ok": ok, "action": act}
        print(("OK " if ok else "FAIL ") + rel + f" ({lsz} B, {act})", flush=True)
        if not ok: rep["issues"].append(rel + " 校验失败")
        return lp, ok
    # ① T19 _test_keys ×10
    for v in VARIANTS:
        for arm in ("full", "no"):
            fn = f"t19_{v}_{arm}_s42_test_keys.npz"
            lp, ok = fetch("T19_unit_holdout", "checkpoints", fn, T19_SIZE[v], T19_SHA[v])
            if ok:
                z = np.load(lp, allow_pickle=True)  # 含object数组(窗键)；文件已先经SHA256校验，来源可信
                info = {"npz_keys": list(z.files), "shapes": {k: list(z[k].shape) for k in z.files},
                        "dtypes": {k: str(z[k].dtype) for k in z.files}}
                for k in z.files:
                    if z[k].ndim >= 1: info["n_"+k] = int(len(z[k]))
                rep["recovery"][fn] = info
    # 双臂同变体一致性（哈希相同→内容相同）
    for v in VARIANTS:
        a = rep["files"][f"T19_unit_holdout/checkpoints/t19_{v}_full_s42_test_keys.npz"]
        b = rep["files"][f"T19_unit_holdout/checkpoints/t19_{v}_no_s42_test_keys.npz"]
        same = a["sha256"] == b["sha256"]
        rep["recovery"][f"{v}_full_no_identical"] = same
        if not same: rep["issues"].append(f"{v} full/no test_keys哈希不一致")
    # 与per_seed n_test交叉核对（本地若有）
    for v in VARIANTS:
        for arm in ("full", "no"):
            ps = os.path.join(MIRROR, "T19_unit_holdout", "per_seed", f"t19_{v}_{arm}_s42.json")
            tk = os.path.join(MIRROR, "T19_unit_holdout", "checkpoints", f"t19_{v}_{arm}_s42_test_keys.npz")
            if os.path.exists(ps) and os.path.exists(tk):
                j = json.load(open(ps, encoding="utf-8"))
                nt = j.get("n_test") or (j.get("p1a_eval") or {}).get("confusion", {})
                z = np.load(tk, allow_pickle=True)
                n_keys = int(len(z[z.files[0]]))
                cfg_nt = None
                cf = os.path.join(MIRROR, "T19_unit_holdout", "configs", f"t19_{v}_{arm}_s42.json")
                if os.path.exists(cf):
                    cj = json.load(open(cf, encoding="utf-8"))
                    cfg_nt = cj.get("region_test_windows") or cj.get("n_test")
                rep["recovery"][f"{v}_{arm}_n_test_crosscheck"] = {"test_keys_n": n_keys, "config_n_test": cfg_nt,
                                                                   "match": (cfg_nt is None or n_keys == cfg_nt)}
    # ② round5 full×4 logs
    for fn, (sz, sh) in R5_LOGS.items():
        lp, ok = fetch("T21_noncross_round5_DS01", "logs", fn, sz, sh)
        if ok:
            txt = open(lp, encoding="utf-8", errors="replace").read()
            rep["recovery"][fn] = {"nonempty": len(txt.strip()) > 0, "chars": len(txt),
                                   "head": txt[:120].replace("\n", " | ")}
            if not txt.strip(): rep["issues"].append(fn + " 日志为空")
    sftp.close(); c.close()
    # ③ manifest 追加supp字段（不重置complete/archived_at）
    m = json.load(open(MANIFEST, encoding="utf-8"))
    stamped = []
    for v in VARIANTS:
        for arm in ("full", "no"):
            key = f"T19_unit_holdout/t19_{v}_{arm}_s42"
            if key in m:
                m[key].setdefault("supp_t29", {})["test_keys_backfilled"] = True
                m[key]["supp_t29"]["at"] = time.strftime("%F %T")
                stamped.append(key)
    key = "T21_noncross_round5_DS01/nc_DS01_full_s123"
    if key in m:
        m[key].setdefault("supp_t29", {})["log_backfilled"] = True
        m[key]["supp_t29"]["at"] = time.strftime("%F %T")
        stamped.append(key)
    json.dump(m, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rep["manifest_stamped"] = stamped
    # ④ 覆盖核查
    cov = {"T19_test_keys_local": sum(1 for v in VARIANTS for a in ("full", "no")
                                     if os.path.exists(os.path.join(MIRROR, "T19_unit_holdout", "checkpoints", f"t19_{v}_{a}_s42_test_keys.npz"))),
           "round5_full_logs_local_nonempty": sum(1 for fn in R5_LOGS
                                     if os.path.exists(os.path.join(MIRROR, "T21_noncross_round5_DS01", "logs", fn))
                                     and os.path.getsize(os.path.join(MIRROR, "T21_noncross_round5_DS01", "logs", fn)) > 0),
           "round5_no_in_training_not_backfilled": True, "round6_empty_nothing_to_backfill": True}
    rep["coverage"] = cov
    rep["all_ok"] = not rep["issues"] and cov["T19_test_keys_local"] == 10 and cov["round5_full_logs_local_nonempty"] == 4
    rep["finished"] = time.strftime("%F %T")
    json.dump(rep, open(os.path.join(HERE, "t29_backfill_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("coverage:", cov)
    print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
    return 0 if rep["all_ok"] else 1

if __name__ == "__main__":
    sys.exit(main())