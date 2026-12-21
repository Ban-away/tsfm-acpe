# -*- coding: utf-8 -*-
"""t28: DS01 s42 full/no 双臂归档恢复核验（优先，仅s42）。
①轻量件+权重下载（与归档PID40552协同：其当前在round3，DS01在round4队列后段；本脚本先取DS01并写manifest防重复）
②大小+MD5+SHA256三重校验（服务器期望值内嵌，2026-12-20 21:40服务器实测）
③torch加载恢复证据：encoder state_dict键/张量规模、head dict完整性、标准化参数
④与Codex独立复算核对：1532/382/45245窗、composite 0.903207/0.816121
⑤不删除任何服务器原件（未校验不清理；校验后亦留给归档策略处置）
"""
import os, sys, json, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(MIRROR, "T23_sync"))
from t23_sftp import client

GRP = "T21_noncross_round4_N1"
RBASE = f"/root/autodl-tmp/code/runs/ablation_main_20261217/{GRP}"
LBASE = os.path.join(MIRROR, GRP)
MANIFEST = os.path.join(MIRROR, "_roll_archive_manifest.json")

# 服务器实测期望（size, md5, sha256）；轻量件md5=None（仅sha256）
EXPECT = {
    "checkpoints/nc_DS01_full_s42.encoder.pt": (477991067, "66edcc0e20d943b04f399b59aa48d978", "d4391dad063c28bacb2eeffa10a236a9c2a6a17625394dc18515b36f5645f34c"),
    "checkpoints/nc_DS01_full_s42.head.pt": (8493733, "8cfecfe9f38fbd9a204eaf704ecd689f", "6311504090a7cc3429a40d435470bb71df2ce8e02fb5eae394bb4d7314d00264"),
    "checkpoints/nc_DS01_no_s42.encoder.pt": (477990715, "22fef8c43c625f774bd8e91f54362671", "323920b18449a28894816920ffe93d28a53b831addf21ca439bbb43c68a59ce5"),
    "checkpoints/nc_DS01_no_s42.head.pt": (8493637, "9415ad76460497e4a65736b6efc0c606", "b50129ad06004b4648699203c2e52bb95cbbdca9afe33f7518517e87d9d2636a"),
    "configs/nc_DS01_full_s42.json": (None, None, "f83392527adeab4140bd6bae8ce2d9d03f4d468f6d4b285d36c4c5ec6609b324"),
    "configs/nc_DS01_no_s42.json": (None, None, "bdfabb65dac8ad4f1732a72b9d6e220632eb83bf1645168fe1f5a5601a2fe134"),
    "raw_scores/nc_DS01_full_s42.npz": (None, None, "4bd9fdfdd1a12aceed38e36aabf180453f68b2b18119038aee4a031560701446"),
    "raw_scores/nc_DS01_no_s42.npz": (None, None, "3a66f6aaf6f94386c56e528636f775e0e6f3d54589bdc6ac0408191dad9ef5ef"),
    "per_seed/nc_DS01_full_s42.json": (None, None, "0d5d0914929704251c3f6c20265125ce40e5cc626a8cd44ef57b43ed6c89fb30"),
    "per_seed/nc_DS01_no_s42.json": (None, None, "0b71d5717bec7f0c7936820993bbef9aed6a1ab6102124f4652d2e14f5d52eb5"),
    "per_seed/nc_DS01_full_s42.p1a_eval.json": (None, None, "dc0a6c58105f87a9f21204fdafc5a342f669a8080aaa4b1eabd1128eca50d2ce"),
    "per_seed/nc_DS01_no_s42.p1a_eval.json": (None, None, "35653cd3e40061c3abcf381310d2eab93f44c88a4ccc4f8cc16f8e98efe7359c"),
    "logs/nc_DS01_full_s42.log": (None, None, "efee42171e753717c790e1bacc94965883e0161865b47b974495c1e023838ad0"),
    "logs/nc_DS01_no_s42.log": (None, None, "b00be4e3c19e81ec0da2d18e1bbbf2b781b1c3842824c964a8d811700d912f97"),
    "logs/sched_nc_DS01_full_s42.log": (None, None, "fdddd9de4d6df7473756f149cf160ec8bca4842f9075c4d9eab81d06bc5ee294"),
    "logs/sched_nc_DS01_no_s42.log": (None, None, "1fc42b6e617a9a008657a420f965346e54544790c7646195883569be4e64ebab"),
}
ORDER = [k for k in EXPECT if not k.startswith("checkpoints/")] + \
        ["checkpoints/nc_DS01_full_s42.head.pt", "checkpoints/nc_DS01_no_s42.head.pt",
         "checkpoints/nc_DS01_full_s42.encoder.pt", "checkpoints/nc_DS01_no_s42.encoder.pt"]

def hashes(p):
    m = hashlib.md5(); s = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()

def main():
    rep = {"task": "t28 DS01双臂恢复核验", "started": time.strftime("%F %T"), "files": {}, "issues": []}
    c = client(); sftp = c.open_sftp()
    for rel in ORDER:
        lp = os.path.join(LBASE, rel.replace("/", os.sep))
        rp = f"{RBASE}/{rel}"
        esz, emd5, esha = EXPECT[rel]
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        rsz = sftp.stat(rp).st_size
        if esz is not None and rsz != esz:
            rep["issues"].append(f"{rel}: 服务器大小{rsz}!=期望{esz}（服务器件可能已变动）")
        if os.path.exists(lp) and os.path.getsize(lp) == rsz:
            action = "already_present"
        else:
            t0 = time.time()
            sftp.get(rp, lp)
            action = f"downloaded_{time.time()-t0:.0f}s"
        lsz = os.path.getsize(lp)
        lmd5, lsha = hashes(lp)
        ok = (lsz == rsz) and (lsha == esha) and (emd5 is None or lmd5 == emd5)
        rep["files"][rel] = {"size": lsz, "md5": lmd5, "sha256": lsha,
                             "size_ok": lsz == rsz, "sha256_ok": lsha == esha,
                             "md5_ok": (emd5 is None or lmd5 == emd5), "action": action, "ok": ok}
        print(("OK " if ok else "FAIL ") + rel + f" ({lsz} B, {action})", flush=True)
        if not ok:
            rep["issues"].append(f"{rel}: 校验失败")
    sftp.close(); c.close()

    # ---- torch 加载恢复证据
    import torch
    load_ev = {}
    for arm in ("full", "no"):
        tag = f"nc_DS01_{arm}_s42"
        enc = torch.load(os.path.join(LBASE, "checkpoints", tag+".encoder.pt"), map_location="cpu", weights_only=True)
        head = torch.load(os.path.join(LBASE, "checkpoints", tag+".head.pt"), map_location="cpu", weights_only=False)
        n_enc = len(enc); n_par = sum(int(v.numel()) for v in enc.values() if hasattr(v, "numel"))
        hd = head.get("head", {})
        ev = {"encoder_state_dict_keys": n_enc, "encoder_param_tensors": n_par,
              "encoder_sample_keys": list(enc.keys())[:3],
              "head_meta": {k: head.get(k) for k in ("ns", "dm", "win", "lat", "cond_dim", "film_mode", "vae_mode",
                                                      "use_film", "concat", "seed", "commit", "mod_position", "ns_out")},
              "head_state_dict_keys": len(hd),
              "head_extra_modules": {k: (len(head[k]) if isinstance(head.get(k), dict) else head.get(k)) for k in ("rep_film", "out_res")},
              "loadable": True}
        # 标准化参数：head dict 或 config
        cfg = json.load(open(os.path.join(LBASE, "configs", tag+".json"), encoding="utf-8"))
        ss = cfg.get("strict_stats") or {}
        ev["strict_stats"] = {k: ss.get(k) for k in ("n_train_windows", "n_sample_points", "accum_dtype",
                                                      "std_definition", "stats_sha256", "fit_after_split", "same_transform_train_val_test")}
        ev["config_norm_keys"] = [k for k in cfg.keys() if any(t in k.lower() for t in ("norm", "mx", "sx", "mw", "sw", "stat"))]
        for k in ("mx", "sx", "mw", "sw", "norm_stats", "standardization"):
            if k in head: ev["head_norm_field_"+k] = str(head[k])[:120]
            if k in cfg: ev["config_norm_field_"+k] = str(cfg[k])[:120]
        # 逐窗键/标签/窗数（npz）
        import numpy as np
        z = np.load(os.path.join(LBASE, "raw_scores", tag+".npz"))
        ev["npz_keys"] = list(z.files)
        ev["n_test"] = int(len(z["scores"]))
        if "units" in z.files: ev["n_units"] = int(len(np.unique(z["units"])))
        ps = json.load(open(os.path.join(LBASE, "per_seed", tag+".json"), encoding="utf-8"))
        ev["train_windows"] = cfg.get("train_windows"); ev["val_windows"] = cfg.get("val_windows")
        p1a = ps.get("p1a_eval") or json.load(open(os.path.join(LBASE, "per_seed", tag+".p1a_eval.json"), encoding="utf-8"))
        ev["composite5"] = p1a.get("composite5")
        ev["threshold_p99"] = p1a.get("threshold_p99")
        ev["confusion"] = p1a.get("confusion")
        load_ev[arm] = ev
        print(f"LOAD {arm}: encoder keys={n_enc} params={n_par/1e6:.1f}M head keys={len(hd)} composite5={ev['composite5']}", flush=True)
    rep["load_evidence"] = load_ev
    # Codex 复算核对
    codex = {"full": {"windows": (1532, 382, 45245), "composite": 0.903207},
             "no": {"windows": (1532, 382, 45245), "composite": 0.816121}}
    chk = {}
    for arm in ("full", "no"):
        ev = load_ev[arm]
        w = (ev["train_windows"], ev["val_windows"], ev["n_test"])
        chk[arm] = {"windows_match": w == codex[arm]["windows"], "windows": w,
                    "composite_match": abs(ev["composite5"] - codex[arm]["composite"]) < 5e-7,
                    "composite": ev["composite5"]}
        if not chk[arm]["windows_match"] or not chk[arm]["composite_match"]:
            rep["issues"].append(f"{arm}: 与Codex复算不符 {chk[arm]}")
    rep["codex_crosscheck"] = chk
    rep["all_ok"] = not rep["issues"]
    rep["finished"] = time.strftime("%F %T")
    json.dump(rep, open(os.path.join(HERE, "ds01_recovery_evidence.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---- manifest 标记（防归档重复下载；不删除服务器原件）
    if rep["all_ok"]:
        m = json.load(open(MANIFEST, encoding="utf-8"))
        for arm in ("full", "no"):
            key = f"{GRP}/nc_DS01_{arm}_s42"
            m[key] = {"complete": True, "failed_run": False, "ckpt_deleted": False, "ckpt_archived": True,
                      "archived_at": time.strftime("%F %T"),
                      "note": "t28手动优先归档+三重哈希校验+torch加载恢复证据（ds01_recovery_evidence.json）；服务器原件保留未清理"}
        json.dump(m, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        rep["manifest_marked"] = True
        print("manifest marked DS01 full/no (complete=True, ckpt_deleted=False)")
    print("ALL_OK" if rep["all_ok"] else "ISSUES: " + str(rep["issues"]))
    return 0 if rep["all_ok"] else 1

if __name__ == "__main__":
    sys.exit(main())