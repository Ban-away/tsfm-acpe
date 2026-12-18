# -*- coding: utf-8 -*-
"""t5 G4 试跑预检：位置正确/单因素/主协议/形状/保存/开销记录（任务书§6）。"""
import json, os, sys
import numpy as np
import torch

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position"
TAGS = sys.argv[1:]
assert TAGS, "need tags"
EXPECT = {"concat": ("input-concat", 18, 14, 0),
          "repr": ("repr-film", 14, 14, 4 * 2 * 768 + 2 * 768),
          "resid": ("output-residual", 14, 14, 4 * 14 * 60 + 14 * 60)}
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ck = torch.load(ps["checkpoint_path"], map_location="cpu", weights_only=False)
    loss = np.array(ps["loss_curve"]); kl = np.array(ps["kl_curve"])
    arm = tag.split("_")[1]
    mode, ns_in, ns_out, extra = EXPECT[arm]
    checks = {
        "mod_position_correct": cfg["mod_position"] == mode and ck["mod_position"] == mode,
        "ns_in_out": cfg["ns_in"] == ns_in and cfg["ns_out"] == ns_out,
        "extra_params": ps["extra_param_count"] == extra,
        "head_clip_false": cfg["head_clip"] is False,
        "full_vae_kl": cfg["vae_mode"] == "legacy" and cfg["KL_WEIGHT"] == 0.001,
        "input_global": cfg["input_norm"] == "global",
        "main_protocol": cfg["EP"] == 300 and cfg["BS"] == 64 and cfg["args"]["seed"] == int(tag.split("_s")[-1])
                         and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
                         and cfg["LR_ENC"] == 0.001 and cfg["LR_HEAD"] == 0.005
                         and cfg["WD"] == 0.001 and cfg["GRAD_CLIP"] == 1.0,
        "loss_finite_decreasing": bool(np.isfinite(loss).all()) and float(loss[:10].mean()) > float(loss[-10:].mean()),
        "no_divergence": ps["converged"] and float(loss.max()) < 1e6,
        "kl_curve_finite": bool(np.isfinite(kl).all()),
        "npz_shapes_keys": z["scores"].shape == (33692,) and z["sq_half"].shape == (33692, 14, 2)
                           and z["val_scores"].shape == (427,)
                           and set(z.files) >= {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"},
        "ckpt_log_exist": os.path.getsize(ps["checkpoint_path"]) > 1e6 and os.path.getsize(f"{OUT}/logs/{tag}.log") > 0,
        "threshold_recorded": ps["threshold_p99_value"] > 0,
        "train_seconds_reasonable": 300 < ps["train_seconds"] < 7200,
        "eval_seconds_recorded": ps.get("eval_seconds", 0) > 0,
        "position_response": "position" in ps["film_response_val"] or arm == "concat" or "gamma_mean" in ps["film_response_val"],
        "primary_metric_present": "paper5_full" in ps["primary_metrics"],
    }
    if arm == "concat":
        checks["concat_ckpt_ns_out"] = ck["ns_out"] == 14
    if arm == "repr":
        checks["repr_ckpt_present"] = ck["rep_film"] is not None
    if arm == "resid":
        checks["resid_ckpt_present"] = ck["out_res"] is not None
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "train_seconds": ps["train_seconds"], "eval_seconds": ps.get("eval_seconds"),
                   "final_loss": ps["final_loss"],
                   "paper5_full": ps["primary_metrics"]["paper5_full"],
                   "auc_late": ps["primary_metrics"]["auc_late"],
                   "head_params": ps["head_param_count"], "extra_params": ps["extra_param_count"],
                   "film_response": ps["film_response_val"], "gpu": cfg["gpu"], "commit": cfg["commit"]}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL",
          json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check_g4.json", "w"), ensure_ascii=False, indent=1)
print("TRIAL_CHECK_G4_DONE", "PASS" if all(r["all_ok"] for r in report.values()) else "FAIL")
