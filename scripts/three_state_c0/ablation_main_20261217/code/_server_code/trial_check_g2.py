# -*- coding: utf-8 -*-
"""t3 G2 试跑预检：KL严格0/采样开关/head_clip=false/后验记录/形状/保存（任务书§4）。"""
import json, os, sys
import numpy as np
import torch

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G2_strict_vae"
TAGS = sys.argv[1:]
assert TAGS, "need tags"
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ck = torch.load(ps["checkpoint_path"], map_location="cpu", weights_only=False)
    sd = ck["head"]
    loss = np.array(ps["loss_curve"]); kl = np.array(ps["kl_curve"])
    arm = "det" if "_det_" in tag else "sampnokl"
    mode = "deterministic" if arm == "det" else "sample_nokl"
    post = ps["posterior_val"]
    checks = {
        "vae_mode_correct": cfg["vae_mode"] == mode and ck["vae_mode"] == mode,
        "kl_weight_strict_zero": cfg["KL_WEIGHT"] == 0.0,
        "head_clip_false": cfg["head_clip"] is False,
        "film_full_640": cfg["film_mode"] == "full" and ps["film_param_count"] == 640,
        "main_protocol": cfg["EP"] == 300 and cfg["BS"] == 64 and cfg["args"]["seed"] == int(tag.split("_s")[-1])
                         and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
                         and cfg["input_norm"] == "global" and cfg["LR_ENC"] == 0.001 and cfg["LR_HEAD"] == 0.005
                         and cfg["BETA"] == 0.001 and cfg["WD"] == 0.001 and cfg["GRAD_CLIP"] == 1.0,
        "posterior_recorded": all(k in post for k in ("mu_mean", "mu_std", "logvar_mean", "logvar_std", "post_sigma_mean", "kl_final_val"))
                              and all(np.isfinite(v) for v in post.values()),
        "kl_curve_recorded_finite": bool(np.isfinite(kl).all()),
        "loss_finite_decreasing": bool(np.isfinite(loss).all()) and float(loss[:10].mean()) > float(loss[-10:].mean()),
        "no_divergence": ps["converged"] and float(loss.max()) < 1e6,
        "npz_shapes_keys": z["scores"].shape == (33692,) and z["sq_half"].shape == (33692, 14, 2)
                           and z["val_scores"].shape == (427,)
                           and set(z.files) >= {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"},
        "ckpt_log_exist": os.path.getsize(ps["checkpoint_path"]) > 1e6 and os.path.getsize(f"{OUT}/logs/{tag}.log") > 0,
        "threshold_recorded": ps["threshold_p99_value"] > 0,
        "train_seconds_reasonable": 300 < ps["train_seconds"] < 5400,
        "primary_metric_present": "paper5_full" in ps["primary_metrics"],
        "logvar_head_present": "to_logvar.weight" in sd,
    }
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "train_seconds": ps["train_seconds"], "final_loss": ps["final_loss"],
                   "paper5_full": ps["primary_metrics"]["paper5_full"],
                   "auc_late": ps["primary_metrics"]["auc_late"],
                   "thr_p99": ps["threshold_p99_value"],
                   "posterior": post, "kl_curve_last10_mean": float(kl[-10:].mean()),
                   "gpu": cfg["gpu"], "commit": cfg["commit"]}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL",
          json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check_g2.json", "w"), ensure_ascii=False, indent=1)
print("TRIAL_CHECK_G2_DONE", "PASS" if all(r["all_ok"] for r in report.values()) else "FAIL")
