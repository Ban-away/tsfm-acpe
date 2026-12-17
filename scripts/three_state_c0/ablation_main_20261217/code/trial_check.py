# -*- coding: utf-8 -*-
"""t2 试跑预检：显存/损失/梯度/形状/保存/默认初始化/公式（任务书§3.4）。"""
import json, os, sys
import numpy as np
import torch

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch"
TAGS = sys.argv[1:] or ["g1_scale_s42", "g1_shift_s42"]
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ck = torch.load(ps["checkpoint_path"], map_location="cpu", weights_only=False)
    sd = ck["head"]
    film_w = sd["film.weight"]; film_b = sd["film.bias"]
    loss = np.array(ps["loss_curve"]); kl = np.array(ps["kl_curve"])
    arm = "scale" if "scale" in tag else ("shift" if "shift" in tag else "no")
    exp_out = 64 if arm in ("scale", "shift") else 128
    checks = {
        "film_shape_single_branch": list(film_w.shape) == [exp_out, 4],
        "film_default_init_nonzero": float(film_w.abs().sum()) > 0 and float(film_b.abs().sum()) > 0,
        "film_params_320": ps["film_param_count"] == (4 * exp_out + exp_out),
        "loss_finite": bool(np.isfinite(loss).all()),
        "loss_decreasing": float(loss[:10].mean()) > float(loss[-10:].mean()),
        "no_divergence": ps["converged"] and float(loss.max()) < 1e6,
        "kl_recorded": bool(np.isfinite(kl).all()),
        "npz_shapes": z["scores"].shape == (33692,) and z["sq_half"].shape == (33692, 14, 2)
                      and z["val_scores"].shape == (427,),
        "npz_keys": set(z.files) >= {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"},
        "ckpt_exists": os.path.getsize(ps["checkpoint_path"]) > 1e6,
        "log_exists": os.path.getsize(f"{OUT}/logs/{tag}.log") > 0,
        "config_saved": cfg["film_mode"] == (arm if arm != "no" else "full") and cfg["head_clip"] is False
                        and cfg["EP"] == 300 and cfg["BS"] == 64 and cfg["args"]["seed"] == int(tag.split("_s")[-1])
                        and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427,
        "threshold_recorded": ps["threshold_p99_value"] > 0,
        "train_seconds_reasonable": 300 < ps["train_seconds"] < 5400,
        "primary_metric_present": "paper5_full" in ps["primary_metrics"],
    }
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "train_seconds": ps["train_seconds"],
                   "loss_first10_mean": float(loss[:10].mean()), "loss_last10_mean": float(loss[-10:].mean()),
                   "final_loss": ps["final_loss"], "paper5_full": ps["primary_metrics"]["paper5_full"],
                   "auc_late": ps["primary_metrics"]["auc_late"],
                   "thr_p99": ps["threshold_p99_value"],
                   "film_response": ps["film_response_val"], "posterior": ps["posterior_val"],
                   "gpu": cfg["gpu"], "commit": cfg["commit"]}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL", json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check.json", "w"), ensure_ascii=False, indent=1)
print("TRIAL_CHECK_DONE", "PASS" if all(r["all_ok"] for r in report.values()) else "FAIL")
