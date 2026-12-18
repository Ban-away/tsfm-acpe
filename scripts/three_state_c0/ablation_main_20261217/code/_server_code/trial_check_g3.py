# -*- coding: utf-8 -*-
"""t4 G3 试跑预检：逐窗标准化+IdentityNorm/主协议一致/保存/形状（任务书§5）。"""
import json, os, sys
import numpy as np
import torch

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity"
TAGS = sys.argv[1:]
assert TAGS, "need tags"
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ck = torch.load(ps["checkpoint_path"], map_location="cpu", weights_only=False)
    loss = np.array(ps["loss_curve"]); kl = np.array(ps["kl_curve"])
    checks = {
        "input_norm_perwindow": cfg["input_norm"] == "perwindow" and "逐窗" in cfg.get("norm_note", ""),
        "identity_norm_internal": cfg["vae_mode"] == "legacy" and cfg["film_mode"] == "full",
        "head_clip_false": cfg["head_clip"] is False,
        "film_full_640": ps["film_param_count"] == 640,
        "main_protocol": cfg["EP"] == 300 and cfg["BS"] == 64 and cfg["args"]["seed"] == int(tag.split("_s")[-1])
                         and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
                         and cfg["LR_ENC"] == 0.001 and cfg["LR_HEAD"] == 0.005
                         and cfg["BETA"] == 0.001 and cfg["WD"] == 0.001 and cfg["GRAD_CLIP"] == 1.0
                         and cfg["KL_WEIGHT"] == 0.001,
        "loss_finite_decreasing": bool(np.isfinite(loss).all()) and float(loss[:10].mean()) > float(loss[-10:].mean()),
        "no_divergence": ps["converged"] and float(loss.max()) < 1e6,
        "kl_curve_finite": bool(np.isfinite(kl).all()),
        "npz_shapes_keys": z["scores"].shape == (33692,) and z["sq_half"].shape == (33692, 14, 2)
                           and z["val_scores"].shape == (427,)
                           and set(z.files) >= {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"},
        "ckpt_log_exist": os.path.getsize(ps["checkpoint_path"]) > 1e6 and os.path.getsize(f"{OUT}/logs/{tag}.log") > 0,
        "threshold_recorded": ps["threshold_p99_value"] > 0,
        "train_seconds_reasonable": 300 < ps["train_seconds"] < 5400,
        "primary_metric_present": "paper5_full" in ps["primary_metrics"],
    }
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "train_seconds": ps["train_seconds"], "final_loss": ps["final_loss"],
                   "paper5_full": ps["primary_metrics"]["paper5_full"],
                   "auc_late": ps["primary_metrics"]["auc_late"],
                   "thr_p99": ps["threshold_p99_value"],
                   "posterior": ps["posterior_val"], "gpu": cfg["gpu"], "commit": cfg["commit"]}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL",
          json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check_g3.json", "w"), ensure_ascii=False, indent=1)
print("TRIAL_CHECK_G3_DONE", "PASS" if all(r["all_ok"] for r in report.values()) else "FAIL")
