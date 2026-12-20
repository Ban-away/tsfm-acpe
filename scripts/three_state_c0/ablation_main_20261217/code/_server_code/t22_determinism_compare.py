# -*- coding: utf-8 -*-
import numpy as np, json, os
B = "/root/autodl-tmp/code/runs/ablation_main_20261217"
a = np.load(f"{B}/T22_verify_rng/raw_scores/t22_s42_DS02.npz")["scores"]
p2 = f"{B}/T22_verify_rng2/raw_scores/t22_s42_DS02.npz"
if not os.path.exists(p2):
    print("verify2 not done yet"); raise SystemExit(0)
b = np.load(p2)["scores"]
bitwise = bool(np.array_equal(a, b))
print("cross_run_bitwise_identical:", bitwise, "max_abs_diff:", float(np.max(np.abs(a - b))))
d = json.load(open(f"{B}/T22_verify_rng2/per_seed/t22_s42_DS02.json"))
print("verify2 reproduction_status:", d["reproduction_status"],
      "fixed_rng_determinism_bitwise:", d["self_check"]["fixed_rng_determinism_bitwise"],
      "scoring_pass:", d["scoring_pass"], "cal_hs_all_healthy:", d["cal_hs_all_healthy"])
print("CONCLUSION:", "sampling_only_verified (同种子全量重评+跨运行逐位一致,vs P1-A差异仅采样RNG)"
      if bitwise and d["self_check"]["fixed_rng_determinism_bitwise"] else "needs_investigation")
