# -*- coding: utf-8 -*-
import json
s = json.load(open("/root/autodl-tmp/logs_results/g6_condition_audit/g6_splits.json"))
for g in ["INTERP", "EXTRAP"]:
    pu = s["groups"][g]["per_unit"]
    print(g, "train_sum", sum(v["n_train"] for v in pu.values()),
          "val_sum", sum(v["n_val"] for v in pu.values()),
          "remaining", s["groups"][g]["train_remaining"],
          "removed", s["groups"][g]["train_removed"])
print("sha256", s["sha256"][:16])
