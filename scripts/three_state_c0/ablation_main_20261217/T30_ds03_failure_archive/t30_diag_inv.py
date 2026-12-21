# -*- coding: utf-8 -*-
import os, json, hashlib
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
DIRS = ["DS04_456_diag", "G4_repr_diag", "T19_unit_holdout/channel_recovery"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()
os.chdir(BASE)
out = open("/root/t30_diag_inv.jsonl", "w")
n = 0
for d in DIRS:
    for dp, dn, fn in os.walk(d):
        for f in sorted(fn):
            p = os.path.join(dp, f)
            out.write(json.dumps({"rel": p.replace(os.sep, "/"), "size": os.path.getsize(p), "sha256": sha(p)}) + "\n")
            n += 1
out.close()
print("INV_DONE", n)