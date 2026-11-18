# -*- coding: utf-8 -*-
import sys, io, json, os, glob
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

# 1. E3完整JSON
log("=== E3完整JSON ===")
e3_files = glob.glob("/root/autodl-tmp/logs_results/E3_*/e3_*_seed42.json")
for jf in sorted(e3_files):
    with open(jf) as f: r = json.load(f)
    arm = r.get("arm", jf.split("/")[-1])
    log(f"\n{arm}:")
    log(f"  Keys: {list(r.keys())}")
    def find_metrics(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                find_metrics(v, prefix+k+".")
            elif isinstance(v, (int, float)) and v > 0:
                if any(x in k.lower() for x in ["f1","score","auc","pr","precision","recall"]):
                    log(f"  {prefix}{k}: {v}")
    find_metrics(r)

# 2. Moirai模块
log("\n=== Moirai模块 ===")
import subprocess
result = subprocess.run(["grep", "-n", "class.*Moirai", "/root/miniconda3/lib/python3.12/site-packages/uni2ts/model/moirai/module.py"], capture_output=True, text=True)
log(result.stdout[:300] if result.stdout else "no class found")
try:
    from uni2ts.model.moirai.module import Moirai
    log(f"Moirai class: {type(Moirai)}")
except Exception as e:
    log(f"Moirai import error: {e}")

# 3. MOMENT forward
log("\n=== MOMENT forward ===")
try:
    from momentfm import MOMENTPipeline
    import torch
    p = MOMENTPipeline.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", device_map="cuda")
    x = torch.randn(2, 1, 512).cuda()
    out = p(x)
    if hasattr(out, "keys"):
        log(f"Output keys: {out.keys()}")
        if "last_hidden_state" in out:
            log(f"  last_hidden_state shape: {out['last_hidden_state'].shape}")
    elif isinstance(out, tuple):
        log(f"Tuple len={len(out)}, [0]={out[0].shape if hasattr(out[0], 'shape') else type(out[0])}")
    else:
        log(f"Output shape: {out.shape if hasattr(out, 'shape') else type(out)}")
except Exception as e:
    log(f"MOMENT error: {e}")

log("\nDONE")
