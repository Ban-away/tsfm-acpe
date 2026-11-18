# -*- coding: utf-8 -*-
"""Moirai预训练模型验证。"""
import sys, io, os, json, torch, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
log("Loading Moirai...")
try:
    from uni2ts.model.moirai.module import MoiraiModule
    m = MoiraiModule.from_pretrained("/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base")
    log(f"Moirai loaded: {type(m)}")
    # 测试encode
    x = torch.randn(2, 1, 60).cuda()
    with torch.no_grad():
        out = m(x)
    if hasattr(out, "last_hidden_state"):
        D_M = out.last_hidden_state.shape[-1]
    elif isinstance(out, tuple):
        D_M = out[0].shape[-1] if hasattr(out[0], "shape") else 0
    elif hasattr(out, "shape"):
        D_M = out.shape[-1]
    else:
        D_M = 0
    log(f"Output type: {type(out)}, D_M={D_M}")
    result = {"model": "moirai", "loaded": True, "D_M": D_M}
    with open(f"{OUT}/moirai_test.json", "w") as f:
        json.dump(result, f, indent=2)
    log("Moirai OK!")
except Exception as e:
    log(f"Moirai error: {e}")
    result = {"model": "moirai", "loaded": False, "error": str(e)}
    with open(f"{OUT}/moirai_test.json", "w") as f:
        json.dump(result, f, indent=2)
log("Done.")
