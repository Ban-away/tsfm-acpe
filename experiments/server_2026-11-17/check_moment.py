# -*- coding: utf-8 -*-
import sys, io, torch, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from momentfm import MOMENTPipeline
p = MOMENTPipeline.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", device_map="cuda")
# 检查forward签名
import inspect
sig = inspect.signature(p.forward)
print(f"forward signature: {sig}")
# 尝试调用
x = torch.randn(2, 1, 512).cuda()
try:
    out = p(x)
    print(f"Output type: {type(out)}")
except Exception as e1:
    print(f"p(x) error: {e1}")
    try:
        out = p(input_mask=x)
        print(f"input_mask works: {type(out)}")
    except Exception as e2:
        print(f"input_mask error: {e2}")
        try:
            # MOMENT可能需要input_mask
            mask = torch.ones(2, 512).cuda()
            out = p(x, input_mask=mask)
            print(f"with mask works: {type(out)}")
        except Exception as e3:
            print(f"with mask error: {e3}")
            # 检查model属性
            if hasattr(p, "model"):
                print(f"p.model type: {type(p.model)}")
                sig2 = inspect.signature(p.model.forward)
                print(f"model.forward signature: {sig2}")
