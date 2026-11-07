# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
pipe = Chronos2Pipeline.from_pretrained("/root/autodl-tmp/models/amazon/chronos-2", device_map="cuda")
# 探测 hidden dim
ctx = torch.randn(14, 90).cuda().float()
gid = torch.zeros(14, dtype=torch.long).cuda()
with torch.no_grad():
    enc = pipe.model.encode(context=ctx, group_ids=gid)
h = enc[0].last_hidden_state
print("hidden shape:", h.shape)
print("d_model:", h.shape[-1])
# InstanceNorm 位置
for name, mod in pipe.model.named_modules():
    if isinstance(mod, InstanceNorm):
        print("InstanceNorm at:", name)
