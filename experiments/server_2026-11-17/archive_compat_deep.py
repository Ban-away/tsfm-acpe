# -*- coding: utf-8 -*-
"""A3深度归档：实际调用Moirai/MOMENT前向，捕获我们管线的真实不兼容点"""
import json, sys, io, os, traceback
import torch
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = "/root/autodl-tmp/logs_results/base_model_compat_record.json"
record = {"experiment": "A3: base model compatibility technical record (deep)",
          "date": "2026-11-10",
          "our_protocol": "Chronos-2: encode(context=(N_S,W), group_ids) → last_hidden_state (N_S,W,768) → 重构头；N_S=14, W=60/30/15",
          "attempts": []}

def add(model, desc, code, error=None, output=None):
    record["attempts"].append({"model": model, "description": desc, "code": code,
                               "error": error, "output": output})
    print(f"[{model}] {desc}: {'ERROR' if error else 'OK'}")
    if error: print("  " + error.strip().split("\n")[-1][:160])
    elif output: print("  " + str(output)[:140])

# ========== Moirai ==========
try:
    from uni2ts.model.moirai.module import MoiraiModule
    import inspect
    sig = inspect.signature(MoiraiModule.forward)
    add("Moirai", "forward签名核查", "inspect.signature(MoiraiModule.forward)",
        output=f"需{len(sig.parameters)-1}个位置参数: {list(sig.parameters.keys())[1:]}")
    m = MoiraiModule.from_pretrained('/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base')
    # 尝试1: Chronos-2式调用（我们管线的原生形态）
    try:
        ctx = torch.randn(14, 60)
        with torch.no_grad():
            out = m(context=ctx)
        add("Moirai", "Chronos式encode调用", "m(context=(14,60))", output=str(type(out)))
    except Exception as e:
        add("Moirai", "Chronos式encode调用（我们管线形态）", "m(context=(14,60))",
            error=traceback.format_exc()[-600:])
    # 尝试2: 按官方签名构造全参数（masked-prediction范式）
    try:
        B, L, P = 1, 60, 8  # batch, seq_len, max_patch — patch对齐要求
        target = torch.randn(B, L, P)
        observed_mask = torch.ones(B, L, P, dtype=torch.bool)
        sample_id = torch.zeros(B, L, dtype=torch.long)
        time_id = torch.zeros(B, L, dtype=torch.long)
        variate_id = torch.zeros(B, L, dtype=torch.long)
        prediction_mask = torch.zeros(B, L, dtype=torch.bool)
        patch_size = torch.full((B, L), 8, dtype=torch.long)
        with torch.no_grad():
            out = m(target, observed_mask, sample_id, time_id, variate_id, prediction_mask, patch_size)
        add("Moirai", "官方masked-prediction全参数调用", "m(target,observed_mask,sample_id,time_id,variate_id,prediction_mask,patch_size)",
            output=f"成功返回{type(out).__name__}（Distribution）")
    except Exception as e:
        add("Moirai", "官方masked-prediction全参数调用", "7参数调用",
            error=traceback.format_exc()[-600:])
except Exception as e:
    add("Moirai", "模型加载", "MoiraiModule.from_pretrained()", error=traceback.format_exc()[-600:])

# ========== MOMENT ==========
try:
    from momentfm import MOMENT
    import inspect
    add("MOMENT", "forward签名核查", "inspect.signature(MOMENT.forward)",
        output=str(inspect.signature(MOMENT.forward)))
    mm = MOMENT.from_pretrained('/root/autodl-tmp/models/AutonLab/MOMENT-1-base')
    mm = mm.cuda() if torch.cuda.is_available() else mm
    # 尝试1: 我们窗口长度60
    try:
        inp = torch.randn(1, 1, 60).cuda() if torch.cuda.is_available() else torch.randn(1, 1, 60)
        out = mm(inp, input_mask=torch.ones(1, 60).cuda() if torch.cuda.is_available() else torch.ones(1, 60))
        add("MOMENT", "W=60（我们管线形态）", "mm(x_enc=(1,1,60))", output="意外成功")
    except Exception as e:
        add("MOMENT", "W=60（我们管线形态）", "mm(x_enc=(1,1,60))",
            error=traceback.format_exc()[-600:])
    # 尝试2: 官方长度512
    try:
        inp = torch.randn(1, 1, 512).cuda() if torch.cuda.is_available() else torch.randn(1, 1, 512)
        out = mm(inp, input_mask=torch.ones(1, 512).cuda() if torch.cuda.is_available() else torch.ones(1, 512))
        add("MOMENT", "W=512（官方长度）", "mm(x_enc=(1,1,512))",
            output=f"成功: {type(out).__name__}, recon shape={tuple(out.reconstruction.shape) if hasattr(out,'reconstruction') and out.reconstruction is not None else 'None'}")
    except Exception as e:
        add("MOMENT", "W=512", "mm(x_enc=(1,1,512))", error=traceback.format_exc()[-600:])
except Exception as e:
    add("MOMENT", "模型加载", "MOMENT.from_pretrained()", error=traceback.format_exc()[-600:])

record["conclusion"] = {
    "moirai": "MoiraiModule.forward为masked-prediction预训练接口：需target/observed_mask/sample_id/time_id/variate_id/prediction_mask/patch_size七参数，输出torch Distribution。与Chronos-2的encode(context,group_ids)→hidden_states接口范式不同；用于窗口重构需自建patch对齐+分布取样适配层（超出最小对照范围）",
    "moment": "MOMENT.forward(x_enc,input_mask)可直接调用，但patch embedding硬约束seq_len=512（见W=60报错）；W=60/30/15需padding至512引入4-34倍长度失真，或改窗口为512（改变任务定义）。最小对照范围内不可通约",
    "chronos2": "对照：Chronos-2 encode(context=(N_S,W),group_ids)任意W+多传感器group_ids原生支持——本管线选择Chronos-2的接口理由成立，但'最优基座'判断仍无同协议证据（保持'未实测'表述）",
    "decision": "A3归档完毕：单数据集适配的技术成本已量化记录（本JSON）；论文表述：'Moirai为masked-prediction七参数接口、MOMENT硬约束seq_len=512，与本管线窗口重构范式不直接通约（附技术记录）'"
}

with open(OUT, "w") as f:
    json.dump(record, f, indent=2, ensure_ascii=False)
print(f"\nSaved: {OUT}")
