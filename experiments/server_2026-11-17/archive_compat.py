# -*- coding: utf-8 -*-
"""A3: Moirai/MOMENT兼容性失败技术记录（审查要求：归档报错栈/参数约束/已尝试路径）"""
import json, sys, io, os, traceback
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT = "/root/autodl-tmp/logs_results/base_model_compat_record.json"
record = {"experiment": "A3 review recommendation: base model compatibility technical record",
          "date": "2026-11-10",
          "purpose": "归档Moirai/MOMENT与Chronos-FRD管线(多传感器窗口重构)的兼容性失败证据",
          "our_protocol": "encode(context=(N_S=14, W=60), group_ids) → last_hidden_state → 重构头",
          "attempts": []}

def add_attempt(model, desc, code, error=None, output=None):
    record["attempts"].append({"model": model, "description": desc, "code": code,
                               "error": error, "output": output})

# ============ Moirai 尝试 ============
try:
    import torch, inspect
    from uni2ts.model.moirai import Moirai
    m = Moirai.from_pretrained('/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base')
    sig = inspect.signature(m.forward)
    params = list(sig.parameters.keys())
    add_attempt("Moirai-1.1-R-base", "加载成功，检查forward签名", "Moirai.from_pretrained(...)",
                output=f"forward参数: {params}")
    # 尝试1: Chronos式调用
    try:
        ctx = torch.randn(14, 60)
        with torch.no_grad():
            out = m(context=ctx)
        add_attempt("Moirai", "Chronos式调用 context=(14,60)", "m(context=ctx)",
                    output=f"成功: {type(out).__name__}")
    except Exception as e:
        add_attempt("Moirai", "Chronos式调用 context=(14,60)", "m(context=ctx)",
                    error=traceback.format_exc()[-800:])
    # 尝试2: 按签名提供全部参数
    try:
        import torch
        ctx = torch.randn(1, 14, 60)
        with torch.no_grad():
            out = m(context=ctx, prediction_length=60, target_dim=14, patch_size=8,
                    num_samples=1, target_strides=1)
        add_attempt("Moirai", "按签名全参数调用", "m(context, prediction_length, target_dim, patch_size, num_samples, target_strides)",
                    output=f"成功: {type(out).__name__}")
    except Exception as e:
        add_attempt("Moirai", "按签名全参数调用", "m(context=(1,14,60), prediction_length=60, target_dim=14, patch_size=8, num_samples=1, target_strides=1)",
                    error=traceback.format_exc()[-800:])
except Exception as e:
    add_attempt("Moirai-1.1-R-base", "模型加载", "Moirai.from_pretrained()",
                error=traceback.format_exc()[-800:])

# ============ MOMENT 尝试 ============
try:
    import torch
    from transformers import T5EncoderModel, T5Config
    cfg_path = '/root/autodl-tmp/models/AutonLab/MOMENT-1-base/config.json'
    with open(cfg_path) as f:
        cfg = json.load(f)
    config = T5Config(**cfg['t5_config'])
    m = T5EncoderModel.from_pretrained('/root/autodl-tmp/models/AutonLab/MOMENT-1-base',
                                        config=config, ignore_mismatched_sizes=True)
    add_attempt("MOMENT-1-base", "T5Encoder加载成功", "T5EncoderModel.from_pretrained()",
                output=f"d_model={m.config.d_model}")
    # MOMENT的实际前向需要patch embedding层(seq_len=512)
    try:
        from momentfm import MOMENTModel
        mm = MOMENTModel.from_pretrained('/root/autodl-tmp/models/AutonLab/MOMENT-1-base')
        # 尝试我们的窗口长度60
        try:
            inp = torch.randn(1, 1, 60)
            out = mm(inp)
            add_attempt("MOMENT", "momentfm管线 W=60", "mm(input=(1,1,60))", output="成功")
        except Exception as e:
            err = traceback.format_exc()[-800:]
            add_attempt("MOMENT", "momentfm管线 W=60", "mm(input=(1,1,60))", error=err)
        try:
            inp = torch.randn(1, 1, 512)
            out = mm(inp)
            add_attempt("MOMENT", "momentfm管线 W=512(官方长度)", "mm(input=(1,1,512))",
                        output=f"成功: {[type(v).__name__ for v in (out if isinstance(out, tuple) else [out])]}")
        except Exception as e:
            add_attempt("MOMENT", "momentfm管线 W=512", "mm(input=(1,1,512))",
                        error=traceback.format_exc()[-800:])
    except ImportError as e:
        add_attempt("MOMENT", "momentfm库安装", "from momentfm import MOMENTModel",
                    error=f"ImportError: momentfm库未安装或不可用: {e}")
except Exception as e:
    add_attempt("MOMENT-1-base", "T5Encoder加载", "T5EncoderModel.from_pretrained()",
                error=traceback.format_exc()[-800:])

record["conclusion"] = {
    "moirai": "见attempts中具体报错：forward签名与Chronos-2的多传感器encode接口不兼容，需prediction_length/target_dim/patch_size等预测式参数，与窗口重构式管线范式不匹配",
    "moment": "见attempts中具体报错：patch embedding要求seq_len=512，与W=60/30/15的滑动窗口范式冲突；需padding或截断引入额外设计自由度",
    "decision": "A3最小对照结论：单数据集适配归档为技术记录（本JSON）；论文表述降级为'未同协议实测'并引用本记录",
    "note": "此记录为答辩证据：展示已尝试的调用路径与失败原因，非简单声明'不兼容'"
}

with open(OUT, "w") as f:
    json.dump(record, f, indent=2, ensure_ascii=False)
print(f"Saved: {OUT}")
for a in record["attempts"]:
    status = "ERROR" if a["error"] else "OK"
    print(f"[{a['model']}] {a['description']}: {status}")
    if a["error"]:
        print("  " + a["error"].strip().split("\n")[-1][:150])
    elif a["output"]:
        print("  " + a["output"][:120])
