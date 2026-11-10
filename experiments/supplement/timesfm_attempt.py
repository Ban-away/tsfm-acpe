import json, traceback, sys, io, inspect
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
rec = {"experiment": "A3: timesfm forward attempt record (v3 API)"}
try:
    from timesfm import TimesFM_2p5_200M_torch
    rec["import"] = "OK: from timesfm import TimesFM_2p5_200M_torch"
    rec["methods"] = [m for m in dir(TimesFM_2p5_200M_torch) if not m.startswith("_")][:12]
    try:
        tfm = TimesFM_2p5_200M_torch.from_pretrained("/root/autodl-tmp/models/google/timesfm-2.5-200m")
        rec["load"] = "OK"
        import torch
        try:
            out = tfm.forecast(torch.randn(2, 60))
            rec["forecast_call"] = f"OK: {type(out)}"
        except Exception as e:
            rec["forecast_error"] = traceback.format_exc()[-500:]
            try:
                sig = inspect.signature(TimesFM_2p5_200M_torch.forecast)
                rec["forecast_sig"] = str(sig)[:300]
            except Exception:
                pass
    except Exception as e:
        rec["load_error"] = traceback.format_exc()[-500:]
except Exception as e:
    rec["import_error"] = traceback.format_exc()[-400:]
json.dump(rec, open("/root/autodl-tmp/logs_results/timesfm_attempt.json","w"), indent=2, ensure_ascii=False)
print(json.dumps(rec, indent=1, ensure_ascii=False)[:700])
