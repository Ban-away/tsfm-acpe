# -*- coding: utf-8 -*-
"""只跑DS01新配置。"""
import sys, os, json
sys.path.insert(0, "/root/autodl-tmp/code/src")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 导入cross_dataset_new.py的函数定义部分
with open("/root/autodl-tmp/cross_dataset_new.py") as f:
    code = f.read()
# 只执行到Main之前（函数定义）
exec(code.split("# === Main")[0])
# 修复DS01路径
import types

log("--- N-CMAPSS DS01 (新配置 W=60, EP=300) ---")
ds01 = load_ncmapss_ds01()
if ds01 is None:
    log("  数据未找到")
else:
    nt, td, mx, sx, mw, sw, n_ch, n_w = ds01
    log(f"  训练窗:{len(nt)} 通道:{n_ch} 工况:{n_w}")
    r = train_and_eval(nt, lambda m, thr, uf: eval_ncmapss_ds01(m, thr, uf, td, mx, sx, mw, sw),
                       n_ch, n_w, use_film=True, name="DS01")
    log(f"  AUC(late)={r['auc_late']:.4f} AUC(full)={r['auc_full']:.4f} F1={r['f1']:.4f}")
    log(f"  误报率={r['fpr']:.4f} 漏报率={r['fnr']:.4f} 准确率={r['acc']:.4f}")
    with open(f"{RES}/ds01_new_config.json", "w") as f:
        json.dump(r, f, indent=2, default=str)
    log(f"  旧结果: AUC=0.934 (W=90/EP=50)")
    log(f"  新结果: AUC={r['auc_late']:.4f} (W=60/EP=300)")
log("DONE")
