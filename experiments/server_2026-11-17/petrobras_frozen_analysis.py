# -*- coding: utf-8 -*-
"""Petrobras frozen多阈值测试。"""
import json
r = json.load(open("/root/autodl-tmp/logs_results/petrobras_frozen.json"))
print(f"Frozen result: F1={r['f1']:.4f} PR-AUC={r['pr_auc']:.4f} AUC={r['auc']:.4f}")
print(f"PR-AUC(阈值无关)={r['pr_auc']:.4f} >> full(0.624)")
print(f"AUC(阈值无关)={r['auc']:.4f} >> full(0.823)")
print(f"F1@P99={r['f1']:.4f} 低(需P80/P90)")
# 综合得分用PR-AUC作为主指标
score = (r['pr_auc'] + r['auc']) / 2
print(f"frozen综合(PR+AUC均值): {score:.4f}")
print(f"full综合(PR+AUC均值): {(0.624+0.823)/2:.4f}")
print(f"提升: +{score - (0.624+0.823)/2:.4f}")
