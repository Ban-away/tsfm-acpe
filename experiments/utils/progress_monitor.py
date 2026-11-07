#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""进度看板监控器：持续运行，检测配置完成，写progress_board.txt和key_findings.txt"""
import time, re, os, json, sys

LOGS = {
    "/tmp/combo_gpu0.log": "GPU0-combo",
    "/tmp/combo_gpu2.log": "GPU2-combo",
    "/tmp/gpu1_urgent.log": "GPU1-urgent",
    "/tmp/universal_gpu0.log": "GPU0-universal",
    "/tmp/universal_gpu1.log": "GPU1-universal",
    "/tmp/universal_gpu2.log": "GPU2-universal",
    "/tmp/b0j_gpu0.log": "GPU0-B0j",
    "/tmp/b0j_gpu2.log": "GPU2-B0j",
}

BOARD = "/tmp/progress_board.txt"
FINDINGS = "/tmp/key_findings.txt"
RES_DIR = "/root/autodl-tmp/code/runs/full_validation"

# 已报告的配置（避免重复）
reported = set()
# 加载已报告的
if os.path.exists(BOARD):
    with open(BOARD) as f:
        for line in f:
            m = re.search(r'\] (\S+) DONE', line)
            if m:
                reported.add(m.group(1))

# 关键节点
key_configs = {
    "C0_all_winners": "全赢家组合（C0候选）",
    "C0_EP300": "交互验证:EP回300",
    "C0_gc_default": "交互验证:gc回1.0",
    "C0_loss_mse": "交互验证:loss回mse",
    "C0_lr_default": "交互验证:lr回2e-3",
    "C5_cfg4": "锚点(cfg4基线)",
    "freeze_2": "B0j:冻结前2层",
    "freeze_4": "B0j:冻结前4层",
    "layerwise_decay": "B0j:层级lr衰减",
    "kl_anneal_linear": "B0j:KL线性退火",
    "kl_anneal_cyclical": "B0j:KL循环退火",
}

def extract_result(line):
    """从 => xxx: F1=0.89xx 行提取配置名和F1"""
    m = re.search(r'=>\s*(\S+).*F1=([\d.]+).*AUC=([\d.]+)', line)
    if m:
        return m.group(1), float(m.group(2)), float(m.group(3))
    # chronos_combo格式: => 最优: max_P93 AUC=0.9853 F1=0.8868
    m = re.search(r'=>\s*最优:.*AUC=([\d.]+).*F1=([\d.]+)', line)
    if m:
        return None, float(m.group(2)), float(m.group(1))
    return None, None, None

def get_current_config(logfile):
    """从日志最后几行提取当前正在跑的配置名"""
    try:
        with open(logfile) as f:
            lines = f.readlines()[-20:]
        for line in reversed(lines):
            m = re.search(r'=== (\S+) ===', line)
            if m:
                return m.group(1)
    except:
        pass
    return None

def write_finding(config, f1, auc):
    """写关键发现"""
    if config not in key_configs:
        return
    ts = time.strftime("%H:%M")
    with open(FINDINGS, "a") as f:
        f.write(f"[{ts}] 关键配置完成: {config} ({key_configs[config]})\n")
        f.write(f"  F1={f1:.4f} AUC={auc:.4f}\n")
        
        # 特殊分析
        if config == "C0_all_winners":
            f.write(f"\n  === C0方向分析 ===\n")
            if f1 > 0.8912:
                f.write(f"  C0_all_winners(F1={f1:.4f}) > EP_400单独(F1=0.8912)\n")
                f.write(f"  → 全赢家组合有效，C0=C0_all_winners\n")
            else:
                f.write(f"  C0_all_winners(F1={f1:.4f}) <= EP_400单独(F1=0.8912)\n")
                f.write(f"  → 确认EP饱和效应，C0=EP_400（最简最优）\n")
                f.write(f"  → 需补充不含EP的组合测试\n")
        f.write("\n")

print("进度看板监控器启动", flush=True)
while True:
    for logfile, label in LOGS.items():
        if not os.path.exists(logfile):
            continue
        try:
            with open(logfile) as f:
                content = f.read()
        except:
            continue
        
        # 检查新的完成行
        for line in content.split("\n"):
            if "=>" in line and "F1=" in line:
                config, f1, auc = extract_result(line)
                if f1 is None:
                    continue
                # 获取当前配置名
                if config is None:
                    config = get_current_config(logfile) or label
                if config not in reported:
                    reported.add(config)
                    ts = time.strftime("%H:%M")
                    entry = f"[{ts}] {config} DONE F1={f1:.4f} AUC={auc:.4f} ({label})"
                    with open(BOARD, "a") as f:
                        f.write(entry + "\n")
                    print(entry, flush=True)
                    write_finding(config, f1, auc)
        
        # 检查日志是否全部完成
        if "DONE" in content[-200:] and label + "-ALLDONE" not in reported:
            reported.add(label + "-ALLDONE")
            ts = time.strftime("%H:%M")
            entry = f"[{ts}] {label} 全部完成(日志DONE)"
            with open(BOARD, "a") as f:
                f.write(entry + "\n")
            print(entry, flush=True)
    
    time.sleep(30)
