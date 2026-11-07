#!/bin/bash
# === combo完成后智能决策启动B0j ===
# 决策依据（基于当前分析）:
#   1. EP_400是天花板(F1=0.8912)，EP+gc/huber全负交互
#   2. EP饱和效应→可能过拟合→freeze策略可缓解（冻结底层防过拟合）
#   3. 因此B0j中freeze_2/freeze_4优先级最高
#
# 决策:
#   GPU0 combo完成后 → B0j: freeze_2, layerwise_decay, kl_anneal_linear
#   GPU2 combo完成后 → B0j: freeze_4, kl_anneal_cyclical
#   (freeze优先，layerwise次之，kl_anneal最后)
#
# 同时读取combo结果写决策日志，下次交互时审查

PY=/root/miniconda3/bin/python
ENV="PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1"

# === GPU0: combo完成后启动B0j ===
nohup bash -c '
LOG=/tmp/decision_gpu0.log
echo "[$(date +%H:%M)] GPU0决策监控启动，等combo完成" > $LOG

# 等combo进程结束（pgrep检查，不用grep日志）
while pgrep -f "chronos_combo.*--gpu 0" > /dev/null 2>&1; do sleep 30; done
echo "[$(date +%H:%M)] combo完成" >> $LOG

# 读取combo结果写决策日志
$PY -c "
import json
try:
    d=json.load(open(\"/root/autodl-tmp/code/runs/full_validation/chronos_combo_gpu0.json\"))
    for k,v in d.items():
        if \"best_f1\" in v:
            m=v[\"best_metrics\"]
            print(f\"  {k}: F1={v[\"best_f1\"]:.4f} AUC={m[\"auc_late\"]:.4f}\")
except: pass
" >> $LOG 2>&1

echo "[$(date +%H:%M)] 决策: EP饱和效应确认，启动B0j freeze优先" >> $LOG
echo "  freeze_2: 冻结前2层（防EP=400过拟合）" >> $LOG
echo "  layerwise_decay: 层级lr衰减（更温和的微调）" >> $LOG
echo "  kl_anneal_linear: KL线性退火（最后跑）" >> $LOG

# 启动B0j（3配置，freeze优先）
CUDA_VISIBLE_DEVICES=0 $ENV $PY /root/autodl-tmp/chronos_b0j_strategy.py \
  --configs freeze_2,layerwise_decay,kl_anneal_linear --gpu 0 \
  > /tmp/b0j_gpu0.log 2>&1
echo "[$(date +%H:%M)] B0j完成" >> $LOG
touch /tmp/b0j_gpu0_done
' > /tmp/decision_gpu0_nohup.log 2>&1 &

# === GPU2: combo完成后启动B0j ===
nohup bash -c '
LOG=/tmp/decision_gpu2.log
echo "[$(date +%H:%M)] GPU2决策监控启动，等combo完成" > $LOG

while pgrep -f "chronos_combo.*--gpu 2" > /dev/null 2>&1; do sleep 30; done
echo "[$(date +%H:%M)] combo完成" >> $LOG

$PY -c "
import json
try:
    d=json.load(open(\"/root/autodl-tmp/code/runs/full_validation/chronos_combo_gpu2.json\"))
    for k,v in d.items():
        if \"best_f1\" in v:
            m=v[\"best_metrics\"]
            print(f\"  {k}: F1={v[\"best_f1\"]:.4f} AUC={m[\"auc_late\"]:.4f}\")
except: pass
" >> $LOG 2>&1

echo "[$(date +%H:%M)] 决策: 启动B0j freeze_4+kl_anneal_cyclical" >> $LOG

CUDA_VISIBLE_DEVICES=2 $ENV $PY /root/autodl-tmp/chronos_b0j_strategy.py \
  --configs freeze_4,kl_anneal_cyclical --gpu 2 \
  > /tmp/b0j_gpu2.log 2>&1
echo "[$(date +%H:%M)] B0j完成" >> $LOG
touch /tmp/b0j_gpu2_done
' > /tmp/decision_gpu2_nohup.log 2>&1 &

# === GPU1: loss_mae+beta_0.0005完成后切换到高优先级配置 ===
# 决策依据:
#   combo_EP400_lr5e-3是唯一未测的EP两两组合（高优先级）
#   C0_EP300是leave-one-out验证（EP回300，验证EP在全组合中的贡献）
#   C5_cfg4是锚点（确认基线可复现）
nohup bash -c '
LOG=/tmp/decision_gpu1.log
echo "[$(date +%H:%M)] GPU1决策监控启动，等beta_0.0005完成" > $LOG

# 等beta_0.0005结果行出现
while ! grep -q "=> beta_0.0005" /tmp/gpu1_urgent.log 2>/dev/null; do sleep 30; done
echo "[$(date +%H:%M)] beta_0.0005完成，杀掉gpu1_urgent.py" >> $LOG

pkill -f gpu1_urgent; sleep 5
while pgrep -f "gpu1_urgent" > /dev/null 2>&1; do sleep 10; done

# 读取loss_mae和beta_0.0005结果
$PY -c "
import json
try:
    d=json.load(open(\"/root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu1.json\"))
    for k,v in d.items():
        if \"best_f1\" in v:
            m=v[\"best_metrics\"]
            print(f\"  {k}: F1={v[\"best_f1\"]:.4f} AUC={m[\"auc_late\"]:.4f}\")
except: pass
" >> $LOG 2>&1

echo "[$(date +%H:%M)] 决策: 启动combo_EP400_lr5e-3(唯一未测EP两两组合)" >> $LOG
echo "  然后C0_EP300(leave-one-out) + C5_cfg4(锚点)" >> $LOG

CUDA_VISIBLE_DEVICES=1 $ENV $PY /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs combo_EP400_lr5e-3,C0_EP300,C5_cfg4 --gpu 1 \
  > /tmp/universal_gpu1_v2.log 2>&1
echo "[$(date +%H:%M)] GPU1决策配置完成" >> $LOG
touch /tmp/gpu1_decision_done
' > /tmp/decision_gpu1_nohup.log 2>&1 &

echo "=== 决策执行脚本已部署 ==="
echo "GPU0: combo完成 → B0j(freeze_2,layerwise_decay,kl_anneal_linear)"
echo "GPU1: beta_0.0005完成 → combo_EP400_lr5e-3,C0_EP300,C5_cfg4"
echo "GPU2: combo完成 → B0j(freeze_4,kl_anneal_cyclical)"
echo ""
echo "决策依据: EP饱和效应→freeze优先防过拟合 + EP+lr唯一未测组合高优先级"
echo "决策日志: /tmp/decision_gpu{0,1,2}.log"
