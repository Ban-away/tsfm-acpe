#!/bin/bash
# q26（单卡串行）：补跑 15:27 ENOSPC 丢失的 D-shuf 6 run + E5 m2fix s456
# 背景：15:27 磁盘写满（No space left on device），q25 的 fd002_Dshuf s456/s789、
#       fd004_Dshuf 全 4 种子、e5_m2fix_s456 的 json 均未落盘；容器 15:51 重启后
#       释放出 11G。本队列用磁盘守卫（<5G 跳过）防止再次中断。
# 说明：fd00x_shuf.py 不写 ck.pt（几乎零磁盘增量），e5 写 ~490MB。
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q26.progress
echo "[$(date +%H:%M:%S)] q26 start (single-GPU serial, resume ENOSPC losses)" >> $LOG

avail() { df -BG /root/autodl-tmp | awk 'NR==2{print $4}' | tr -dc '0-9'; }

run() {
  tag=$1; shift
  A=$(avail)
  if [ "$A" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] SKIP $tag (disk ${A}G < 5G)" >> $LOG
    return 1
  fi
  L=logs_results/${tag}.log
  CUDA_VISIBLE_DEVICES=0 $P "$@" >> $L 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] DONE $tag (exit $rc) disk=$(avail)G" >> $LOG
  return $rc
}

for s in 456 789; do
  run fd00xarmed_fd002_Dshuf_s${s} fd00x_shuf.py --dataset fd002 --arm Dshuf --seed ${s}
done
for s in 42 123 456 789; do
  run fd00xarmed_fd004_Dshuf_s${s} fd00x_shuf.py --dataset fd004 --arm Dshuf --seed ${s}
done
echo "[$(date +%H:%M:%S)] q26 dshuf block done" >> $LOG

A=$(avail)
if [ "$A" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] SKIP e5_m2fix_s456 (disk ${A}G)" >> $LOG
else
  L=logs_results/e5_m2fix_s456.log
  CUDA_VISIBLE_DEVICES=0 $P e5_arms.py --arm m2 --ep 40 --bs 16 --acc 2 --per-epoch 2048 --seed 456 \
      --out /root/autodl-tmp/logs_results/e5_m2fix_seed456.json > $L 2>&1
  echo "[$(date +%H:%M:%S)] DONE e5_m2fix_s456 (exit $?) disk=$(avail)G" >> $LOG
fi
echo "[$(date +%H:%M:%S)] q26 ALL DONE" >> $LOG
