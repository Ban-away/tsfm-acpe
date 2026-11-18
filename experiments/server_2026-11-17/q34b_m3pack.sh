#!/bin/bash
# q34b 最终打包（替代 q34：等待目标由 q33 改为 q35，确保 m3 三臂结果一并入包）
#  A) 打包非 pt 产物（json/log/npz，约 12MB）
#  B) 打包 .pt 检查点 → 条目数校验 == 实际文件数 → 通过后才删散文件
cd /root/autodl-tmp || exit 1
L=final_pack.progress
echo "[$(date +%H:%M:%S)] q34b armed, waiting q35" > $L

while ! grep -q 'q35 ALL DONE' logs_results/q35.progress 2>/dev/null; do
  if grep -q 'SMOKE FAILED' logs_results/q35.progress 2>/dev/null; then
    echo "[$(date +%H:%M:%S)] q35 smoke failed, pack anyway" >> $L
    break
  fi
  sleep 120
done
echo "[$(date +%H:%M:%S)] q35 done" >> $L
sleep 30

for i in $(seq 1 30); do
  if ! pgrep -f 'python (c12_shortcut|e5_arms|e5_m3_arms|fdi_armed|fd00x_armed)' >/dev/null 2>&1; then
    echo "[$(date +%H:%M:%S)] no training process, proceed" >> $L
    break
  fi
  sleep 60
done

find logs_results -name '*.pt' | sort > /tmp/pt_list.txt
ptn=$(wc -l < /tmp/pt_list.txt)
ptgb=$(du -cBG $(cat /tmp/pt_list.txt) 2>/dev/null | tail -1 | awk '{print $1}' | tr -d 'G')
freeg=$(df -BG . | tail -1 | awk '{print $4}' | tr -d 'G')
njson=$(find logs_results -name '*.json' | wc -l)
nlog=$(find logs_results -name '*.log' | wc -l)
nall=$(find logs_results -type f -not -name '*.pt' | wc -l)
echo "[$(date +%H:%M:%S)] pt_files=$ptn pt_gb=$ptgb free_gb=$freeg nonpt=$nall json=$njson log=$nlog" >> $L

nice -n 19 tar czf logs_results_archive_final.tar.gz --exclude='*.pt' logs_results 2>pack_err_final.txt
echo "[$(date +%H:%M:%S)] nonpt pack exit=$?" >> $L
echo "size=$(stat -c %s logs_results_archive_final.tar.gz)" >> $L
md5sum logs_results_archive_final.tar.gz >> $L
echo "json=$njson log=$nlog all=$nall" >> $L

if [ "$ptn" -gt 0 ]; then
  if [ $((freeg - ptgb)) -gt 4 ]; then
    MODE=normal
    nice -n 19 tar czf pt_checkpoints_2026-11-17.tar.gz -T /tmp/pt_list.txt 2>pt_err.txt
  else
    MODE=remove-files
    nice -n 19 tar czf pt_checkpoints_2026-11-17.tar.gz --remove-files -T /tmp/pt_list.txt 2>pt_err.txt
  fi
  rc=$?
  echo "[$(date +%H:%M:%S)] pt pack mode=$MODE exit=$rc" >> $L
  if [ $rc -eq 0 ] && [ -s pt_checkpoints_2026-11-17.tar.gz ]; then
    inn=$(tar tzf pt_checkpoints_2026-11-17.tar.gz 2>/dev/null | grep -c '\.pt$')
    echo "[$(date +%H:%M:%S)] pt verify in_archive=$inn expect=$ptn" >> $L
    if [ "$inn" -eq "$ptn" ]; then
      if [ "$MODE" = "normal" ]; then
        find logs_results -name '*.pt' -delete
        echo "[$(date +%H:%M:%S)] loose .pt deleted" >> $L
      fi
      echo "pt_size=$(stat -c %s pt_checkpoints_2026-11-17.tar.gz)" >> $L
      md5sum pt_checkpoints_2026-11-17.tar.gz >> $L
    else
      echo "[$(date +%H:%M:%S)] PT VERIFY FAILED, keep loose files" >> $L
    fi
  else
    echo "[$(date +%H:%M:%S)] PT PACK FAILED, keep loose files" >> $L
    tail -5 pt_err.txt >> $L
  fi
fi

df -h /root/autodl-tmp | tail -1 >> $L
echo "[$(date +%H:%M:%S)] FINAL PACK DONE" >> $L
