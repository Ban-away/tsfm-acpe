#!/bin/bash
# T21 round2限范围放行排程（Codex14:22,16项DS04/DS07×full/no×123/456/789/2024,禁42）。
# DS04 full/no配对GPU0/1先行(8项);DS07待T19 HPTLPT自然结束GPU2/3空闲接(8项)。
# 去重锁+非零失败保留+不自动重训。版本固定ea964b3+p0_ncm SHA8835088(已核)。
S=/root/autodl-tmp/code/scripts/three_state_c0
R2=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round2
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
# 启动前再核p0_ncm SHA
SHA=$($PY -c "import hashlib;print(hashlib.sha256(open('$S/p0_ncm.py','rb').read()).hexdigest())")
if [ "$SHA" != "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23" ]; then
  echo "P0_NCM_SHA_MISMATCH $SHA ABORT" >> "$R2/logs/schedule.log"; exit 1
fi
echo "SHA verified $SHA $(date '+%F %T')" >> "$R2/logs/schedule.log"
run_chain () {
  local gpu=$1 ds=$2 arm=$3
  for seed in 123 456 789 2024; do
    $PY "$S/t21_noncross_runner.py" --dataset "$ds" --arm "$arm" --gpu "$gpu" --seed "$seed" --out-dir "$R2" > "$R2/logs/gpu${gpu}_${ds}_${arm}_s${seed}.log" 2>&1
    echo "[gpu$gpu $ds $arm s$seed] exit=$? $(date '+%F %T')" >> "$R2/logs/schedule.log"
  done
}
# DS04 GPU0/1配对先行
nohup bash -c "$(declare -f run_chain); S=$S; R2=$R2; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 0 DS04 full" >/dev/null 2>&1 &
echo "ds04_full_gpu0_pid=$!"
nohup bash -c "$(declare -f run_chain); S=$S; R2=$R2; PY=$PY; export PYTHONPATH=/root/autodl-tmp/code/src; run_chain 1 DS04 no" >/dev/null 2>&1 &
echo "ds04_no_gpu1_pid=$!"
# DS07等待GPU2/3空闲（T19 HPTLPT自然结束）
nohup bash -c '
S='"$S"'; R2='"$R2"'; PY='"$PY"'; export PYTHONPATH=/root/autodl-tmp/code/src
'"$(declare -f run_chain)"'
while true; do
  M2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2)
  M3=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3)
  if [ "$M2" -lt 500 ] && [ "$M3" -lt 500 ]; then
    if mkdir "$R2/.ds07_launch_lock" 2>/dev/null; then
      echo "DS07 launch GPU2/3 free $(date)" >> "$R2/logs/schedule.log"
      run_chain 2 DS07 full & run_chain 3 DS07 no & wait
      break
    fi
  fi
  sleep 120
done' >/dev/null 2>&1 &
echo "ds07_waiter_pid=$!"
sleep 30
echo "--- procs ---"; ps aux | grep t21_noncross_runner | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- schedule log ---"; tail -4 "$R2/logs/schedule.log"
echo ROUND2_LAUNCHED
