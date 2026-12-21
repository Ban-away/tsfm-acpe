#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 磁盘字节 ==="; /root/miniconda3/bin/python -c "import os;st=os.statvfs('/root/autodl-tmp');fb=st.f_bavail*st.f_frsize;print(f'free={fb}B={fb/1024**3:.2f}GiB 阈值8G={8*1024**3}B')"
echo "=== unified log尾 ==="; tail -5 "$B/unified_scheduler.log"
echo "=== 在训t19_runner/p0_ncm ==="; ps aux | grep -E 't19_runner.py|p0_ncm.py' | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}'
echo "=== 调度器存活 ==="; ps aux | grep t21_unified_scheduler.py | grep -v grep | grep -v _fix | awk '{print $2}'
echo "=== 归档进程 ==="; ps aux | grep -iE 'archive|归档' | grep -v grep | awk '{print $2, $11, $12, $13}' | head -5
echo "=== round3 ckpt占用(可释放已校验) ==="; du -sh "$B/T21_noncross_round3_DS02/checkpoints" 2>/dev/null
echo DIAG_GPU1_DISK_DONE
