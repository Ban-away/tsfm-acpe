#!/usr/bin/env bash
# verify0_ck_e5_extract.sh
# 目的：从 17.4G 顺序归档 pt_checkpoints_2026-11-17.tar.gz 中单次遍历抽取
#       E5 / E5b 各臂各 seed 的 *_ck.pt（零 GPU，纯磁盘 IO），供 verify0_e5_arms_sd.py 复算逐窗分数。
# 背景：ck 已 --remove-files 打包，散文件不存在；全量回传受 AutoDL 按 IP 限速（<0.3 MB/s）不可行。
# 判据：DST 下出现 e5_*_ck.pt，且每个文件大小 >100MB 视为完整。
set -u
ARC=/root/autodl-tmp/pt_checkpoints_2026-11-17.tar.gz
DST=/root/autodl-tmp/ck_e5
LOG=/root/autodl-tmp/logs_results/verify0_ck_e5_extract.log

mkdir -p "$DST"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] START" >> "$LOG"

avail=$(df -Pk /root/autodl-tmp | awk 'NR==2{print int($4/1048576)}')
echo "[$(date '+%H:%M:%S')] disk avail=${avail}G" >> "$LOG"
if [ "${avail:-0}" -lt 8 ]; then
  echo "ABORT: disk avail < 8G, refuse to extract" >> "$LOG"
  echo "ALLDONE" >> "$LOG"
  exit 2
fi

cd /root/autodl-tmp || exit 3
# 单次遍历：gzip 不可 seek，多个 --wildcards 会重复解压，故只用一个宽匹配
tar -xzf "$ARC" --wildcards --no-same-owner -C "$DST" '*e5_*_ck.pt' 2>>"$LOG"
rc=$?
echo "[$(date '+%H:%M:%S')] tar rc=$rc" >> "$LOG"

echo "--- extracted ---" >> "$LOG"
find "$DST" -name '*_ck.pt' -size +100M -printf '%s\t%p\n' 2>/dev/null | sort -k2 >> "$LOG"
echo "--- undersized (suspect truncated) ---" >> "$LOG"
find "$DST" -name '*_ck.pt' -size -100M -printf '%s\t%p\n' 2>/dev/null | sort -k2 >> "$LOG"
echo "[$(date '+%H:%M:%S')] disk avail after=$(df -Pk /root/autodl-tmp | awk 'NR==2{print int($4/1048576)}')G" >> "$LOG"
echo "ALLDONE" >> "$LOG"
