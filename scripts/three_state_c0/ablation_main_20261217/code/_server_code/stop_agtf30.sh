#!/bin/bash
# 停止AGTF30下载（captain变更：用户自行下载，runner不下载）
pkill -f 'agtf30_downloa[d].sh'
pkill -f 'wget.*AGTF30_HPTLPT'
sleep 2
ps aux | grep -E 'agtf30|wget' | grep -v grep | wc -l
# 删除未完成的大文件（保留小元数据文档供后续核验用）
if [ -f /root/agtf30/AGTF30_HPTLPT.h5 ]; then
  SZ=$(stat -c%s /root/agtf30/AGTF30_HPTLPT.h5)
  if [ "$SZ" != "12387561399" ]; then rm -f /root/agtf30/AGTF30_HPTLPT.h5; echo "removed partial h5 ($SZ bytes)"; fi
fi
ls -la /root/agtf30/
echo "DOWNLOAD_STOPPED $(date '+%F %T')"
