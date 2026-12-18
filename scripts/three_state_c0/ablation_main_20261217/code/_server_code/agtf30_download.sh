#!/bin/bash
# t19准备（captain批准提前下载，不占GPU）：AGTF30_HPTLPT.h5 下载+校验+结构检查
# 目标盘：系统盘/root/agtf30（数据盘仅4.8G不足；系统盘27G充足；后续空间释放后可迁移）
D=/root/agtf30
mkdir -p "$D"; cd "$D" || exit 1
B=https://zenodo.org/api/records/24294565/files
LOG=$D/download.log
echo "=== start $(date '+%F %T') ===" >> "$LOG"
for f in README.md MANIFEST_v1.1.json SHA256SUMS_v1.1.txt NOTICE_v1.1.txt LICENSE.txt agtf30_v1.1_index.zip agtf30_v1.1_provenance.zip; do
  if [ ! -s "$f" ]; then
    wget -q --tries=3 --timeout=60 "$B/$f/content" -O "$f" && echo "small ok: $f" >> "$LOG" || echo "small FAIL: $f" >> "$LOG"
  fi
done
if [ ! -s AGTF30_HPTLPT.h5 ] || [ "$(stat -c%s AGTF30_HPTLPT.h5 2>/dev/null)" != "12387561399" ]; then
  echo "big download start $(date '+%F %T')" >> "$LOG"
  wget -c --tries=5 --timeout=120 --progress=dot:giga "$B/AGTF30_HPTLPT.h5/content" -O AGTF30_HPTLPT.h5 >> "$LOG" 2>&1
  echo "big download exit=$? $(date '+%F %T')" >> "$LOG"
fi
SZ=$(stat -c%s AGTF30_HPTLPT.h5 2>/dev/null)
echo "size=$SZ expect=12387561399" >> "$LOG"
if [ "$SZ" = "12387561399" ]; then
  MD5=$(md5sum AGTF30_HPTLPT.h5 | awk '{print $1}')
  echo "md5=$MD5 expect=35f1e7f980afe50eb238fbadae474f3a" >> "$LOG"
  if [ "$MD5" = "35f1e7f980afe50eb238fbadae474f3a" ]; then
    echo "MD5_PASS" >> "$LOG"
    /root/miniconda3/bin/python - >> "$LOG" 2>&1 <<'EOF'
import h5py, json
f = h5py.File("/root/agtf30/AGTF30_HPTLPT.h5", "r")
info = {}
def walk(name, obj):
    if isinstance(obj, h5py.Dataset):
        info[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
f.visititems(walk)
print("H5_KEYS", json.dumps(info)[:3000])
for k in ["W_var", "A_dev", "X_s_dev"]:
    if k in f:
        try: print(k, "attrs/sample:", dict(f[k].attrs), f[k][:2] if f[k].shape[0]>1 else f[k][:])
        except Exception as e: print(k, "read_err", e)
print("H5_INSPECT_DONE")
EOF
  else
    echo "MD5_FAIL" >> "$LOG"
  fi
else
  echo "SIZE_FAIL (wget -c 可续传，重跑本脚本)" >> "$LOG"
fi
echo "=== end $(date '+%F %T') ===" >> "$LOG"
