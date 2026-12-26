#!/usr/bin/env bash
# 在服务器运行：为 /root/autodl-tmp/a4_verify_1226 生成回传核验清单 CSV。
# 用法：bash remote_manifest.sh [远端根目录] [输出CSV]
# 输出列：relpath,bytes,sha256（relpath 相对根目录，/ 分隔）。只读，不改任何原始文件。
set -euo pipefail
ROOT="${1:-/root/autodl-tmp/a4_verify_1226}"
OUT="${2:-/root/autodl-tmp/a4_verify_1226_remote_manifest.csv}"
cd "$ROOT"
echo "relpath,bytes,sha256" > "$OUT"
find . -type f -printf '%P\n' | LC_ALL=C sort | while IFS= read -r f; do
  sz=$(stat -c '%s' "$f")
  h=$(sha256sum "$f" | cut -d' ' -f1)
  printf '%s,%s,%s\n' "$f" "$sz" "$h" >> "$OUT"
done
echo "manifest: $(( $(wc -l < "$OUT") - 1 )) files -> $OUT"
