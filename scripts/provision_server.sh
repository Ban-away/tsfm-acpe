#!/usr/bin/env bash
# provision_server.sh —— AutoDL 新实例一键重建（<30min；实例随时可能释放，环境必须脚本化）
# 用法: bash scripts/provision_server.sh [gitee_repo_git_url]
set -e
REPO="${1:-git@gitee.com:wei-xiaowei_1/tsfm-acpe.git}"
PY=/root/miniconda3/bin/python
DATA=/root/autodl-tmp/pilot/data
WEIGHTS=/root/autodl-tmp/pilot/weights

echo "== 1/5 依赖 =="
$PY -m pip install -q "chronos-forecasting>=2.0" h5py pandas numpy scikit-learn scipy PyYAML tqdm pytest || \
  $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cu121

echo "== 2/5 仓库 =="
if [ ! -d /root/autodl-tmp/pilot/repo/.git ]; then
  git clone "$REPO" /root/autodl-tmp/pilot/repo
else
  cd /root/autodl-tmp/pilot/repo && git fetch --all --tags
fi
cd /root/autodl-tmp/pilot/repo && git checkout main && git pull --ff-only && $PY -m pip install -q -e . || true

echo "== 3/5 权重（Chronos-2，HF 镜像）=="
mkdir -p "$WEIGHTS"
if [ ! -d "$WEIGHTS/chronos-2" ]; then
  HF_ENDPOINT=https://hf-mirror.com $PY - <<'EOF'
from chronos import Chronos2Pipeline
p = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
print("weights OK")
EOF
fi

echo "== 4/5 数据目录 =="
mkdir -p "$DATA" /root/autodl-tmp/pilot/logs /root/autodl-tmp/pilot/repo/runs
ls -la "$DATA" || true
echo "（h5 需从本地上传：python tools/up.py 或 rclone；上传后跑 scripts/verify_data.sh）"

echo "== 5/5 自检 =="
cd /root/autodl-tmp/pilot/repo && PYTHONPATH=src $PY -m pytest tests/test_smoke.py -q
echo "PROVISION DONE"
