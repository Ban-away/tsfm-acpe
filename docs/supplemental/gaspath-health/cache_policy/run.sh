#!/usr/bin/env bash
set -euo pipefail
umask 077
export HOME="$PWD" TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH
PYTHONPATH=$(printf "$PWD/reports/s%s_codex:" 44 29 28 27 26 21 24 23 22 10)
case "$1" in
    29) export CUDA_VISIBLE_DEVICES="" ;;
    440|441|270|271) export CUDA_VISIBLE_DEVICES="${1:2:1}" ;;
    *) exit 2 ;;
esac
exec ionice -c3 nice -n 12 envs/engine/bin/python -Bu reports/cache_policy/rebuild.py "$1" "$2"
