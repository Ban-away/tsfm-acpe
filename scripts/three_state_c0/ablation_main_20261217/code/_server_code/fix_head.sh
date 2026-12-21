#!/bin/bash
cd /root/autodl-tmp/code || exit 1
echo "--- before HEAD ---"; git rev-parse HEAD
git reset --soft ea964b3279a29aad41cdd202c6c7cabb28e8d5c0
echo "--- after HEAD ---"; git rev-parse HEAD
echo "--- p0_ncm SHA ---"; /root/miniconda3/bin/python -c "import hashlib;print(hashlib.sha256(open('scripts/three_state_c0/p0_ncm.py','rb').read()).hexdigest())"
echo "--- round2 files present ---"
R2=runs/ablation_main_20261217/T21_noncross_round2
ls $R2/CODEX_RELEASED $R2/first42_expected.json 2>/dev/null
echo "--- DS04 s123 procs (untouched) ---"; ps aux | grep t21_noncross_runner | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "--- git status short ---"; git status --short | head -20
echo HEAD_FIX_DONE
