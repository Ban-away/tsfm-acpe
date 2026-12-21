#!/bin/bash
cd /root/autodl-tmp/code || exit 1
git add scripts/three_state_c0/setup_round2.py scripts/three_state_c0/t21_round2_launcher.sh runs/ablation_main_20261217/T21_noncross_round2/CODEX_RELEASED runs/ablation_main_20261217/T21_noncross_round2/first42_expected.json runs/ablation_main_20261217/T21_noncross_round2/first42_expected.round2.json runs/ablation_main_20261217/T21_noncross_round1/summary/ds02_full_config_revision.json
git commit -m 'Codex14:22限范围放行T21 round2: p0_ncm SHA8835088+HEAD ea964b3核验匹配;隔离目录T21_noncross_round2+CODEX_RELEASED限task=t21_noncross/DS04,DS07/full,no/123,456,789,2024/version+SHA+禁42;16项清单冻结;DS04 full/no GPU0/1先行(s123起)DS07待HPTLPT自然结束GPU2/3接;DS02 full config修订记录(原hash d86da44/现035a73c仅test_windows字段差异,保留原始禁覆写历史)'
git rev-parse HEAD
