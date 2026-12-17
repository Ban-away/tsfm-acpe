#!/bin/bash
# t1: argparse smoke tests for new arms (no GPU work).
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
export PYTHONPATH=/root/autodl-tmp/code/src
$PY $NCM --help > /tmp/ncm_help.txt 2>&1
echo "help_exit=$?"
grep -E 'film-mode|vae-mode|input-norm|out-dir|save-ckpt' /tmp/ncm_help.txt | head -8
$PY $NCM --exp finetune --no-film --film-mode scale > /tmp/ncm_e1.txt 2>&1
echo "no_film+scale_exit=$? (expect 2)"; tail -1 /tmp/ncm_e1.txt
$PY $NCM --exp finetune --no-vae --vae-mode deterministic > /tmp/ncm_e2.txt 2>&1
echo "no_vae+det_exit=$? (expect 2)"; tail -1 /tmp/ncm_e2.txt
$PY $NCM --exp finetune --vae-mode deterministic --head-clip > /tmp/ncm_e3.txt 2>&1
echo "det+headclip_exit=$? (expect 2)"; tail -1 /tmp/ncm_e3.txt
$PY $NCM --exp finetune --vae-mode sample_nokl --head-clip > /tmp/ncm_e4.txt 2>&1
echo "sampnokl+headclip_exit=$? (expect 2)"; tail -1 /tmp/ncm_e4.txt
echo SMOKE_DONE
