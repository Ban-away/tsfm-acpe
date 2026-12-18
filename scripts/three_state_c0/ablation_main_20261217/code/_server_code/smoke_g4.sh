#!/bin/bash
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
export PYTHONPATH=/root/autodl-tmp/code/src
$PY $NCM --exp finetune --mod-position repr-film --head-clip >/tmp/g4e1.txt 2>&1
echo "repr+headclip_exit=$? (expect 2)"; tail -1 /tmp/g4e1.txt
$PY $NCM --exp finetune --mod-position input-concat --concat >/tmp/g4e2.txt 2>&1
echo "concat+headconcat_exit=$? (expect 2)"; tail -1 /tmp/g4e2.txt
$PY $NCM --exp finetune --mod-position output-residual --input-norm perwindow >/tmp/g4e3.txt 2>&1
echo "resid+perwindow_exit=$? (expect 2)"; tail -1 /tmp/g4e3.txt
$PY $NCM --exp finetune --mod-position repr-film --no-film >/tmp/g4e4.txt 2>&1
echo "repr+nofilm_exit=$? (expect 2)"; tail -1 /tmp/g4e4.txt
echo SMOKE_G4_DONE
