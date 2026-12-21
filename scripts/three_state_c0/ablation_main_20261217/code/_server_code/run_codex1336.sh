#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_noncross_runner.py" "$S/p1a_cnnae.py" "$S/verify_noncross.py" "$S/prefreeze_noncross_manifest.py" "$S/t21_noncross_scheduler.py" "$S/verify_noncross_selftest.py" && echo COMPILE_OK
$PY "$S/prefreeze_noncross_manifest.py"
$PY "$S/verify_noncross_selftest.py"
