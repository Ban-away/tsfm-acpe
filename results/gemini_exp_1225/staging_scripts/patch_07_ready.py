from pathlib import Path
p = Path('/root/autodl-tmp/gemini_exp_1225/code/scripts/07_run_e5_tsfm_zoo_and_fewshot.py')
src = p.read_text()
old = "                if bk not in ready_bks:"
new = "                if status.get(bk, {}).get('status') != 'READY':"
assert old in src, 'pattern not found'
src = src.replace(old, new)
Path(str(p) + '.bak_e5b_fix').write_text(p.read_text())
p.write_text(src)
print('07 patched: ready_bks skip -> direct probe status check (random_flowstate/random_tirex2 now run)')
