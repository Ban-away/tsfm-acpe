import os, subprocess, datetime
os.chdir('/root/autodl-tmp/multichannel_1224')
# verify SHA256 of weights+residuals (skip huge caches for speed; they are hashed in SHA256SUMS)
lines=[l for l in open('SHA256SUMS.txt').read().splitlines() if l.endswith('.npy') or l.endswith('.pt')]
open('_verify_subset.txt','w').write('\n'.join(lines)+'\n')
r=subprocess.run(['sha256sum','-c','_verify_subset.txt'],capture_output=True,text=True)
ok=r.stdout.count(': OK'); bad=r.stdout.count(': FAILED')
print('SHA256 verify weights+residuals+F+S:',ok,'OK',bad,'FAILED')
assert bad==0
os.remove('_verify_subset.txt')
log=f"""t10 multichannel_1224 progress.log
{datetime.datetime.now()} attempt3 modeler
CPU precheck PASS (DS02 12569/3194/33258, DS04 17593/3716/59489; X/Y/info regen exact; stride60/first127/no-cross-flight/units-disjoint/train-val-healthy)
4-cond Chronos cache re-encoded DS02(3.0GB)/DS04(4.96GB) on GPU0/GPU2
24 runs (a/b/c/d x DS02/DS04 x 42/123/789) trained on GPU0/1/2/4 queue, all QUEUE_DONE
arm a reproduces E1 both architecture; eval verified vs frozen (fp100 1.1368/by10 .25/clean10 0)
eval: mc_eval.py (early/late/full AUC + relaxed e02/e03 + seed->unit aggregation + e1 reference)
age negative control: mc_age.py (replicates conclude.py; e1 DS04 early -.1774 == reported -.177)
exploratory trend: mc_trend.py (causal cummean early AUC DS02 .64->.78, DS04 .50->.57)
archive: 24 weights + 24 residuals verified finite/shape; SHA256SUMS 82 entries; failed_tasks.csv empty
conclusion: multichannel improves health baseline err ~13% + late AUC + by10/clean10, but NOT early AUC (data-inherent weak), increases fp100, does NOT reduce DS04 age confounding
"""
open('progress.log','w').write(log)
print('progress.log written')
print('FINAL_OK')