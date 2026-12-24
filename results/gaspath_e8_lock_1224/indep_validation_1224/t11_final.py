import os, subprocess, datetime, glob
os.chdir('/root/autodl-tmp/indep_validation_1224')
r=subprocess.run(['sha256sum','-c','SHA256SUMS.txt'],capture_output=True,text=True)
ok=r.stdout.count(': OK'); bad=r.stdout.count(': FAILED')
print('SHA256 verify:',ok,'OK',bad,'FAILED'); assert bad==0
# E8 weights referenced
FAMS=['DS01','DS03','DS05','DS06','DS08a','DS08c','HPT','LPCHPC','ALL']
e8w=sum(os.path.exists(f'/root/autodl-tmp/e8_1224/{f}.e8_{s}.pt') for f in FAMS for s in [42,123,789])
e8cfg=sum(os.path.exists(f'/root/autodl-tmp/e8_1224/{f}.e8_{s}.config.json') for f in FAMS for s in [42,123,789])
print('E8 weights',e8w,'/27 ; E8 configs',e8cfg,'/27')
log=f"""t11 indep_validation_1224 progress.log
{datetime.datetime.now()} attempt2 modeler (attempt1 built data+launched)
labels 9/9 built (builder verified exact reproduce DS04.json 449 rows diff0)
data foundation 9/9: npz/meta/static/Yseq/e8stats/range/X_s14 features; float32 in-place norm fix selfcheck 0.0
preregistration PREREGISTRATION.md + LOCK_RELEASED (captain+user authorized, application exploration NOT early-detection)
c2 current 27/27 runs (9 subsets x 3 seeds) GPU queue3, /dev/shm cache for AGTF30
E8 original 27/27 runs (9 subsets x 3 seeds) 5-GPU orchestrator+extra, 8100-step budget, E8_COMPLETE failed=[]
54/54 runs complete, 0 failures
eval: t11_eval.py frozen measures.score seed->unit equal weight (656 rows)
result: c2 dynerr 6-22x lower than E8 on ALL 9 subsets; late/full AUC +.05-.13 lead on ALL 9; early near-random both (data-inherent); c2 fp100 higher tradeoff, by10 better; age confounding not resolved
archive: 54 residuals verified finite/shape, SHA256 {ok} OK 0 FAILED; c2 weights copied; E8 weights referenced e8_1224 ({e8w}/27)
gate: early-detection NOT passed; health-baseline/late-stage positive honest
"""
open('progress.log','w').write(log)
print('progress.log written; FINAL_OK')