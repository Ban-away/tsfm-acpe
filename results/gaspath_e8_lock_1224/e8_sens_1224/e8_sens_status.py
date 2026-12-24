import json, os, subprocess, glob, time
os.chdir('/root/autodl-tmp/e8_sens_1224')
print('TIME', time.strftime('%F %T'))
if os.path.exists('sens_queue_state.json'):
    st = json.load(open('sens_queue_state.json')); counts = {}
    for t, v in st['tasks'].items():
        counts[v['status']] = counts.get(v['status'], 0) + 1
        print(f"{t:18s} {v['status']:14s} gpu{v['gpu']} pid{v['pid']} ep{v['ep']}" + (f" exit{v['exit']}" if v['exit'] is not None else ''))
    print('COUNTS', counts)
else:
    print('no sens_queue_state.json yet')
print('GPU', subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().replace('\n',' | '))
print('--- progress tail ---')
if os.path.exists('sens_progress.log'): print(open('sens_progress.log').read()[-1500:])
print('--- scheduler.log tail ---')
if os.path.exists('sens_scheduler.log'): print(open('sens_scheduler.log').read()[-800:])
print('--- runlog epoch tails ---')
for p in sorted(glob.glob('logs/*.runlog')):
    txt = open(p, errors='replace').read()
    eps = [l for l in txt.split('\n') if 'Ep ' in l or 'DONE' in l or 'DIVERGED' in l or 'ERROR' in l]
    print(os.path.basename(p), '::', (eps[-1] if eps else '(no epoch)')[-110:])
print('FAILED', glob.glob('*.FAILED.json'))
print('OUTPUT_NPY', sorted(glob.glob('*.e8sens_*.npy')))
ps = subprocess.run(['ps','aux'],capture_output=True,text=True).stdout
for l in ps.split('\n'):
    if ('e8_sens' in l) and 'grep' not in l: print('PROC', l[:150])
