import json, os, subprocess, glob, time
os.chdir('/root/autodl-tmp/e8_1224')
print('TIME', time.strftime('%F %T'))
st = json.load(open('queue_state.json'))
counts = {}
for t, v in st['tasks'].items():
    counts[v['status']] = counts.get(v['status'], 0) + 1
    line = f"{t:16s} {v['status']:14s} gpu{v['gpu']} pid{v['pid']} ep{v['ep']}"
    if v['exit'] is not None: line += f" exit{v['exit']}"
    print(line)
print('COUNTS', counts)
print('GPU', subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().replace('\n',' | '))
print('--- latest epoch per running runlog ---')
for p in sorted(glob.glob('logs/*.runlog')):
    txt = open(p, errors='replace').read()
    eps = [l for l in txt.split('\n') if l.strip().startswith('20') and ('Ep ' in l or 'DONE' in l or 'DIVERGED' in l or 'ERROR' in l)]
    last = eps[-1] if eps else '(no epoch yet)'
    print(os.path.basename(p), '::', last[-120:])
fail = glob.glob('*.FAILED.json')
print('FAILED_FILES', fail)
for f in fail:
    print('==', f, open(f).read()[:400])
print('OUTPUT_NPY', sorted(glob.glob('*.e8_*.npy')))
if os.path.exists('e8_methods.csv'):
    print('--- e8_methods.csv ---'); print(open('e8_methods.csv').read())
