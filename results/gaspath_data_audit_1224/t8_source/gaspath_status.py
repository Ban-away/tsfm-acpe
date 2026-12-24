import os, glob, json, subprocess, time
os.chdir('/root/autodl-tmp/gaspath_audit_features')
print('TIME', time.strftime('%T'))
if os.path.exists('gaspath_queue_state.json'):
    st = json.load(open('gaspath_queue_state.json')); counts = {}
    for f, v in st['tasks'].items():
        counts[v['status']] = counts.get(v['status'], 0) + 1
        print(f"{f:10s} {v['status']:14s} gpu{v['gpu']} pid{v['pid']}")
    print('COUNTS', counts)
print('GPU', subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().replace('\n',' | '))
if os.path.exists('gaspath_progress.log'): print('--- progress ---'); print(open('gaspath_progress.log').read()[-1800:])
print('--- runlog tails ---')
for p in sorted(glob.glob('logs/*.runlog')):
    txt = open(p, errors='replace').read()
    ls = [l for l in txt.split('\n') if 'DONE' in l or 'TOP early' in l or 'Error' in l or 'Traceback' in l]
    print(os.path.basename(p), '::', (ls[-1] if ls else txt.strip().split('\n')[-1])[:130])
print('FAILED', glob.glob('*.FAILED.json') if glob.glob('*.FAILED.json') else 'none')
print('channel_features.csv exists', os.path.exists('channel_features.csv'))
