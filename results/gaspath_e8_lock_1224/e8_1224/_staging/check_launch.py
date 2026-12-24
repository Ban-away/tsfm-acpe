import json, subprocess, os, time
os.chdir('/root/autodl-tmp/e8_1224')
print('---PROGRESS---')
print(open('progress.log').read() if os.path.exists('progress.log') else 'no progress.log')
print('---SCHEDULER.LOG---')
print(open('scheduler.log').read()[-2000:] if os.path.exists('scheduler.log') else 'none')
print('---GPU---')
print(subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv'],
                     capture_output=True, text=True).stdout)
print('---STATE---')
st = json.load(open('queue_state.json'))
for t, v in st['tasks'].items():
    print(t, v['status'], 'gpu', v['gpu'], 'pid', v['pid'], 'ep', v['ep'], 'start', v['start'])
print('---TRAIN PROCS---')
ps = subprocess.run(['ps', 'aux'], capture_output=True, text=True).stdout
for l in ps.split('\n'):
    if 'e8_train' in l and 'grep' not in l:
        print(l[:160])
print('---RUNLOG TAILS---')
for f in sorted(os.listdir('logs')) if os.path.isdir('logs') else []:
    p = 'logs/' + f
    print('==', f)
    print(open(p).read()[-600:])
