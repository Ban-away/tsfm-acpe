import os, shutil, glob
os.chdir('/root/autodl-tmp/e8_1224')
dst = 'logs/aborted_restart1'
os.makedirs(dst, exist_ok=True)
moved = []
for pat in ['*.claim', '*.log', 'queue_state.json', 'progress.log', 'scheduler.log']:
    for p in glob.glob(pat):
        if os.path.isfile(p):
            shutil.move(p, os.path.join(dst, os.path.basename(p))); moved.append(p)
for p in glob.glob('logs/*.runlog'):
    shutil.move(p, os.path.join(dst, os.path.basename(p))); moved.append(p)
print('moved', moved)
print('remaining claims', glob.glob('*.claim'))
print('remaining npy outputs', glob.glob('*.e8_*.npy'))
