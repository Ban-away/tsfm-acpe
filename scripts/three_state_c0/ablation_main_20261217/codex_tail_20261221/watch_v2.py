"""Only restart the dispatcher itself, never a trainer."""
from dispatch_v2 import *
lock=(Q/'watch_v2.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
    p=sp.Popen([PY,'-u',str(Q/'dispatch_v2.py'),'run'],cwd=Q)
    rc=p.wait()
    if rc==0:break
    record('watch','controller_exit',rc=rc)
    time.sleep(30)
