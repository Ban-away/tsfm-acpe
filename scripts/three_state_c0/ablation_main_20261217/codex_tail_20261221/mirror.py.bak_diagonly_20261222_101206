from tail_queue import *
dst=Q/'summary'
dst.mkdir(exist_ok=True)
def sync():
    files={Q/'events.jsonl':'events.jsonl.log',Q/'plan.json':'plan.json',
           Q/'trace42/batches.jsonl':'trace42.batches.jsonl.log',
           Q/'trace42/run.log':'trace42.run.log',
           Q/'replay123/run.log':'replay123.run.log',
           Q/'replay123/replay.json':'replay123.json',
           T/'first42_expected.json':'t19_manifest.json',
           D/'first42_expected.json':'ds08c_manifest.json',
           D/'CODEX_RELEASED':'ds08c_release.json'}
    for p in list(Q.glob('worker*.log'))+list(Q.glob('*.wait.log')):
        files[p]=p.name
    for p,n in files.items():
        if not p.is_file():continue
        d=dst/n
        if d.exists() and d.stat().st_mtime_ns>=p.stat().st_mtime_ns:continue
        b=p.read_bytes()
        if p.suffix=='.json':
            try:json.loads(b)
            except ValueError:continue
        if p.suffix=='.jsonl' and not b.endswith(b'\n'):continue
        tmp=dst/(n+'.tmp')
        tmp.write_bytes(b)
        tmp.replace(d)
    events=[json.loads(line) for line in (Q/'events.jsonl').read_text().splitlines() if line.endswith('}')]
    return len({e['tag'] for e in events if e['status']=='diagnostic_exit'})==2
if __name__=='__main__':
    with (Q/'mirror.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in range(2880):
            try:
                if sync():break
            except Exception: traceback.print_exc()
            time.sleep(60)

