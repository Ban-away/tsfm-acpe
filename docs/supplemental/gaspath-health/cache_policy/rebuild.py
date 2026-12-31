"""Offline rebuild of selected derived arrays. Never overwrite a run or publish private hashes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os, sys, hashlib, fcntl, json, shutil
from contextlib import contextmanager

ROOT = Path.cwd()
PRIVATE = ROOT/'reports/cache_policy'
TMP = ROOT/'.tmp'
STAGES = {'29': ['pair_samples.npy']}
for i in ('0', '1'):
    STAGES['44'+i] = ['pre'+i+'.npy']
    STAGES['27'+i] = ['h6_'+i+'.npz', 'h2_'+i+'.npz']


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def local(p):
    require(p.resolve() == p and p.is_relative_to(ROOT), 'unexpected path')
    return p


def digest(path):
    h = hashlib.sha256()
    with local(path).open('rb') as stream:
        for buf in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(buf)
    return h.hexdigest()


@contextmanager
def scratch():
    require(ROOT == Path(__file__).resolve().parents[2] and local(TMP).is_dir(), 'wrong workdir')
    with TemporaryDirectory(prefix='rebuild-', dir=TMP) as d:
        yield local(Path(d))


def run(key, mode):
    require(__debug__ and key in STAGES and mode in ('check', 'restore'), 'bad arguments')
    require(local(PRIVATE).is_dir(), 'missing private directory')
    dest = local(ROOT/('runs/s'+key[:2]+'_codex'))
    files = [local(dest/n) for n in STAGES[key]]
    proof = PRIVATE/('verified-'+key+'.json')
    with local(PRIVATE/('guard-'+key)).open('a') as guard, scratch() as out:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'check':
            require(not proof.exists() and all(p.is_file() for p in files), 'missing source or already checked')
            expected = {p.name: digest(p) for p in files}
        else:
            expected = json.loads(local(proof).read_text())
            require(set(expected) == set(STAGES[key]), 'invalid receipt')
            require(any(not p.exists() for p in files), 'already present')
            for p in files:
                if p.exists():
                    require(digest(p) == expected[p.name], 'different file already present')
        if key == '29':
            import buildpair29 as m
            shutil.copyfile(local(dest/'pair_index.npz'), out/'pair_index.npz')
            m.R = out
            m.main()
            require(digest(out/'pair_jobs.npz') == digest(dest/'pair_jobs.npz'), 'pair index mismatch')
        else:
            if key[:2] == '44':
                import cache44 as m
            else:
                import encode27 as m
            m.R = out
            m.write = lambda *args: None  # keep original report
            m.main(int(key[-1]))
        require(all(digest(out/p.name) == expected[p.name] for p in files), 'different bytes')
        if mode == 'check':
            with proof.open('x') as f:
                json.dump(expected, f, indent=2)
        else:
            for p in files:
                if not p.exists():
                    os.link(out/p.name, local(p))
        print('PASS', mode, key, len(files), flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
