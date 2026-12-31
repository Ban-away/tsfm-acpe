"""Use an isolated temporary directory for one foreground job. Never search old directories."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


def run(cmd):
    root = Path(__file__).resolve().parents[2]
    parent = root/'.tmp'
    if not cmd or root != Path.cwd() or parent.resolve() != parent or not parent.is_dir():
        raise RuntimeError('use from the project root with a foreground command and a local .tmp')
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix='job-', dir=parent) as job:
        env = dict(os.environ, HOME=str(root), TMPDIR=job, TEMP=job, TMP=job,
                   GASPATH_SCRATCH=job, PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run(cmd, env=env, check=False).returncode


if __name__ == '__main__':
    sys.exit(run(sys.argv[1:]))
