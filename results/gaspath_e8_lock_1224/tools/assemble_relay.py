# t4 integrator: verify relay pieces -> assemble missing chunks -> verify chunk hashes.
import hashlib, shutil
from pathlib import Path

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
STG = ROOT / '_t4_staging'
RELAY = STG / 'relay_raw'
CHUNKS = STG / 'chunks'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

man = {}
for line in (STG / 'pieces_sha256.txt').read_text(encoding='utf-8').splitlines():
    a = line.split()
    if len(a) == 2:
        man[a[1]] = a[0]
print('piece manifest entries:', len(man))
assert len(man) == 56, 'expected 56 pieces (049 + 053-058)'
bad = []
for name, h in sorted(man.items()):
    p = RELAY / name
    if not p.exists() or sha(p) != h:
        bad.append(name)
assert not bad, f'piece hash mismatch: {bad}'
print('all 56 relay pieces verified')

cman = {}
for line in (STG / 'chunks_sha256.txt').read_text(encoding='utf-8').splitlines():
    a = line.split()
    if len(a) == 2:
        cman[a[1]] = a[0]
for i in ['049', '053', '054', '055', '056', '057', '058']:
    name = f'chunk_{i}'
    pieces = sorted(RELAY.glob(f'p_{i}_*'))
    assert len(pieces) == 8, f'{name}: expected 8 pieces, got {len(pieces)}'
    out = CHUNKS / name
    with open(out, 'wb') as o:
        for p in pieces:
            with open(p, 'rb') as f:
                shutil.copyfileobj(f, o, 1 << 20)
    assert sha(out) == cman[name], f'{name} assembled hash mismatch'
    print(f'{name} assembled + verified ({out.stat().st_size} bytes)')
# final: all 59 chunks present and verified
allc = sorted(CHUNKS.glob('chunk_*'))
assert len(allc) == 59
for c in allc:
    assert sha(c) == cman[c.name], f'final chunk mismatch {c.name}'
print('ALL_59_CHUNKS_VERIFIED')