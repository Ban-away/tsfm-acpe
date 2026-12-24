# t4 integrator: concatenate chunks -> verify tar SHA -> extract -> verify 184 files -> E8 archive artifacts.
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
STG = ROOT / '_t4_staging'
E8 = ROOT / 'e8_1224'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

# 1) concatenate chunks in order
tar_path = STG / 'e8_1224.tar'
chunks = sorted((STG / 'chunks').glob('chunk_*'))
assert len(chunks) == 59, f'expected 59 chunks, got {len(chunks)}'
# verify each chunk against manifest first
man = {}
for line in (STG / 'chunks_sha256.txt').read_text(encoding='utf-8').splitlines():
    a = line.split()
    if len(a) == 2:
        man[a[1]] = a[0]
for c in chunks:
    assert sha(c) == man[c.name], f'chunk hash mismatch {c.name}'
print('all 59 chunk hashes verified')
with open(tar_path, 'wb') as out:
    for c in chunks:
        with open(c, 'rb') as f:
            shutil.copyfileobj(f, out, 1 << 20)
print('concatenated tar size:', tar_path.stat().st_size)
# 2) tar sha vs server
expected = (STG / 'e8_1224.tar.sha256').read_text(encoding='utf-8').split()[0]
actual = sha(tar_path)
assert actual == expected, f'TAR SHA MISMATCH {actual} != {expected}'
print('TAR SHA256 MATCH:', actual)
# 3) extract (overwrites the 10 identical text files; t4 metrics.csv/unit_metrics.csv untouched)
r = subprocess.run(['tar', '-xf', str(tar_path), '-C', str(ROOT)], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
print('extracted')
# 4) verify all 184 files against server-side full manifest (generated from tar-extracted copy on server)
full = {}
for line in (STG / 'e8_full_sha256.txt').read_text(encoding='utf-8').splitlines():
    parts = line.split(maxsplit=1)
    if len(parts) == 2:
        full[parts[1].strip().lstrip('./')] = parts[0]
bad, missing, ok = [], [], 0
for rel, h in sorted(full.items()):
    p = E8 / rel
    if not p.exists():
        missing.append(rel); continue
    if sha(p) == h:
        ok += 1
    else:
        bad.append(rel)
print(f'local verify: ok={ok}/{len(full)} mismatch={bad} missing={missing}')
assert not bad and not missing
# also verify original frozen 141-item manifest
orig = {}
for line in (E8 / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    parts = line.split(maxsplit=1)
    if len(parts) == 2:
        orig[parts[1].strip().lstrip('*')] = parts[0]
bad2 = [n for n, h in orig.items() if sha(E8 / n) != h]
print(f'frozen SHA256SUMS.txt (141): ok={len(orig)-len(bad2)}/{len(orig)} mismatch={bad2}')
assert not bad2
# 5) config_snapshot.json from 12 run configs + env + precheck
runs = {}
for fam in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    for s in [42, 123, 789]:
        tag = f'{fam}.e8_{s}'
        runs[tag] = json.load(open(E8 / f'{tag}.config.json', encoding='utf-8'))
cfg = {
    'stage': 'E8原方案严格复现（e8_1224）',
    'generated_by': 'integrator (t4)', 'generated_date': '2026-12-24',
    'nature': '归档配置快照：12 run config.json全文 + 环境/预检 + 冻结协议引用；不改动任何原始证据',
    'protocol_sha256': sha(E8 / 'E8_PROTOCOL.md'),
    'frozen_protocol_ref': {'path': 'joint_1224/frozen_protocol.json', 'sha256': sha(ROOT / 'joint_1224' / 'frozen_protocol.json')},
    'step_budget_preregistered': 8100,
    'env_snapshot': json.load(open(E8 / 'env_snapshot.json', encoding='utf-8')),
    'precheck': json.load(open(E8 / 'precheck.json', encoding='utf-8')),
    'run_configs': runs,
    'summary_sha256': sha(E8 / 'e8_summary.json'),
    'frozen_manifest_sha256': sha(E8 / 'SHA256SUMS.txt'),
    'aggregation': 'measures.score原样复用；先种子后机组等权（evaljoint口径）；ensemble另报',
}
(E8 / 'config_snapshot.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
print('config_snapshot.json written')
# 6) SHA256SUMS_FULL.txt covering every file except itself
lines = []
for p in sorted(E8.rglob('*')):
    if p.is_file() and p.name != 'SHA256SUMS_FULL.txt':
        rel = str(p.relative_to(E8)).replace('\\', '/')
        lines.append(f'{sha(p)}  {rel}')
(E8 / 'SHA256SUMS_FULL.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'SHA256SUMS_FULL.txt written: {len(lines)} entries')
print('E8_ARTIFACTS_DONE')