# t4 integrator: verify local joint/stage5/age/dyn files against server-side SHA256 manifests.
import hashlib, json, re
from pathlib import Path
ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
STG = ROOT / '_t4_staging'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def load_manifest(p):
    d = {}
    for line in p.read_text(encoding='utf-8').splitlines():
        m = re.match(r'^([0-9a-f]{64})\s+\*?(.+)$', line.strip())
        if m:
            d[m.group(2).lstrip('./').replace('\\', '/')] = m.group(1)
    return d

report = {}
# joint: full manifest
man = load_manifest(STG / 'joint_remote_sha256.txt')
local_dir = ROOT / 'joint_1224'
mismatch, missing, ok = [], [], 0
for rel, h in sorted(man.items()):
    p = local_dir / rel
    if not p.exists():
        missing.append(rel); continue
    if sha(p) == h:
        ok += 1
    else:
        mismatch.append(rel)
local_files = {str(p.relative_to(local_dir)).replace('\\', '/') for p in local_dir.rglob('*') if p.is_file() and '__pycache__' not in str(p)}
extra = sorted(local_files - set(man.keys()))
report['joint_1224'] = {'manifest_entries': len(man), 'ok': ok, 'mismatch': mismatch, 'missing_local': missing, 'local_extra_not_in_remote_manifest': extra}
print('joint_1224:', json.dumps(report['joint_1224'], ensure_ascii=False, indent=1))

# stage5 / age / dyn: csv manifests
for name, mf in [('stage5_1224', 'stage5_csv_sha256.txt'), ('age_1224', 'age_csv_sha256.txt'), ('dyn_1360226', 'dyn_csv_sha256.txt')]:
    man = load_manifest(STG / mf)
    mismatch, missing, ok = [], [], 0
    for rel, h in sorted(man.items()):
        p = ROOT / name / rel
        if not p.exists():
            missing.append(rel); continue
        if sha(p) == h:
            ok += 1
        else:
            mismatch.append(rel)
    report[name] = {'manifest_entries': len(man), 'ok': ok, 'mismatch': mismatch, 'missing_local': missing}
    print(name + ':', json.dumps(report[name], ensure_ascii=False))

(STG / 'local_vs_remote_hash_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
allok = all(v['ok'] == v['manifest_entries'] and not v['mismatch'] and not v['missing_local'] for v in report.values())
print('ALL_MATCH' if allok else 'DIFFERENCES_FOUND')