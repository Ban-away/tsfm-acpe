# t4 integrator: dyn_1360226 local-vs-remote analysis (read-only).
import hashlib, json
from pathlib import Path
ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
STG = ROOT / '_t4_staging'
DYN = ROOT / 'dyn_1360226'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

# remote hashes captured from server (this turn)
remote_json_prep = {
 'DS02.json': 'af340766de593f854e9245f4cb9906dac1415bc5d8273c345972eeac1c75c76e',
 'DS04.json': '3503348a173a9cf12ecb0fe3e6f11fff4b0fd4433b6142122446f5de0f714351',
 'HPC.json': 'd2cb4172168e41242a2dd382f5e38e4fd73f2c709dde76c1a05ecab3fbe9f65d',
 'HPTLPT.json': 'daf44d89383b08ec0be9c6a1051591e0241323ee54b765ce20099b67a6d49ff8',
 'prep.py': 'ee6c95f4bb22f364c0bfb6740a70b85cbb553c77043a9fb7cfd7a4ea1720c6d8',
}
print('== dyn json/prep.py local vs remote ==')
for name, h in remote_json_prep.items():
    p = DYN / name
    if not p.exists():
        print(name, 'MISSING locally'); continue
    lh = sha(p)
    print(name, 'MATCH' if lh == h else f'DIFF local={lh[:16]} remote={h[:16]}')

# CRLF hypothesis for the 8 mismatched csvs
remote_csv = {}
for line in (STG / 'dyn_csv_sha256.txt').read_text(encoding='utf-8').splitlines():
    parts = line.split()
    if len(parts) == 2:
        remote_csv[parts[1].lstrip('*')] = parts[0]
print()
print('== dyn csv mismatch analysis (CRLF normalization) ==')
for name, rh in sorted(remote_csv.items()):
    p = DYN / name
    if not p.exists():
        print(name, 'MISSING'); continue
    b = p.read_bytes()
    lh = hashlib.sha256(b).hexdigest()
    if lh == rh:
        print(name, 'MATCH'); continue
    norm = b.replace(b'\r\n', b'\n')
    nh = hashlib.sha256(norm).hexdigest()
    print(name, f'raw_diff size_local={len(b)} CRLF_normalized_match={nh == rh}')