# -*- coding: utf-8 -*-
"""Download cleanup archives from AutoDL with md5 verification (local side)."""
import os, sys, hashlib, time, paramiko

HOST, PORT, USER = "connect.nmb2.seetacloud.com", 37689, "root"
AR_REMOTE = "/root/autodl-tmp/_cleanup_archive_20261217"
AR_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_archive_cleanup_20261217")
AR_LOCAL = os.path.abspath(AR_LOCAL)
os.makedirs(AR_LOCAL, exist_ok=True)

FILES = {
    "dataset_ncmapss.tar.gz": "62c31307149e6ec1f642659309425b80",
    "tranad_artifacts.tar.gz": "671d9d48f2a07a3cc5921f928d810177",
    "gt_dynamic_logs.tar.gz": "f93411d1a2fe42b671176662bf7b0782",
    "fdi_ds03_relation_logs.tar.gz": "ab4b56d826ebfbe5d5f7b06cf36c12f4",
    "sota_provenance.json": None,
}
# aero_features.pt downloaded from its original location
EXTRA = [("/root/autodl-tmp/results/aero_features.pt", "edd6fcd3978f2d42f9df06420e53bc30")]
for repo in ["TranAD", "Anomaly-Transformer", "Time-Series-Library", "TimesNet"]:
    FILES[f"{repo}_local_changes.patch"] = None

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=os.environ["SSHPASS"],
          timeout=30, allow_agent=False, look_for_keys=False)
sftp = c.open_sftp()

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

items = [(f"{AR_REMOTE}/{n}", n, m) for n, m in FILES.items()] + \
        [(r, os.path.basename(r), m) for r, m in EXTRA]
ok = True
for remote, name, expect in items:
    local = os.path.join(AR_LOCAL, name)
    if os.path.exists(local) and expect is not None and md5(local) == expect:
        print(f"{name}: already downloaded, md5 OK, skip", flush=True)
        continue
    t0 = time.time()
    sftp.get(remote, local)
    dt = time.time() - t0
    size = os.path.getsize(local)
    got = md5(local)
    status = "OK" if (expect is None or got == expect) else "MD5-MISMATCH"
    if status != "OK":
        ok = False
    print(f"{name}: {size} bytes in {dt:.0f}s ({size/1e6/max(dt,1e-9):.1f} MB/s) md5={got} {status}", flush=True)
sftp.close(); c.close()
print("ALL_OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
