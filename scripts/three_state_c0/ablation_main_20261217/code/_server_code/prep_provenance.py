# -*- coding: utf-8 -*-
"""Save git provenance (diff patches for dirty public clones) before .git removal."""
import os, subprocess, json

AR = "/root/autodl-tmp/_cleanup_archive_20261217"
prov = {}
for repo in ["TranAD", "Anomaly-Transformer", "Time-Series-Library", "TimesNet"]:
    b = f"/root/autodl-tmp/code/sota/{repo}"
    url = subprocess.run(["git", "-C", b, "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "-C", b, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    # TranAD 工作区删除了大量公开数据文件，其删除 diff 高达数百MB且可由上游恢复；
    # 仅保留代码改动补丁，数据删除清单记录在 status 中。
    scope = ["--", "main.py", "src"] if repo == "TranAD" else []
    diff = subprocess.run(["git", "-C", b, "diff"] + scope, capture_output=True, text=True).stdout
    status = subprocess.run(["git", "-C", b, "status", "--porcelain"], capture_output=True, text=True).stdout
    patch = os.path.join(AR, f"{repo}_local_changes.patch")
    open(patch, "w").write(diff)
    prov[repo] = {"url": url, "commit": commit, "patch_bytes": len(diff), "status": status.splitlines()}
open(os.path.join(AR, "sota_provenance.json"), "w").write(json.dumps(prov, indent=1))
print(json.dumps(prov, indent=1))

# where is dataset_ncmapss generated / referenced?
r = subprocess.run("grep -rln 'dataset_ncmapss' /root/autodl-tmp/code --include='*.py' --include='*.sh' --include='*.md' 2>/dev/null | grep -v sota/dataset_ncmapss | head -10", shell=True, capture_output=True, text=True)
print("references:\n" + r.stdout)
print("DONE")
