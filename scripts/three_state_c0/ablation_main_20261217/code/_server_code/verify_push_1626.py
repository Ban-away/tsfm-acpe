# -*- coding: utf-8 -*-
import hashlib, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
r = open(f"{S}/t21_noncross_runner.py", encoding="utf-8").read()
print("t21_noncross_runner SHA256=", hashlib.sha256(open(f"{S}/t21_noncross_runner.py", "rb").read()).hexdigest())
print("p0_ncm SHA256=", hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest())
print("HEAD=", subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
print("--- 保留逻辑grep ---")
for l in r.split("\n"):
    if "outer_exit.json" in l or "保留不覆盖" in l or "if os.path.exists(_fp)" in l or "Codex16:26" in l:
        print(" ", l.strip())
print("outer_exit_count=", r.count("outer_exit.json"))
print("preserve_check_count=", r.count("if os.path.exists(_fp)"))
print("VERIFY_PUSH_DONE")
