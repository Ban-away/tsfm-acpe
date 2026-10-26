# -*- coding: utf-8 -*-
"""AutoDL 远程执行助手: python rrun.py "<shell command>" [timeout_sec]"""
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import paramiko

HOST, PORT, USER = "connect.nmb1.seetacloud.com", 28068, "root"
PASS = os.environ["AUTODL_PASS"]

mode = sys.argv[1]
if mode == "-f":
    cmd = open(sys.argv[2], encoding="utf-8").read()
    timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 600
else:
    cmd = mode
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 600

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30, banner_timeout=30, auth_timeout=30)
stdin, stdout, stderr = cli.exec_command(cmd, timeout=timeout, get_pty=False)
out = stdout.read().decode("utf-8", "replace")
err = stderr.read().decode("utf-8", "replace")
code = stdout.channel.recv_exit_status()
if out:
    print(out, end="" if out.endswith("\n") else "\n")
if err:
    print("[stderr]", err, end="" if err.endswith("\n") else "\n")
print(f"[exit={code}]")
cli.close()
sys.exit(0)
