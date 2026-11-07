# -*- coding: utf-8 -*-
"""远程执行（AutoDL SSH）：rrun.py "<命令>" [超时秒]
主机/端口/密码全部走环境变量（AUTODL_HOST, AUTODL_PORT, AUTODL_USER, AUTODL_PASS）——仓库内不落任何凭据。
示例（PowerShell）：
  $env:AUTODL_HOST="connect.nmb1.seetacloud.com"; $env:AUTODL_PORT="28068"
  $env:AUTODL_USER="root"; $env:AUTODL_PASS="<实例密码>"
  python scripts/remote/rrun.py "pgrep -f tsfm_acpe.run && tail -5 logs/*.log" 30
"""
import io
import os
import sys

import paramiko

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HOST = os.environ.get("AUTODL_HOST", "connect.nmb1.seetacloud.com")
PORT = int(os.environ.get("AUTODL_PORT", "28068"))
USER = os.environ.get("AUTODL_USER", "root")
PASS = os.environ["AUTODL_PASS"]

cmd = sys.argv[1]
timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 60
cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30, banner_timeout=30, auth_timeout=30)
stdin, stdout, stderr = cli.exec_command(cmd, timeout=timeout)
out = stdout.read().decode("utf-8", "replace")
err = stderr.read().decode("utf-8", "replace")
code = stdout.channel.recv_exit_status()
if out:
    print(out)
if err:
    print("[stderr]", err, file=sys.stderr)
print(f"[exit={code}]")
cli.close()
