# -*- coding: utf-8 -*-
"""SFTP 上传：up.py <本地文件> <远程路径>
凭据走环境变量（同 rrun.py），仓库内不落任何密码。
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

local, remote = sys.argv[1], sys.argv[2]
t = paramiko.Transport((HOST, PORT))
t.connect(username=USER, password=PASS)
sftp = paramiko.SFTPClient.from_transport(t)
sftp.put(local, remote)
print(f"uploaded: {local} -> {remote}")
sftp.close()
t.close()
