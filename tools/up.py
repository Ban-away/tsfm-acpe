# -*- coding: utf-8 -*-
"""SFTP 上传: python up.py <local_path> <remote_path>"""
import sys, os
import paramiko
HOST, PORT, USER = "connect.nmb1.seetacloud.com", 28068, "root"
cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=PORT, username=USER, password=os.environ["AUTODL_PASS"], timeout=30)
sftp = cli.open_sftp()
sftp.put(sys.argv[1], sys.argv[2])
print("uploaded:", sys.argv[1], "->", sys.argv[2])
sftp.close(); cli.close()
