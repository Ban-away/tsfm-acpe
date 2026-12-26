# -*- coding: utf-8 -*-
import os, sys, paramiko
host="connect.nmb1.seetacloud.com"; port=33261; user="root"; pwd=os.environ["SSHPASS"]
c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(host,port=port,username=user,password=pwd,timeout=30,allow_agent=False,look_for_keys=False)
s=c.open_sftp()
local=sys.argv[1]; remote=sys.argv[2]
s.put(local, remote); print("uploaded", local, "->", remote, os.path.getsize(local))
s.close()
if len(sys.argv)>3:
    cmd=sys.argv[3]; to=int(sys.argv[4]) if len(sys.argv)>4 else 120
    i,o,e=c.exec_command(cmd,timeout=to)
    print(o.read().decode("utf-8","replace")); er=e.read().decode("utf-8","replace")
    if er.strip(): print("[stderr]",er)
    print("[exit=%d]"%o.channel.recv_exit_status())
c.close()
