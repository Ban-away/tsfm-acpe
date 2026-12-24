import sys, time
time.sleep(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
exec(open('/root/autodl-tmp/e8_1224/e8_status.py').read())
