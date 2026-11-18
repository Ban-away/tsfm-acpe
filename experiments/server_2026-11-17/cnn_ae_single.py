import sys
seed = int(sys.argv[1])
exec(open("/root/autodl-tmp/cnn_ae_fair.py").read().replace("SEEDS = [42, 123, 456]", f"SEEDS = [{seed}]"))
