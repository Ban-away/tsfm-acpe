# -*- coding: utf-8 -*-
# B s42 fixed99 第三次重试补丁：副本脚本，训练后释放 optimizer、评测分块 32->16（不改数值语义）
src = open('/root/autodl-tmp/verify0_condnorm_ds02_fixed.py').read()

old1 = 'pipe.model.eval(); head.eval()'
assert src.count(old1) == 1, 'anchor1 count=%d' % src.count(old1)
src = src.replace(old1, 'del opt, sch\ntorch.cuda.empty_cache()\n' + old1, 1)

old2 = 'for bi in range(0, len(val_tensors), 32):'
assert src.count(old2) == 1, 'anchor2 count=%d' % src.count(old2)
src = src.replace(old2, 'for bi in range(0, len(val_tensors), 16):', 1)

old3 = 'for bi in range(0, len(wt), 32):'
assert src.count(old3) == 1, 'anchor3 count=%d' % src.count(old3)
src = src.replace(old3, 'for bi in range(0, len(wt), 16):', 1)

open('/root/autodl-tmp/verify0_condnorm_ds02_fixed_b42.py', 'w').write(src)
print('patched OK')
