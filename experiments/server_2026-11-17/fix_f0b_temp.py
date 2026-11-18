
import re
src = open('/root/autodl-tmp/f0b_aero_arms.py', encoding='utf-8').read()
old = """def temp_of_file(fn):
    with open(os.path.join(TEST, fn)) as f:
        rows = [l.split(',') for l in f.readlines()[:300]]
    col5 = [float(r[5].strip()) for r in rows]
    return float(np.median(col5)) - 273.15"""
new = """import torch as _torch
_cal = _torch.load('/root/autodl-tmp/aero_features.pt', weights_only=False)['meta']['temp_cal']
def temp_of_file(fn):
    with open(os.path.join(TEST, fn)) as f:
        rows = [l.split(',') for l in f.readlines()[:300]]
    col5 = [float(r[5].strip()) for r in rows]
    return _cal['slope'] * float(np.median(col5)) + _cal['intercept']  # 标定后摄氏(与E1/E2 per_file一致)"""
assert old in src, '未找到目标段'
src = src.replace(old, new)
src = src.replace("'file_temps_c': {fn: round(t, 1) for fn, t in sorted(file_temp.items())}",
                  "'file_temps_c': {fn: round(t, 1) for fn, t in sorted(file_temp.items())},\n    'temp_scale_note': '标定后摄氏=col5×%.4f%+.2f(R2=1.0000), 与E1/E2 per_file.temp_c同口径; v1版曾用col5-273.15(偏+14.95, 分桶不变因单调平移)' % (_cal['slope'], _cal['intercept'])")
open('/root/autodl-tmp/f0b_aero_arms.py', 'w', encoding='utf-8').write(src)
print('f0b脚本已改')
