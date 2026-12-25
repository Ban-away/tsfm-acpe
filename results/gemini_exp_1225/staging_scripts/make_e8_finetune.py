from pathlib import Path
src = Path('/root/autodl-tmp/e8_1224/e8_train.py').read_text()
all14 = "['DS01','DS02','DS03','DS04','DS05','DS06','DS07','DS08a','DS08c','HPC','HPT','HPTLPT','LPCHPC','ALL']"
old = "choices=['DS02', 'DS04', 'HPC', 'HPTLPT']"
assert old in src, 'choices pattern not found'
src = src.replace(old, 'choices=' + all14)
Path('/root/autodl-tmp/e8_1224/e8_orig_finetune.py').write_text(src)
print('e8_orig_finetune.py created; DS07 in choices:', "'DS07'" in src, '; LPCHPC:', "'LPCHPC'" in src)
