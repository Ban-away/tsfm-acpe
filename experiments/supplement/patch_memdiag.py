import io, sys

src = "/root/autodl-tmp/verify0_condnorm_ds02_fixed_b42.py"
dst = "/tmp/diag_b42.py"

s = io.open(src, encoding="utf-8").read()

# EP 300 -> 3（只为观察每个 epoch 训练后的真实显存占用）
before = "W=60; STR=60; EP=300;"
assert before in s, "EP 行未找到"
s = s.replace(before, "W=60; STR=60; EP=3;", 1)

# 在每个 epoch 末打印 alloc / peak / reserved
old = "    torch.cuda.empty_cache()  # 防止显存碎片导致OOM"
assert old in s, "empty_cache 行未找到"
new = old + (
    '\n    print(f"[MEM] ep{ep+1} alloc={torch.cuda.memory_allocated()/2**30:.2f}G'
    ' peak={torch.cuda.max_memory_allocated()/2**30:.2f}G'
    ' reserved={torch.cuda.memory_reserved()/2**30:.2f}G", flush=True)'
)
s = s.replace(old, new, 1)

io.open(dst, "w", encoding="utf-8").write(s)
print("patched ->", dst, "EP=3, MEM prints:", s.count("[MEM]"))
