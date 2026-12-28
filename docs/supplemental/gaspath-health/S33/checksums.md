# S33　训练和复核校验清单

以下为本轮执行时使用的四份脚本和方案校验文件。只在复核环境缺少原有文件时从本记录恢复。清单不包含模型或数据。

## cache

```bash
( set -C; cat > runs/s33_codex/cache.sha256 <<'CHECKSUM'
81c07f21a5c67c6ef5dc00db513b0bb824907b68f5c51efd47b02f5f516a1440  reports/s33_codex/plan.md
8ed0e970dc6728b47dd053e04565c18badce7b1f2648623f40733bd556a26ed9  reports/s33_codex/core33.py
3c1bc2630e077125d8460b4913006b8031154b2cdb34fe2a18bd1dc01c978cd1  reports/s33_codex/cache33.py
CHECKSUM
)
```

## train

```bash
( set -C; cat > runs/s33_codex/train.sha256 <<'CHECKSUM'
81c07f21a5c67c6ef5dc00db513b0bb824907b68f5c51efd47b02f5f516a1440  reports/s33_codex/plan.md
58d0a10e7557beac5c2e3b2f779e73d514e828298073924758167ed7860797de  reports/s33_codex/training.md
655a4d23c20913e432693de5acc3efce0b34010c77f4c0fb979a8d786500d293  reports/s33_codex/train33.py
0021a8dc3f27a85fc931f90f168a98230ffb7f01910029cbc42dbd90f3196bdb  reports/s33_codex/prepare33.py
8ed0e970dc6728b47dd053e04565c18badce7b1f2648623f40733bd556a26ed9  reports/s33_codex/core33.py
CHECKSUM
)
```

## reflect

```bash
( set -C; cat > runs/s33_codex/reflect.sha256 <<'CHECKSUM'
50bcd440329c16bdcc369f95bb02e5699c72568344b4a0fb2e6ba3ac4bace5aa  reports/s33_codex/reflect.md
8ed0e970dc6728b47dd053e04565c18badce7b1f2648623f40733bd556a26ed9  reports/s33_codex/core33.py
25d9dadd7f5902d5ffc9be30ec5e71dd0194dbed4add41d25871a139a8ffac94  reports/s33_codex/reflect33.py
3c1bc2630e077125d8460b4913006b8031154b2cdb34fe2a18bd1dc01c978cd1  reports/s33_codex/cache33.py
CHECKSUM
)
```

## locked

```bash
( set -C; cat > runs/s33_codex/locked.sha256 <<'CHECKSUM'
10911da19e6426b5593a59e816f7a1bc4b3e778d6fb0d81f49a2182610ea23b9  reports/s33_codex/third.md
8ed0e970dc6728b47dd053e04565c18badce7b1f2648623f40733bd556a26ed9  reports/s33_codex/core33.py
c1fb5d9a5606274e9ae7a42079ddf7bf0aabe9c79a52c284f0d81a17981e8be6  reports/s33_codex/locked33.py
3c1bc2630e077125d8460b4913006b8031154b2cdb34fe2a18bd1dc01c978cd1  reports/s33_codex/cache33.py
25d9dadd7f5902d5ffc9be30ec5e71dd0194dbed4add41d25871a139a8ffac94  reports/s33_codex/reflect33.py
655a4d23c20913e432693de5acc3efce0b34010c77f4c0fb979a8d786500d293  reports/s33_codex/train33.py
CHECKSUM
)
```
