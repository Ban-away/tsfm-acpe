# t4 integrator: build Gitee sync tree + archive manifests + summary report.
# Run AFTER t4_artifacts_e8.py. Copies text evidence only; large binaries stay local (MANIFEST-only on Gitee).
import hashlib, json, shutil
from pathlib import Path

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
STG = ROOT / '_t4_staging'
REPO = STG / 'tsfm-acpe'
DEST = REPO / 'results' / 'gaspath_e8_lock_1224'
J = ROOT / 'joint_1224'
E8 = ROOT / 'e8_1224'
E2 = ROOT / 'e2_decision_1224'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def dir_manifest(d, exclude_names=(), exclude_dirs=('__pycache__',)):
    lines = []
    for p in sorted(d.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(d)
        if any(part in exclude_dirs for part in rel.parts):
            continue
        if p.name in exclude_names:
            continue
        lines.append(f'{sha(p)}  {str(rel).replace(chr(92), "/")}')
    return '\n'.join(lines) + '\n'

# ---- stage manifests (local archives) ----
(J / 'SHA256SUMS.txt').write_text(dir_manifest(J, exclude_names=('SHA256SUMS.txt',)), encoding='utf-8')
(E2 / 'SHA256SUMS.txt').write_text(dir_manifest(E2, exclude_names=('SHA256SUMS.txt',)), encoding='utf-8')
print('joint SHA256SUMS.txt entries:', len((J / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()))
print('e2 SHA256SUMS.txt entries:', len((E2 / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()))

# ---- build sync tree ----
if DEST.exists():
    shutil.rmtree(DEST)
DEST.mkdir(parents=True)
TEXT_EXT = {'.py', '.csv', '.json', '.md', '.log', '.txt'}

def copy_text(src_dir, dst_dir, extra_ext=(), exclude_dirs=('__pycache__',)):
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src_dir.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(src_dir)
        if any(part in exclude_dirs for part in rel.parts):
            continue
        if p.suffix.lower() in TEXT_EXT | set(extra_ext) or p.name in ('queue.lock', 'scheduler.lock'):
            t = dst_dir / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, t)
            n += 1
    return n

nj = copy_text(J, DEST / 'joint_1224')
ne = copy_text(E8, DEST / 'e8_1224', extra_ext=('.runlog', '.claim'))
n2 = copy_text(E2, DEST / 'e2_decision_1224')
print('copied text files: joint', nj, 'e8', ne, 'e2', n2)

# reference inputs (small, with provenance)
REF = DEST / 'reference_inputs'
REF.mkdir()
ref_map = {}
for src, name in [
    (ROOT / 'stage5_1224' / 'methods.csv', 'stage5_methods.csv'),
    (ROOT / 'stage5_1224' / 'units.csv', 'stage5_units.csv'),
    (ROOT / 'age_1224' / 'summary.csv', 'age_summary.csv'),
    (ROOT / 'age_1224' / 'noise_summary.csv', 'age_noise_summary.csv'),
    (ROOT / 'age_1224' / 'status.json', 'age_status.json'),
    (ROOT / 'age_1224' / 'age_control.csv', 'age_control.csv'),
    (ROOT / 'age_1224' / 'matched.csv', 'age_matched.csv'),
    (ROOT / 'age_1224' / 'paired.csv', 'age_paired.csv'),
    (ROOT / 'dyn_1360226' / 'prep.py', 'dyn_prep.py'),
]:
    shutil.copyfile(src, REF / name)
    ref_map[name] = {'source': str(src.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha(src)}
for fam in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    src = ROOT / 'dyn_1360226' / f'{fam}.json'
    shutil.copyfile(src, REF / f'dyn_{fam}.json')
    ref_map[f'dyn_{fam}.json'] = {'source': f'dyn_1360226/{fam}.json', 'sha256': sha(src)}
for name in ['coverage.csv', 'engines.csv', 'event_units.csv', 'events.csv', 'metrics.csv', 'paired.csv', 'strat.csv', 'strat_units.csv']:
    src = ROOT / 'dyn_1360226' / name
    shutil.copyfile(src, REF / f'dyn_{name}')
    ref_map[f'dyn_{name}'] = {'source': f'dyn_1360226/{name}', 'sha256': sha(src)}
prov = {
    'note': 'E2重算所需小型参照输入（服务器权威字节）。大文件（权重/残差/npz/h5/tgz）仅SHA256清单，见各阶段SHA256SUMS。',
    'server_root': '/root/autodl-tmp', 'server': 'connect.nmb1.seetacloud.com:33261',
    'files': ref_map,
    'large_files_manifest_only': {
        'e8_1224': 'SHA256SUMS.txt(141项冻结)+SHA256SUMS_FULL.txt(全量)；.pt/.npy/.npz不上传',
        'joint_1224': 'SHA256SUMS.txt；.pt/.npy/.npz/.tgz不上传',
        'dyn_1360226': '{DS02,DS04,HPC,HPTLPT}.npz共1.7GB保留服务器；SHA256见PROVENANCE_LARGE.json',
    },
}
(REF / 'PROVENANCE.json').write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding='utf-8')
# large dyn npz hashes (server-side, captured this turn)
large = {
    'dyn_1360226/DS02.npz': {'bytes': 103729166, 'sha256': '7c32ec23c41f0027c13fbbf60303e8376812af83f03531cd699b3ec3c13a5c6d'},
    'dyn_1360226/DS04.npz': {'bytes': 170969298, 'sha256': 'd6457ab29c9bdb2d77ccd366e2e75ec1397a7ce14d34b0481cab443d53f91270'},
    'dyn_1360226/HPC.npz': {'bytes': 722079382, 'sha256': 'a6a35bc738716528dcce734e5782c5838d601a4e9e6dc32877a2299625f1353e'},
    'dyn_1360226/HPTLPT.npz': {'bytes': 700540618, 'sha256': 'b2fd039c3c2d4a8bdf5d070bc6a8fa6b6acb210b600de2116766c290183546c9'},
    'note': '服务器权威SHA256（2026-12-24 t4采集）；大npz保留服务器/root/autodl-tmp/dyn_1360226，不上传Gitee',
}
(REF / 'PROVENANCE_LARGE.json').write_text(json.dumps(large, ensure_ascii=False, indent=1), encoding='utf-8')
shutil.copyfile(ROOT / '实验任务总清单_联合模型与独立验证.md', DEST / '实验任务总清单_联合模型与独立验证.md')
for n in ['t4_stats_report.json', 'local_vs_remote_hash_report.json', 'dyn_sync_record.json']:
    shutil.copyfile(STG / n, DEST / n)
print('reference inputs + reports copied')
# archive tools (verification scripts preserved with the archive)
TOOLS = DEST / 'tools'
TOOLS.mkdir()
for n in ['t4_stats.py', 't4_artifacts_e1e2.py', 't4_artifacts_e8.py', 't4_gitee_prep.py',
          'verify_local_hashes.py', 'dyn_check.py', 'chunk_download.ps1', 'piece_download.ps1',
          'assemble_relay.py', 'inspect_structure.py', 'inspect2.py']:
    shutil.copyfile(STG / n, TOOLS / n)
print('tools copied')
# ledger row (repo convention: results/EXPERIMENTS.md traceability)
ledger = REPO / 'results' / 'EXPERIMENTS.md'
row = '| ARCHIVE-gaspath-e8-lock-1224-20261224 | 2026-12-24 | (本提交) | E8_PROTOCOL.md + frozen_protocol.json | SHA256SUMS: E8 141项冻结/全量184+归档件, joint 201项 | 六锁定条件形式满足; E2无达标优胜结构; age门控未满足 | HOLD-不放行 | results/gaspath_e8_lock_1224/ | labels 0/9 ready; t5 steelman补充待附记 |'
txt = ledger.read_text(encoding='utf-8')
if 'ARCHIVE-gaspath-e8-lock-1224-20261224' not in txt:
    ledger.write_text(txt.rstrip('\n') + '\n' + row + '\n', encoding='utf-8')
    print('ledger row appended')

# ---- summary report ----
stats = json.load(open(STG / 't4_stats_report.json', encoding='utf-8'))
lock = json.load(open(E2 / 'lock_conditions.json', encoding='utf-8'))
comp = (E2 / 'e2_comparison.csv').read_text(encoding='utf-8')
crit = (E2 / 'e2_criteria.csv').read_text(encoding='utf-8')
nchecks = len(stats['checks'])
npass = sum(1 for c in stats['checks'] if c['ok'])
worst = max(c.get('max_abs_diff', 0) for c in stats['checks'])
mm = lock['main_metrics']
def row(scheme, fam):
    v = mm[scheme][fam]
    return f"| {scheme} | {fam} | {v['dynerr']:.5f} | {v['fp100']:.3f} | {v['clean10']:.3f} | {v['by10']:.3f} | {v['by20']:.3f} | {v['earlyauc']:.3f} |"
tables = '\n'.join(row(s, f) for s in ['joint_both', 'external_fullzero', 'original_e8', 'e1_base'] for f in ['DS02', 'DS04', 'HPC', 'HPTLPT'])
report_md = f"""# 统计汇总与归档校验报告（t4，2026-12-24）

编制：integrator（团队 gaspath-e8-lock-1224，任务 t4）。范围：E1复核（joint_1224）+ E8复现（e8_1224）+ E2决策（e2_decision_1224）。

## 一、汇总口径（冻结）

- 权威实现：joint_1224/evaljoint.py 第15行 `groupby(['family','model','type']).mean(numeric_only=True)`（skipna）。
- 协议表述"先按种子对每机组平均，再按测试机组等权"：对无NaN的平衡面板与冻结扁平均值逐列等价（本次重算最大差≤3.6e-15，已验证）。
- `hours`（仅参考）：部分机组跨种子检出状态不一致，冻结口径=已检出(unit,seed)行等权均值；逐机组种子均值口径另存于 unit_metrics.csv（agg=seed_mean）。
- `thr`：unit表按6位小数存储每种子阈值，族级重算容差2e-5（存储舍入，非聚合差异）。
- ensemble（三种子残差均值）单独标注，不与mean混用。

## 二、主指标（先种子后机组等权，冻结协议）

| 方案 | 数据 | dynerr | fp100 | clean10 | by10 | by20 | earlyauc |
|---|---|---:|---:|---:|---:|---:|---:|
{tables}

E8原方案 by10 全0、clean10 全0、健康误差高于联合约3.4–10.9倍 → 支持"改进来自新任务/新结构而非协议变化"。
联合vs外接互不支配（联合c3/c4✓c1/c2✗；外接c1/c2✓c3/c4✗）→ 无达标优胜结构。

## 三、独立重算校验（t4_stats.py）

- 检查项：{nchecks}，通过：{npass}，最大绝对差：{worst:.3e}（thr存储舍入项，容差内）。
- E8：methods(mean/ensemble)==unit重算；seeds.csv逐种子==机组等权；summary.json一致；all_12_verified=true。
- E1：final.csv(mean/ensemble)==final_unit.csv重算（6位小数存储，容差1.1e-6）；stage5交叉核对≤6.9e-10。
- E2：comparison==独立重构（差0）；criteria矩阵一致；lock_conditions.main_metrics一致（差0）；四方案unit等权==metrics。
- 明细：t4_stats_report.json（逐检查逐列差值）；重算脚本 tools/t4_stats.py。

## 四、双端SHA256校验

- E8：服务器端 sha256sum -c SHA256SUMS.txt 141/141 OK；tar解包副本全量清单184项；本地解包后184/184相符、141/141相符；tar整包SHA256={sha(STG / 'e8_1224.tar') if (STG / 'e8_1224.tar').exists() else '(见e8_1224.tar.sha256)'}。
- E1：服务器joint_1224全量201项清单，本地201/201相符（含16个0字节.claim锁文件补齐）。
- 参照：stage5 7csv、age 15csv 全部相符；dyn 4json+prep.py相符，8csv以服务器权威字节替换本地CRLF/浮点末位序列化副本（无实质差异，见dyn_sync_record.json）。
- dyn大npz（1.7GB）保留服务器，SHA256清单见 reference_inputs/PROVENANCE_LARGE.json。

## 五、锁定条件最终状态

- 六条锁定条件形式均满足（formally_all_six_met=true）。
- **独立验证：HOLD**（不放行54任务，不签发LOCK_RELEASED）。
- 阻塞：①E2预注册选择标准无达标优胜结构；②age预注册门控未满足（alarm_candidates=[]，DS04超机龄受控配对=0）；③独立子集labels前置0/9 ready。
- 解锁路径A（证据）/B（授权）见 lock_conditions.json 与 方案决策文件_20261224.md。
- 主贡献表述固定=运行条件引导健康基准建模与动态响应校正；早期检测=待验证应用结果。

## 六、E2判据矩阵（原文）

```csv
{crit.strip()}
```
"""
(DEST / '统计汇总与校验报告_20261224.md').write_text(report_md, encoding='utf-8')

# ---- README ----
readme = f"""# gaspath-e8-lock-1224 归档交付（2026-12-24）

燃机气路退化检测后续实验：E1复核验证 + E8原方案严格复现 + E2公平比较汇总 + 方案决策与锁定条件评估。
团队 gaspath-e8-lock-1224；本目录由 integrator（t4）归档。完整本地归档（含大权重/残差）位于
`方案与实验/03_评审与修订/燃机退化研究路线论证_20261223/公开数据与模型设计/`；服务器证据 `/root/autodl-tmp/`（connect.nmb1.seetacloud.com:33261）。

## 决策结论

**独立验证 HOLD**：六条锁定条件形式均满足，但E2选择标准无达标优胜结构 + age预注册门控未满足 + labels前置0/9 ready。
不签发 LOCK_RELEASED，不放行54任务。详见 e2_decision_1224/方案决策文件_20261224.md 与 lock_conditions.json。

## 目录

- `joint_1224/` E1复核：final/final_unit + 冻结协议 + t1审计（72检查0失败）+ t4统计件 + 全量SHA256SUMS（权重仅清单）。
- `e8_1224/` E8复现：12run（4数据集×3种子）协议/指标/配置/日志 + 冻结SHA256SUMS(141) + 全量SHA256SUMS_FULL；.pt权重/.npy残差仅清单不上传。
- `e2_decision_1224/` E2比较+决策+锁定评估 + t4统计件。
- `reference_inputs/` E2重算所需小型参照（stage5/age/dyn权威字节）+ 溯源SHA256。
- `统计汇总与校验报告_20261224.md` 汇总口径、主指标、{nchecks}项重算校验、双端SHA256、锁定状态。
- `实验任务总清单_联合模型与独立验证.md` 任务书（权威依据）。

## 复算

本地完整归档下运行 `python e2_decision_1224/e2_summary.py`（只读）可复现E2表；`python tools/t4_stats.py` 复现全部统计校验（51项）。
大文件（E8权重5.8GB/残差、joint权重、dyn npz）不上传Gitee，按SHA256清单向服务器或本地归档索取。

## 同步范围

轻量文本（py/csv/json/md/log/txt/runlog/claim/lock）。论文TeX不在本任务范围（Codex负责）。
"""
(DEST / 'README.md').write_text(readme, encoding='utf-8')

# ---- ARCHIVE_MANIFEST ----
e8full = E8 / 'SHA256SUMS_FULL.txt'
manifest_md = f"""# 归档清单（ARCHIVE_MANIFEST，t4，2026-12-24）

## 阶段证据与清单SHA256

| 阶段 | 本地目录 | 清单 | 清单SHA256 | 条目 |
|---|---|---|---|---|
| E1复核 | joint_1224/ | SHA256SUMS.txt | {sha(J / 'SHA256SUMS.txt')} | {len((J / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines())} |
| E8复现(冻结) | e8_1224/ | SHA256SUMS.txt | {sha(E8 / 'SHA256SUMS.txt')} | 141 |
| E8复现(全量) | e8_1224/ | SHA256SUMS_FULL.txt | {sha(e8full) if e8full.exists() else '(待解包)'} | {len(e8full.read_text(encoding='utf-8').splitlines()) if e8full.exists() else 0} |
| E2决策 | e2_decision_1224/ | SHA256SUMS.txt | {sha(E2 / 'SHA256SUMS.txt')} | {len((E2 / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines())} |

## 服务器证据（保留，未清理）

- /root/autodl-tmp/e8_1224（7.4GB，141项冻结清单+全量184项；12run全权重/残差/日志）
- /root/autodl-tmp/joint_1224（316MB，201项）、stage5_1224（8GB）、age_1224（391MB）、dyn_1360226（1.8GB，含4大npz）
- 独立验证预备：e8_1224/INDEP_READY.md + indep_*（HOLD硬门控，LOCK_RELEASED absent，0/9 ready）

## 关键结果文件SHA256

- e8_summary.json: {sha(E8 / 'e8_summary.json')}
- e8_methods.csv: {sha(E8 / 'e8_methods.csv')}
- 方案决策文件_20261224.md: {sha(E2 / '方案决策文件_20261224.md')}
- lock_conditions.json: {sha(E2 / 'lock_conditions.json')}
- frozen_protocol.json: {sha(J / 'frozen_protocol.json')}
- E8整包tar: {sha(STG / 'e8_1224.tar') if (STG / 'e8_1224.tar').exists() else '(见staging e8_1224.tar.sha256)'}

## 锁定条件最终状态

formally_all_six_met=true；independent_validation=**HOLD**；lock_released_recommended=false。
阻塞：E2选择标准无达标结构 / age门控未满足 / labels 0/9 ready。解锁路径A（证据）B（授权）。

## Gitee

repo: gitee.com/wei-xiaowei_1/tsfm-acpe 分支: experiment-minimal-verify 路径: results/gaspath_e8_lock_1224/
提交号：以推送后Gitee HEAD为准（见队长回报与任务t4输出）。大权重/残差/npz仅SHA256清单。
"""
(DEST / 'ARCHIVE_MANIFEST_20261224.md').write_text(manifest_md, encoding='utf-8')

# ---- top-level manifest of synced tree ----
(DEST / 'SHA256SUMS.txt').write_text(dir_manifest(DEST, exclude_names=('SHA256SUMS.txt',)), encoding='utf-8')
print('GITEE_TREE_READY')
print('synced files:', len(list(DEST.rglob('*'))))
