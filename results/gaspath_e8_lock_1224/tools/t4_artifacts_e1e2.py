# t4 integrator: generate E1/E2 stage archive artifacts (progress.log, failed_tasks.csv, config_snapshot.json).
# E8 artifacts generated after tar extraction (separate script). Original evidence files are never modified.
import hashlib, json
from pathlib import Path
from datetime import date

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
J = ROOT / 'joint_1224'
E2 = ROOT / 'e2_decision_1224'
TODAY = '2026-12-24'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

FAILED_HEADER = 'tag,family,seed,status,exit,start,end\n'

# ---------------- E1 ----------------
ea = json.load(open(J / 'E1_audit_results.json', encoding='utf-8'))
fp = json.load(open(J / 'frozen_protocol.json', encoding='utf-8'))
verif = (J / 'verification.txt').read_text(encoding='utf-8', errors='replace')
checks_lines = '\n'.join(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['check']}" + (f" — {c['detail']}" if c.get('detail') else '') for c in ea['checks'])
progress = f"""# joint_1224 / E1复核验证 阶段 progress.log
# 性质：t4归档整合索引（{TODAY}，integrator）。原始运行日志原样保留于本目录，本文件不是运行时日志。
# 阶段：E1联合模型复核验证（Codex joint_1224训练/评估）+ t1审计复核（团队 gaspath-e8-lock-1224）

[训练] 48 runs = 4数据集(DS02/DS04/HPC/HPTLPT) × 4模型(base/q/c/both) × 3种子(42/123/789)
       head-only冻结特征，8ep BS384 lr3e-3 wd1e-3 clip1.0，1200健康验证窗选轮（frozen_protocol.json e1_reference_training_protocol）
       原始日志：run0.log run1.log run2.log run3.log run4.log（按种子）；split*.log cache*.log recover*.log
[评估] measures.py + evaljoint.py（冻结）；final.log；final.csv 52行 / final_unit.csv 1100行
       探索性分析（非冻结规则）：AG.csv/AGunit.csv NC.csv/NCunit.csv combination.csv drift/trend/duration等
[t1审计] audit_e1.py → E1_audit_results.json：{len(ea['checks'])}项检查，failed={ea['failed']}
       7张表由残差重算一致：{', '.join(ea['recomputed_csvs'])}
       48权重+48残差有限性、5归档tgz SHA256、labels.json逐字节、窗数/机组互斥/健康标签核验
[t1文档] E1_verification.md、联合模型与早期退化检出复核.md、frozen_protocol.json（协议冻结v1.0）
[t4统计] metrics.csv / unit_metrics.csv 由 t4_stats.py 独立重算生成（先种子后机组等权，冻结evaljoint口径）
       E1全部重算校验通过（final(mean/ensemble)==unit重算，stage5交叉核对<1e-9）
[状态] COMPLETE。failed_tasks.csv 空（无失败任务）。

== verification.txt（原文嵌入）==
{verif}
== E1_audit_results.json 检查清单（{len(ea['checks'])}项）==
{checks_lines}
"""
(J / 'progress.log').write_text(progress, encoding='utf-8')
(J / 'failed_tasks.csv').write_text(FAILED_HEADER, encoding='utf-8')
cfg = {
    'stage': 'E1复核验证（joint_1224）',
    'generated_by': 'integrator (t4)', 'generated_date': TODAY,
    'nature': '归档配置快照：冻结协议全文 + 关键脚本/证据SHA256；不改动任何原始证据',
    'frozen_protocol_sha256': sha(J / 'frozen_protocol.json'),
    'frozen_protocol': fp,
    'models': ['base', 'q', 'c', 'both', 'jointReg(ensemble-only)'],
    'seeds': [42, 123, 789],
    'key_script_sha256': {n: sha(J / n) for n in ['measures.py', 'evaljoint.py', 'joint.py', 'feat.py', 'audit_e1.py', 'verify.py']},
    'audit': {'n_checks': len(ea['checks']), 'failed': ea['failed'], 'recomputed_csvs': ea['recomputed_csvs'],
              'audit_results_sha256': sha(J / 'E1_audit_results.json')},
    'aggregation': 'evaljoint.py groupby(family,model,type).mean(skipna)；先种子后机组等权（NaN-free列两序等价）；hours参考only',
    'evidence_manifest': 'SHA256SUMS.txt（201项与服务器逐一相符 + t1本地审计产物 + t4归档件）',
}
(J / 'config_snapshot.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
print('E1 artifacts written: progress.log, failed_tasks.csv, config_snapshot.json')

# ---------------- E2 ----------------
console = (E2 / 'e2_summary_console.log').read_text(encoding='utf-8', errors='replace')
lock = json.load(open(E2 / 'lock_conditions.json', encoding='utf-8'))
key_lines = [l for l in console.splitlines() if any(k in l for k in ['cross-check', 'integrity', 're-verified', 'criteria', 'HOLD', 'alarm_candidates', 'status.json'])]
progress2 = f"""# e2_decision_1224 / E2公平比较+方案决策 阶段 progress.log
# 性质：t4归档整合索引（{TODAY}，integrator）。原始控制台记录 e2_summary_console.log 原样保留。
# 阶段：E2公平比较汇总 + 方案决策文件 + 锁定条件评估（t3 auditor）

[t3] e2_summary.py（CPU，只读归档）：统一冻结协议 measures.score 先种子后机组等权
     输入：joint_1224/final.csv(mean) + stage5_1224/methods.csv + e8_1224/e8_methods.csv(e8/e8orig,mean) + age_1224/summary.csv等
     交叉核对：stage5 vs final.csv full-zero/full-scale 最大差 6.9e-10
     E8完整性：methods(mean)==unit三种子等权聚合、ensemble单独核对、summary.json一致、9文件SHA256复核
     产出：e2_comparison.csv e2_criteria.csv e2_age_protocol.csv lock_conditions.json 方案决策文件_20261224.md
[决策] 独立验证 HOLD（不放行54任务）；六条锁定条件形式均满足但结构固定被E2选择标准+age预注册门控阻塞；labels前置0/9 ready
[更正记录] 外接臂实为full-zero（任务文本chronos-fixed误标）；任务书§一外接DS02/DS04误差混用age-ensemble口径，统一为mean口径
[t4] 独立重算（t4_stats.py）：E2 comparison==重构（差0）、criteria矩阵一致、lock main_metrics一致（差0）、
     四方案unit_metrics等权==metrics（NaN-free列）；metrics.csv / unit_metrics.csv 生成
[状态] COMPLETE。failed_tasks.csv 空（e2_summary.py全部断言通过，无失败任务）。

== e2_summary_console.log 关键行（原文摘录）==
{chr(10).join(key_lines)}
"""
(E2 / 'progress.log').write_text(progress2, encoding='utf-8')
(E2 / 'failed_tasks.csv').write_text(FAILED_HEADER, encoding='utf-8')
inputs = {
    'joint_1224/final.csv': J / 'final.csv', 'joint_1224/final_unit.csv': J / 'final_unit.csv',
    'joint_1224/frozen_protocol.json': J / 'frozen_protocol.json', 'joint_1224/measures.py': J / 'measures.py',
    'joint_1224/evaljoint.py': J / 'evaljoint.py',
    'stage5_1224/methods.csv': ROOT / 'stage5_1224' / 'methods.csv', 'stage5_1224/units.csv': ROOT / 'stage5_1224' / 'units.csv',
    'e8_1224/e8_methods.csv': ROOT / 'e8_1224' / 'e8_methods.csv', 'e8_1224/e8_unit.csv': ROOT / 'e8_1224' / 'e8_unit.csv',
    'e8_1224/e8_summary.json': ROOT / 'e8_1224' / 'e8_summary.json', 'e8_1224/E8_PROTOCOL.md': ROOT / 'e8_1224' / 'E8_PROTOCOL.md',
    'age_1224/summary.csv': ROOT / 'age_1224' / 'summary.csv', 'age_1224/noise_summary.csv': ROOT / 'age_1224' / 'noise_summary.csv',
    'age_1224/status.json': ROOT / 'age_1224' / 'status.json',
    'e2_decision_1224/e2_summary.py': E2 / 'e2_summary.py',
}
cfg2 = {
    'stage': 'E2公平比较汇总+方案决策+锁定条件评估（e2_decision_1224）',
    'generated_by': 'integrator (t4)', 'generated_date': TODAY,
    'decision': {'date': lock['decision_date'], 'independent_validation': lock['independent_validation'],
                 'lock_released_recommended': lock['lock_released_recommended'],
                 'formally_all_six_met': lock['formally_all_six_met'], 'hold_reasons': lock['hold_reasons'],
                 'unlock_paths': lock['unlock_paths']},
    'criteria_definitions': {
        'c1': '四组dynerr不劣于对照（<= +1e-9）', 'c2': '至少两组dynerr改善（< -1e-9）',
        'c3': 'DS02和DS04 fp100不增加', 'c4': '至少一组N-CMAPSS和一组AGTF30 clean10提高'},
    'aggregation': '冻结evaljoint口径：groupby(family,model,type).mean(skipna)；先种子后机组等权（NaN-free列两序等价）；hours参考only（混合检出按已检出(unit,seed)行均值）',
    'input_sha256': {k: sha(v) for k, v in inputs.items()},
    'six_conditions': lock['six_conditions'],
    'evidence_manifest': 'SHA256SUMS.txt',
}
(E2 / 'config_snapshot.json').write_text(json.dumps(cfg2, ensure_ascii=False, indent=1), encoding='utf-8')
print('E2 artifacts written: progress.log, failed_tasks.csv, config_snapshot.json')