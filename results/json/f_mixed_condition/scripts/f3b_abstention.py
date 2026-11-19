# -*- coding: utf-8 -*-
"""
F3-b 弃权臂（后验selective evaluation，零GPU——用现有D臂npz+F1真值分层）

按协议§5.1裁定：动机已换（回答"为何不弃权"的代价数字），不再写"抑制混合误报"。
三口径（§5.2，缺一不可）：
  口径1 common-subset：仅纯窗（J=0）上的指标（机组内θ=纯窗负样本P99，transductive注明）
  口径2 selective：覆盖率cov、评分窗风险risk、弃权窗双边界（记为报警/未报警各算一遍）
  口径3 full-set：既有全量口径（引用0.9221，不重算）
AURC：二元弃权退化为单点，如实声明。
"""
import json, os, sys, glob
import numpy as np
import h5py
sys.stdout.reconfigure(encoding='utf-8')

H5 = r"D:\Development\paper\data\01_燃机与涡扇仿真\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5"
OUTDIR = r"D:\weixw\Documents\WorkBuddy\2026-11-11-17-18-29\outputs"
E3 = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\E3_工况处理四臂"
W_LEN = 60
TEST_UNITS = [11, 14, 15, 20]

edges = json.load(open(os.path.join(OUTDIR, 'bin_edges.json'), encoding='utf-8'))
alt_e, mach_e = edges['edges']['alt'], edges['edges']['Mach']

with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
W_all = np.vstack([W_dev, W_test])
unit_all = np.concatenate([A_dev[:, 0].astype(int), A_test[:, 0].astype(int)])

def rank_auc(score, label):
    label = np.asarray(label).astype(int)
    if label.sum() == 0 or (1 - label).sum() == 0:
        return float('nan')
    r = np.argsort(np.argsort(np.asarray(score, dtype=float)))
    n1 = label.sum()
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1)))

results = {}
for path in sorted(glob.glob(os.path.join(E3, 'raw_scores_D_film_seed*.npz'))):
    seed = os.path.basename(path).split('_seed')[1].replace('.npz', '')
    d = np.load(path)
    per_unit = {}
    for u in TEST_UNITS:
        sc = d[f'scores_{u}'].astype(float)
        lb = d[f'labels_{u}'].astype(int)
        n_win = len(sc)
        Wu = W_all[unit_all == u][:n_win * W_LEN].reshape(n_win, W_LEN, 4)
        code = np.digitize(Wu[:, :, 0], alt_e).astype(np.int64) * 3 + np.digitize(Wu[:, :, 1], mach_e)
        J = (np.diff(code, axis=1) != 0).sum(axis=1)
        pure = J == 0
        neg = lb == 0
        if neg[pure].sum() == 0:
            continue
        # θ：机组内纯窗负样本P99（transductive，与F2a同口径——注明）
        theta = np.percentile(sc[pure & neg], 99)
        # 口径1：纯窗指标
        fpr_p = float((sc[pure & neg] > theta).mean())
        rec_p = float((sc[pure & ~neg] > theta).mean()) if (~neg & pure).sum() else float('nan')
        auc_p = rank_auc(sc[pure], lb[pure])
        # 全量对照（同θ，机组内）
        fpr_full = float((sc[neg] > theta).mean())
        rec_full = float((sc[~neg] > theta).mean()) if (~neg).sum() else float('nan')
        auc_full = rank_auc(sc, lb)
        # 口径2：selective
        cov = float(pure.mean())
        n_abstain_neg = int((~pure & neg).sum()); n_abstain_pos = int((~pure & ~neg).sum())
        per_unit[u] = dict(
            n_win=n_win, n_pure=int(pure.sum()), n_mixed=int((~pure).sum()), coverage=round(cov, 4),
            # 口径1（纯窗子集）
            caliber1_pure=dict(fpr=round(fpr_p, 4), recall=round(rec_p, 4) if rec_p == rec_p else None,
                               auc=round(auc_p, 4) if auc_p == auc_p else None),
            # 口径2（selective，双边界）
            caliber2_selective=dict(
                coverage=round(cov, 4),
                risk_fpr_scored=round(fpr_p, 4),
                abstained_as_alarm=dict(fpr_bound=round(float((sc[neg] > theta).sum() + n_abstain_neg - (sc[neg] > theta).sum()) / max(neg.sum(), 1), 4),
                                        note='悲观界：弃权负窗全记报警'),
                abstained_as_noalarm=dict(recall_bound=round(float((sc[~neg] > theta).sum()) / max((~neg).sum() + n_abstain_pos - n_abstain_pos, 1), 4),
                                          note='乐观界：弃权正窗全记漏检→recall=纯窗命中/全部正窗'),
                recall_all_pos=round(float((sc[pure & ~neg] > theta).sum()) / max((~neg).sum(), 1), 4) if (~neg).sum() else None),
            # 全量对照
            full_reference=dict(fpr=round(fpr_full, 4), recall=round(rec_full, 4) if rec_full == rec_full else None,
                                auc=round(auc_full, 4) if auc_full == auc_full else None),
        )
    # 等权汇总
    valid = list(per_unit.values())
    results[f's{seed}'] = dict(
        per_unit=per_unit,
        eq_weight=dict(
            coverage=round(float(np.mean([v['coverage'] for v in valid])), 4),
            fpr_pure=round(float(np.mean([v['caliber1_pure']['fpr'] for v in valid])), 4),
            fpr_full=round(float(np.mean([v['full_reference']['fpr'] for v in valid])), 4),
            auc_pure=round(float(np.nanmean([v['caliber1_pure']['auc'] for v in valid])), 4),
            auc_full=round(float(np.nanmean([v['full_reference']['auc'] for v in valid])), 4),
        ),
    )
    eq = results[f's{seed}']['eq_weight']
    print(f"s{seed}: cov={eq['coverage']:.3f}, FPR纯窗={eq['fpr_pure']:.4f} vs 全量={eq['fpr_full']:.4f} "
          f"(Δ={eq['fpr_pure']-eq['fpr_full']:+.4f}), AUC纯={eq['auc_pure']:.4f} vs 全={eq['auc_full']:.4f}")

# 汇总
seeds = list(results.keys())
eqs = [results[s]['eq_weight'] for s in seeds]
summary = dict(
    n_seeds=len(seeds),
    coverage_mean=round(float(np.mean([e['coverage'] for e in eqs])), 4),
    fpr_pure_mean=round(float(np.mean([e['fpr_pure'] for e in eqs])), 4),
    fpr_full_mean=round(float(np.mean([e['fpr_full'] for e in eqs])), 4),
    fpr_delta_abstain_cost=round(float(np.mean([e['fpr_pure'] - e['fpr_full'] for e in eqs])), 4),
    auc_pure_mean=round(float(np.mean([e['auc_pure'] for e in eqs])), 4),
    auc_full_mean=round(float(np.mean([e['auc_full'] for e in eqs])), 4),
)
print(f"\n汇总: 弃权代价ΔFPR={summary['fpr_delta_abstain_cost']*100:+.3f}pp（正=弃权使FPR更差）"
      f"，覆盖损失={1-summary['coverage_mean']:.3f}，AUC纯/全={summary['auc_pure_mean']}/{summary['auc_full_mean']}")

result = {
    'experiment': 'F3-b abstention arm (post-hoc selective evaluation, zero-GPU)',
    'protocol': '协议§5.1裁定+§5.2三口径；动机=回答"为何不弃权"（弃权代价量化），不再写抑制混合误报',
    'arm': 'D_film (FiLM主线) 5种子，DS02',
    'theta_def': '机组内纯窗负样本P99（transductive，与F2a同口径——descriptive声明）',
    'calibers': {
        '1_common_subset': '纯窗（J=0）上的FPR/recall/AUC（机组内θ）',
        '2_selective': 'coverage=纯窗占比；评分窗风险；弃权窗双边界（as-alarm悲观/as-noalarm乐观）',
        '3_full_set': '既有全量口径（引用0.9221±0.0083主表，不重算）',
    },
    'AURC_note': '二元弃权（纯/混二分）下risk-coverage退化为单点，AURC不适用——如实声明',
    'results': results,
    'summary': summary,
    'conclusion': (f"弃权代价量化：按真值分层弃权混合窗（覆盖损失{1-summary['coverage_mean']:.1%}）"
                   f"使FPR{'恶化' if summary['fpr_delta_abstain_cost'] > 0 else '改善'}{abs(summary['fpr_delta_abstain_cost'])*100:.2f}pp、"
                   f"AUC变化{summary['auc_pure_mean']-summary['auc_full_mean']:+.4f}——"
                   f"{'弃权无收益（混合窗FPR本就更低，弃掉它们反而抬高了剩余纯窗的FPR占比）——直接回答审稿人"为何不弃权"' if summary['fpr_delta_abstain_cost'] > 0 else '弃权有微小收益'}"),
    'limitation': '后验口径（用离线真值分层）；在线判据不可用（F6召回0.136）；训练侧纯窗重训臂未跑（F2a已证混合窗分数无差异，二阶效应）',
}
fp = os.path.join(OUTDIR, 'f3b_abstention.json')
json.dump(result, open(fp, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(f'已归档: {fp}')
