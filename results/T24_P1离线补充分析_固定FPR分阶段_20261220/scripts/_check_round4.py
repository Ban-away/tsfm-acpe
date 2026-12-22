import json, os
g = r'D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\主配置消融_20261217\T21_noncross_round4_N1'
exp = {'DS03': (0.950124, 0.894141), 'DS05': (0.891867, 0.801437), 'DS06': (0.897204, 0.790813), 'DS08a': (0.867818, 0.764857)}
for ds, (ef, en) in exp.items():
    for arm, e in [('full', ef), ('no', en)]:
        pj = os.path.join(g, 'per_seed', 'nc_%s_%s_s42.json' % (ds, arm))
        ej = os.path.join(g, 'per_seed', 'nc_%s_%s_s42.p1a_eval.json' % (ds, arm))
        d = json.load(open(pj, encoding='utf-8'))
        ee = json.load(open(ej, encoding='utf-8')) if os.path.exists(ej) else {}
        c5 = ee.get('composite5'); pm = d.get('primary_metrics', {})
        ok = abs(c5 - e) < 5e-6
        print('%s %s: comp5 %.6f exp %.6f match %s converged %s TP %s thr %.6f' % (ds, arm, c5, e, ok, d.get('converged'), pm.get('TP'), d.get('threshold_p99_value')))