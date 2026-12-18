# -*- coding: utf-8 -*-
"""P0-C Part A：G5 192份CPU输出逐数据集协议审计表。
记录原始分区/采样单位/窗长/单位边界/正例判据/晚段划分/正负例数/空集；
核验连续异常段不跨机组/文件（重建组边界，比对存档yl与逐组中点yl）；
FD002 majority vs any两种窗标签是否相同；Zenodo负例数；UCI525 153窗87正例。
"""
import os, sys, io, json, importlib.util
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(BASE)
if os.path.isdir("/root/autodl-tmp"):  # 服务器模式（数据在服务器）
    G5SCRIPT = "/root/autodl-tmp/logs_results/g5_cpu_baselines/g5_cpu_baselines.py"
    CB = "/root/autodl-tmp/logs_results/g5_cpu_baselines"
    OUTDIR = "/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_external_audit"
else:
    G5 = os.path.join(RES, "G5_协议审计与CPU基线_2026-12-17")
    G5SCRIPT = os.path.join(G5, "scripts", "g5_cpu_baselines.py")
    CB = os.path.join(G5, "cpu_baselines")
    OUTDIR = BASE
os.makedirs(OUTDIR, exist_ok=True)
spec = importlib.util.spec_from_file_location("g5cb", G5SCRIPT)
g5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g5)

DS_LIST = g5.DS_LIST
SEEDS = g5.SEEDS; DEFAULT = g5.DEFAULT_SEEDS
LABEL_NOTE = {
    "fd001": "寿命后30%伪标签(y[int(n*0.7):]=1)，majority窗标签", "fd002": "同FD001",
    "fd003": "同FD001", "fd004": "同FD001；多工况6regime单独报",
    "fdi": "注入故障fon=(fault_a+b+c)>0，官方train/test机组，majority窗标签",
    "skab": "真实anomaly标注，majority窗标签",
    "uci525_noco": "CO>全序列P95伪标签，any窗标签（窗内任一点越界）",
    "zenodo_t1": "寿命后30%伪标签，majority窗标签", "zenodo_t2": "同T1", "zenodo_t3": "同T1（完全分离仅情形说明）",
    "hai_2007": "官方test真实Attack>0标签，majority窗标签", "hai_2103": "同20.07", "hai_2204": "同20.07"}
PARTITION = {
    "fd001": "train_FD001.txt单文件100机组", "fd002": "train_FD002.txt单文件260机组",
    "fd003": "train_FD003.txt单文件100机组", "fd004": "train_FD004.txt单文件249机组(6工况)",
    "fdi": "FDI-Bench/DS04/parquet train.parquet+test.parquet",
    "skab": "SKAB/data/valve1/*.csv 16文件", "uci525_noco": "gt_industrial/uci525/gt_201*.csv 5文件按时间拼接",
    "zenodo_t1": "Data_repositry.xlsx sheet0单series", "zenodo_t2": "sheet1单series", "zenodo_t3": "sheet2单series",
    "hai_2007": "hai-20.07/train*.csv+test*.csv官方划分", "hai_2103": "hai-21.03官方划分", "hai_2204": "hai-22.04官方划分"}
SAMPLING = {
    "fd001": "机组(engine)", "fd002": "机组", "fd003": "机组", "fd004": "机组",
    "fdi": "机组(engine_id×split)", "skab": "文件", "uci525_noco": "时间窗(跨文件拼接)",
    "zenodo_t1": "时间窗(单series)", "zenodo_t2": "时间窗", "zenodo_t3": "时间窗",
    "hai_2007": "官方train/test块", "hai_2103": "官方块", "hai_2204": "官方块"}

table = []; issues = []
for ds in DS_LIST:
    groups, n_feat, N_W, ds_name = g5.LOADERS[ds]()
    agw = {}
    for gname, (Xg, yg, Cg) in groups.items():
        ws, ls, cs = g5.build_windows(Xg, yg, Cg, "any" if ds == "uci525_noco" else "majority")
        if len(ws) > 0: agw[gname] = (ws, ls, cs)
    tr_w, va_w, te_w, split_mode = g5.make_split(ds, agw, 42)
    # 组边界（te_w按组顺序拼接）
    bounds = []; pos = 0
    if ds.startswith("fd0"):
        gnames = list(agw.keys()); n_tr = int(len(gnames) * 0.65)
        test_groups = gnames[n_tr:]
    elif ds == "skab":
        gnames = list(agw.keys()); n_tr = int(len(gnames) * 0.75)
        test_groups = gnames[n_tr:]
    elif ds == "fdi":
        test_groups = [g for g in agw if g.startswith("test_")]
    elif ds.startswith("hai"):
        test_groups = ["test_0"]
    elif ds == "uci525_noco":
        test_groups = list(agw.keys())  # 时间拼接，组=文件
    else:
        test_groups = ["series"]
    # te_w构造顺序核对：fd/skab按test_groups顺序；fdi按gnames中test_顺序；uci按items顺序（文件序）
    y = np.array([it[1] for it in te_w])
    yl_saved = g5.late_labels(y)
    # 逐组中点晚段标签
    yl_bygroup = np.zeros(len(y), bool)
    idx = 0; group_sizes = []
    for gname in test_groups:
        ws, ls, cs = agw[gname]
        if ds == "uci525_noco":
            # uci的te_w是全部items[i2:]，跨文件连续；按文件窗数切分
            n_all = len(ls)
            # 该文件在拼接中的测试窗数需按全局i2切——改用累计偏移
            pass
        group_sizes.append((gname, len(ls)))
    # 通用：按te_w中窗口对象身份定位组边界
    obj_group = {}
    for gname in test_groups:
        for w in agw[gname][0]:
            obj_group[id(w)] = gname
    gseq = [obj_group.get(id(it[0]), "?") for it in te_w]
    # 连续异常段
    runs = []; in_run = False
    for i in range(len(y) + 1):
        if i < len(y) and y[i] == 1:
            if not in_run: st = i; in_run = True
        else:
            if in_run: runs.append((st, i)); in_run = False
    cross = [(a, b) for a, b in runs if len(set(gseq[a:b])) > 1]
    # 逐组中点yl
    yl_g = np.zeros(len(y), bool)
    for gname in dict.fromkeys(gseq):
        m = np.array([g == gname for g in gseq])
        yy = y[m]
        ll = g5.late_labels(yy)
        yl_g[m] = ll
    diff_late = int((yl_g != yl_saved).sum())
    # 存档npz核对（seed42各方法y一致）
    npz_y = None; npz_yl = None
    for m in (["mad"] if ds.startswith("fd0") else []) + ["pca"]:
        p = os.path.join(CB, f"{ds}_s42_{m}.npz")
        if os.path.exists(p):
            z = np.load(p); npz_y = z["y"]; npz_yl = z["yl"]; break
    y_match = bool(npz_y is not None and np.array_equal(npz_y, y))
    yl_match = bool(npz_yl is not None and np.array_equal(npz_yl, yl_saved))
    n_pos = int(y.sum()); n_neg = int(len(y) - n_pos)
    # FD002两种窗标签
    fd002_same = None
    if ds == "fd002":
        ys_any = []
        for gname in test_groups:
            Xg, yg, Cg = groups[gname]
            ws, ls, cs = g5.build_windows(Xg, yg, Cg, "any")
            ys_any += ls
        fd002_same = bool(np.array_equal(np.array(ys_any), y))
    rec = {"dataset": ds, "ds_name": ds_name, "original_partition": PARTITION[ds],
           "sampling_unit": SAMPLING[ds], "W": 60, "STR": 60, "split": split_mode,
           "n_groups_total": len(agw), "n_test_groups": len(test_groups),
           "unit_boundary": "构窗逐组进行，窗口不跨机组/文件（构造保证）",
           "positive_criterion": LABEL_NOTE[ds],
           "late_definition": "连续异常段中点起为晚段（存档yl，拼接向量上计算）",
           "n_test": len(y), "n_pos": n_pos, "n_neg": n_neg,
           "empty_set": (n_pos == 0 or n_neg == 0),
           "n_anomaly_runs": len(runs), "cross_unit_runs": len(cross),
           "late_label_diff_if_per_group": diff_late,
           "npz_y_match": y_match, "npz_yl_match": yl_match,
           "seeds": SEEDS.get(ds, DEFAULT),
           "n_baselines": 6 if ds.startswith("fd0") else 5}
    if fd002_same is not None: rec["fd002_majority_equals_any"] = fd002_same
    table.append(rec)
    if cross: issues.append(f"{ds}: {len(cross)}个连续异常段跨机组/文件，逐组晚段标签与存档差{diff_late}窗")
    if not y_match or not yl_match: issues.append(f"{ds}: npz标签与重建不一致")
    print(f"{ds}: n={len(y)} pos={n_pos} neg={n_neg} runs={len(runs)} cross={len(cross)} late_diff={diff_late} npz_ok={y_match and yl_match}"
          + (f" fd002_same={fd002_same}" if fd002_same is not None else ""))

json.dump({"table": table, "issues": issues}, open(os.path.join(OUTDIR, "g5_protocol_table.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("ISSUES:", issues if issues else "none")
