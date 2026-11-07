# -*- coding: utf-8 -*-
"""全库内容级完整性审计（不只比字节数）
   .h5 -> h5py 打开+key结构   .mat -> scipy.io.loadmat   .csv -> 解析行列数
   .gz -> gzip 读到末尾        .rar -> 7z t CRC           .xlsx -> openpyxl sheet
   结果写成 JSON 台账，供论文数据章引用。"""
import os, sys, io, json, gzip, zipfile, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
D = r"d:\development\paper\data"
SZ = r"C:\Program Files\7-Zip\7z.exe"
import subprocess
R = {}          # 结果
def rec(cat, name, ok, detail):
    R.setdefault(cat, []).append({"name": name, "ok": bool(ok), "detail": str(detail)[:200]})
    print(f"  {'✅' if ok else '❌'} {name:<46} {str(detail)[:110]}")

def sec(t): print("\n" + "="*94 + f"\n{t}\n" + "="*94)
def P(*a): return os.path.join(D, *a)

# ============ 01 燃机与涡扇仿真 ============
sec("01_燃机与涡扇仿真 / N-CMAPSS  (h5py 打开 + 17 key 结构)")
import h5py
ds = P("01_燃机与涡扇仿真", "N-CMAPSS", "data_set")
EXPECT_KEYS = 17
for f in sorted(os.listdir(ds)):
    if not f.endswith(".h5"): continue
    fp = os.path.join(ds, f)
    try:
        with h5py.File(fp, "r") as h:
            k = sorted(h.keys())
            shapes = {x: h[x].shape for x in ["X_s_test", "Y_test"] if x in h}
        rec("N-CMAPSS", f, len(k) == EXPECT_KEYS, f"{len(k)} keys, {shapes}")
    except Exception as e:
        rec("N-CMAPSS", f, False, f"{type(e).__name__}: {str(e)[:90]}")
ph = P("01_燃机与涡扇仿真", "N-CMAPSS", "PHM2021")
for f in sorted(os.listdir(ph)):
    fp = os.path.join(ph, f)
    try:
        with h5py.File(fp, "r") as h: k = sorted(h.keys())
        rec("N-CMAPSS/PHM2021", f, len(k) > 0, f"{len(k)} keys: {k[:6]}")
    except Exception as e:
        rec("N-CMAPSS/PHM2021", f, False, f"{type(e).__name__}: {str(e)[:80]}")

sec("01 / C-MAPSS  (文本解析 train/test/RUL)")
cm = P("01_燃机与涡扇仿真", "C-MAPSS")
for f in sorted(os.listdir(cm)):
    if not f.endswith(".txt"): continue
    fp = os.path.join(cm, f)
    try:
        with open(fp, encoding="utf-8", errors="replace") as fh:
            lines = [l for l in fh.read().strip().split("\n") if l.strip()]
        nc = len(lines[0].split()) if lines else 0
        rec("C-MAPSS", f, len(lines) > 0, f"{len(lines)} 行 × {nc} 列")
    except Exception as e:
        rec("C-MAPSS", f, False, f"{type(e).__name__}")

sec("01 / geared-turbofan-sysid  (scipy.io.loadmat 逐个)")
import scipy.io as sio
gt = P("01_燃机与涡扇仿真", "geared-turbofan-sysid")
mats = sorted(f for f in os.listdir(gt) if f.endswith(".mat"))
gbad = []
for m in mats:
    try:
        d = sio.loadmat(os.path.join(gt, m))
        k = [x for x in d if not x.startswith("__")]
        npts = max((d[x].shape[0] for x in k if hasattr(d[x], "shape")), default=0)
    except Exception as e:
        gbad.append((m, str(e)[:50])); npts = 0
rec("GT-SysID", f"{len(mats)} 个 .mat 批量校验", not gbad,
    f"{len(mats)-len(gbad)}/{len(mats)} 可读" + (f"; 失败 {gbad[:3]}" if gbad else ""))
# 长瞬态单独报
for t in ["687200104111158_out.mat", "687200104111637_out.mat", "687200104120604_out.mat"]:
    fp = os.path.join(gt, t)
    if os.path.exists(fp):
        d = sio.loadmat(fp); k = [x for x in d if not x.startswith("__")]
        rec("GT-SysID/长瞬态", t, "time" in k, f"{d['time'].shape[0]} 点, keys={k}")

sec("01 / turbofan-sensor-fdi-bench  (metadata JSON + raw_csv 抽样解析)")
fb = P("01_燃机与涡扇仿真", "turbofan-sensor-fdi-bench")
for s in ["DS01", "DS02", "DS03", "DS04"]:
    sp = os.path.join(fb, s)
    if not os.path.isdir(sp): continue
    try:
        with open(os.path.join(sp, "metadata", "suite_metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
        # raw_csv 抽样
        rc = os.path.join(sp, "raw_csv")
        sample = None
        if os.path.isdir(rc):
            for r_, _, fs_ in os.walk(rc):
                cs = [x for x in fs_ if x.endswith(".csv")]
                if cs: sample = os.path.join(r_, sorted(cs)[0]); break
        nrows = ncol = 0
        if sample:
            with open(sample, encoding="utf-8", errors="replace") as f:
                head = f.readline().strip().split(",")
                ncol = len(head); nrows = 1 + sum(1 for _ in f)
        obs = [c for c in (head if sample else []) if c.endswith("_obs")]
        tru = [c for c in (head if sample else []) if c.endswith("_truth")]
        ok = meta.get("total_engines", 0) > 0 and ncol > 0
        rec("FDI-Bench", s, ok,
            f"{meta.get('total_engines')} 台/{meta.get('cycles_per_engine')} cycles; 抽样csv {nrows}行×{ncol}列; obs={len(obs)} truth={len(tru)}")
    except Exception as e:
        rec("FDI-Bench", s, False, f"{type(e).__name__}: {str(e)[:80]}")

# ============ 02 真实燃机与电厂 ============
sec("02_真实燃机与电厂  (CSV/XLSX/TXT 解析)")
r2 = P("02_真实燃机与电厂")
def check_csv(fp, label, cat="02_真实燃机"):
    try:
        with open(fp, encoding="utf-8", errors="replace") as f:
            head = f.readline().strip()
            n = 1 + sum(1 for _ in f)
        sep = "," if "," in head else ("\t" if "\t" in head else None)
        nc = len(head.split(sep)) if sep else 0
        rec(cat, label, n > 1 and nc > 0, f"{n} 行 × {nc} 列")
        return n, nc
    except Exception as e:
        rec(cat, label, False, f"{type(e).__name__}: {str(e)[:70]}"); return 0, 0

tot525 = 0
for f in sorted(os.listdir(os.path.join(r2, "UCI525_燃机CO_NOx排放_2011-2015"))):
    n, c = check_csv(os.path.join(r2, "UCI525_燃机CO_NOx排放_2011-2015", f), f"UCI525/{f}")
    tot525 += n - 1
print(f"     UCI525 五年合计数据行: {tot525}")
check_csv(os.path.join(r2, "Petrobras", "Petrobras_DataSet.csv"), "Petrobras/Petrobras_DataSet.csv")
check_csv(os.path.join(r2, "UCI294_联合循环电厂CCPP", "ccpp.csv"), "UCI294/ccpp.csv")
# CODLAG 是空白分隔
cd = os.path.join(r2, "UCI316_CODLAG舰船燃机推进", "UCI CBM Dataset", "data.txt")
try:
    with open(cd, encoding="utf-8", errors="replace") as f:
        lines = [l for l in f.read().strip().split("\n") if l.strip()]
    nc = len(lines[0].split())
    rec("02_真实燃机", "UCI316_CODLAG/data.txt", len(lines) > 11000 and nc == 18, f"{len(lines)} 行 × {nc} 列")
except Exception as e:
    rec("02_真实燃机", "UCI316_CODLAG/data.txt", False, str(e)[:70])
# Zenodo xlsx
zx = os.path.join(r2, "Zenodo22237139_三台燃机环境功率", "Data_repository.xlsx")
try:
    import openpyxl
    wb = openpyxl.load_workbook(zx, read_only=True)
    info = {sn: wb[sn].max_row for sn in wb.sheetnames}
    rec("02_真实燃机", "Zenodo三机组/Data_repository.xlsx", len(info) == 3, f"3 sheet 行数={info}")
except Exception as e:
    rec("02_真实燃机", "Zenodo三机组/Data_repository.xlsx", False, f"{type(e).__name__}: {str(e)[:60]}")

# ============ 03 PHM ============
sec("03_PHM挑战赛多机型  (目录结构 + 抽样解析)")
ph_dir = P("03_PHM挑战赛多机型", "PHM2024_2025多机型")
for sub in sorted(os.listdir(ph_dir)):
    sp = os.path.join(ph_dir, sub)
    if not os.path.isdir(sp): continue
    fs = []
    for r_, _, f_ in os.walk(sp):
        fs += [os.path.join(r_, x) for x in f_]
    exts = {}
    for x in fs: exts[os.path.splitext(x)[1].lower()] = exts.get(os.path.splitext(x)[1].lower(), 0) + 1
    # 抽样打开一个 csv
    samp = next((x for x in fs if x.lower().endswith(".csv")), None)
    detail = f"{len(fs)} 文件, 扩展名 {exts}"
    ok = len(fs) > 0
    if samp:
        try:
            with open(samp, encoding="utf-8", errors="replace") as f:
                h = f.readline().strip(); nr = 1 + sum(1 for _ in f)
            detail += f"; 抽样 {os.path.basename(samp)} {nr}行×{len(h.split(','))}列"
        except Exception as e:
            ok = False; detail += f"; 抽样失败 {type(e).__name__}"
    rec("03_PHM", sub, ok, detail)

# ============ 04 通用基准 ============
sec("04_通用时序异常检测基准  (抽样解析 csv)")
b4 = P("04_通用时序异常检测基准")
random.seed(42)
for sub in ["TSB-AD-M", "TSB-AD-U", "TSB-UAD-Public"]:
    sp = os.path.join(b4, sub)
    allf = []
    for r_, _, f_ in os.walk(sp):
        allf += [os.path.join(r_, x) for x in f_ if x.lower().endswith(".csv")]
    samp = random.sample(allf, min(6, len(allf)))
    bad = []
    for x in samp:
        try:
            with open(x, encoding="utf-8", errors="replace") as f:
                h = f.readline(); n = 1 + sum(1 for _ in f)
            if n < 2: bad.append((os.path.basename(x), "空"))
        except Exception as e:
            bad.append((os.path.basename(x), type(e).__name__))
    rec("04_基准", sub, not bad, f"{len(allf)} 个 csv, 抽样 {len(samp)} 个解析{'全部成功' if not bad else f', 失败{bad}'}")
    if sub == "TSB-UAD-Public":
        cats = sorted([c for c in os.listdir(sp) if os.path.isdir(os.path.join(sp, c))])
        rec("04_基准", "TSB-UAD-Public 类别", len(cats) == 18, f"{len(cats)} 类: {cats}")

# ============ 05 轴承振动 ============
sec("05_轴承振动高频 / CWRU + Ottawa  (scipy.io.loadmat 逐个)")
for name, expect in [("CWRU_轴承故障", 161), ("Ottawa_变转速轴承", 60)]:
    bp = os.path.join(P("05_轴承振动高频"), name)
    ms = sorted(f for f in os.listdir(bp) if f.endswith(".mat"))
    bad = []
    for m in ms:
        try: sio.loadmat(os.path.join(bp, m))
        except Exception as e: bad.append((m, str(e)[:45]))
    rec("05_轴承", name, len(ms) == expect and not bad,
        f"{len(ms)}/{expect} 个 .mat, loadmat 失败 {len(bad)}" + (f" {bad[:3]}" if bad else ""))

sec("05 / XJTU-SY  (抽样 csv 解析 + 目录结构)")
xj = P("05_轴承振动高频", "XJTU-SY_全寿命轴承", "XJTU-SY_Bearing_Datasets")
conds = sorted([c for c in os.listdir(xj) if os.path.isdir(os.path.join(xj, c))])
tot_csv = 0; badx = []
for c in conds:
    cp = os.path.join(xj, c)
    bs = sorted([b for b in os.listdir(cp) if os.path.isdir(os.path.join(cp, b))])
    for b in bs:
        bp = os.path.join(cp, b)
        cs = [f for f in os.listdir(bp) if f.endswith(".csv")]
        tot_csv += len(cs)
        if cs:
            try:
                with open(os.path.join(bp, sorted(cs)[0]), encoding="utf-8", errors="replace") as f:
                    h = f.readline().strip(); n = 1 + sum(1 for _ in f)
                if n < 32000: badx.append((f"{c}/{b}/{sorted(cs)[0]}", f"仅{n}行"))
            except Exception as e:
                badx.append((f"{c}/{b}", type(e).__name__))
rec("05_轴承", "XJTU-SY 结构", len(conds) == 3 and not badx,
    f"{len(conds)} 工况, {tot_csv} csv, 首文件行数异常 {len(badx)}" + (f" {badx[:3]}" if badx else ""))

sec("05 / Paderborn  (7z t CRC 逐个)")
pbp = P("paderborn")
if os.path.isdir(pbp):
    rars = sorted(f for f in os.listdir(pbp) if f.endswith(".rar"))
    badr = []
    for f in rars:
        r = subprocess.run([SZ, "t", os.path.join(pbp, f)], capture_output=True, text=True, errors="replace")
        if not (r.returncode == 0 and "Everything is Ok" in r.stdout): badr.append(f)
    rec("05_轴承", f"Paderborn {len(rars)} 个 rar", not badr,
        f"7z t 全部通过" if not badr else f"失败 {badr}")
else:
    pbp2 = P("05_轴承振动高频", "Paderborn_轴承损伤")
    rec("05_轴承", "Paderborn", os.path.isdir(pbp2), "已归位" if os.path.isdir(pbp2) else "目录缺失")

# ============ 06 多源异构 ============
sec("06_多源异构ICS与日志 / HAI  (gzip 读到末尾)")
hai = P("06_多源异构ICS与日志", "HAI_工控ICS测试床")
gzok = gzbad = 0
for v in ["hai-20.07", "hai-21.03"]:
    vp = os.path.join(hai, v)
    if not os.path.isdir(vp): continue
    for f in sorted(os.listdir(vp)):
        if not f.endswith(".gz"): continue
        try:
            with gzip.open(os.path.join(vp, f), "rb") as g:
                n = 0
                while g.read(1 << 22): n += 1
            gzok += 1
        except Exception:
            gzbad += 1
rec("06_多源", "HAI .csv.gz", gzbad == 0, f"{gzok} 个 gz 读到末尾全部完整, 失败 {gzbad}")
# LFS 指针状态
lfs = []
for v in ["hai-22.04", "hai-23.05", "haiend-23.05"]:
    vp = os.path.join(hai, v)
    if os.path.isdir(vp):
        fs = [f for f in os.listdir(vp) if os.path.isfile(os.path.join(vp, f))]
        ptr = [f for f in fs if os.path.getsize(os.path.join(vp, f)) < 1000]
        lfs.append(f"{v}:{len(fs)}文件/{len(ptr)}指针")
rec("06_多源", "HAI LFS 状态", False, "不可用(已知): " + ", ".join(lfs))
lh = P("06_多源异构ICS与日志", "LogHub")
for f in sorted(os.listdir(lh)):
    fp = os.path.join(lh, f)
    with open(fp, encoding="utf-8", errors="replace") as fh: n = sum(1 for _ in fh)
    rec("06_多源", f"LogHub/{f}", n > 1000, f"{n} 行")

# ============ 07 工具 ============
sec("07_燃机仿真工具与代码  (关键文件存在性)")
for tool, key in [("NASA_T-MATS_Simulink热力学模型", None), ("NASA_pyCycle_Python热力循环", None)]:
    tp = P("07_燃机仿真工具与代码", tool)
    n = sum(len(f) for _, _, f in os.walk(tp))
    has_git = os.path.isdir(os.path.join(tp, ".git"))
    rec("07_工具", tool, n > 100, f"{n} 文件, git仓库={has_git}")

# ============ 汇总 ============
sec("审计汇总")
tot = sum(len(v) for v in R.values())
okc = sum(1 for v in R.values() for x in v if x["ok"])
print(f"  检查项 {tot}, 通过 {okc}, 未通过 {tot-okc}")
print("\n  未通过项明细:")
for cat, items in R.items():
    for x in items:
        if not x["ok"]:
            print(f"    [{cat}] {x['name']}: {x['detail']}")
with open(r"C:\Users\weixw\AppData\Local\Temp\opencode\audit_result.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(f"\n  结果已写 audit_result.json")
