# -*- coding: utf-8 -*-
"""全文图件保真清晰化：复用原脚本，仅将 PDF 字体改为 TrueType (Type 42)。

所有输出均写入本目录 generated，不覆盖原 PNG/PDF。N-CMAPSS 四图沿用
原 crop_nc_lr.py 的自动裁边算法，但直接裁切矢量 PDF，而不是裁切位图。
"""
from __future__ import annotations

import json
import os
import runpy
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pymupdf
from PIL import Image

P = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis")
F = P / "figures"
BASE = F / "clarity_2026-11-28"
OUT = BASE / "generated"
OUT.mkdir(parents=True, exist_ok=True)

_original_savefig = Figure.savefig


def savefig_with_pdf(self, fname, *args, **kwargs):
    """重定向 PNG，避免原图被覆盖；同步以 TrueType 字体输出 PDF。"""
    target = OUT / Path(fname).name
    result = _original_savefig(self, target, *args, **kwargs)
    if target.suffix.lower() == ".png":
        pdf_kwargs = dict(kwargs)
        pdf_kwargs["format"] = "pdf"
        _original_savefig(self, target.with_suffix(".pdf"), *args, **pdf_kwargs)
    return result


Figure.savefig = savefig_with_pdf
RESULTS = {}


def run_script(key: str, path: Path, replacements=None, cwd=None):
    old_cwd = Path.cwd()
    try:
        text = path.read_text(encoding="utf-8")
        for old, new in (replacements or []):
            if old not in text:
                raise RuntimeError(f"路径替换目标不存在: {old}")
            text = text.replace(old, new)
        if cwd:
            os.chdir(cwd)
        ns = {"__name__": "__main__", "__file__": str(path)}
        exec(compile(text, str(path), "exec"), ns)
        RESULTS[key] = "ok"
        print(f"EXPORT_OK {key}", flush=True)
    except Exception as exc:
        RESULTS[key] = f"ERROR: {exc}"
        print(f"EXPORT_ERROR {key}: {exc}", flush=True)
        traceback.print_exc()
    finally:
        os.chdir(old_cwd)
        plt.close("all")


# 2-2、2-5、3-2、5-1、5-7、5-8、5-9、5-11：直接复用当前源脚本。
run_script("2-2", F / "generate_fig_sensor_channels_v3.py")
run_script("2-5", F / "generate_fig_degradation_v2.py")
run_script("3-2", F / "draw_seed_stability_v5.py")
run_script("5-1", F / "generate_chapter5_figs.py", cwd=OUT)
run_script(
    "5-2", F / "draw_threshold_joint.py",
    replacements=[("1-中期考核\\实验数据", "1-中期考核\\03_实验数据")],
)
run_script("5-7", Path(r"D:\Development\paper\code\results\figures\gen_chronos_film_ablation.py"))
run_script("5-8", F / "gen_fdi_aero_gt_fig.py")
run_script("5-9", F / "gen_3w_transition.py")
run_script("5-11", F / "gen_fig_n01_evidence.py")

# N-CMAPSS：不执行文件末尾的 main，修正历史数据目录后逐图调用。
try:
    nc_path = Path(r"D:\Development\paper\data\main\N-CMAPSS\data_set\redesign\nc_plots.py")
    nc = runpy.run_path(str(nc_path), run_name="nc_source")
    # runpy 返回值与函数 globals 可能不是同一个字典，直接修正式函数命名空间。
    nc_global = nc["save"].__globals__
    nc_global["D"] = r"D:\Development\paper\data\main\N-CMAPSS\data_set"
    nc_global["OUT"] = str(OUT)
    for key, func in (("2-3", "fig_nc05"), ("2-4", "fig_nc03"),
                      ("2-6", "fig_nc01"), ("2-7", "fig_nc02")):
        try:
            nc_global["style"]()
            nc_global[func]()
            RESULTS[key] = "ok"
            print(f"EXPORT_OK {key}", flush=True)
        except Exception as exc:
            RESULTS[key] = f"ERROR: {exc}"
            print(f"EXPORT_ERROR {key}: {exc}", flush=True)
            traceback.print_exc()
        finally:
            plt.close("all")
except Exception as exc:
    print(f"NC_IMPORT_ERROR: {exc}", flush=True)
    traceback.print_exc()


def bands(flags):
    out, start, cur = [], 0, flags[0]
    for i in range(1, len(flags)):
        if flags[i] != cur:
            out.append((start, i - 1, cur))
            start, cur = i, flags[i]
    out.append((start, len(flags) - 1, cur))
    return out


def crop_nc_pdf(source_stem: str, target_stem: str):
    """按原 PNG 的自动检测结果裁切 PDF；PAD 与原脚本一致。"""
    source_png = OUT / f"{source_stem}.png"
    source_pdf = OUT / f"{source_stem}.pdf"
    im = Image.open(source_png).convert("RGB")
    w, h = im.size
    g = im.convert("L")
    px = g.load()
    rowflags = [any(px[x, y] < 240 for x in range(0, w, 2)) for y in range(h)]
    rb = bands(rowflags)
    top = rb[2][1] + 1
    bottom = rb[-2][0]
    colflags = [any(px[x, y] < 240 for y in range(top, bottom, 2)) for x in range(w)]
    cb = bands(colflags)
    keep = [b for b in cb if b[2]]
    pad = 18
    left = max(0, keep[0][0] - pad)
    right = min(w, keep[-1][1] + 1 + pad)

    doc = pymupdf.open(source_pdf)
    page = doc[0]
    r = page.rect
    clip = pymupdf.Rect(
        r.x0 + r.width * left / w,
        r.y0 + r.height * top / h,
        r.x0 + r.width * right / w,
        r.y0 + r.height * bottom / h,
    )
    page.set_cropbox(clip)
    target_pdf = OUT / f"{target_stem}.pdf"
    doc.save(target_pdf, garbage=4, deflate=True)
    doc.close()
    im.crop((left, top, right, bottom)).save(OUT / f"{target_stem}.png", optimize=True)
    print(f"CROP_OK {target_stem}: {(left, top, right, bottom)}", flush=True)


for source, target in (
    ("nc05_通道冗余结构", "fig-nc-redundancy"),
    ("nc03_工况主导度", "fig-nc-conditioning"),
    ("nc01_飞行包线与航段", "fig-nc-envelope"),
    ("nc02_退化与故障注入", "fig-nc-degradation"),
):
    try:
        crop_nc_pdf(source, target)
    except Exception as exc:
        RESULTS[target] = f"CROP_ERROR: {exc}"
        print(f"CROP_ERROR {target}: {exc}", flush=True)
        traceback.print_exc()

(BASE / "export_results.json").write_text(
    json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(RESULTS, ensure_ascii=False, indent=2), flush=True)
