# -*- coding: utf-8 -*-
"""Paderborn 收尾脚本（等 seg_dl.py 下载结束后运行）

做三件事：
  1. 逐个 7z t CRC 校验全部 .rar（内容级校验，不只比字节数 —— 见 数据集索引.md §3.5）
  2. 校验通过后清理 .parts / .segs_done 冗余分段
  3. 把 paderborn 移动归位到 05_轴承振动高频/Paderborn_轴承损伤

用法：  python finish_paderborn.py
安全：  若仍有 seg_dl.py 进程在跑（存在活跃 .parts 且 rar 数 < 31），会提示但不强行移动。
"""
import os
import sys
import io
import shutil
import subprocess

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

D = r"d:\development\paper\data"
PB = os.path.join(D, "paderborn")
BEAR = os.path.join(D, "05_轴承振动高频")
SZ = r"C:\Program Files\7-Zip\7z.exe"
EXPECT = 31          # Zenodo 15845309 共 31 个包


def verify(rars):
    """7z t 内容级校验"""
    ok, bad = [], []
    for f in rars:
        fp = os.path.join(PB, f)
        r = subprocess.run([SZ, "t", fp], capture_output=True, text=True, errors="replace")
        good = (r.returncode == 0 and "Everything is Ok" in r.stdout)
        nf = next((l.strip() for l in r.stdout.split("\n") if l.strip().startswith("Files:")), "")
        (ok if good else bad).append(f)
        print(f"  {'OK  ' if good else 'FAIL'} {f:<12} {os.path.getsize(fp)/1e6:>7.1f} MB  {nf}")
    return ok, bad


def main():
    if not os.path.isdir(PB):
        print(f"目录不存在: {PB}（可能已归位）")
        return

    rars = sorted(f for f in os.listdir(PB) if f.endswith(".rar"))
    print(f"Paderborn 当前 {len(rars)}/{EXPECT} 个 .rar\n")

    # 1. 校验
    print("--- 1. 7z t 内容级校验 ---")
    ok, bad = verify(rars)
    print(f"\n校验: OK {len(ok)}, FAIL {len(bad)} {bad}")

    # 2. 清理冗余分段（仅在校验全通过时）
    print("\n--- 2. 清理冗余分段 ---")
    if bad:
        print("  [跳过] 有 rar 校验失败，保留分段以便重来")
    else:
        for junk in [".segs_done"]:
            jp = os.path.join(PB, junk)
            if os.path.isdir(jp):
                sz = sum(os.path.getsize(os.path.join(r_, x))
                         for r_, _, fs_ in os.walk(jp) for x in fs_)
                shutil.rmtree(jp, ignore_errors=True)
                print(f"  [清理] {junk}/  释放 {sz/1e9:.2f} GB")
        # .parts 只删对应 rar 已完成的
        pp = os.path.join(PB, ".parts")
        if os.path.isdir(pp):
            for s in sorted(os.listdir(pp)):
                sp = os.path.join(pp, s)
                if os.path.isdir(sp) and s in ok:
                    sz = sum(os.path.getsize(os.path.join(sp, x)) for x in os.listdir(sp)
                             if os.path.isfile(os.path.join(sp, x)))
                    shutil.rmtree(sp, ignore_errors=True)
                    print(f"  [清理] .parts/{s}  释放 {sz/1e6:.0f} MB")
            if os.path.isdir(pp) and not os.listdir(pp):
                os.rmdir(pp); print("  [删空目录] .parts")

    # 3. 归位
    print("\n--- 3. 归位到 05_轴承振动高频 ---")
    incomplete = len(rars) < EXPECT
    parts_left = os.path.isdir(os.path.join(PB, ".parts")) and bool(os.listdir(os.path.join(PB, ".parts")))
    if incomplete and parts_left:
        print(f"  [延后] 仅 {len(rars)}/{EXPECT} 且仍有分段在装配 → seg_dl.py 可能仍在运行。")
        print(f"         下载结束后重跑本脚本即可归位。")
        return
    dst = os.path.join(BEAR, "Paderborn_轴承损伤")
    if os.path.exists(dst):
        print(f"  [跳过] 目标已存在: {dst}")
        return
    shutil.move(PB, dst)
    n = len([f for f in os.listdir(dst) if f.endswith(".rar")])
    sz = sum(os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst)
             if os.path.isfile(os.path.join(dst, f)))
    print(f"  [移动] paderborn -> 05_轴承振动高频/Paderborn_轴承损伤  ({n} 个 .rar, {sz/1e9:.2f} GB)")

    # 4. 最终报告
    print("\n--- 最终 05_轴承振动高频 ---")
    for e in sorted(os.listdir(BEAR)):
        ep = os.path.join(BEAR, e)
        if os.path.isdir(ep):
            cnt = sum(len(f) for _, _, f in os.walk(ep))
            s = sum(os.path.getsize(os.path.join(r_, f)) for r_, _, fs_ in os.walk(ep) for f in fs_)
            print(f"  {e:<28} {cnt:>6} files {s/1e9:>7.2f} GB")


if __name__ == "__main__":
    main()
