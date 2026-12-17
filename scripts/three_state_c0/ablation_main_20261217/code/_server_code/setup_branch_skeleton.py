# -*- coding: utf-8 -*-
"""t1: 建实验目录骨架 + 从干净代码建实验分支并记录 commit。"""
import os, subprocess, json

CODE = "/root/autodl-tmp/code"
ROOT = f"{CODE}/runs/ablation_main_20261217"
SUBS = ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary", "figures"]

GROUPS = {
    "G1_film_branch": {
        "title": "G1 FiLM 单支路消融",
        "arms": "scale-only(--film-mode scale) / shift-only(--film-mode shift)；full 与 noFiLM 复用 E3 归档",
        "runs": "新增 10 run（2臂×5种子）；GPU0 scale / GPU1 shift；首种子42试跑合格后排队",
        "family": "F1: full vs scale / full vs shift / scale vs shift（paper5_full@max_P99, Holm3）；F1aux: noFiLM vs 各调制臂（Holm3）",
    },
    "G2_strict_vae": {
        "title": "G2 严格变分组件消融",
        "arms": "deterministic(--vae-mode deterministic, z=μ,KL=0) / sample-noKL(--vae-mode sample_nokl, 采样,KL=0)；均 head_clip=false；full VAE 复用主配置",
        "runs": "新增 10 run（2臂×5种子）；GPU0 det / GPU1 samp-noKL；首种子42试跑合格后排队",
        "family": "F2: full vs det / full vs samp-noKL / det vs samp-noKL（paper5_full@max_P99, Holm3）",
    },
    "G3_norm_identity": {
        "title": "G3 输入标准化与内部恒等映射独立消融",
        "arms": "perwin+ID(--input-norm perwindow, 内部IdentityNorm)；主配置与 restoreIN 复用归档（restoreIN 仅晚段AUC可用）",
        "runs": "新增 5 run（1臂×5种子）；首种子42试跑合格后排队",
        "family": "F3: main vs restoreIN / main vs perwin / restoreIN vs perwin（auc_late@max, Holm3）；F3b: main vs perwin（paper5_full, 单检验）",
    },
    "G4_mod_position": {
        "title": "G4 工况调制位置对照",
        "arms": "input-concat(--concat, 已有接口) / representation-FiLM / output-residual（后两者实现待 G4 任务）；latent-FiLM 复用主配置",
        "runs": "新增 15 run（3臂×5种子）；实现与单测完成后首种子试跑",
        "family": "F4: latent vs concat / latent vs repr / latent vs residual（paper5_full@max_P99, Holm3）；F4aux: 新臂两两（Holm3）",
    },
}

README_T = """# {title}

> 状态：**未开始训练**（t1 准备完成于 2026-12-17）。协议与检验族见上级 `PROTOCOL.md`（预注册，运行后不得更改）。

- 实验臂：{arms}
- 运行计划：{runs}
- 检验族：{family}
- 目录：configs / logs / checkpoints / raw_scores / per_seed / summary / figures（任务书 §11）。
- checkpoints 仅存 head 权重（~11MB/run）；编码器权重（477MB/run）默认不归档——磁盘约束，
  复现需按 configs 中 commit+seed 重训；此限制已写入 PROTOCOL §6。
- 复现命令模板（主配置公共参数见 PROTOCOL §1/§4）：
  `/root/miniconda3/bin/python /root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py --exp finetune --ep 300 --gpu <0|1> --seed <s> --tag <arm_s> --out-dir <本目录> <臂参数>`
- 代码分支：`ablation-main-20261217`；commit 见 PROTOCOL §7 回填记录。
"""

for g, meta in GROUPS.items():
    for sub in SUBS:
        os.makedirs(f"{ROOT}/{g}/{sub}", exist_ok=True)
    readme = f"{ROOT}/{g}/README.md"
    if not os.path.exists(readme):
        open(readme, "w", encoding="utf-8").write(README_T.format(**meta))
    # 保留空目录占位
    for sub in SUBS:
        keep = f"{ROOT}/{g}/{sub}/.gitkeep"
        if not os.path.exists(keep):
            open(keep, "w").write("")

gi = f"{ROOT}/.gitignore"
if not os.path.exists(gi):
    open(gi, "w").write("checkpoints/\n*.pt\n")

def git(*a, check=True):
    r = subprocess.run(["git", "-C", CODE] + list(a), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(a)} failed: {r.stderr}")
    return r.stdout.strip()

print("current branch:", git("branch", "--show-current"))
print("HEAD before:", git("rev-parse", "HEAD"))

# 建实验分支（自当前干净基线 HEAD）
if "ablation-main-20261217" not in git("branch", "--list"):
    git("checkout", "-b", "ablation-main-20261217")
else:
    git("checkout", "ablation-main-20261217")

# commit 1: 收编此前未提交的代码改动与结果归档（基线快照）
git("add", "scripts/three_state_c0/p0_fdi.py", "scripts/three_state_c0/p0_skab.py",
    "experiments/supplement", "runs/full_validation")
staged = git("diff", "--cached", "--stat")
if staged:
    git("commit", "-m", "基线收编: p0_fdi/p0_skab npz增强+clean_runner脚本+未跟踪结果JSON归档(t1准备)")
    print("commit1:", git("rev-parse", "HEAD"))
else:
    print("commit1: nothing staged (already clean)")

# commit 2: t1 新臂实现 + 单测 + 实验骨架与协议
git("add", "scripts/three_state_c0/ablation_lib.py", "scripts/three_state_c0/p0_ncm.py",
    "tests/test_ablation_arms.py", "runs/ablation_main_20261217")
git("commit", "-m", "t1: G1/G2/G3新臂(film-mode/vae-mode/input-norm)+17项单测+实验目录骨架与预注册协议")
c2 = git("rev-parse", "HEAD")
print("commit2:", c2)

# commit 3: 回填 commit 记录（PROTOCOL 与 commit_record.json）
json.dump({"branch": "ablation-main-20261217", "base_commit": "954e109",
           "code_commit": c2}, open(f"{ROOT}/commit_record.json", "w"), indent=1)
prot = f"{ROOT}/PROTOCOL.md"
if os.path.exists(prot):
    txt = open(prot, encoding="utf-8").read()
    txt = txt.replace("<!-- COMMIT_RECORD: 待 git 提交后回填 -->",
                      f"COMMIT_RECORD: branch=ablation-main-20261217, base=954e109 (experiment-minimal-verify), "
                      f"code_commit={c2}（新臂实现+单测+骨架）；本记录由后续回填提交写入。")
    open(prot, "w", encoding="utf-8").write(txt)
git("add", "runs/ablation_main_20261217")
git("commit", "-m", "t1: 回填实验分支commit记录")
c3 = git("rev-parse", "HEAD")
print("commit3:", c3)

status = git("status", "--porcelain")
print("status after:", repr(status[:500]) if status else "CLEAN")
print("log:", git("log", "--oneline", "-5"))
print("branch:", git("branch", "--show-current"))
print("DONE")
