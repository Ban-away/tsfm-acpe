# t28 报告：DS01 s42 full/no 双臂归档恢复核验（ALL_OK）

> integrator，2026-12-20 23:09。attempt e2a979b0。仅 s42，非批量放行。服务器原件一律未清理。

## ① 哈希校验（16件全部通过：大小+MD5+SHA256 三重）

本地 `T21_noncross_round4_N1/`（镜像内），与服务器 21:40 实测值逐件比对：

| 件 | 大小(B) | MD5 | SHA256(前16) | 结果 |
|---|---|---|---|---|
| full encoder.pt | 477991067 | 66edcc0e20d943b04f399b59aa48d978 | d4391dad063c28ba | ✓（下载1944s） |
| full head.pt | 8493733 | 8cfecfe9f38fbd9a204eaf704ecd689f | 6311504090a7cc34 | ✓ |
| no encoder.pt | 477990715 | 22fef8c43c625f774bd8e91f54362671 | 323920b18449a288 | ✓（下载3375s） |
| no head.pt | 8493637 | 9415ad76460497e4a65736b6efc0c606 | b50129ad06004b46 | ✓ |
| configs×2 / raw_scores npz×2 / per_seed×2 / p1a_eval×2 / logs×2 / sched_logs×2 | — | SHA256全对 | 见evidence JSON | ✓ |

服务器大小与 Codex 给定值完全一致（full 477991067/8493733，no 477990715/8493637）。

## ② 本地恢复证据（torch 2.14.1+cpu 实际加载）

- **encoder.pt 可加载**：双臂各 170 个 state_dict 键、119.5M 参数张量（shared.weight / input_patch_embedding… Chronos-2 结构完整）。
- **head.pt 可加载**：head state_dict 10 键 + 元数据 ns=14/dm=768/win=60/lat=64/cond_dim=4/film_mode=full/vae_mode=legacy/seed=42/commit=5f7c72a/mod_position=latent/ns_out=14；use_film=True(full)/False(no) 区分支路；rep_film/out_res=None（latent位置无额外模块）。
- **标准化参数在 head.pt 内**：mx/sx（14传感）+ mw/sw（4工况）双臂一致；config strict_stats：n_train=1532、91920点、float64总体std+1e-6、fit_after_split、三端同变换、**stats_sha256=ba9f6985…双臂相同**（单因素一致性）。
- **与 Codex 独立复算吻合**：窗数 1532/382/45245 ✓；composite5 full=0.9032074940708876（0.903207✓）、no=0.8161208101118337（0.816121✓）；P99阈值 full 0.009861934 / no 0.019955182；混淆 full TP14730/FP365/FN17655/TN12495，no TP5950/FP353/FN26435/TN12507。
- npz 键齐全：scores/y/ye/yl/units/wt/sq_half/val_scores/val_sq_half（可复算全部聚合与阈值）。

## ③ 与归档 PID40552 协同

- 归档进程（roll_archive.py 30，16:17起）当时在 round3 队列（DS01 在其 round4 后段，约2.5h后才轮到）→ 按任务授权手动优先取 DS01，无同文件抢占。
- **manifest 已标记** `T21_noncross_round4_N1/nc_DS01_{full,no}_s42`：complete=True、ckpt_archived=True、**ckpt_deleted=False**、note=t28手动归档+三重校验+恢复证据 → 归档进程见 complete 即跳过，不会重复下载。
- 注：若归档进程用旧内存快照覆写 manifest 致标记丢失，其按大小跳过逻辑也不会重复下载（本地件大小一致），仅多做一次md5复核；发现丢失可重新标记。

## ④ 服务器原件

**未删除任何服务器原件**（未校验不清理；校验后亦保留，删除仅由归档策略在磁盘<8G时执行；当前服务器14G空闲>8G）。

## ⑤ 归档进度（23:09快照）

| 轮 | 进度 |
|---|---|
| round1 | 9/9 complete |
| round2 | 16/16 complete |
| round3_DS02 | 7/12 complete（full_s789 22:00归档；full_s2024/no_s456/no_s789/no_s2024/cnnae_s2024 归档中，约2h补齐12/12） |
| round4_N1 | **DS01 full/no 2件由t28完成归档核验**；DS05_full_s42已终态待归档；DS03/DS05_no/DS06等4个p0_ncm在训（未触碰） |

服务器磁盘：14G空闲(90%)。证据：`ds01_recovery_evidence.json`（逐件哈希+加载证据+Codex核对）。