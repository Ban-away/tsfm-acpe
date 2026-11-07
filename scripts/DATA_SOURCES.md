# 数据来源与完整性策略（大文件不入库，凭 CRC 可重建）

Gitee 限制：单文件 100MB、仓库建议 <500MB → **h5/权重/窗缓存永不入 git**。
入库的只有：本说明、`crc_audit.py`、CRC 清单（`data_manifest/crc_audit.json`，若已提交）。

## N-CMAPSS（方法研发主数据）

- 来源：NASA PCoE "Turbofan Engine Degradation Simulation Data Set 2"（N-CMAPSS），
  官方 zip：`17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip`
- 10 个 h5：DS01-005 / DS02-006 / DS03-012 / DS04 / DS05 / DS06 / DS07 / DS08a-009 / DS08c-008 / DS08d-010
- **DS08d-010.h5 官方包自损**（zip 成员比其 HDF5 超级块 stored_eof 短 32B）→ 永久排除（ADR-0004），
  DS08 家族以 08a/08c 为准。
- 完整性：本地全 10 文件 CRC-32 与官方 zip 逐字节一致，审计记录
  `D:\Development\paper\data\N-CMAPSS\crc_audit.json` + `ds08d_restore_log.md`（论文目录，不入 git）。
- 服务器核验：上传后 `bash scripts/verify_data.sh /root/autodl-tmp/data`。

## C-MAPSS FD001–004（文献对标 + 跨工况）

- 来源：NASA PCoE "Turbofan Engine Degradation Simulation Data Set"（原始 C-MAPSS）。
- 文件：train/test/RUL_FD001–004.txt（本地 `D:\Development\paper\data\C-MAPSS\`，体量小，仍不入库）。

## Petrobras（真实工业燃机）

- 来源：Petrobras 公开燃机监控数据集（单 CSV，81 列 = role + offset_seconds + 79 测点）。
- 三段 role 时间不连续 → 三段独立口径、严禁跨段窗（手册 §1.3）。

## PHM2024/2025（增量）

- 来源：PHM Society Data Challenge；zip CRC 已验（记录在案）。

## Chronos-2 权重

- `amazon/chronos-2`（HuggingFace，Apache-2.0）；国内镜像 `HF_ENDPOINT=https://hf-mirror.com`。
- 服务器缓存 `/root/autodl-tmp/pilot/weights/chronos-2`（provision_server.sh 自动拉取）。

---

# 附：2026-11-07 新增/补齐数据集与下载源实测台账

> 本节由数据完整性核查任务补充。完整台账见 `docs/V5/数据集索引与完整性台账.md`
> （随数据保存的副本在 `D:\Development\paper\data\数据集索引.md`）。
> **本地数据根目录已按 8 类重组**，各数据集新路径见下表；服务器路径不受影响。

## A. 本地目录已分类重组（8 类）

```
D:\Development\paper\data\
├── 01_燃机与涡扇仿真/     N-CMAPSS · C-MAPSS · geared-turbofan-sysid · turbofan-sensor-fdi-bench
├── 02_真实燃机与电厂/     Petrobras · UCI525_燃机CO_NOx排放_2011-2015 · UCI294_联合循环电厂CCPP
│                          · UCI316_CODLAG舰船燃机推进 · Zenodo22237139_三台燃机环境功率
├── 03_PHM挑战赛多机型/    PHM2024_2025多机型
├── 04_通用时序异常检测基准/ TSB-AD-M · TSB-AD-U · TSB-UAD-Public
├── 05_轴承振动高频/       XJTU-SY_全寿命轴承 · CWRU_轴承故障 · Ottawa_变转速轴承 · Paderborn_轴承损伤
├── 06_多源异构ICS与日志/  HAI_工控ICS测试床 · LogHub
├── 07_燃机仿真工具与代码/ NASA_T-MATS_Simulink热力学模型 · NASA_pyCycle_Python热力循环
└── 90_下载工具与清单/     跨境数据重取 · 本次下载任务_2026-11-07
```

**所有实验脚本引用服务器路径（`/root/autodl-tmp/data/...`），不引用本地路径 → 本次本地重组不影响任何脚本与已完成实验结果。**

## B. 新增数据集与获取渠道（全部无需申请）

| 数据集 | 获取渠道 | 许可 | 实测速度 | 状态 |
|---|---|---|---|---|
| **Turbofan Sensor-FDI-Bench** | Zenodo `10.5281/zenodo.19046204`，直链 `zenodo.org/api/records/20053482/files/turbofan-sensor-fdi-bench.zip/content` | CC BY 4.0 | — | ✅ DS01–04 完整（406 MB）。**清洗真值唯一来源**：每通道配对 `<sensor>_obs` / `<sensor>_truth` |
| **XJTU-SY 全寿命轴承** | 无合法直链（仅 Google Drive/Dropbox/MEGA/百度网盘），本机已有分卷 rar | 开放 | Google Drive 在本机不通 | ✅ 6 分卷解压校验通过（9217 文件 / 12,220,812,451 字节） |
| **Paderborn 轴承** | ⚠️ **改用 Zenodo `15845309`**（van den Hoogen, Osnabrück University），**非**校内服务器 | CC BY 4.0 | 校内 `groups.uni-paderborn.de` 单连接仅 **10.9 KB/s**；Zenodo 单连接 9.8 KB/s，但 **32 路 × 4 MB 分段并发聚合 252–449 KB/s** | 🔄 23/31 |
| **Ottawa 变转速轴承** | Mendeley Data `v43hmbwxpm`，公开 API 可取 60 个文件直链 | CC BY 4.0 | **302.9 KB/s**（远优于早前记录的 ~30 KB/s） | ✅ 60/60 |
| **CWRU 轴承** | `engineering.case.edu/sites/default/files/{100..318}.mat`，**161 个全静态直链、无鉴权** | 开放 | 24–49 KB/s | ✅ 161/161 |
| **UCI 525 燃机 CO/NOx 排放** | `archive.ics.uci.edu/static/public/551/...zip` | CC BY 4.0 | — | ✅ 36733 行 × 11 列，2011–2015 五年小时级真实燃机电厂 |
| **UCI 294 CCPP / UCI 316 CODLAG** | UCI ML Repository | CC BY 4.0 | — | ✅ 9569×5 / 11934×18 |
| **Zenodo 22237139 三台燃机** | Zenodo | CC BY 4.0 | — | ✅ 3 sheet（1570/1708/1442 行）；**仅 ≤9 变量，只够工况基线，不能做检测** |
| **TSB-AD-M / TSB-AD-U / TSB-UAD-Public** | `github.com/TheDatumOrg/TSB-AD`、`thedatum.org/datasets/TSB-UAD-Public.zip` | 开放 | — | ✅ 200 / 870 / 2062 条 |
| **Geared Turbofan SysID** | Zenodo `15756783`（ITA 巴西，AIAA SciTech 2025） | CC BY 4.0 | zenodo 30–60 KB/s | ✅ 33/33 `.mat`，含三条长瞬态 342667/365001/351667 点 |
| **HAI** | `github.com/icsdataset/hai`（**Git-LFS 仓库**） | 开放 | — | ⚠️ 仅 `hai-20.07`(4 gz) + `hai-21.03`(8 gz) 可用，见 §D |
| **LogHub** | `cdn.jsdelivr.net/gh/logpai/loghub@master/...`（raw.githubusercontent 超时时的可用镜像） | Apache-2.0 | jsDelivr 70 KB/s | ⚠️ 仅 3×2k 行**样本**，非全量 |

## C. 需申请、未获取（不作为任何实验的前置依赖）

| 数据 | 原因 |
|---|---|
| nbsdc 航改燃机 D30 / 龙江广瀚工业燃机 / 叶尖间隙振动 等 7 项 | 平台接口实测 **403**；官方开放接口明言"仅面向机构提供元数据信息服务，**不包含实体数据文件**"；实体文件只有"注册→申请→审批→FTP"一条路。**未发现任何合法镜像** |
| ICS-MMOC3（Zenodo 19510939） | Restricted，需登录申请 |
| Zenodo 20043163 工业涡轴数字孪生 / 3484801 MSDS | Restricted，`files=0` |
| SWaT / WADI | iTrust 表单申请（TSB-AD 内已含 SWaT 子集，无需重复申请） |

> **数据合规判据**：判据不是"数据来自哪个单位"，而是"是否需要由本人实践单位提供"。
> 企业/电厂/高校来源的**公开**数据集（Petrobras=巴西国油、UCI525=意大利燃机电厂、CODLAG=舰船燃机、
> HAI=首尔大测试床、XJTU-SY=西安交大+企业台架）一律可用；需本人实践单位提供的一律禁用。
> 详见 `docs/V5/新增数据实验方案_v1.1.md` §0。

## D. 两条必须记住的完整性教训

### D1 🔴 字节数校验不足以保证文件可用，必须做内容级校验

CWRU 下载中查出 **9 个"大小完全正确但内容损坏"的 `.mat`**（124/162/169/175/190/214/215/217/226）：`scipy.io.loadmat` 报 `Mat file appears to be corrupt (first 20 bytes == 0)`，读头部 116 字节发现**全是 `0x00`**。

- **根因**：旧下载器 `robust_dl.py` 失败时留下的 `.part` 是**零填充桩**（各 1.0 MB 全 0）。续传用 `Range: bytes=1048576-` 在其后追加正确数据 → **总长度与 `Content-Length` 完全一致，字节数校验通过，但前 1 MB 是垃圾**。
- **处置**：删除坏文件**及其 `.part`**（必须清掉零填充基座，否则续传重蹈覆辙），HEAD 取真实 `Content-Length` 后全新重下（79.3 MB / 55 min），复验 `loadmat` **161/161 通过**。
- **固化规则**：
  1. 续传前判断 `.part` 是否零填充桩（读头部若干字节，全 0 则删除重下）——已实现为 `scripts/resume_dl.py` 的 `is_zero_stub()`；
  2. 完整性校验必须加内容级：`.mat`→`loadmat`、`.h5`→`h5py.File()`+key 结构、`.csv`→解析行列数、`.rar/.zip`→`7z t` CRC、`.gz`→`gzip.open` 读到末尾。
- 旁证：早前《跨境数据重取记录》已提到"CWRU 有 1 个 `123.mat` 是半截的"，当时只发现 1 个，本次系统体检发现 **9 个** → 该问题此前已多次发生但未被完整清查。
- 全库审计脚本：`scripts/audit_data_integrity.py`，结果 `data_manifest/integrity_audit_2026-11-07.json`（61 项检查，59 通过；2 项未通过为 DS08d-010 源损坏与 HAI LFS 不可获取）。

### D2 ⚠️ 按扩展名筛文件会误判"数据缺失"

`TSB-UAD-Public` 首轮审计报 **"0 个 csv"**，一度似数据缺失；实际它用 **`.out` 格式**，2062 个文件全在，18 类分布完整（Daphnet 45 / Dodgers 1 / ECG 53 / GHL 126 / Genesis 6 / IOPS 58 / KDD21 250 / MGAB 10 / MITDB 32 / NAB 58 / NASA-MSL 54 / NASA-SMAP 108 / OPPORTUNITY 465 / Occupancy 10 / SMD 281 / SVDB 115 / SensorScope 23 / YAHOO 367）。

- `.out` 为**两列 `值,标签`**，首列 float，**末列标签混用 `0` / `0.0` / `1` / `False`，读取后必须先归一化**，否则会把 `False` 当第三类或解析报错。
- 教训：**"0 个匹配"必须先区分是格式不同还是数据缺失**，不能直接判定损坏。

## E. HAI 仓库的 Git-LFS 陷阱

`hai` 是 **Git-LFS 仓库**，`git clone` 后大文件只是**指针文件**（每个 136–137 B，形如 `version https://git-lfs.github.com/spec/v1 / oid sha256:... / size ...`）。

- `hai-22.04/` 的 10 个明文 csv **全是指针**（真实应 35–143 MB，合计 ~865 MB）；`git lfs pull` 返回 **exit=0 但取回 0 字节**（需 GitHub 鉴权/配额）→ **不可获取**。
- `hai-23.05/`、`haiend-23.05/` 工作树文件缺失，为空目录。
- **可用仅** `hai-20.07`(4 个 `.csv.gz`，解压后 401 MB) + `hai-21.03`(8 个 `.csv.gz`，解压后 693 MB)，12 个 gz 已逐个 `gzip.open` 读到末尾校验通过。
- **`.csv.gz` 不必解压**：`pandas.read_csv(..., compression="gzip")` 直接读；保持 gz 形态可避免在 git 仓库内产生 1.1 GB 未跟踪文件。

## F. 大文件不入库原则（沿用并确认）

本次整理**删除了已验证冗余的压缩包，共释放 37.8 GB**（删除前均逐字节/哈希校验解压结果完整）：

| 删除项 | 释放 | 校验依据 |
|---|---|---|
| `N-CMAPSS` 外层 zip(15.76 GB) + 内层 `data_set.zip`(14.73 GB) + 重解出的校验副本(2.89 GB) | **33.4 GB** | **SHA256 比对**：本地 `DS08d-010.h5` 与 zip 内版本哈希完全一致 `693B035B…AF884`；其余 11 个文件字节数全吻合；9/10 h5 `h5py` 可打开且 17 key 结构完整 |
| XJTU-SY 6 分卷 rar + 3 照片 rar | **4.44 GB** | `7z t` *Everything is Ok* + 落盘 12,220,812,451 字节与清单逐字节吻合 |
| `codlag.zip` / `code.zip` / `__MACOSX` / `.DS_Store` | ~4 MB | 逐文件字节数一致（CODLAG `data.txt` 11934×18；GT `code/` 6/6 一致） |

> 与本文档开头"大文件不入库、凭 CRC 可重建"的原则一致：**压缩包在解压结果经内容级校验通过后即为纯冗余**。
> 唯一例外是 DS08d-010——它在官方包内即已损坏，删包不影响（ADR-0004 已判定永久排除）。

## G. 下载工具（已入库 `scripts/`）

| 脚本 | 用途 |
|---|---|
| `scripts/resume_dl.py` | 通用断点续传下载器，修复 `robust_dl.py` 三个缺陷：① 无 `Range` 续传 ② 仅比字节数（放过 9 个损坏文件）→ 新增 `is_zero_stub()` ③ **Windows gbk 控制台 `print` 中文抛 `UnicodeEncodeError` 直接杀死进程**（本轮三个后台任务无汇总行即退出的直接原因）→ `sys.stdout/stderr` 包 `TextIOWrapper(utf-8)`，读清单用 `utf-8-sig` 容忍 BOM |
| `scripts/seg_dl_paderborn.py` | Paderborn 专用：32 路 × 4 MB 分段并发（把 Zenodo 单连接 9.8 KB/s 提到聚合 252–449 KB/s），幂等、装配后按字节数校验、先写 `.tmp` 再改名 |
| `scripts/finish_paderborn.py` | 下载结束后收尾：`7z t` 逐个内容级校验 → 清理 `.parts`/`.segs_done` 冗余分段 → 归位到 `05_轴承振动高频/Paderborn_轴承损伤`。任一步不满足条件即安全退出 |
| `scripts/audit_data_integrity.py` | 全库内容级完整性审计（61 项），输出 JSON 台账 |

## H. 引用要求（新增部分）

| 数据集 | 引用 |
|---|---|
| Sensor-FDI-Bench | Yildirim A., Bolemant M., Nöthen M. (DLR). *Turbofan Sensor-FDI-Bench*, PHM Europe 2026, Oslo. DOI 10.5281/zenodo.19046204（CC BY 4.0）。**须同时引用数据集 DOI + 论文，并转述其免责声明** *"not intended to represent validated real-engine fault behaviour"* |
| Geared Turbofan SysID | de Melo G.A. et al. *System Identification of an Advanced Geared Turbofan Model Using Neural Networks*, AIAA SciTech 2025, Zenodo 15756783（CC BY 4.0）。**须注明 "simulated dynamic response"**，不冒充真机试车数据 |
| Paderborn | Zenodo 15845309, van den Hoogen J. (Osnabrück University), DOI 10.5281/zenodo.15845309（CC BY 4.0）；原始方法见 Lessmeier C. et al. PHM Europe 2016 |
| Ottawa | Huang H., Baddour N. *Bearing Vibration Data under Time-varying Rotational Speed Conditions*, Mendeley Data V2, DOI 10.17632/v43hmbwxpm.2（CC BY 4.0） |
| CWRU | Case Western Reserve University Bearing Data Center；Smith & Randall 2015 |
| XJTU-SY | Lei Y. et al.（西安交大 + 浙江长兴昇阳科技），标注试验台来源 |
| UCI 525 / 294 / 316 | UCI ML Repository 编号 525 / 294 / 316（CC BY 4.0）+ 原始数据作者 |
| Zenodo 22237139 | 引用 Zenodo record（CC BY 4.0） |
| TSB-AD / TSB-UAD | Liu Q., Paparrizos J. *The Elephant in the Room*, NeurIPS 2024 D&B |
| HAI | 首尔大 ICS 数据集，标注版本（20.07 / 21.03） |
| NASA T-MATS / pyCycle | Apache-2.0，标注 NASA 与仓库地址 |

> ⚠️ **FDI-Bench 与 N-CMAPSS 不是同源仿真**：两者共享同一套 NASA 涡扇**变量命名体系**（14 个传感器名全部对得上，工况量 XM/ALT/DTISA/EPR 可与 alt/Mach/T2/TRA 映射），但 FDI-Bench 是 Yildirim 等的**独立合成生成器**产物，健康指数轨迹 "derived from open literature"。论文中**不得表述为"同模拟器/同源"**，正确表述是"同一 NASA 涡扇变量体系下的独立合成基准"。

> ⚠️ **T-MATS 需 MATLAB + Simulink 许可证**，autodl 环境不具备 → 瞬态自仿真改用纯 Python 的 **pyCycle**。
