# -*- coding: utf-8 -*-
"""三侧通道映射（手册步骤 0.7 的载体）：N-CMAPSS 14 传感器 ↔ C-MAPSS 14 保持通道 ↔ Petrobras 79 测点。

映射文件 data/channel_map.json 由 scripts/build_channel_map.py 生成骨架（含本文件的语义提示），
阶段 0 人工复核后冻结（needs_review 全部置 false 才算完成 E01 通道映射任务）。
"""

# N-CMAPSS X_s 通道语义（依官方数据文档；运行时以 h5 X_s_var 实际名称为准）
NCMAPSS_SENSOR_FAMILIES = {
    "T": "温度测点（T24/T30/T48/T50 等，风扇/LPC/HPT/LPT 出口温度）",
    "P": "压力测点（P24/P30/P40/P50 等）",
    "N": "换算转速（Nf 风扇/Nc 核心机）",
    "Sm": "部件效率/流量调制健康参数（SmFan/SmLPC/SmHPT/SmLPT 等）",
    "W": "流量（Wf 燃油/W24 进气等）",
}

# C-MAPSS 保持的 14 通道（剔除 s1,s5,s6,s10,s16,s18,s19 近零方差，手册 §2.3）
CMAPSS_KEEP = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

# Petrobras 测点前缀语义（由 CSV 列名归纳）
PETROBRAS_PREFIXES = {
    "FCV": "燃料控制阀开度",
    "PIT": "压力（指示/变送）",
    "PT": "压力变送",
    "TE": "温度元件",
    "TIT": "透平进口温度",
    "VE": "振动（速度）",
    "VT": "振动（速度透平端）",
    "XT": "轴振动 X-Y",
    "ZT": "轴位移/轴向",
    "ZY": "轴位移 Y",
}

# N-CMAPSS ↔ C-MAPSS 语义对应提示（阶段0 复核项；生成骨架时写入 needs_review=true）
NCMAPSS_CMAPSS_HINTS = {
    "T24": "s2/s3 温度族对应（复核）",
    "P30": "s4 压力族对应（复核）",
    "Nf": "s10 类换算转速（注意 s10 在 C-MAPSS 被剔除）",
}


def load_map(path):
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
