# -*- coding: utf-8 -*-
"""TSFM-ACPE：时序大模型驱动的燃机运行异常状态检测。

方法基准（最终版研究思路说明 §三）：
  支路Q  同机纵向基线评分（工况分箱冻结包络 + detrend）→ 渐变退化
  支路L  冻结 Chronos-2 一步分位数预测偏离分 z        → 突发异常
  决策层 双红线（机内共形 α）+ CUSUM 变点（k/h/h₂）+ M窗N次踩线确认 + 四级状态

正确性基准：legacy/pilot/pilot_v3.py（v4c，七轮验证的最终实现）。
所有公式移植保持逐行等价；差异处以 ADR（docs/decisions/）记录。
"""
__version__ = "0.1.0"
