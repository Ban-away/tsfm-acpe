# -*- coding: utf-8 -*-
"""决策层：CUSUM 变点 + M窗N次踩线合流 + 四级状态机（docx §三(三)）。"""
from .cusum import fit_params, run_cusum
from .fusion import persist_confirm, episodes_from, classify_episodes, fuse_anomaly
from .states import four_levels, attribute_channels
