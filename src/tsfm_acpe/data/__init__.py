# -*- coding: utf-8 -*-
"""数据层：N-CMAPSS / C-MAPSS / Petrobras 统一适配器 + 标签 + 窗口化 + 通道映射。"""
from .ncmapss import NCMAPSSAdapter
from .cmapss import CMAPSSAdapter
from .petrobras import PetrobrasAdapter
from .windowing import window_ends, build_masks, qh_mask_from_T


def get_adapter(cfg):
    kind = cfg["data"]["kind"]
    if kind == "ncmapss":
        return NCMAPSSAdapter(cfg)
    if kind == "cmapss":
        return CMAPSSAdapter(cfg)
    if kind == "petrobras":
        return PetrobrasAdapter(cfg)
    raise ValueError(f"未知 data.kind: {kind}")
