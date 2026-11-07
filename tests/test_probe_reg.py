# -*- coding: utf-8 -*-
"""P0 探针单测：source_probe 在本地（chronos 已装）应返回可用结果。"""
import os
import importlib.util

import pytest


def _load_probe_reg():
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "probe_reg.py")
    spec = importlib.util.spec_from_file_location("probe_reg", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_source_probe_available():
    try:
        import chronos  # noqa: F401
    except Exception:
        pytest.skip("chronos 未安装")
    mod = _load_probe_reg()
    r = mod.source_probe()
    assert r["available"] is True
    assert r["model_py"].endswith("model.py")
    text = " ".join(r.get("reg_append_evidence", []) + r.get("future_append_evidence", [])).lower()
    assert "reg" in text or "future" in text or "patches" in text
    assert r["reg_index"] == -2 and r["confirmed"] is True
