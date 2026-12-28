"""评测指标辅助函数。"""
from __future__ import annotations

import numpy as np


def summarize(values):
    v = np.asarray(values, dtype=float)
    return dict(mean=float(np.mean(v)), std=float(np.std(v)),
                median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                min=float(np.min(v)), max=float(np.max(v)))


def success_rate(flags):
    return float(np.mean(np.asarray(flags, dtype=float)))
