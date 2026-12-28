"""DBSCAN 点云聚类（用于激光雷达点云中的动态障碍物检测）。"""
from __future__ import annotations

import numpy as np


def dbscan(points, eps=0.30, min_samples=3):
    """基础 DBSCAN（O(N^2)，点云量小，足够实时）。

    参数
    ----
    points : (N, 2/3) ndarray
    eps : 邻域半径（米）
    min_samples : 核心点最少邻居数
    返回
    ----
    labels : (N,) int，-1 表示噪声
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=int)
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    neigh = d2 <= eps * eps
    core = neigh.sum(axis=1) >= min_samples
    labels = np.full(n, -1, dtype=int)
    cid = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        stack = [i]
        labels[i] = cid
        while stack:
            j = stack.pop()
            if not core[j]:
                continue
            for k in np.where(neigh[j])[0]:
                if labels[k] == -1:
                    labels[k] = cid
                    stack.append(k)
        cid += 1
    return labels


def cluster_centroids(points, labels, min_points=4):
    """返回每个簇的质心、点数、包围盒半径。"""
    out = []
    for c in range(labels.max() + 1 if len(labels) else 0):
        idx = np.where(labels == c)[0]
        if len(idx) < min_points:
            continue
        p = points[idx]
        cxy = p.mean(axis=0)
        rad = float(np.max(np.linalg.norm(p[:, :2] - cxy, axis=1)))
        out.append(dict(center=cxy[:2], n=len(idx), radius=rad))
    return out
