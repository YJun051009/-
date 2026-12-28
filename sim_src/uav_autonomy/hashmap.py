"""轻量体素地图：空间哈希（稀疏） vs 稠密栅格，用于障碍查询与内存/时延对比。

- `SpatialHashMap`：以体素坐标 (ix, iy) 为键的字典哈希，只存被占据体素，支持
  “由近及远逐环搜索最近障碍距离”（ring search），适合城市街区这类稀疏占据场景；
- `DenseGrid`：定界 numpy 布尔栅格，查询为 O(1) 但内存随范围×分辨率增长。

对应 C++ 版本基准见 bench/voxel_memory.cpp（experiment 3）。
"""
from __future__ import annotations

import math
import numpy as np


class SpatialHashMap:
    def __init__(self, resolution=0.25):
        self.res = float(resolution)
        self.voxels = {}          # (ix, iy) -> 命中点数

    def clear(self):
        self.voxels.clear()

    def insert_points(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        if len(pts) == 0:
            return
        keys = np.floor(pts / self.res).astype(np.int64)
        for k in map(tuple, keys):
            self.voxels[k] = self.voxels.get(k, 0) + 1

    @property
    def n_voxels(self):
        return len(self.voxels)

    def nbytes_estimate(self):
        """字典开销 + 键/值对象的保守估计（仅用于相对对比）。"""
        return len(self.voxels) * 56

    def is_free(self, p, radius=0.0):
        """p 周围 radius 内（含）无占据体素则视为自由。"""
        ix, iy = int(math.floor(p[0] / self.res)), int(math.floor(p[1] / self.res))
        r = max(0, int(math.ceil(radius / self.res)))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if (ix + dx, iy + dy) in self.voxels:
                    return False
        return True

    def nearest_distance(self, p, max_radius=3.0):
        """由近及远逐环搜索最近占据体素中心距离；max_radius 内无占据返回 inf。

        环 r 内体素中心到 p 的距离下界约为 (r-1)*res，因此当已找到的
        最短距离小于该下界即可提前结束搜索（early break）。
        """
        ix, iy = int(math.floor(p[0] / self.res)), int(math.floor(p[1] / self.res))
        max_ring = int(math.ceil(max_radius / self.res))
        vox = self.voxels
        if (ix, iy) in vox:
            return 0.0
        best = float("inf")
        for ring in range(0, max_ring + 1):
            if ring >= 1 and (ring - 1) * self.res > best:
                break
            cells = ([(0, 0)] if ring == 0 else
                     [(dx, dy) for dx in range(-ring, ring + 1)
                      for dy in range(-ring, ring + 1)
                      if max(abs(dx), abs(dy)) == ring])
            for dx, dy in cells:
                if (ix + dx, iy + dy) in vox:
                    cx = (ix + dx + 0.5) * self.res
                    cy = (iy + dy + 0.5) * self.res
                    d = math.hypot(cx - p[0], cy - p[1])
                    if d < best:
                        best = d
        return best if best <= max_radius else float("inf")


class DenseGrid:
    def __init__(self, x_min, x_max, y_min, y_max, resolution=0.25):
        self.res = float(resolution)
        self.x_min, self.y_min = float(x_min), float(y_min)
        self.nx = int(math.ceil((x_max - x_min) / self.res)) + 1
        self.ny = int(math.ceil((y_max - y_min) / self.res)) + 1
        self.grid = np.zeros((self.nx, self.ny), dtype=bool)
        self.counts = np.zeros((self.nx, self.ny), dtype=np.int32)

    def insert_points(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        if len(pts) == 0:
            return
        ix = np.floor((pts[:, 0] - self.x_min) / self.res).astype(int)
        iy = np.floor((pts[:, 1] - self.y_min) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        np.add.at(self.counts, (ix[ok], iy[ok]), 1)
        self.grid = self.counts > 0

    @property
    def n_voxels(self):
        return int(self.grid.sum())

    def nbytes_estimate(self):
        """占据位图常驻内存（bool 1 B/单元）；counts 仅在构建期使用，不常驻。"""
        return int(self.grid.nbytes)

    def is_free(self, p, radius=0.0):
        i = int(math.floor((p[0] - self.x_min) / self.res))
        j = int(math.floor((p[1] - self.y_min) / self.res))
        r = max(0, int(math.ceil(radius / self.res)))
        i0, i1 = max(0, i - r), min(self.nx, i + r + 1)
        j0, j1 = max(0, j - r), min(self.ny, j + r + 1)
        if i0 >= i1 or j0 >= j1:
            return True
        return not bool(self.grid[i0:i1, j0:j1].any())

    def nearest_distance(self, p, max_radius=3.0):
        """在窗口内取最近占据栅格中心距离（向量化，口径与哈希版一致）。"""
        i = int(math.floor((p[0] - self.x_min) / self.res))
        j = int(math.floor((p[1] - self.y_min) / self.res))
        r = int(math.ceil(max_radius / self.res))
        i0, i1 = max(0, i - r), min(self.nx, i + r + 1)
        j0, j1 = max(0, j - r), min(self.ny, j + r + 1)
        sub = self.grid[i0:i1, j0:j1]
        if not sub.any():
            return float("inf")
        ii, jj = np.nonzero(sub)
        cx = self.x_min + (ii + i0 + 0.5) * self.res
        cy = self.y_min + (jj + j0 + 0.5) * self.res
        d = float(np.sqrt((cx - p[0]) ** 2 + (cy - p[1]) ** 2).min())
        return d if d <= max_radius else float("inf")
