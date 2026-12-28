"""城市仿真环境：读取 maps/city_test/city_map.txt，构建静态建筑、动态障碍物与激光雷达仿真。

说明：本仿真环境为“轻量级 2.5D 城市街道”闭环仿真（水平面 2D 栅格 / 几何体），
      场景几何完全来自仓库中的 Gazebo 城市地图坐标（city_map.txt），
      用于在没有 ROS / GPU 的普通计算机上快速验证算法与产出对比数据。
"""
from __future__ import annotations

import math
import os
import re
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CITY_MAP = os.path.join(REPO_ROOT, "maps", "city_test", "city_map.txt")


class Box:
    """轴对齐建筑长方体（水平投影为矩形，向下延伸到地面）。"""

    def __init__(self, x0, x1, y0, y1, h=6.0, name=""):
        self.x0, self.x1 = float(min(x0, x1)), float(max(x0, x1))
        self.y0, self.y1 = float(min(y0, y1)), float(max(y0, y1))
        self.h = float(h)
        self.name = name

    def dist(self, p):
        """点到矩形的最短距离（内部为 0）。"""
        px, py = float(p[0]), float(p[1])
        dx = max(self.x0 - px, 0.0, px - self.x1)
        dy = max(self.y0 - py, 0.0, py - self.y1)
        return math.hypot(dx, dy)

    def grad(self, p):
        """从矩形指向点 p 的单位方向（点在内时返回朝最近边界的单位向量）。"""
        px, py = float(p[0]), float(p[1])
        dx = max(self.x0 - px, 0.0, px - self.x1)
        dy = max(self.y0 - py, 0.0, py - self.y1)
        if dx == 0.0 and dy == 0.0:
            # 内部：朝最近边推
            dl, dr, db, dt = px - self.x0, self.x1 - px, py - self.y0, self.y1 - py
            m = min(dl, dr, db, dt)
            if m == dl:
                return np.array([-1.0, 0.0])
            if m == dr:
                return np.array([1.0, 0.0])
            if m == db:
                return np.array([0.0, -1.0])
            return np.array([0.0, 1.0])
        nx = (self.x0 - px) if px < self.x0 else ((px - self.x1) if px > self.x1 else 0.0)
        ny = (self.y0 - py) if py < self.y0 else ((py - self.y1) if py > self.y1 else 0.0)
        n = math.hypot(nx, ny)
        return np.array([nx / n, ny / n])


class MovingObstacle:
    """在街道上横穿的行人/车辆（匀速或转弯）。"""

    def __init__(self, x, y0, vy, t_start, vx=0.0, radius=0.25, color="#d62728"):
        self.x0, self.y0 = float(x), float(y0)
        self.vx, self.vy = float(vx), float(vy)
        self.t_start = float(t_start)
        self.radius = float(radius)
        self.color = color

    def pos(self, t):
        if t < self.t_start:
            return None
        dt = t - self.t_start
        return np.array([self.x0 + self.vx * dt, self.y0 + self.vy * dt])

    def active(self, t):
        p = self.pos(t)
        if p is None:
            return False
        return abs(p[1]) <= 1.6 and -1.0 <= p[0] <= 36.0


def load_city_map(path=CITY_MAP):
    """解析 city_map.txt：bld_0  x=4.00  y=3.50  size=4x4x6.0m"""
    boxes = []
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    pat = re.compile(
        r"(\w+)\s+x=([-\d.]+)\s+y=([-\d.]+)\s+size=([\d.]+)x([\d.]+)x([\d.]+)m")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            name, cx, cy, sx, sy, h = m.groups()
            cx, cy, sx, sy, h = map(float, (cx, cy, sx, sy, h))
            boxes.append(Box(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, h, name))
    return boxes


def street_corridor(boxes, clearance=0.12):
    """自由街道走廊（SFC 的凸走廊近似）：|y| ≤ y_corridor，x ∈ [x_min, x_max]。"""
    y_hi = min(b.y0 for b in boxes if b.y0 > 0) - clearance
    y_lo = max(b.y1 for b in boxes if b.y1 < 0) + clearance
    x_min = 0.0
    x_max = max(b.x1 for b in boxes if b.y0 > 0) + 4.0
    return x_min, x_max, y_lo, y_hi


# ---------------- 激光雷达仿真 ----------------

def _ray_box(ox, oy, dx, dy, box):
    """2D 射线与矩形求交，返回最近正 t（无交返回 inf）。"""
    tmin, tmax = 0.0, float("inf")
    for o, d, lo, hi in ((ox, dx, box.x0, box.x1), (oy, dy, box.y0, box.y1)):
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return float("inf")
        else:
            t1, t2 = (lo - o) / d, (hi - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return float("inf")
    return tmin if tmax >= 0 else float("inf")


def _ray_circle(ox, oy, dx, dy, cx, cy, r):
    fx, fy = ox - cx, oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0:
        return float("inf")
    sq = math.sqrt(disc)
    t1 = -b - sq
    t2 = -b + sq
    if t1 > 0:
        return t1
    if t2 > 0:
        return t2
    return float("inf")


def lidar_scan(origin, boxes, obstacles, t, n_beams=180, max_range=6.0,
               range_sigma=0.03, clutter_rate=0.03, rng=None):
    """360° 单线激光雷达仿真：返回 Nx2 世界系点云（xy）及每条光束量程。"""
    if rng is None:
        rng = np.random.default_rng(0)
    ox, oy = float(origin[0]), float(origin[1])
    ang = np.linspace(0.0, 2 * math.pi, n_beams, endpoint=False) + rng.normal(0, 0.005, n_beams)
    pts = []
    # 只保留量程内的建筑
    near_boxes = [b for b in boxes if b.dist(origin) <= max_range + 0.2]
    for a in ang:
        dx, dy = math.cos(a), math.sin(a)
        best = max_range
        for b in near_boxes:
            tt = _ray_box(ox, oy, dx, dy, b)
            if tt < best:
                best = tt
        for ob in obstacles:
            p = ob.pos(t)
            if p is None or not ob.active(t):
                continue
            tt = _ray_circle(ox, oy, dx, dy, p[0], p[1], ob.radius)
            if tt < best:
                best = tt
        if best >= max_range - 1e-9:
            continue
        r = best + rng.normal(0, range_sigma)
        if r <= 0.05 or r >= max_range:
            continue
        if rng.random() < 0.03:   # 少量漏检
            continue
        pts.append([ox + r * dx, oy + r * dy])
    pts = np.array(pts) if pts else np.zeros((0, 2))
    # 少量散射杂点
    if rng.random() < 0.5 and len(pts):
        k = max(1, int(clutter_rate * len(pts)))
        clutter = origin + rng.uniform(-max_range * 0.5, max_range * 0.5, size=(k, 2))
        pts = np.vstack([pts, clutter])
    return pts


def default_scenario(seed=0, n_obstacles=4):
    """生成一次随机动态障碍物场景（行人横穿街道，横穿时刻与无人机到达时刻重叠）。"""
    rng = np.random.default_rng(seed)
    xs = [8.0, 13.5, 19.0, 24.5, 28.5][:n_obstacles]
    obs = []
    colors = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]
    for i, x in enumerate(xs):
        x = x + rng.uniform(-0.8, 0.8)
        vy = rng.uniform(0.75, 1.25) * (1 if rng.random() < 0.5 else -1)
        y0 = -1.45 * (1 if vy > 0 else -1)
        # 无人机名义到达时刻 t_arr ≈ (x-1)/1.1；让障碍物在 t_arr 附近位于街心
        t_arr = (x - 1.0) / 1.1
        t_mid = t_arr + rng.uniform(-0.6, 0.9)
        half = 1.45 / abs(vy)
        t0 = t_mid - half
        obs.append(MovingObstacle(x, y0, vy, t0, radius=rng.uniform(0.22, 0.30),
                                  color=colors[i % len(colors)]))
    return obs
