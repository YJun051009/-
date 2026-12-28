"""闭环仿真：城市街道环境中的“感知 → 预测 → 规划 → 动态阈值协调”全流程。

流程（每个仿真步 dt=0.02s）：
  1. 机载融合定位（可开关）：以真值轨迹加退化观测驱动 fusion.ESIKF，
     输出带误差的位置/速度估计（loc_mode = perfect / baseline / ours）；
  2. 激光雷达 10Hz 扫描（从定位估计位姿出发）→ 静态地图背景剔除 → DBSCAN 聚类；
  3. 多目标跟踪（Tracker）+ IMM/CV 预测 → 动态障碍物航迹；
  4. 局部 B 样条优化器 5Hz 重规划（SFC 走廊约束 + 静态/动态障碍排斥）；
  5. 动态阈值协调器根据局部轨迹与全局参考的偏离度调节安全阈值（ours）
     或使用固定阈值（fixed 基线）；
  6. 双积分无人机模型跟踪参考轨迹（控制器反馈量同样来自定位估计），检测碰撞并统计指标。

可复现：所有随机性由 seed 决定。
"""
from __future__ import annotations

import math
import numpy as np

from . import dbscan, fusion
from .world import lidar_scan, load_city_map, street_corridor, default_scenario
from .coordinator import DynamicThresholdCoordinator, FixedThreshold
from .planner import BSplineTraj, GlobalPath, LocalPlanner
from .tracker import Tracker

DRONE_RADIUS = 0.15
OBS_DT = 0.05          # 融合定位观测频率（与 exp1 一致：20 Hz）


class OnboardLocalizer:
    """机载多模态融合定位（复用 fusion.py 的 ESIKF + 传感器健康度 + NIS 门控）。

    mode:
      - "perfect"  ：直接用真值位姿（无误差，作为对照）；
      - "baseline" ：固定观测噪声 R、无野值抑制；
      - "ours"     ：健康度评估 → R 自适应缩放 + NIS 卡方门控。
    观测模型与 exp1_fusion_degraded 完全相同（场景噪声倍率/野值率取自 fusion.SCENARIOS），
    只是真值轨迹换成闭环仿真的实际飞行轨迹。
    """

    def __init__(self, mode="perfect", scenario="compound", seed=0, dt=0.02):
        self.mode = mode
        self.scenario = scenario
        self.dt = float(dt)
        self.cfg = fusion.SCENARIOS[scenario] if mode != "perfect" else fusion.SCENARIOS["normal"]
        self.rng = np.random.default_rng(9000 + int(seed))
        self.R_l = (fusion.SIGMA_LIDAR * self.cfg["lidar_mult"]) ** 2 * np.eye(3)
        self.R_v = (fusion.SIGMA_VIS * self.cfg["vis_mult"]) ** 2 * np.eye(3)
        self.h_l = fusion.SensorHealthTracker()
        self.h_v = fusion.SensorHealthTracker()
        self.filt = None
        self.next_obs = 0.0
        self.est_p = None
        self.est_v = None
        self.errs = []

    def reset(self, p, v, t=0.0):
        p = np.asarray(p, float)
        v = np.asarray(v, float)
        self.est_p = p.copy()
        self.est_v = v.copy()
        self.next_obs = t
        if self.mode == "perfect":
            self.filt = None
            return
        x0 = np.array([p[0], p[1], 0.0, v[0], v[1], 0.0])
        P0 = np.eye(6) * 1e-3
        self.filt = fusion.ESIKF(x0, P0, self.dt)

    def step(self, t, a_cmd, p_true, v_true):
        """推进一步：IMU 预测 + （20 Hz）退化观测更新；返回估计位置/速度。"""
        if self.mode == "perfect":
            self.est_p = np.asarray(p_true, float).copy()
            self.est_v = np.asarray(v_true, float).copy()
            return self.est_p, self.est_v
        a_true = np.array([a_cmd[0], a_cmd[1], 0.0], float)
        a_meas = a_true + self.rng.normal(0, fusion.SIGMA_IMU, 3)
        self.filt.predict(a_meas, fusion.Q_ACC)
        if t >= self.next_obs - 1e-9:
            self.next_obs = t + OBS_DT
            z_true = np.array([p_true[0], p_true[1], 0.0])
            zl = z_true + self.rng.normal(0, 1, 3) * np.sqrt(np.diag(self.R_l))
            if self.cfg["lidar_out"] > 0 and self.rng.random() < self.cfg["lidar_out"]:
                zl = zl + self.rng.normal(0, 3.0, 3)
            fusion.update_with_health(self.filt, zl, self.R_l, self.h_l, self.mode)
            zv = z_true + self.rng.normal(0, 1, 3) * np.sqrt(np.diag(self.R_v))
            if self.cfg["vis_out"] > 0 and self.rng.random() < self.cfg["vis_out"]:
                zv = zv + self.rng.normal(0, 3.0, 3)
            fusion.update_with_health(self.filt, zv, self.R_v, self.h_v, self.mode)
        self.est_p = self.filt.x[0:2].copy()
        self.est_v = self.filt.x[3:5].copy()
        self.errs.append(float(np.linalg.norm(self.est_p - np.asarray(p_true, float)[:2])))
        return self.est_p, self.est_v

    def rmse(self, warmup=1.0, dt=0.02):
        k0 = int(warmup / dt)
        e = np.asarray(self.errs[k0:], float) if len(self.errs) > k0 else np.asarray(self.errs, float)
        if len(e) == 0:
            return 0.0, 0.0
        return float(np.sqrt(np.mean(e ** 2))), float(np.max(e))


def cluster_detections(points, boxes, street_lo, street_hi):
    """静态地图背景剔除 + DBSCAN 聚类 → 动态障碍物候选质心。"""
    if len(points) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    # 背景剔除：落在建筑外扩 0.35m 内的点属于静态结构
    keep = np.ones(len(points), dtype=bool)
    for b in boxes:
        # 向量化：框外扩后的矩形的 dist
        dx = np.maximum(np.maximum(b.x0 - points[:, 0], 0.0), points[:, 0] - b.x1)
        dy = np.maximum(np.maximum(b.y0 - points[:, 1], 0.0), points[:, 1] - b.y1)
        keep &= np.hypot(dx, dy) > 0.35
    pts = points[keep]
    if len(pts) < 4:
        return np.zeros((0, 2)), np.zeros((0, 2))
    labels = dbscan.dbscan(pts, eps=0.30, min_samples=3)
    cents = []
    for c in range(labels.max() + 1 if len(labels) else 0):
        p = pts[labels == c]
        if len(p) < 4:
            continue
        cxy = p.mean(axis=0)
        rad = float(np.max(np.linalg.norm(p - cxy, axis=1)))
        if rad > 0.75:
            continue  # 过大可能是残留墙体
        if not (street_lo - 0.3 < cxy[1] < street_hi + 0.3):
            continue
        cents.append(cxy)
    if not cents:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.array(cents), pts


class ClosedLoopSim:
    def __init__(self, method="ours", seed=0, T_max=70.0, dt=0.02, goal_x=None,
                 loc_mode="perfect", loc_scenario="compound", pred_model="imm",
                 pred_metric=False):
        self.method = method
        self.seed = int(seed)
        self.dt = float(dt)
        self.T_max = float(T_max)
        self.loc_mode = loc_mode
        self.loc_scenario = loc_scenario
        self.pred_model = pred_model
        self.pred_metric = bool(pred_metric)

        self.boxes = load_city_map()
        self.corridor = street_corridor(self.boxes)
        self.x_min, self.x_max, self.y_lo, self.y_hi = self.corridor
        self.goal_x = float(goal_x if goal_x is not None else self.x_max - 2.0)
        self.obstacles = default_scenario(seed)
        self.rng = np.random.default_rng(1000 + seed)

        self.global_path = GlobalPath(0.0, self.goal_x, y0=0.0, speed=1.1)
        self.planner = LocalPlanner(self.boxes, self.corridor)
        if method == "ours":
            self.coordinator = DynamicThresholdCoordinator(margin_min=0.20, margin_max=0.60, d_ref=0.35)
        else:
            self.coordinator = FixedThreshold(0.35)
        self.tracker = Tracker(dt=0.1, gate=0.9, confirm_hits=3, max_misses=6, model=pred_model)

        # 无人机状态（真值 + 机载定位估计）
        self.p = np.array([1.0, 0.0])
        self.v = np.array([0.0, 0.0])
        self.p_hat = self.p.copy()
        self.v_hat = self.v.copy()
        self.localizer = OnboardLocalizer(loc_mode, loc_scenario, seed, dt=self.dt)
        self.localizer.reset(self.p, self.v)
        self.t = 0.0
        self.traj = None
        self.t_plan = 0.0
        self.next_scan = 0.0
        self.next_plan = 0.0

        # 记录
        self.hist = []          # every 0.1s: dict(t, x, y, margin, dev, n_tracks)
        self.replans = 0
        self.margins = []
        self.devs = []
        self.min_clearance = float("inf")
        self.collision = False
        self.done = False
        self.success = False
        self.path_length = 0.0
        self.last_xy = self.p.copy()
        self.tracks_seen = {}
        self.pred_errs = []          # 航迹 1s 预测误差（相对真值障碍物）

    # ---------------- 感知/跟踪 ----------------
    def _scan(self):
        # 激光雷达与检测均基于机载定位估计位姿（定位误差会传导到感知）
        pts = lidar_scan(self.p_hat, self.boxes, self.obstacles, self.t,
                         n_beams=180, max_range=6.0, range_sigma=0.03, rng=self.rng)
        dets, _ = cluster_detections(pts, self.boxes, self.y_lo, self.y_hi)
        self.tracker.step(dets)
        for tr in self.tracker.confirmed():
            pos, vel = tr.state()
            self.tracks_seen[tr.id] = (pos.copy(), vel.copy())
        if self.pred_metric:
            self._score_prediction()

    def _score_prediction(self):
        """对已确认的动态航迹做 1s 开环预测，与最近真值障碍物的真实位置比较。"""
        t_ahead = self.t + 1.0
        for tr in self.tracker.confirmed():
            pos, vel = tr.state()
            if np.linalg.norm(vel) < 0.15:
                continue
            best, best_d = None, 1.6
            for ob in self.obstacles:
                q = ob.pos(self.t)
                if q is None or not ob.active(self.t):
                    continue
                d = float(np.linalg.norm(q - pos))
                if d < best_d:
                    best, best_d = ob, d
            if best is None or not best.active(t_ahead):
                continue
            pred = np.asarray(tr.imm.predict_ahead(10), float)   # 10 步 = 1.0 s
            true_future = best.pos(t_ahead)
            if true_future is None:
                continue
            self.pred_errs.append(float(np.linalg.norm(pred - true_future)))

    # ---------------- 规划 ----------------
    def _plan(self):
        margin = self.coordinator.margin
        dyn = self.tracker.dynamic_tracks(v_min=0.15)
        traj = self.planner.plan(self.t, self.p_hat, self.v_hat, self.goal_x, margin,
                                 tracks=dyn, global_path=self.global_path, n_iter=12, lr=0.01)
        self.traj = traj
        self.t_plan = self.t
        self.replans += 1
        # 偏离度：局部轨迹采样点到全局参考折线的最大距离 → 更新阈值
        samples = traj.sample(self.planner.ts)
        dev = max(self.global_path.distance_to(q) for q in samples)
        self.devs.append(dev)
        new_margin = self.coordinator.update(dev)
        self.margins.append(new_margin)

    # ---------------- 一个仿真步 ----------------
    def step(self):
        dt = self.dt
        # 1) 感知与规划触发
        if self.t >= self.next_scan:
            self._scan()
            self.next_scan += 0.1
        if self.t >= self.next_plan or self.traj is None:
            self._plan()
            self.next_plan = self.t + 0.2

        # 2) 跟踪参考轨迹（控制器反馈量来自机载定位估计）
        t_loc = min(self.t - self.t_plan + 0.25, self.traj.T - 0.05)
        p_ref, v_ref = self.traj.eval(t_loc)
        a_cmd = 4.0 * (p_ref - self.p_hat) + 3.0 * (v_ref - self.v_hat)
        an = np.linalg.norm(a_cmd)
        if an > 4.0:
            a_cmd *= 4.0 / an
        self.v = self.v + a_cmd * dt
        vn = np.linalg.norm(self.v)
        if vn > 1.6:
            self.v *= 1.6 / vn
        self.p = self.p + self.v * dt
        self.t += dt
        self.path_length += float(np.linalg.norm(self.p - self.last_xy))
        self.last_xy = self.p.copy()
        # 2b) 机载融合定位：IMU 预测 + 退化观测更新 → 新的位姿估计
        self.p_hat, self.v_hat = self.localizer.step(self.t, a_cmd, self.p, self.v)

        # 3) 碰撞与间隔统计
        d_static = min(b.dist(self.p) for b in self.boxes) - DRONE_RADIUS
        d_dyn = float("inf")
        for ob in self.obstacles:
            if ob.active(self.t):
                d = float(np.linalg.norm(self.p - ob.pos(self.t))) - ob.radius - DRONE_RADIUS
                d_dyn = min(d_dyn, d)
        clearance = min(d_static, d_dyn)
        self.min_clearance = min(self.min_clearance, clearance)
        if clearance < -0.02:
            self.collision = True

        # 4) 记录
        if int(round(self.t / 0.1)) != int(round((self.t - dt) / 0.1)):
            self.hist.append(dict(t=self.t, x=float(self.p[0]), y=float(self.p[1]),
                                  margin=float(self.coordinator.margin),
                                  dev=float(self.devs[-1]) if self.devs else 0.0,
                                  n_tracks=len(self.tracker.confirmed())))

        # 5) 终止判断
        if self.p[0] >= self.goal_x:
            self.success = not self.collision
            self.done = True
        elif self.collision or self.t >= self.T_max:
            self.done = True

    def run(self):
        while not self.done:
            self.step()
        return self.metrics()

    def metrics(self):
        dyn_active = sum(1 for ob in self.obstacles if ob.t_start < self.T_max)
        loc_rmse, loc_max = self.localizer.rmse(dt=self.dt)
        pred1 = float(np.sqrt(np.mean(np.square(self.pred_errs)))) if self.pred_errs else float("nan")
        return dict(
            method=self.method, seed=self.seed, success=int(self.success and not self.collision),
            collision=int(self.collision), time=float(self.t), path_length=float(self.path_length),
            min_clearance=float(self.min_clearance),
            replans=int(self.replans),
            margin_mean=float(np.mean(self.margins)) if self.margins else 0.0,
            margin_max=float(np.max(self.margins)) if self.margins else 0.0,
            dev_mean=float(np.mean(self.devs)) if self.devs else 0.0,
            dev_max=float(np.max(self.devs)) if self.devs else 0.0,
            n_obstacles=int(len(self.obstacles)),
            tracks_confirmed=int(len(self.tracks_seen)),
            loc_mode=self.loc_mode, loc_scenario=self.loc_scenario,
            pred_model=self.pred_model,
            loc_rmse=loc_rmse, loc_max=loc_max,
            pred1_rmse=pred1, n_pred_pairs=len(self.pred_errs),
        )
