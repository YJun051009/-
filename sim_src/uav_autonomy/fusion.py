"""多模态融合定位（ESIKF 框架）+ 传感器健康度动态权重（创新点一）

设计要点
--------
1. 状态量 x = [p(3), v(3)]，IMU 加速度作为控制输入做预测；
2. 两类观测：
   - LiDAR 里程计（扫描匹配位置，基准噪声 sigma_l）
   - 视觉里程计（相机位置，基准噪声 sigma_v）
3. 基线方法：固定观测噪声 R（按标称值），无野值抑制（baseline_ekf）；
4. 本方法（ours）：
   - 用新息 NIS（normalized innovation squared）在线评估每个传感器健康度
     health = exp(-max(0, nis_norm - 1) / kappa)，nis_norm = NIS / dof；
   - 将健康度映射为观测噪声协方差缩放：R_eff = R_nom / max(health, h_min)；
   - 对瞬时野值做卡方门控（NIS > gate 的观测直接剔除）；
   即“健康度评估 → 测量噪声协方差 R 的缩放”，对应申报书创新点一。

所有实验均由本文件 + experiments/exp1_fusion_degraded.py 复现。
"""
from __future__ import annotations

import numpy as np


class ESIKF:
    """迭代扩展卡尔曼滤波（位置观测为线性模型，迭代一次即收敛；保留迭代形式以便后续接入非线性观测）。"""

    def __init__(self, x0, P0, dt):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.dt = dt
        self.n = 6
        # 状态转移：p += v*dt + 0.5*a*dt^2, v += a*dt
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        self.F = F
        B = np.zeros((6, 3))
        B[0:3, :] = 0.5 * dt * dt * np.eye(3)
        B[3:6, :] = dt * np.eye(3)
        self.B = B

    def predict(self, a_imu, q_acc):
        self.x = self.F @ self.x + self.B @ np.asarray(a_imu, dtype=float)
        q = np.zeros((6, 6))
        q[0:3, 0:3] = (0.25 * self.dt ** 4) * (q_acc ** 2) * np.eye(3)
        q[0:3, 3:6] = (0.5 * self.dt ** 3) * (q_acc ** 2) * np.eye(3)
        q[3:6, 0:3] = q[0:3, 3:6]
        q[3:6, 3:6] = (self.dt ** 2) * (q_acc ** 2) * np.eye(3)
        self.P = self.F @ self.P @ self.F.T + q
        return self.x

    def update_pos(self, z, R, iterations=1):
        """位置观测 z = x[0:3]，迭代 EKF 更新。返回新息 NIS。"""
        H = np.zeros((3, 6))
        H[:, 0:3] = np.eye(3)
        z = np.asarray(z, dtype=float)
        x_pred = self.x.copy()
        x_it = self.x.copy()
        nis = np.nan
        for _ in range(iterations):
            y = z - H @ x_it
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            x_it = x_pred + K @ y
            nis = float(y @ np.linalg.solve(S, y))
        self.x = x_it
        I = np.eye(self.n)
        # Joseph 形式保证数值稳定
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T
        return nis


class SensorHealthTracker:
    """基于新息序列的传感器健康度评估（滑动窗口 NIS → health ∈ (0,1]）。"""

    def __init__(self, window=25, kappa=2.5, h_min=0.05, gate=16.27):
        self.window = int(window)
        self.kappa = float(kappa)
        self.h_min = float(h_min)
        self.gate = float(gate)  # chi2(3, 0.999) ≈ 16.27
        self.buf = []

    def push(self, nis):
        self.buf.append(float(nis))
        if len(self.buf) > self.window:
            self.buf.pop(0)
        return self.health()

    def health(self):
        if not self.buf:
            return 1.0
        nis_norm = float(np.mean(self.buf)) / 3.0  # dof = 3
        h = float(np.exp(-max(0.0, nis_norm - 1.0) / self.kappa))
        return max(self.h_min, min(1.0, h))

    def inflate(self, R_nom):
        h = self.health()
        return R_nom / max(h, self.h_min), h


def make_truth_traj(T=40.0, dt=0.05, seed=0):
    """一条带加速/转弯的城市飞行真值轨迹（3D），返回 t, p(3), v(3), a(3)。"""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T + 1e-9, dt)
    # 速度沿 x 前进 2 m/s，叠加横向/垂向正弦机动（模拟转弯与爬升）
    wx, wy, wz = 0.35, 0.5, 0.27
    px = 2.0 * t + 2.5 * np.sin(wx * t)
    py = 4.0 * np.sin(wy * t) + 1.0 * np.sin(2 * wy * t)
    pz = 3.0 + 0.8 * np.sin(wz * t)
    p = np.stack([px, py, pz], axis=1)
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    # 每种子叠加亚厘米级初值扰动，保证不同种子的真值轨迹略有差异
    p += rng.normal(0, 0.01)
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    return t, p, v, a


# 场景配置：每类退化场景给出 (lidar 噪声倍率, lidar 野值率, 视觉噪声倍率, 视觉野值率)
SCENARIOS = {
    "normal":   dict(lidar_mult=1.0, lidar_out=0.0, vis_mult=1.0,  vis_out=0.0),
    "dark":     dict(lidar_mult=1.0, lidar_out=0.0, vis_mult=8.0,  vis_out=0.15),
    "textureless": dict(lidar_mult=1.2, lidar_out=0.05, vis_mult=12.0, vis_out=0.20),
    "corridor": dict(lidar_mult=8.0, lidar_out=0.10, vis_mult=2.0,  vis_out=0.05),
    "fast_rot": dict(lidar_mult=3.0, lidar_out=0.05, vis_mult=6.0,  vis_out=0.12),
    "lidar_outlier": dict(lidar_mult=2.0, lidar_out=0.25, vis_mult=2.0, vis_out=0.05),
    "compound": dict(lidar_mult=5.0, lidar_out=0.12, vis_mult=10.0, vis_out=0.20),
}

SIGMA_LIDAR = 0.08   # m
SIGMA_VIS = 0.15     # m
SIGMA_IMU = 0.20     # m/s^2
Q_ACC = 0.35         # 过程噪声加速度谱密度


def update_with_health(filt, z, R, tracker, method):
    """用一帧观测更新滤波器（本方法：NIS 门控 + 健康度缩放 R；基线：固定 R 直接更新）。

    返回该观测是否被接受。该函数被 run_fusion 与闭环仿真（sim.OnboardLocalizer）
    共用，保证“融合实验”和“闭环实验”中定位模块口径一致。
    """
    if method == "baseline":
        filt.update_pos(z, R)
        return True
    x_back, P_back = filt.x.copy(), filt.P.copy()
    nis = filt.update_pos(z, R)
    if nis > tracker.gate:
        # 瞬时野值：拒收，并把饱和 NIS 推入健康度窗口（该传感器健康度下降）
        filt.x, filt.P = x_back, P_back
        tracker.push(tracker.gate)
        return False
    tracker.push(nis)
    # 健康度反馈：用缩放后的 R 再更新一次
    R_scaled, _ = tracker.inflate(R)
    filt.x, filt.P = x_back, P_back
    filt.update_pos(z, R_scaled)
    return True


def run_fusion(scenario, seed=0, T=40.0, dt=0.05, method="ours", degrade=True):
    """运行一次融合定位仿真，返回轨迹误差序列（米）与统计量。"""
    cfg = SCENARIOS[scenario] if degrade else SCENARIOS["normal"]
    rng = np.random.default_rng(seed)
    t, p_true, v_true, a_true = make_truth_traj(T=T, dt=dt, seed=seed)

    x0 = np.concatenate([p_true[0], v_true[0]])
    P0 = np.eye(6) * 1.0
    filt = ESIKF(x0, P0, dt)

    R_l = (SIGMA_LIDAR * cfg["lidar_mult"]) ** 2 * np.eye(3)
    R_v = (SIGMA_VIS * cfg["vis_mult"]) ** 2 * np.eye(3)
    # 走廊/退化场景：LiDAR 在某一轴上发生几何退化（沿走廊方向尺度不可观）
    lidar_aniso = np.eye(3)
    if scenario == "corridor":
        lidar_aniso = np.diag([4.0, 1.0, 1.0])

    h_l = SensorHealthTracker()
    h_v = SensorHealthTracker()

    err = np.zeros(len(t))
    accepted = {"lidar": 0, "vis": 0}
    total = {"lidar": 0, "vis": 0}

    for k in range(1, len(t)):
        a_meas = a_true[k] + rng.normal(0, SIGMA_IMU, 3)
        filt.predict(a_meas, Q_ACC)

        # ---- LiDAR 观测 ----
        zl = p_true[k] + rng.normal(0, 1, 3) * np.sqrt(np.diag(R_l)) * np.sqrt(np.diag(lidar_aniso))
        if cfg["lidar_out"] > 0 and rng.random() < cfg["lidar_out"]:
            zl = zl + rng.normal(0, 3.0, 3)  # 野值：3m 级跳变
        total["lidar"] += 1
        if update_with_health(filt, zl, R_l, h_l, method):
            accepted["lidar"] += 1

        # ---- 视觉观测 ----
        zv = p_true[k] + rng.normal(0, 1, 3) * np.sqrt(np.diag(R_v))
        if cfg["vis_out"] > 0 and rng.random() < cfg["vis_out"]:
            zv = zv + rng.normal(0, 3.0, 3)
        total["vis"] += 1
        if update_with_health(filt, zv, R_v, h_v, method):
            accepted["vis"] += 1

        err[k] = np.linalg.norm(filt.x[0:3] - p_true[k])
        if not np.isfinite(err[k]):
            err[k] = 100.0

    rmse = float(np.sqrt(np.mean(err[1:] ** 2)))
    max_err = float(np.max(err[1:]))
    p95 = float(np.percentile(err[1:], 95))
    return dict(
        scenario=scenario, method=method, seed=seed,
        rmse=rmse, max_err=max_err, p95=p95,
        err_series=err,
        accept_rate_lidar=accepted["lidar"] / max(1, total["lidar"]),
        accept_rate_vis=accepted["vis"] / max(1, total["vis"]),
    )
