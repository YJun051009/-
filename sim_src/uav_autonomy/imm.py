"""IMM 交互多模型运动预测（创新点三）

模型集：CV（匀速）、CA（匀加速）、CT+（左转 ω=+ω0）、CT-（右转 ω=-ω0）。
每个模型一个线性/近似线性卡尔曼滤波，IMM 负责：
  1) 模型概率混合（mixing）；
  2) 各模型条件预测 + 观测更新；
  3) 用似然更新模型概率；
  4) 输出加权组合状态（供局部规划器做动态障碍物轨迹预测）。

对照实验（experiments/exp2_imm_prediction.py）：
  - CV-only 卡尔曼滤波
  - CA-only 卡尔曼滤波
  - IMM（本实现）
在“直线→转弯→直线→加速→直线→反向转弯”的机动目标上，比较 1s 预测的 RMSE。
"""
from __future__ import annotations

import numpy as np

# ---------------- 单模型卡尔曼滤波 ----------------


class _KF:
    """通用线性卡尔曼滤波（n 维状态、2 维位置观测）。"""

    def __init__(self, F, H, Q, R, x0, P0):
        self.F = np.asarray(F, float)
        self.H = np.asarray(H, float)
        self.Q = np.asarray(Q, float)
        self.R = np.asarray(R, float)
        self.x = np.asarray(x0, float).copy()
        self.P = np.asarray(P0, float).copy()
        self.n = self.x.shape[0]

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(self.n) - K @ self.H) @ self.P
        # 高斯似然（用于 IMM 模型概率更新）
        detS = np.linalg.det(S)
        ll = -0.5 * (y @ np.linalg.solve(S, y) + np.log(max(detS, 1e-12)))
        return float(ll)

    def return_cov(self):
        return self.P

    def predict_ahead(self, steps):
        """开环预测 steps 步后的位置（不更新）。"""
        F = self.F
        x = self.x.copy()
        for _ in range(steps):
            x = F @ x
        return x[0:2]


def cv_model(dt, q, R, x0):
    F = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    Q = q * np.array([
        [dt ** 3 / 3, 0, dt ** 2 / 2, 0],
        [0, dt ** 3 / 3, 0, dt ** 2 / 2],
        [dt ** 2 / 2, 0, dt, 0],
        [0, dt ** 2 / 2, 0, dt],
    ], float)
    P0 = np.diag([1.0, 1.0, 4.0, 4.0])
    return _KF(F, H, Q, R, x0, P0)


def ca_model(dt, q, R, x0):
    F = np.array([
        [1, 0, dt, 0, 0.5 * dt ** 2, 0],
        [0, 1, 0, dt, 0, 0.5 * dt ** 2],
        [0, 0, 1, 0, dt, 0],
        [0, 0, 0, 1, 0, dt],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ], float)
    H = np.zeros((2, 6))
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    Q = q * np.eye(6) * dt ** 2 * 0.05
    Q[0, 0] = Q[1, 1] = q * dt ** 5 / 20
    Q[2, 2] = Q[3, 3] = q * dt ** 3 / 3
    Q[4, 4] = Q[5, 5] = q * dt
    P0 = np.diag([1.0, 1.0, 4.0, 4.0, 9.0, 9.0])
    return _KF(F, H, Q, R, x0, P0)


def ct_model(dt, omega, q, R, x0):
    """协调转弯模型：状态 [x, y, vx, vy]；F 为非线性转移的局部线性化。"""
    th = omega * dt
    c, s = np.cos(th), np.sin(th)
    F = np.array([
        [1, 0, np.sin(th) / omega, -(1 - c) / omega],
        [0, 1, (1 - c) / omega, np.sin(th) / omega],
        [0, 0, c, -s],
        [0, 0, s, c],
    ], float)
    if abs(omega) < 1e-6:
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    Q = q * np.array([
        [dt ** 3 / 3, 0, dt ** 2 / 2, 0],
        [0, dt ** 3 / 3, 0, dt ** 2 / 2],
        [dt ** 2 / 2, 0, dt, 0],
        [0, dt ** 2 / 2, 0, dt],
    ], float)
    P0 = np.diag([1.0, 1.0, 4.0, 4.0])
    return _KF(F, H, Q, R, x0, P0)


class IMM:
    """交互多模型滤波器。models: list of (name, kf, omega_or_None)。"""

    def __init__(self, dt, omega=0.7, q=0.2, meas_sigma=0.3, x_meas=None):
        self.dt = float(dt)
        self.R = (meas_sigma ** 2) * np.eye(2)
        R = self.R
        x = x_meas if x_meas is not None else np.zeros(2)
        # 统一映射：每个模型提供自己的初始状态
        z = np.asarray(x, float)
        self.models = [
            ("CV", cv_model(dt, q, R, np.array([z[0], z[1], 0.0, 0.0])), None, 4),
            ("CA", ca_model(dt, q, R, np.array([z[0], z[1], 0.0, 0.0, 0.0, 0.0])), None, 6),
            ("CT+", ct_model(dt, +omega, q, R, np.array([z[0], z[1], 0.0, 0.0])), +omega, 4),
            ("CT-", ct_model(dt, -omega, q, R, np.array([z[0], z[1], 0.0, 0.0])), -omega, 4),
        ]
        self.mu = np.ones(len(self.models)) / len(self.models)
        # 模型转移概率矩阵（对角占优：模型保持性强）
        # 参数（omega=0.7, q=0.2, 对角 0.96）经 60s 机动目标扫参确定，见 experiments/exp2
        self.Pi = np.array([
            [0.96, 0.0133, 0.0133, 0.0134],
            [0.0133, 0.96, 0.0133, 0.0134],
            [0.0133, 0.0133, 0.96, 0.0134],
            [0.0133, 0.0133, 0.0134, 0.96],
        ], float)

    # ---- 状态转换工具：统一到“位置+速度”的 4 维表示 ----
    def _state4(self, i, x):
        if self.models[i][3] == 4:
            return x.copy()
        else:  # CA: [x,y,vx,vy,ax,ay]
            return np.array([x[0], x[1], x[2], x[3]], float)

    def _set_state4(self, i, x4):
        """把混合后的 4 维状态写回第 i 个模型（保留其原有加速度状态或置零）。"""
        kf = self.models[i][1]
        if self.models[i][3] == 4:
            kf.x = x4.copy()
        else:
            ax, ay = kf.x[4], kf.x[5]
            kf.x = np.array([x4[0], x4[1], x4[2], x4[3], ax, ay], float)

    def predict(self):
        n = len(self.models)
        # 1) 混合概率 mu_ij
        c_bar = self.Pi.T @ self.mu  # 预测模型概率
        c_bar = np.maximum(c_bar, 1e-12)
        # 2) 每个模型的混合初值
        mixed_x = []
        for j in range(n):
            w = (self.Pi[:, j] * self.mu) / c_bar[j]
            x_mix = np.zeros(4)
            for i in range(n):
                x_mix += w[i] * self._state4(i, self.models[i][1].x)
            mixed_x.append(x_mix)
        for j in range(n):
            self._set_state4(j, mixed_x[j])
        # 3) 各模型独立预测
        for _, kf, _, _ in self.models:
            kf.predict()
        self._c_bar = c_bar

    def update(self, z):
        n = len(self.models)
        log_lik = np.zeros(n)
        for j, (_, kf, _, _) in enumerate(self.models):
            log_lik[j] = kf.update(z)
        # 模型概率更新：mu_j ∝ c_bar_j * exp(log_lik_j)
        log_post = np.log(np.maximum(self._c_bar, 1e-12)) + log_lik
        log_post -= np.max(log_post)
        mu = np.exp(log_post)
        self.mu = mu / np.sum(mu)

    def combined_state(self):
        """加权组合后的 [x, y, vx, vy] 与 2×2 位置协方差。"""
        n = len(self.models)
        x4 = np.zeros(4)
        for i in range(n):
            x4 += self.mu[i] * self._state4(i, self.models[i][1].x)
        Pf = np.zeros((4, 4))
        for i in range(n):
            x_i = self._state4(i, self.models[i][1].x)
            d = x_i - x4
            P4 = self.models[i][1].P[:4, :4]
            Pf += self.mu[i] * (P4 + np.outer(d, d))
        return x4, Pf

    def predict_ahead(self, steps):
        """多步开环预测（每个模型各自预测后按模型概率加权）。"""
        n = len(self.models)
        pos = np.zeros(2)
        for i, (_, kf, _, _) in enumerate(self.models):
            pos += self.mu[i] * kf.predict_ahead(steps)
        return pos


# ---------------- 对照：单模型 CV / CA 滤波器 ----------------

class SingleModelFilter:
    def __init__(self, kind, dt, q=0.8, meas_sigma=0.3, x_meas=None):
        R = (meas_sigma ** 2) * np.eye(2)
        z = x_meas if x_meas is not None else np.zeros(2)
        if kind == "CV":
            self.kf = cv_model(dt, q, R, np.array([z[0], z[1], 0.0, 0.0]))
            self.dim = 4
        else:
            self.kf = ca_model(dt, q, R, np.array([z[0], z[1], 0.0, 0.0, 0.0, 0.0]))
            self.dim = 6

    def predict(self):
        self.kf.predict()

    def update(self, z):
        self.kf.update(z)

    def predict_ahead(self, steps):
        return self.kf.predict_ahead(steps)


# ---------------- 机动目标真值轨迹 ----------------

def make_maneuver_target(T=60.0, dt=0.1, seed=0):
    """生成带机动的目标轨迹：直线 → 左转 → 直线 → 加速 → 直线 → 右转 → 直线。"""
    rng = np.random.default_rng(seed)
    n = int(round(T / dt)) + 1
    t = np.arange(n) * dt
    p = np.zeros((n, 2))
    x, y = 0.0, 0.0
    speed = 1.0
    heading = 0.0
    for k in range(1, n):
        tt = t[k]
        if 10.0 <= tt < 16.0:
            omega = 0.6          # 左转
            accel = 0.0
        elif 26.0 <= tt < 34.0:
            omega = 0.0
            accel = 0.5          # 加速
        elif 44.0 <= tt < 50.0:
            omega = -0.7         # 右转
            accel = 0.0
        else:
            omega = 0.0
            accel = 0.0
        if 34.0 <= tt < 36.0:
            accel = -0.5         # 减速
        speed = max(0.2, speed + accel * dt)
        heading += omega * dt
        x += speed * np.cos(heading) * dt
        y += speed * np.sin(heading) * dt
        p[k] = [x, y]
    # 观测噪声
    obs = p + rng.normal(0, 0.3, size=p.shape)
    return t, p, obs


def run_prediction_experiment(kind="IMM", seed=0, T=60.0, dt=0.1, horizon_s=1.0, meas_sigma=0.3):
    """运行一次滤波+1s 预测，返回时间序列的预测误差。kind ∈ {IMM, CV, CA}"""
    t, p_true, obs = make_maneuver_target(T=T, dt=dt, seed=seed)
    steps = int(round(horizon_s / dt))
    if kind == "IMM":
        filt = IMM(dt, omega=0.7, q=0.2, meas_sigma=meas_sigma, x_meas=obs[0])
    else:
        filt = SingleModelFilter(kind, dt, q=0.8, meas_sigma=meas_sigma, x_meas=obs[0])

    n = len(t)
    pred_err = np.full(n, np.nan)
    pos_err = np.full(n, np.nan)
    mu_hist = []
    for k in range(1, n):
        filt.predict()
        filt.update(obs[k])
        if k + steps < n:
            pred = filt.predict_ahead(steps)
            pred_err[k] = np.linalg.norm(pred - p_true[k + steps])
        if kind == "IMM":
            x4, _ = filt.combined_state()
            pos_err[k] = np.linalg.norm(x4[0:2] - p_true[k])
            mu_hist.append(filt.mu.copy())
        else:
            x = filt.kf.x
            pos_err[k] = np.linalg.norm(x[0:2] - p_true[k])
            mu_hist.append(np.array([1.0, 0.0]))
    return dict(t=t, p_true=p_true, obs=obs, pred_err=pred_err, pos_err=pos_err,
                mu=np.array(mu_hist) if mu_hist else None)
