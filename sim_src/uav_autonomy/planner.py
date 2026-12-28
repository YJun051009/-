"""全局参考路径 + 安全飞行走廊（SFC）+ B 样条局部轨迹优化器。

- 全局参考：沿街道中心线的折线（全局访问顺序由 TSP/规则给出，本仿真为沿街飞行）；
- 局部轨迹：均匀三次 B 样条（控制点即优化变量），代价函数包含
    平滑性 + 参考轨迹贴合 + 静态障碍排斥 + 动态障碍（IMM 预测）排斥，
  并对控制点施加走廊边界约束（SFC 凸走廊 = 街道可行区域），
  使用带约束的梯度下降求解（MINCO 思路的轻量化实现）。
"""
from __future__ import annotations

import numpy as np

from .world import Box


def bspline_basis(ts, dt_ctrl, n_ctrl):
    """均匀三次 B 样条基矩阵 B（M×n_ctrl）。

    曲线由控制点 P[0..n_ctrl-1] 定义，段 i (s∈[i,i+1)) 使用 P[i..i+3]，
    有效域 s ∈ [0, n_ctrl-3]，总时长 T = (n_ctrl-3)*dt_ctrl。
    """
    ts = np.asarray(ts, float)
    M = len(ts)
    B = np.zeros((M, n_ctrl))
    for j, t in enumerate(ts):
        s = t / dt_ctrl
        i = int(np.floor(s))
        i = min(max(i, 0), n_ctrl - 4)
        u = min(max(s - i, 0.0), 1.0)
        b = np.array([(1 - u) ** 3 / 6.0,
                      (3 * u ** 3 - 6 * u ** 2 + 4) / 6.0,
                      (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6.0,
                      u ** 3 / 6.0])
        B[j, i:i + 4] = b
    return B


class BSplineTraj:
    def __init__(self, ctrl, dt_ctrl):
        self.P = np.asarray(ctrl, float).copy()
        self.dt_ctrl = float(dt_ctrl)
        self.n_ctrl = len(self.P)
        self.T = (self.n_ctrl - 3) * self.dt_ctrl

    def sample(self, ts):
        B = bspline_basis(ts, self.dt_ctrl, self.n_ctrl)
        return B @ self.P

    def eval(self, t):
        t = min(max(float(t), 0.0), self.T)
        B = bspline_basis([t], self.dt_ctrl, self.n_ctrl)
        p = (B @ self.P)[0]
        dt = 1e-3
        t2 = min(t + dt, self.T)
        t1 = max(t2 - dt, 0.0)
        p2 = (bspline_basis([t2], self.dt_ctrl, self.n_ctrl) @ self.P)[0]
        p1 = (bspline_basis([t1], self.dt_ctrl, self.n_ctrl) @ self.P)[0]
        v = (p2 - p1) / max(t2 - t1, 1e-9)
        return p, v


class GlobalPath:
    """沿街道中心线的全局参考路径（y = y0）。"""

    def __init__(self, x_start, x_goal, y0=0.0, speed=1.1):
        self.x_start, self.x_goal, self.y0 = x_start, x_goal, y0
        self.speed = speed

    def at_x(self, x):
        return np.array([float(x), self.y0])

    def distance_to(self, p):
        """点到全局参考折线（直线段）的距离；超过终点后只计横向偏离。"""
        x = float(p[0])
        if x >= self.x_goal:
            return abs(float(p[1]) - self.y0)
        px = min(max(x, self.x_start), self.x_goal)
        return float(np.linalg.norm(np.asarray(p[:2]) - np.array([px, self.y0])))


class LocalPlanner:
    def __init__(self, boxes, corridor, n_ctrl=9, dt_ctrl=0.42, horizon_dt=0.15):
        self.boxes = boxes
        self.x_min, self.x_max, self.y_lo, self.y_hi = corridor
        self.n_ctrl = int(n_ctrl)
        self.dt_ctrl = float(dt_ctrl)
        self.horizon_dt = float(horizon_dt)
        self.T = (self.n_ctrl - 3) * self.dt_ctrl
        n_samp = int(round(self.T / horizon_dt)) + 1
        self.ts = np.linspace(0.0, self.T, n_samp)
        self.B = bspline_basis(self.ts, self.dt_ctrl, self.n_ctrl)
        self.B_start = bspline_basis([0.12], self.dt_ctrl, self.n_ctrl)[0]

        # 代价权重
        self.w_smooth = 3.0
        self.w_ref = 0.12
        self.w_static = 80.0
        self.w_dyn = 120.0
        self.w_start = 40.0
        self.prev_ctrl = None

    # ---------------- 初始化控制点 ----------------
    def _init_ctrl(self, p, v, goal_x, y_ref):
        n = self.n_ctrl
        P = np.zeros((n, 2))
        P[0] = p
        P[1] = p
        spd = max(float(np.linalg.norm(v)), 0.6)
        d = np.array([1.0, 0.0])
        if np.linalg.norm(v) > 0.2:
            d = v / np.linalg.norm(v)
            d = 0.7 * d + 0.3 * np.array([1.0, 0.0])
            d /= np.linalg.norm(d)
        for i in range(2, n):
            P[i] = p + d * spd * self.dt_ctrl * (i - 1)
        # 末段朝目标方向/街道中心
        P[:, 1] = np.clip(P[:, 1], self.y_lo, self.y_hi)
        # 若已有上一帧解，做热启动平移
        if self.prev_ctrl is not None and len(self.prev_ctrl) == n:
            shift = p - self.prev_ctrl[0]
            P_hot = self.prev_ctrl + shift
            # 只在不侵入障碍的时候采用
            ok = True
            pos = self.B @ P_hot
            for b in self.boxes:
                for q in pos:
                    if b.dist(q) < 0.25:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                P = P_hot
        return P

    # ---------------- 优化 ----------------
    def plan(self, t_now, p, v, goal_x, margin, tracks=None, global_path=None,
             n_iter=12, lr=0.01):
        p = np.asarray(p, float)
        v = np.asarray(v, float)
        y_ref = global_path.y0 if global_path is not None else 0.0
        P = self._init_ctrl(p, v, goal_x, y_ref)
        tracks = tracks or []

        # 动态障碍物：预先算出未来各采样时刻的 IMM 预测位置
        dyn_preds = []   # list of (M,2) arrays
        for tr in tracks:
            trk = tr["track"]
            steps = np.round(self.ts / 0.1).astype(int)
            preds = np.array([trk.imm.predict_ahead(k) for k in steps])  # (M,2)
            dyn_preds.append(preds)

        # 全局参考路径在各采样时刻的期望位置（按当前 x 与名义速度推进）
        if global_path is not None:
            x_ref = np.minimum(p[0] + global_path.speed * self.ts, goal_x)
            ref_pos = np.stack([x_ref, np.full_like(x_ref, y_ref)], axis=1)
        else:
            ref_pos = None

        n = self.n_ctrl
        lo_y = self.y_lo + 0.08
        hi_y = self.y_hi - 0.08

        for it in range(n_iter):
            pos = self.B @ P                      # (M,2)
            grad_P = np.zeros_like(P)

            # 1) 平滑项（控制点二阶差分）
            dd = P[2:] - 2 * P[1:-1] + P[:-2]
            g_s = np.zeros_like(P)
            g_s[2:] += 2 * self.w_smooth * dd
            g_s[1:-1] += -4 * self.w_smooth * dd
            g_s[:-2] += 2 * self.w_smooth * dd
            grad_P += g_s

            # 2) 参考轨迹贴合（含 terminal）
            grad_pos = np.zeros_like(pos)
            if ref_pos is not None:
                grad_pos += 2 * self.w_ref * (pos - ref_pos)
            # 3) 起点衔接：0.12s 后的位置 / 期望 (p + v*0.12)
            pos_start = self.B_start @ P
            grad_pos0 = 2 * self.w_start * (pos_start - (p + v * 0.12))
            grad_P += np.outer(self.B_start, grad_pos0)

            # 4) 静态障碍
            for b in self.boxes:
                for j, q in enumerate(pos):
                    d = b.dist(q)
                    r_safe = margin + 0.22
                    if d < r_safe:
                        g = b.grad(q)
                        coef = -2 * self.w_static * (r_safe - d)
                        grad_pos[j] += coef * g

            # 5) 动态障碍（IMM 预测）
            for preds in dyn_preds:
                for j, q in enumerate(pos):
                    dvec = q - preds[j]
                    d = float(np.linalg.norm(dvec))
                    r_safe = margin + 0.32
                    if d < r_safe and d > 1e-6:
                        grad_pos[j] += -2 * self.w_dyn * (r_safe - d) * (dvec / d)

            grad_P += self.B.T @ grad_pos

            # 投影：起点控制点固定
            grad_P[0] = 0.0
            grad_P[1] = 0.0
            # 梯度裁剪，防止数值爆炸
            gn = np.linalg.norm(grad_P)
            if gn > 50.0:
                grad_P *= 50.0 / gn
            P = P - lr * grad_P
            # SFC 硬约束：控制点留在走廊内
            P[:, 1] = np.clip(P[:, 1], lo_y, hi_y)
            # 控制点 max 步长限制（保持相邻点有序朝前）
            P[:, 0] = np.maximum(P[:, 0], p[0] - 0.2)
            # 不允许控制点越过目标太多
            P[:, 0] = np.minimum(P[:, 0], goal_x + 1.5)

        self.prev_ctrl = P.copy()
        return BSplineTraj(P, self.dt_ctrl)
