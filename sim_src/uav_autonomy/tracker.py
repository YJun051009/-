"""多目标跟踪 + IMM 运动预测（面向激光雷达聚类结果）。

关联策略：预测位置与检测质心的最近邻贪婪匹配（带门限），
         新检测连续命中 3 帧后确认为有效航迹；
         每条航迹维护一个 IMM 滤波器（innovation 3），输出预测位置。
"""
from __future__ import annotations

import numpy as np

from .imm import IMM, SingleModelFilter


class CVTrackFilter:
    """仅匀速（CV）单模型滤波器，接口与 IMM 保持一致（combined_state / predict_ahead）。

    用于闭环消融实验：跟踪器结构与参数完全相同，只把每条航迹的运动模型从
    IMM(CV/CA/CT±) 换成单一 CV，以量化“多模型预测”在闭环避障中的贡献。
    """

    def __init__(self, dt, q=0.8, meas_sigma=0.15, x_meas=None):
        self.kf = SingleModelFilter("CV", dt, q=q, meas_sigma=meas_sigma, x_meas=x_meas).kf

    def predict(self):
        self.kf.predict()

    def update(self, z):
        self.kf.update(z)

    def combined_state(self):
        return self.kf.x.copy(), self.kf.P.copy()

    def predict_ahead(self, steps):
        return self.kf.predict_ahead(steps)


class Track:
    def __init__(self, tid, z, dt=0.1, model="imm"):
        self.id = tid
        if model == "cv":
            self.imm = CVTrackFilter(dt, q=0.8, meas_sigma=0.15, x_meas=z)
        else:
            self.imm = IMM(dt, omega=0.7, q=0.2, meas_sigma=0.15, x_meas=z)
        self.hits = 1
        self.misses = 0
        self.age = 1
        self.last_z = np.asarray(z, float).copy()

    def predict(self):
        self.imm.predict()
        self.age += 1

    def update(self, z):
        self.imm.update(z)
        self.hits += 1
        self.misses = 0
        self.last_z = np.asarray(z, float).copy()

    def state(self):
        x4, P = self.imm.combined_state()
        return x4[0:2], x4[2:4]

    def predict_future(self, steps_list):
        return [self.imm.predict_ahead(k) for k in steps_list]


class Tracker:
    def __init__(self, dt=0.1, gate=0.9, confirm_hits=3, max_misses=6, model="imm"):
        self.dt = dt
        self.gate = gate
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.model = model          # "imm"（本方法）或 "cv"（消融基线）
        self.tracks = []
        self._next_id = 1

    def step(self, detections):
        dets = np.asarray(detections, float).reshape(-1, 2)
        for tr in self.tracks:
            tr.predict()
        used = np.zeros(len(dets), dtype=bool)
        for tr in self.tracks:
            pos, _ = tr.state()
            if len(dets) == 0:
                tr.misses += 1
                continue
            d = np.linalg.norm(dets - pos, axis=1)
            d[used] = 1e9
            j = int(np.argmin(d))
            if d[j] < self.gate:
                tr.update(dets[j])
                used[j] = True
            else:
                tr.misses += 1
        for j in range(len(dets)):
            if not used[j]:
                self.tracks.append(Track(self._next_id, dets[j], self.dt, model=self.model))
                self._next_id += 1
        self.tracks = [t for t in self.tracks
                       if t.misses <= self.max_misses and not (t.hits < self.confirm_hits and t.misses > 1)]
        return self.tracks

    def confirmed(self):
        return [t for t in self.tracks if t.hits >= self.confirm_hits and t.misses == 0]

    def dynamic_tracks(self, v_min=0.15):
        out = []
        for t in self.confirmed():
            pos, vel = t.state()
            if np.linalg.norm(vel) >= v_min:
                out.append(dict(id=t.id, pos=pos, vel=vel, track=t))
        return out
