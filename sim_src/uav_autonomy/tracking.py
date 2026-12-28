"""多目标跟踪（ByteTrack 风格两阶段关联）与 MOT 评测。

设计
----
1. `linear_sum_assignment`：匈牙利算法（Jonker-Volgenant 增广路形式），纯 numpy 实现，
   不依赖 scipy；矩形代价矩阵直接支持，单元测试用暴力枚举校验最优性。
2. `ByteTracker`：两阶段关联（ByteTrack 思路的轻量实现）
   - 阶段一：高分检测（score ≥ high_thresh）与全部在用航迹做 IoU（+位置门限）匹配；
   - 阶段二：未匹配航迹与低分检测（low_thresh ≤ score < high_thresh，多为遮挡/截断目标）
     再次匹配，从低置信度框中“捞回”目标，降低漏检导致的航迹断裂与 ID 切换；
   - 未匹配高分检测初始化新航迹；失配航迹进入 lost 缓冲（max_time_lost 帧）后可被重新激活；
   - 每条航迹内置 CV 卡尔曼滤波（复用 imm.cv_model）做预测平滑。
3. `GreedyTracker`：基线——只保留高分检测、按预测位置最近邻贪婪匹配（与闭环仿真里的
   tracker.Tracker 同一策略），用于消融对比。
4. `make_mot_scenario`：合成街道行人 MOT 场景（匀速/转弯/短暂停留、建筑遮挡造成漏检或
   低置信度检测、随机虚警），供 `experiments/exp8_mot_tracking.py` 做 MOTA / IDF1 / ID
   switches 评测。

诚实边界：本模块的评测使用合成检测（非真实相机图像），验证的是“关联与航迹管理”算法本身；
YOLOv8 等检测器接入后只需把检测框/置信度塞进同一接口。
"""
from __future__ import annotations

import numpy as np

from .imm import cv_model


# ---------------------------------------------------------------- 匈牙利算法

def linear_sum_assignment(cost):
    """最小代价二分图匹配（矩形矩阵）。返回 [(row, col), ...]。"""
    cost = np.asarray(cost, float)
    if cost.size == 0:
        return []
    n, m = cost.shape
    transposed = False
    if n > m:
        cost = cost.T
        n, m = m, n
        transposed = True
    INF = 1e18
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)      # p[j] = 匹配到列 j 的行（1-indexed）
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row = cost[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = []
    for j in range(1, m + 1):
        if p[j] > 0:
            pairs.append((j - 1, p[j] - 1) if transposed else (p[j] - 1, j - 1))
    pairs.sort()
    return pairs


# ---------------------------------------------------------------- 检测与几何

class Detection:
    __slots__ = ("x", "y", "score", "size")

    def __init__(self, x, y, score=1.0, size=0.6):
        self.x = float(x)
        self.y = float(y)
        self.score = float(score)
        self.size = float(size)      # 检测框边长（中点检测器用固定尺寸近似）

    @property
    def box(self):
        h = self.size / 2.0
        return (self.x - h, self.x + h, self.y - h, self.y + h)


def iou_box(a, b):
    ix0, ix1 = max(a[0], b[0]), min(a[1], b[1])
    iy0, iy1 = max(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - inter
    return inter / max(ua, 1e-9)


# ---------------------------------------------------------------- 跟踪器

class _ByteTrack:
    def __init__(self, tid, det, dt, q=0.8, meas_sigma=0.12):
        self.id = tid
        self.kf = cv_model(dt, q, (meas_sigma ** 2) * np.eye(2),
                           np.array([det.x, det.y, 0.0, 0.0]))
        self.size = det.size
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.score = det.score
        self.state = "tracked"      # tracked / lost / removed

    def predict(self):
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1

    def update(self, det):
        self.kf.update(np.array([det.x, det.y]))
        self.hits += 1
        self.time_since_update = 0
        self.score = det.score
        self.state = "tracked"

    @property
    def xy(self):
        return self.kf.x[0:2].copy()

    @property
    def box(self):
        h = self.size / 2.0
        x, y = self.kf.x[0], self.kf.x[1]
        return (x - h, x + h, y - h, y + h)


class ByteTracker:
    """两阶段关联跟踪器（ByteTrack 思路）。"""

    def __init__(self, dt=0.1, high_thresh=0.5, low_thresh=0.2, iou_thresh=0.2,
                 max_time_lost=30, min_hits=2, pos_gate=1.2, q=0.8, meas_sigma=0.12):
        self.dt = float(dt)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_time_lost = int(max_time_lost)
        self.min_hits = int(min_hits)
        self.pos_gate = float(pos_gate)
        self.q = float(q)
        self.meas_sigma = float(meas_sigma)
        self.tracks = []
        self._next_id = 1
        self.frame = 0

    # ---- 关联阶段 ----
    def _associate(self, tracks, dets):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        cost = np.full((len(tracks), len(dets)), 1e6)
        for i, tr in enumerate(tracks):
            tb = tr.box
            for j, d in enumerate(dets):
                if np.linalg.norm(tr.kf.x[0:2] - np.array([d.x, d.y])) > self.pos_gate:
                    continue
                iou = iou_box(tb, d.box)
                if iou < self.iou_thresh:
                    continue
                cost[i, j] = 1.0 - iou
        pairs = [(i, j) for i, j in linear_sum_assignment(cost) if cost[i, j] < 1e5]
        mt = {i for i, _ in pairs}
        md = {j for _, j in pairs}
        return (pairs,
                [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    def step(self, detections):
        detections = [d if isinstance(d, Detection) else Detection(*d) for d in detections]
        self.frame += 1
        for tr in self.tracks:
            tr.predict()

        high = [d for d in detections if d.score >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        # 阶段一：高分检测 ↔ 在跟踪/丢失但仍在缓冲内的航迹
        pool = [t for t in self.tracks if t.state in ("tracked", "lost")]
        pairs, un_t, un_d = self._associate(pool, high)
        for i, j in pairs:
            pool[i].update(high[j])
        # 阶段二：阶段一未匹配航迹 ↔ 低分检测（遮挡目标恢复）
        rest = [pool[i] for i in un_t]
        pairs2, un_r, _ = self._associate(rest, low)
        for i, j in pairs2:
            rest[i].update(low[j])
        for i in un_r:
            rest[i].state = "lost" if rest[i].time_since_update <= self.max_time_lost else "removed"

        # 新航迹：仅由未匹配的高分检测初始化
        for j in un_d:
            self.tracks.append(_ByteTrack(self._next_id, high[j], self.dt,
                                          q=self.q, meas_sigma=self.meas_sigma))
            self._next_id += 1

        self.tracks = [t for t in self.tracks
                       if not (t.state == "removed" or t.time_since_update > self.max_time_lost)]
        return self.tracks

    def confirmed(self):
        return [t for t in self.tracks
                if t.state == "tracked" and t.hits >= self.min_hits and t.time_since_update == 0]


class GreedyTracker:
    """基线：单阶段最近邻贪婪关联，只使用高分检测（无低分恢复、无丢失缓冲）。"""

    def __init__(self, dt=0.1, high_thresh=0.5, gate=0.9, confirm_hits=2):
        self.dt = float(dt)
        self.high_thresh = float(high_thresh)
        self.gate = float(gate)
        self.confirm_hits = int(confirm_hits)
        self.tracks = []
        self._next_id = 1

    def step(self, detections):
        detections = [d if isinstance(d, Detection) else Detection(*d) for d in detections]
        high = [d for d in detections if d.score >= self.high_thresh]
        for tr in self.tracks:
            tr.predict()
        used = np.zeros(len(high), dtype=bool)
        for tr in self.tracks:
            if len(high) == 0:
                break
            xy = tr.xy
            d = np.array([np.linalg.norm(xy - np.array([det.x, det.y])) for det in high])
            d[used] = 1e9
            j = int(np.argmin(d))
            if d[j] < self.gate:
                tr.update(high[j])
                used[j] = True
        for j, det in enumerate(high):
            if not used[j]:
                self.tracks.append(_ByteTrack(self._next_id, det, self.dt))
                self._next_id += 1
        self.tracks = [t for t in self.tracks
                       if t.time_since_update <= 6 and not (t.hits < self.confirm_hits and t.time_since_update > 1)]
        return self.tracks

    def confirmed(self):
        return [t for t in self.tracks
                if t.hits >= self.confirm_hits and t.time_since_update == 0]


# ---------------------------------------------------------------- 合成 MOT 场景

def make_mot_scenario(seed=0, n_ped=6, T=30.0, dt=0.1, occluder_x=(6.0, 14.0, 22.0, 30.0)):
    """生成合成街道行人 MOT 场景。

    - 行人在 y∈[-1.4,1.4] 的街道上沿 ±x 行走，速度 0.7~1.4 m/s，每 4~7 s 有 40% 概率变速；
    - 遮挡：行人 x 坐标落在 occluder_x 附近的窗口内（建筑立柱/门洞）时，
      60% 概率漏检、40% 概率产生低置信度（0.25~0.45）且带更大定位噪声的检测；
    - 虚警：每帧 5% 概率出现一个低置信度随机虚警。
    返回 list of frame: dict(gt=[(gid, x, y)], dets=[(x, y, score)])
    """
    rng = np.random.default_rng(seed)
    peds = []
    for gid in range(1, n_ped + 1):
        x = rng.uniform(0.0, 4.0) + (gid - 1) * 2.0 % 30.0
        y = rng.uniform(-1.2, 1.2)
        vx = rng.uniform(0.7, 1.4) * (1 if rng.random() < 0.7 else -1)
        peds.append(dict(id=gid, x=x, y=y, vx=vx, y_goal=y, next_turn=rng.uniform(4.0, 7.0)))
    frames = []
    n_steps = int(round(T / dt))
    for k in range(n_steps):
        t = k * dt
        gt, dets = [], []
        for pd in peds:
            # 速度/方向扰动
            if t >= pd["next_turn"]:
                pd["next_turn"] = t + rng.uniform(4.0, 7.0)
                if rng.random() < 0.4:
                    pd["vx"] = float(np.clip(pd["vx"] * rng.choice([0.6, 1.4]), -1.8, 1.8))
                else:
                    pd["vx"] = -pd["vx"] if rng.random() < 0.25 else pd["vx"]
                pd["y_goal"] = float(np.clip(pd["y"] + rng.uniform(-0.8, 0.8), -1.3, 1.3))
            pd["x"] += pd["vx"] * dt
            if pd["x"] > 38.0 or pd["x"] < -2.0:
                pd["vx"] = -pd["vx"]
            pd["y"] += float(np.clip(pd["y_goal"] - pd["y"], -0.5 * dt, 0.5 * dt))
            gx = pd["x"] + rng.normal(0, 0.01)
            gy = pd["y"] + rng.normal(0, 0.01)
            gt.append((pd["id"], gx, gy))
            occluded = any(abs(gx - ox) < 0.8 for ox in occluder_x)
            if occluded:
                if rng.random() < 0.6:
                    continue                      # 完全遮挡 → 漏检
                dets.append((gx + rng.normal(0, 0.15), gy + rng.normal(0, 0.15), float(rng.uniform(0.25, 0.45))))
            else:
                dets.append((gx + rng.normal(0, 0.05), gy + rng.normal(0, 0.05), float(rng.uniform(0.70, 0.95))))
        if rng.random() < 0.05:                   # 低置信度虚警
            dets.append((float(rng.uniform(0, 30)), float(rng.uniform(-1.5, 1.5)), float(rng.uniform(0.22, 0.45))))
        frames.append(dict(t=t, gt=gt, dets=dets))
    return frames


# ---------------------------------------------------------------- MOT 评测

def output_tracks(tracker):
    """当前帧对外输出的航迹（两类跟踪器口径一致：已确认且本帧被观测更新）。"""
    return tracker.confirmed()


def evaluate_mot(frames, tracker, match_radius=0.7):
    """按帧做 GT↔航迹 匹配，返回 MOTA / IDF1 / ID switches / 召回等指标。"""
    gt_total = 0
    fn = fp = idsw = 0
    n_tracks_out = 0
    last_match = {}          # gid -> tid
    pair_count = {}          # (gid, tid) -> 匹配帧数
    for fr in frames:
        tracker.step(fr["dets"])
        preds = [t for t in output_tracks(tracker) if t.time_since_update == 0]
        gts = fr["gt"]
        gt_total += len(gts)
        n_tracks_out += len(preds)
        matched_gt, matched_tr = set(), set()
        if preds and gts:
            C = np.zeros((len(gts), len(preds)))
            for i, (gid, gx, gy) in enumerate(gts):
                for j, tr in enumerate(preds):
                    C[i, j] = np.linalg.norm(tr.xy - np.array([gx, gy]))
            for i, j in linear_sum_assignment(C):
                if C[i, j] <= match_radius:
                    gid = gts[i][0]
                    tid = preds[j].id
                    matched_gt.add(i)
                    matched_tr.add(j)
                    pair_count[(gid, tid)] = pair_count.get((gid, tid), 0) + 1
                    if gid in last_match and last_match[gid] != tid:
                        idsw += 1
                    last_match[gid] = tid
        fn += len(gts) - len(matched_gt)
        fp += len(preds) - len(matched_tr)
    mota = 1.0 - (fn + fp + idsw) / max(gt_total, 1)
    # IDF1：在全序列上对 (gid, tid) 共现帧数矩阵做一次全局匹配
    gids = sorted({g for g, _ in pair_count})
    tids = sorted({t for _, t in pair_count})
    idtp = 0
    if gids and tids:
        M = np.zeros((len(gids), len(tids)))
        for (g, t), c in pair_count.items():
            M[gids.index(g), tids.index(t)] = c
        idtp = sum(M[i, j] for i, j in linear_sum_assignment(-M))
    idf1 = 2.0 * idtp / max(gt_total + n_tracks_out, 1)
    return dict(mota=mota, idf1=idf1, idsw=idsw, fn=fn, fp=fp,
                gt_total=gt_total, pred_total=n_tracks_out,
                recall=1.0 - fn / max(gt_total, 1),
                precision=1.0 - fp / max(n_tracks_out, 1))
