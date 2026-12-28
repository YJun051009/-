#!/usr/bin/env python3
"""实验八：多目标跟踪关联策略对比（单阶段贪婪 vs ByteTrack 风格两阶段）

合成街道行人 MOT 场景（uav_autonomy.tracking.make_mot_scenario，10 seeds × 30 s @10 Hz）：
匀速/变速/转向行人 + 4 处建筑遮挡窗口（60% 漏检、40% 低置信度检测）+ 5% 虚警。
两种跟踪器拿到完全相同的检测流：
  - greedy：单阶段最近邻贪婪，仅使用 score≥0.5 的高分检测（无低分恢复、无丢失缓冲）；
  - bytetrack：两阶段关联（高分匹配 + 低分检测捞回 + lost 缓冲 30 帧 + 匈牙利最优分配）。
指标：MOTA、IDF1、ID switches、召回率、精确率（GT↔航迹按 0.7 m 半径逐帧匹配）。

用法：
    python3 experiments/exp8_mot_tracking.py [n_seeds]
输出：
    experiments/results/exp8_mot_summary.csv
    experiments/results/exp8_mot_seeds.csv
"""
import csv
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))
from uav_autonomy import tracking  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    summary, seed_rows = [], []
    for kind in ["greedy", "bytetrack"]:
        acc = []
        for seed in range(n_seeds):
            frames = tracking.make_mot_scenario(seed=seed)
            if kind == "greedy":
                trk = tracking.GreedyTracker()
            else:
                trk = tracking.ByteTracker()
            r = tracking.evaluate_mot(frames, trk)
            seg = tracking.make_mot_scenario(seed=100 + seed)   # 第二组独立实例（泛化检查）
            trk2 = tracking.GreedyTracker() if kind == "greedy" else tracking.ByteTracker()
            r2 = tracking.evaluate_mot(seg, trk2)
            acc.append(r)
            seed_rows.append(dict(kind=kind, seed=seed, **{k: r[k] for k in
                                                           ["mota", "idf1", "idsw", "recall", "precision"]},
                                  mota_extra=r2["mota"], idsw_extra=r2["idsw"]))
        summary.append(dict(
            kind=kind, n_seeds=n_seeds,
            mota=float(np.mean([a["mota"] for a in acc])),
            idf1=float(np.mean([a["idf1"] for a in acc])),
            idsw=float(np.mean([a["idsw"] for a in acc])),
            recall=float(np.mean([a["recall"] for a in acc])),
            precision=float(np.mean([a["precision"] for a in acc])),
            fn=float(np.mean([a["fn"] for a in acc])),
            fp=float(np.mean([a["fp"] for a in acc])),
        ))

    print(f"{'跟踪器':<12}{'MOTA':>8}{'IDF1':>8}{'ID切换':>8}{'召回率':>8}{'精确率':>8}")
    for r in summary:
        print(f"{r['kind']:<12}{r['mota']:>8.3f}{r['idf1']:>8.3f}{r['idsw']:>8.1f}"
              f"{r['recall']:>8.3f}{r['precision']:>8.3f}")

    with open(os.path.join(RES, "exp8_mot_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(RES, "exp8_mot_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)


if __name__ == "__main__":
    main()
