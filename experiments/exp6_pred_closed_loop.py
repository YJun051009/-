#!/usr/bin/env python3
"""实验六：闭环消融——多模型预测 IMM vs 单模型 CV

跟踪器结构、关联门限、确认逻辑与规划器参数完全相同，只把每条航迹的
运动模型从 IMM(CV/CA/CT±) 换成单模型 CV（tracker.CVTrackFilter），在闭环中同时统计：
  1. 航迹对未来 1 s 的开环预测误差（相对真值障碍物，pred1_rmse）；
  2. 任务级指标（成功率 / 碰撞率 / 最小间隔）。

用法：
    python3 experiments/exp6_pred_closed_loop.py [n_seeds]
输出：
    experiments/results/exp6_pred_closed_loop_seeds.csv
    experiments/results/exp6_pred_closed_loop_summary.csv
"""
import csv
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))
from uav_autonomy.sim import ClosedLoopSim  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    all_rows, summary = [], []
    for pred_model in ["cv", "imm"]:
        for method in ["fixed", "ours"]:
            rows = []
            for seed in range(n_seeds):
                sim = ClosedLoopSim(method=method, seed=seed, pred_model=pred_model, pred_metric=True)
                rows.append(sim.run())
            all_rows.extend(rows)
            clr = [r["min_clearance"] for r in rows]
            pe = [r["pred1_rmse"] for r in rows if np.isfinite(r["pred1_rmse"])]
            summary.append(dict(
                pred_model=pred_model, method=method, n_seeds=n_seeds,
                success_rate=float(np.mean([r["success"] for r in rows])),
                collision_rate=float(np.mean([r["collision"] for r in rows])),
                time_mean=float(np.mean([r["time"] for r in rows])),
                clearance_mean=float(np.mean(clr)),
                clearance_min=float(np.min(clr)),
                pred1_rmse_mean=float(np.mean(pe)) if pe else float("nan"),
                pred1_pairs_mean=float(np.mean([r["n_pred_pairs"] for r in rows])),
                tracks_confirmed=float(np.mean([r["tracks_confirmed"] for r in rows])),
            ))

    print(f"{'预测模型':<8}{'协调器':<8}{'成功率':>8}{'碰撞率':>8}{'用时(s)':>9}"
          f"{'最小间隔均值(m)':>14}{'1s预测RMSE(m)':>14}{'预测样本数':>10}")
    for r in summary:
        print(f"{r['pred_model']:<8}{r['method']:<8}{r['success_rate']:>8.2f}{r['collision_rate']:>8.2f}"
              f"{r['time_mean']:>9.2f}{r['clearance_mean']:>14.3f}"
              f"{r['pred1_rmse_mean']:>14.4f}{r['pred1_pairs_mean']:>10.1f}")

    with open(os.path.join(RES, "exp6_pred_closed_loop_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(RES, "exp6_pred_closed_loop_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
