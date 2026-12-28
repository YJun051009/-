#!/usr/bin/env python3
"""实验五：端到端闭环——机载融合定位退化对“感知—规划—控制”的影响

目的
----
实验一证明了健康度驱动的融合定位可以降低位姿误差，但它只到“位姿误差”为止。
本实验把 fusion.ESIKF（与 exp1 同一套代码、同一套场景噪声/野值模型）接进闭环仿真
sim.OnboardLocalizer：激光雷达扫描原点、规划起点与控制器反馈量全部使用定位估计位姿，
定位误差会经感知与规划传导到避障与飞行安全，从而量化“定位退化 → 任务失败”的因果链。

对比设置（协调器固定为动态阈值方法 ours，只变定位模块）
    perfect / normal          ：真值位姿（上界，无定位误差）
    baseline / normal         ：固定 R 融合，无传感器退化
    ours / normal             ：健康度自适应 R，无传感器退化
    baseline / compound       ：固定 R 融合，复合退化（LiDAR×5 + 12% 野值，视觉×10 + 20% 野值）
    ours / compound           ：本文融合方法，复合退化
    baseline / lidar_outlier  ：固定 R 融合，LiDAR 野值场景（×2 + 25% 野值）
    ours / lidar_outlier      ：本文融合方法，LiDAR 野值场景

用法：
    python3 experiments/exp5_end_to_end.py [n_seeds]
输出：
    experiments/results/exp5_end_to_end_seeds.csv
    experiments/results/exp5_end_to_end_summary.csv
    experiments/results/exp5_traj_{perfect,baseline,ours}.csv （compound 场景代表种子轨迹）
    experiments/results/exp5_loc_error.csv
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

CONFIGS = [
    ("perfect", "normal"),
    ("baseline", "normal"),
    ("ours", "normal"),
    ("baseline", "compound"),
    ("ours", "compound"),
    ("baseline", "lidar_outlier"),
    ("ours", "lidar_outlier"),
]

PLOT_SEED = 1


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    all_rows, summary = [], []
    for loc_mode, scen in CONFIGS:
        rows = []
        for seed in range(n_seeds):
            sim = ClosedLoopSim(method="ours", seed=seed, loc_mode=loc_mode, loc_scenario=scen)
            m = sim.run()
            rows.append(m)
            if seed == PLOT_SEED and scen == "compound":
                with open(os.path.join(RES, f"exp5_traj_{loc_mode}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t", "x", "y", "margin", "dev", "n_tracks"])
                    for h in sim.hist:
                        w.writerow([f"{h['t']:.2f}", f"{h['x']:.3f}", f"{h['y']:.3f}",
                                    f"{h['margin']:.3f}", f"{h['dev']:.3f}", h["n_tracks"]])
                if loc_mode == "ours":
                    with open(os.path.join(RES, "exp5_loc_error.csv"), "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["t", "err_ours"])
                        for i, e in enumerate(sim.localizer.errs):
                            w.writerow([f"{(i + 1) * sim.dt:.2f}", f"{e:.4f}"])
        all_rows.extend(rows)
        clr = [r["min_clearance"] for r in rows]
        summary.append(dict(
            loc_mode=loc_mode, scenario=scen, n_seeds=n_seeds,
            loc_rmse_mean=float(np.mean([r["loc_rmse"] for r in rows])),
            loc_max_mean=float(np.mean([r["loc_max"] for r in rows])),
            success_rate=float(np.mean([r["success"] for r in rows])),
            collision_rate=float(np.mean([r["collision"] for r in rows])),
            timeout_rate=float(np.mean([1 - r["success"] - r["collision"] for r in rows])),
            time_mean=float(np.mean([r["time"] for r in rows])),
            path_mean=float(np.mean([r["path_length"] for r in rows])),
            clearance_mean=float(np.mean(clr)),
            clearance_p10=float(np.percentile(clr, 10)),
            clearance_min=float(np.min(clr)),
        ))

    print(f"{'定位模式':<10}{'场景':<15}{'定位RMSE(m)':>12}{'成功率':>8}{'碰撞率':>8}"
          f"{'用时(s)':>9}{'平均最小间隔(m)':>16}{'最差间隔(m)':>12}")
    for r in summary:
        print(f"{r['loc_mode']:<10}{r['scenario']:<15}{r['loc_rmse_mean']:>12.3f}"
              f"{r['success_rate']:>8.2f}{r['collision_rate']:>8.2f}{r['time_mean']:>9.2f}"
              f"{r['clearance_mean']:>16.3f}{r['clearance_min']:>12.3f}")

    with open(os.path.join(RES, "exp5_end_to_end_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(RES, "exp5_end_to_end_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
