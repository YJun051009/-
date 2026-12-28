#!/usr/bin/env python3
"""实验四：城市街道动态障碍物场景闭环仿真（固定阈值 vs 动态阈值协调器）

用法：
    python3 experiments/exp4_closed_loop.py [n_seeds]
输出：
    experiments/results/exp4_closed_loop_seeds.csv
    experiments/results/exp4_closed_loop_summary.csv
    experiments/results/exp4_traj_ours.csv / exp4_traj_fixed.csv（代表种子轨迹，供绘图）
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

PLOT_SEED = 1   # 代表性场景（障碍物造成明显绕行）


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    all_rows = []
    summary = []
    for method in ["fixed", "ours"]:
        rows = []
        for seed in range(n_seeds):
            sim = ClosedLoopSim(method=method, seed=seed)
            m = sim.run()
            rows.append(m)
            if seed == PLOT_SEED:
                with open(os.path.join(RES, f"exp4_traj_{method}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t", "x", "y", "margin", "dev", "n_tracks"])
                    for h in sim.hist:
                        w.writerow([f"{h['t']:.2f}", f"{h['x']:.3f}", f"{h['y']:.3f}",
                                    f"{h['margin']:.3f}", f"{h['dev']:.3f}", h["n_tracks"]])
                # 障碍物真实轨迹
                if method == "fixed":
                    with open(os.path.join(RES, "exp4_obstacles.csv"), "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["id", "t", "x", "y", "radius"])
                        for i, ob in enumerate(sim.obstacles):
                            for t in np.arange(0, sim.t, 0.1):
                                if ob.active(t):
                                    p = ob.pos(t)
                                    w.writerow([i, f"{t:.2f}", f"{p[0]:.3f}", f"{p[1]:.3f}", f"{ob.radius:.3f}"])
        all_rows.extend(rows)
        succ = np.mean([r["success"] for r in rows])
        coll = np.mean([r["collision"] for r in rows])
        summary.append(dict(
            method=method, n_seeds=n_seeds,
            success_rate=succ, collision_rate=coll,
            time_mean=float(np.mean([r["time"] for r in rows])),
            path_mean=float(np.mean([r["path_length"] for r in rows])),
            clearance_mean=float(np.mean([r["min_clearance"] for r in rows])),
            clearance_p10=float(np.percentile([r["min_clearance"] for r in rows], 10)),
            clearance_min=float(np.min([r["min_clearance"] for r in rows])),
            dev_max_mean=float(np.mean([r["dev_max"] for r in rows])),
            margin_mean=float(np.mean([r["margin_mean"] for r in rows])),
            margin_max_mean=float(np.mean([r["margin_max"] for r in rows])),
            replans_mean=float(np.mean([r["replans"] for r in rows])),
            tracks_confirmed=float(np.mean([r["tracks_confirmed"] for r in rows])),
        ))

    print(f"{'方法':<8}{'成功率':>8}{'碰撞率':>8}{'用时(s)':>9}{'平均最小间隔(m)':>16}"
          f"{'P10间隔(m)':>11}{'平均偏离(m)':>12}{'平均阈值(m)':>12}")
    for r in summary:
        print(f"{r['method']:<8}{r['success_rate']:>8.2f}{r['collision_rate']:>8.2f}"
              f"{r['time_mean']:>9.2f}{r['clearance_mean']:>16.3f}{r['clearance_p10']:>11.3f}"
              f"{r['dev_max_mean']:>12.3f}{r['margin_mean']:>12.3f}")

    with open(os.path.join(RES, "exp4_closed_loop_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(RES, "exp4_closed_loop_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
