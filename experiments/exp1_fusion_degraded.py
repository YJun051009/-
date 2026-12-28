#!/usr/bin/env python3
"""实验一：退化场景下的自适应多模态融合定位对比

用法：
    python3 experiments/exp1_fusion_degraded.py
输出：
    experiments/results/exp1_fusion_degraded.csv   （每场景每方法汇总）
    experiments/results/exp1_fusion_degraded_seeds.csv
    experiments/results/exp1_fusion_timeseries.csv （dark 场景单次误差曲线）
"""
import csv
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))
from uav_autonomy import fusion  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)

SEEDS = list(range(10))
SCENARIOS = ["normal", "dark", "textureless", "corridor", "fast_rot", "lidar_outlier", "compound"]
METHODS = ["baseline", "ours"]


def main():
    rows = []
    seed_rows = []
    ts = {}
    for scen in SCENARIOS:
        for method in METHODS:
            rmses, maxs, p95s, acc_l, acc_v = [], [], [], [], []
            for seed in SEEDS:
                r = fusion.run_fusion(scen, seed=seed, method=method)
                rmses.append(r["rmse"])
                maxs.append(r["max_err"])
                p95s.append(r["p95"])
                acc_l.append(r["accept_rate_lidar"])
                acc_v.append(r["accept_rate_vis"])
                seed_rows.append(dict(scenario=scen, method=method, seed=seed,
                                      rmse=r["rmse"], max_err=r["max_err"], p95=r["p95"],
                                      accept_lidar=r["accept_rate_lidar"],
                                      accept_vis=r["accept_rate_vis"]))
                if scen == "lidar_outlier" and seed == 0:
                    times = np.arange(len(r["err_series"])) * 0.05
                    ts[method] = r["err_series"]
            rows.append(dict(scenario=scen, method=method,
                             rmse_mean=float(np.mean(rmses)), rmse_std=float(np.std(rmses)),
                             max_err_mean=float(np.mean(maxs)),
                             p95_mean=float(np.mean(p95s)),
                             accept_lidar=float(np.mean(acc_l)),
                             accept_vis=float(np.mean(acc_v))))

    if "baseline" in ts and "ours" in ts:
        with open(os.path.join(RES, "exp1_fusion_timeseries.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "err_baseline", "err_ours"])
            for i in range(1, len(ts["ours"])):
                w.writerow([f"{i*0.05:.2f}", f"{ts['baseline'][i]:.4f}", f"{ts['ours'][i]:.4f}"])

    # 汇总对比
    print(f"{'场景':<14}{'方法':<10}{'ATE-RMSE(m)':>12}{'P95误差(m)':>12}{'最大误差(m)':>12}"
          f"{'LiDAR接受率':>12}{'视觉接受率':>12}")
    for scen in SCENARIOS:
        for method in METHODS:
            r = next(x for x in rows if x["scenario"] == scen and x["method"] == method)
            print(f"{scen:<14}{method:<10}{r['rmse_mean']:>12.4f}{r['p95_mean']:>12.4f}"
                  f"{r['max_err_mean']:>12.4f}{r['accept_lidar']:>12.3f}{r['accept_vis']:>12.3f}")
    print("\n相对固定噪声基线（baseline）的 RMSE 降幅：")
    for scen in SCENARIOS:
        b = next(x for x in rows if x["scenario"] == scen and x["method"] == "baseline")["rmse_mean"]
        o = next(x for x in rows if x["scenario"] == scen and x["method"] == "ours")["rmse_mean"]
        print(f"  {scen:<14} {b:.4f} -> {o:.4f}  ({(b - o) / b * 100:+.1f}%)")

    with open(os.path.join(RES, "exp1_fusion_degraded.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RES, "exp1_fusion_degraded_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)


if __name__ == "__main__":
    main()
