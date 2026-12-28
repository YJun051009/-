#!/usr/bin/env python3
"""实验二：IMM 多模型运动预测对比（IMM vs CV-only vs CA-only）

用法：
    python3 experiments/exp2_imm_prediction.py
输出：
    experiments/results/exp2_imm_prediction.csv
    experiments/results/exp2_imm_prediction_seeds.csv
    experiments/results/exp2_imm_timeseries.csv  （seed=0，IMM 模型概率与位置轨迹，用于绘图）
"""
import csv
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))
from uav_autonomy import imm  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)

SEEDS = list(range(20))


def main():
    rows, seed_rows = [], []
    for kind in ["CV", "CA", "IMM"]:
        pred_1s, pos_r, pred_2s, fail = [], [], [], []
        for seed in SEEDS:
            r = imm.run_prediction_experiment(kind, seed=seed, horizon_s=1.0)
            e1 = r["pred_err"][~np.isnan(r["pred_err"])]
            pe = r["pos_err"][~np.isnan(r["pos_err"])]
            r2 = imm.run_prediction_experiment(kind, seed=seed, horizon_s=2.0)
            e2 = r2["pred_err"][~np.isnan(r2["pred_err"])]
            pred_1s.append(float(np.sqrt(np.mean(e1 ** 2))))
            pred_2s.append(float(np.sqrt(np.mean(e2 ** 2))))
            pos_r.append(float(np.sqrt(np.mean(pe ** 2))))
            fail.append(float(np.mean(e1 > 0.5)))   # 1s 预测误差超过 0.5m 视为预测失效
            seed_rows.append(dict(kind=kind, seed=seed, pred1_rmse=pred_1s[-1],
                                  pred2_rmse=pred_2s[-1], pos_rmse=pos_r[-1], fail_rate=fail[-1]))
        rows.append(dict(kind=kind,
                         pred1_rmse_mean=float(np.mean(pred_1s)), pred1_rmse_std=float(np.std(pred_1s)),
                         pred2_rmse_mean=float(np.mean(pred_2s)),
                         pos_rmse_mean=float(np.mean(pos_r)),
                         fail_rate_mean=float(np.mean(fail))))
        if kind == "IMM":
            r = imm.run_prediction_experiment("IMM", seed=0, horizon_s=1.0)
            with open(os.path.join(RES, "exp2_imm_timeseries.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x_true", "y_true", "x_obs", "y_obs", "pred_err",
                            "mu_CV", "mu_CA", "mu_CTp", "mu_CTm"])
                mu = r["mu"]
                for k in range(1, len(r["t"])):
                    w.writerow([f"{r['t'][k]:.2f}",
                                f"{r['p_true'][k,0]:.3f}", f"{r['p_true'][k,1]:.3f}",
                                f"{r['obs'][k,0]:.3f}", f"{r['obs'][k,1]:.3f}",
                                f"{r['pred_err'][k]:.4f}" if np.isfinite(r['pred_err'][k]) else "",
                                f"{mu[k-1,0]:.4f}", f"{mu[k-1,1]:.4f}",
                                f"{mu[k-1,2]:.4f}", f"{mu[k-1,3]:.4f}"])

    print(f"{'方法':<8}{'1s预测RMSE(m)':>16}{'2s预测RMSE(m)':>16}{'定位RMSE(m)':>14}{'失效概率':>12}")
    for r in rows:
        print(f"{r['kind']:<8}{r['pred1_rmse_mean']:>16.4f}{r['pred2_rmse_mean']:>16.4f}"
              f"{r['pos_rmse_mean']:>14.4f}{r['fail_rate_mean']:>12.3f}")
    cv = rows[0]["pred1_rmse_mean"]
    print("\nIMM 相对 CV 的 1s 预测 RMSE 降幅：%.1f%%" % ((cv - rows[2]["pred1_rmse_mean"]) / cv * 100))

    with open(os.path.join(RES, "exp2_imm_prediction.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RES, "exp2_imm_prediction_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)


if __name__ == "__main__":
    main()
