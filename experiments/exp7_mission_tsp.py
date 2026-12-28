#!/usr/bin/env python3
"""实验七：多目标任务全局规划（TSP 访问顺序 + 多机 min-max 任务分配）

随机城市任务点实例：起点（基地）在原点，n 个目标点均匀分布在 40m×40m 区域，
每档 n 取 20 个随机种子，比较：
  - NN（最近邻构造）
  - 2opt（最近邻 + 2-opt 局部搜索，本文全局层默认方法）
  - exact（Held-Karp 精确解，仅 n<=12 时计算，作为最优性基准）
并统计 2-opt 相对 NN 的航程降幅、距精确最优的间隙与求解耗时；
再对 n=20、k=3 台无人机比较两种分配策略的 makespan（各机最大航程）：
  - split_equal：按节点数均分的朴素分段
  - split_minmax：DP 最小化最大航程的分段

用法：
    python3 experiments/exp7_mission_tsp.py
输出：
    experiments/results/exp7_mission_tsp.csv
    experiments/results/exp7_multi_uav.csv
"""
import csv
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))
from uav_autonomy import mission  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)

SEEDS = list(range(20))
NS = [8, 12, 16, 20]


def random_points(n, seed, size=40.0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.0, size, size=(n, 2))
    return np.vstack([[0.0, 0.0], pts])


def main():
    rows = []
    for n in NS:
        acc = {m: dict(len=[], ms=[]) for m in ["nn", "2opt", "exact"]}
        for seed in SEEDS:
            pts = random_points(n, seed)
            D = mission.pairwise_dist(pts)
            t0 = time.perf_counter()
            nn = mission.nearest_neighbor(D, 0)
            acc["nn"]["len"].append(mission.path_length(nn, D))
            acc["nn"]["ms"].append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            op = mission.two_opt(nn, D)
            acc["2opt"]["len"].append(mission.path_length(op, D))
            acc["2opt"]["ms"].append((time.perf_counter() - t0) * 1e3)

            if n <= 12:
                t0 = time.perf_counter()
                ex, _ = mission.held_karp(D, 0)
                acc["exact"]["len"].append(mission.path_length(ex, D))
                acc["exact"]["ms"].append((time.perf_counter() - t0) * 1e3)
        ex_mean = float(np.mean(acc["exact"]["len"])) if acc["exact"]["len"] else float("nan")
        for m in ["nn", "2opt", "exact"]:
            if not acc[m]["len"]:
                continue
            L = float(np.mean(acc[m]["len"]))
            rows.append(dict(
                n_targets=n, method=m, n_seeds=len(acc[m]["len"]),
                tour_len_mean=L,
                tour_len_std=float(np.std(acc[m]["len"])),
                time_ms_mean=float(np.mean(acc[m]["ms"])),
                gap_to_exact_pct=(L - ex_mean) / ex_mean * 100 if np.isfinite(ex_mean) else float("nan"),
            ))

    print("TSP 访问顺序（20 seeds 平均）：")
    print(f"{'n':>4}{'方法':>8}{'航程(m)':>11}{'耗时(ms)':>10}{'较精确解间隙(%)':>16}")
    for r in rows:
        gap = f"{r['gap_to_exact_pct']:>16.2f}" if np.isfinite(r["gap_to_exact_pct"]) else f"{'-':>16}"
        print(f"{r['n_targets']:>4}{r['method']:>8}{r['tour_len_mean']:>11.2f}"
              f"{r['time_ms_mean']:>10.3f}{gap}")
    nn12 = next(r for r in rows if r["n_targets"] == 12 and r["method"] == "nn")["tour_len_mean"]
    op12 = next(r for r in rows if r["n_targets"] == 12 and r["method"] == "2opt")["tour_len_mean"]
    print(f"\n2-opt 相对最近邻的航程降幅（n=12）：{(nn12 - op12) / nn12 * 100:+.1f}%")

    # ---- 多机 min-max 分配 ----
    uav_rows = []
    n, k = 20, 3
    for seed in SEEDS:
        pts = random_points(n, seed)
        D = mission.pairwise_dist(pts)
        order = mission.two_opt(mission.nearest_neighbor(D, 0), D)
        routes_dp, mk_dp = mission.split_minmax(order, D, k)
        # 朴素按节点数均分
        chunks = np.array_split(np.array(order), k)
        mk_eq = max(mission.path_length(list(c), D) for c in chunks)
        single = mission.path_length(order, D)
        uav_rows.append(dict(seed=seed, single_uav_len=single,
                             equal_split_makespan=float(mk_eq),
                             minmax_split_makespan=float(mk_dp),
                             speedup_equal=single / float(mk_eq),
                             speedup_minmax=single / float(mk_dp),
                             route_lens_minmax=";".join(
                                 f"{mission.path_length(r, D):.2f}" for r in routes_dp)))
    with open(os.path.join(RES, "exp7_multi_uav.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(uav_rows[0].keys()))
        w.writeheader()
        w.writerows(uav_rows)
    with open(os.path.join(RES, "exp7_mission_tsp.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    s_mean = float(np.mean([r["single_uav_len"] for r in uav_rows]))
    eq_mean = float(np.mean([r["equal_split_makespan"] for r in uav_rows]))
    dp_mean = float(np.mean([r["minmax_split_makespan"] for r in uav_rows]))
    print(f"\n多机任务分配（n=20, k=3, 20 seeds）：单机航程 {s_mean:.2f} m")
    print(f"  按节点数均分   makespan {eq_mean:.2f} m  (加速 {s_mean / eq_mean:.2f}×)")
    print(f"  DP min-max 分段 makespan {dp_mean:.2f} m  (加速 {s_mean / dp_mean:.2f}×, "
          f"较均分 {(eq_mean - dp_mean) / eq_mean * 100:+.1f}%)")


if __name__ == "__main__":
    main()
