#!/usr/bin/env python3
"""根据 experiments/results 中的实验数据生成论文/报告用图（docs/figures/*.png）"""
import csv
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5
plt.rcParams["figure.dpi"] = 160

SCEN_CN = {
    "normal": "正常", "dark": "暗光", "textureless": "弱纹理/白墙",
    "corridor": "长直走廊(LiDAR退化)", "fast_rot": "快速旋转",
    "lidar_outlier": "LiDAR野值", "compound": "复合退化",
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fig1_fusion():
    rows = read_csv(os.path.join(RES, "exp1_fusion_degraded.csv"))
    scens = list(SCEN_CN.keys())
    base = [float(next(r for r in rows if r["scenario"] == s and r["method"] == "baseline")["rmse_mean"]) for s in scens]
    ours = [float(next(r for r in rows if r["scenario"] == s and r["method"] == "ours")["rmse_mean"]) for s in scens]
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.3))
    x = np.arange(len(scens))
    w = 0.38
    ax[0].bar(x - w / 2, base, w, label="固定噪声基线", color="#9bb3c9")
    ax[0].bar(x + w / 2, ours, w, label="本文（健康度动态加权）", color="#1e5f8e")
    ax[0].set_yscale("log")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([SCEN_CN[s] for s in scens], rotation=18, ha="right", fontsize=9)
    ax[0].set_ylabel("位置误差 RMSE (m, 对数坐标)")
    ax[0].set_title("(a) 7 类场景下的定位精度对比（10 次蒙特卡洛）")
    ax[0].legend(fontsize=8.5, loc="upper left")
    ax[0].grid(axis="y", alpha=0.3)
    for xi, b, o in zip(x, base, ours):
        red = (b - o) / b * 100
        ax[0].text(xi, max(b, o) * 1.25, f"{red:+.0f}%" if abs(red) > 1 else "≈0%",
                   ha="center", fontsize=7.5, color="#333")

    ts = read_csv(os.path.join(RES, "exp1_fusion_timeseries.csv"))
    t = np.array([float(r["t"]) for r in ts])
    eb = np.array([float(r["err_baseline"]) for r in ts])
    eo = np.array([float(r["err_ours"]) for r in ts])
    ax[1].plot(t, eb, color="#9bb3c9", lw=1.1, label="固定噪声基线")
    ax[1].plot(t, eo, color="#1e5f8e", lw=1.1, label="本文（健康度动态加权）")
    ax[1].set_xlabel("时间 (s)")
    ax[1].set_ylabel("位置误差 (m)")
    ax[1].set_title("(b) LiDAR 野值场景单次误差曲线（seed=0）")
    ax[1].legend(fontsize=8.5)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_fusion_degraded.png"))
    plt.close(fig)


def fig2_imm():
    rows = read_csv(os.path.join(RES, "exp2_imm_prediction.csv"))
    ts = read_csv(os.path.join(RES, "exp2_imm_timeseries.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))

    t = np.array([float(r["t"]) for r in ts])
    xt = np.array([float(r["x_true"]) for r in ts])
    yt = np.array([float(r["y_true"]) for r in ts])
    xo = np.array([float(r["x_obs"]) for r in ts])
    yo = np.array([float(r["y_obs"]) for r in ts])
    ax[0].plot(xt, yt, color="#1e5f8e", lw=1.8, label="真值轨迹")
    ax[0].scatter(xo[::12], yo[::12], s=6, color="#bbbbbb", label="量测(每1.2s采样显示)")
    # 标注机动段
    for i_seg, (t0, t1) in enumerate([(10, 16), (26, 34), (44, 50)]):
        idx = (t >= t0) & (t <= t1)
        ax[0].plot(xt[idx], yt[idx], color="#d62728", lw=2.6,
                   label="机动段(左转/加速/右转)" if i_seg == 0 else None)
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].set_title("(a) 机动目标轨迹")
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[0].grid(alpha=0.3)

    mu = np.array([[float(r[k]) for k in ("mu_CV", "mu_CA", "mu_CTp", "mu_CTm")] for r in ts])
    # 1s 滑动平均，便于观察模型概率的趋势
    k = np.ones(10) / 10.0
    mu_s = np.stack([np.convolve(mu[:, i], k, mode="same") for i in range(4)], axis=1)
    mu_s = mu_s / np.maximum(mu_s.sum(axis=1, keepdims=True), 1e-9)
    ax[1].stackplot(t, mu_s[:, 0], mu_s[:, 1], mu_s[:, 2], mu_s[:, 3],
                    labels=["CV 匀速", "CA 匀加速", "CT+ 左转", "CT- 右转"],
                    colors=["#4c72b0", "#dd8452", "#55a868", "#c44e52"], alpha=0.85)
    ax[1].set_xlim(t[0], t[-1])
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("时间 (s)")
    ax[1].set_ylabel("模型概率")
    ax[1].set_title("(b) IMM 模型概率演化")
    ax[1].legend(fontsize=7.5, loc="upper right", ncol=2, framealpha=0.9)

    kinds = ["CV", "CA", "IMM"]
    p1 = [float(next(r for r in rows if r["kind"] == k)["pred1_rmse_mean"]) for k in kinds]
    p2 = [float(next(r for r in rows if r["kind"] == k)["pred2_rmse_mean"]) for k in kinds]
    x = np.arange(3)
    ax[2].bar(x - 0.18, p1, 0.36, label="1s 预测 RMSE", color="#1e5f8e")
    ax[2].bar(x + 0.18, p2, 0.36, label="2s 预测 RMSE", color="#2e8bc0", alpha=0.75)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(["CV-only", "CA-only", "IMM(本文)"])
    ax[2].set_ylabel("预测位置 RMSE (m)")
    ax[2].set_title("(c) 预测精度对比（20 次蒙特卡洛）")
    ax[2].legend(fontsize=8)
    ax[2].grid(axis="y", alpha=0.3)
    for xi, a, b in zip(x, p1, p2):
        ax[2].text(xi - 0.18, a + 0.05, f"{a:.2f}", ha="center", fontsize=7.5)
        ax[2].text(xi + 0.18, b + 0.05, f"{b:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_imm_prediction.png"))
    plt.close(fig)


def fig3_memory():
    txt = open(os.path.join(RES, "exp3_voxel_memory.txt"), encoding="utf-8").read()
    vals = {}
    for m in re.finditer(r"(稠密体素网格|空间哈希\(逐体素\)|分块空间哈希\(16\^3\))\t([\d.]+)", txt):
        vals[m.group(1)] = float(m.group(2))
    names = ["稠密体素网格", "分块空间哈希(16^3)", "空间哈希(逐体素)"]
    # 兼容正则未匹配到括号后缀的情况
    data = []
    for n in names:
        if n in vals:
            data.append(vals[n])
        else:
            base = "分块空间哈希" if "分块" in n else ("空间哈希(逐体素)" if "逐体素" in n else n)
            cand = [v for k, v in vals.items() if k.startswith(base)]
            data.append(cand[0] if cand else float("nan"))
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    colors = ["#9bb3c9", "#2e8bc0", "#1e5f8e"]
    bars = ax.bar(["稠密体素网格", "分块空间哈希\n(EPIC 风格 16³ 块)", "逐体素空间哈希"], data, color=colors, width=0.55)
    ax.set_ylabel("内存占用 (MiB)")
    ax.set_title("32 位占据场地图内存占用对比（100×100×30m, 0.2m 分辨率）")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, data):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.2f} MiB", ha="center", fontsize=9)
    if data[0] == data[0]:
        red = (1 - data[2] / data[0]) * 100
        ax.text(0.05, 0.93, f"逐体素哈希相对稠密网格内存降幅: {red:.1f}%",
                transform=ax.transAxes, fontsize=9.5, color="#1a7f5a")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_voxel_memory.png"))
    plt.close(fig)


def fig4_closed_loop():
    fig, ax = plt.subplots(1, 3, figsize=(15.2, 4.4))
    obs = read_csv(os.path.join(RES, "exp4_obstacles.csv"))
    ids = sorted({int(r["id"]) for r in obs})
    for i in ids:
        pts = np.array([[float(r["x"]), float(r["y"])] for r in obs if int(r["id"]) == i])
        ax[0].plot(pts[:, 0], pts[:, 1], "--", color="#d62728", lw=1.2, alpha=0.7)
        ax[0].scatter(pts[len(pts) // 2, 0], pts[len(pts) // 2, 1], s=28, color="#d62728", zorder=5)
    for method, color, label in [("fixed", "#9bb3c9", "固定阈值 0.35m"), ("ours", "#1e5f8e", "动态阈值(本文)")]:
        rows = read_csv(os.path.join(RES, f"exp4_traj_{method}.csv"))
        xs = np.array([float(r["x"]) for r in rows])
        ys = np.array([float(r["y"]) for r in rows])
        ax[0].plot(xs, ys, color=color, lw=1.8, label=label)
    ax[0].axhline(1.38, color="#666", lw=1.0)
    ax[0].axhline(-1.38, color="#666", lw=1.0)
    ax[0].text(2, 1.15, "建筑边界 |y|=1.38m", fontsize=8, color="#555")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].set_title("(a) 代表场景飞行轨迹（seed=1）")
    ax[0].set_ylim(-1.9, 1.9)
    ax[0].legend(fontsize=7.5, loc="lower right", ncol=1)
    ax[0].grid(alpha=0.3)

    for method, color, label in [("fixed", "#9bb3c9", "固定阈值"), ("ours", "#1e5f8e", "动态阈值")]:
        rows = read_csv(os.path.join(RES, f"exp4_traj_{method}.csv"))
        t = np.array([float(r["t"]) for r in rows])
        m = np.array([float(r["margin"]) for r in rows])
        d = np.array([float(r["dev"]) for r in rows])
        ax[1].plot(t, m, color=color, lw=1.6, label=f"安全阈值 {label}")
        ax[1].plot(t, d, "--", color=color, lw=1.2, alpha=0.8, label=f"轨迹偏离度 {label}")
    ax[1].set_xlabel("时间 (s)")
    ax[1].set_ylabel("阈值 / 偏离度 (m)")
    ax[1].set_title("(b) 阈值与偏离度动态响应")
    ax[1].legend(fontsize=7.5)
    ax[1].grid(alpha=0.3)

    summary = read_csv(os.path.join(RES, "exp4_closed_loop_summary.csv"))
    s_fixed = next(r for r in summary if r["method"] == "fixed")
    s_ours = next(r for r in summary if r["method"] == "ours")
    metrics = [("成功率", float(s_fixed["success_rate"]), float(s_ours["success_rate"])),
               ("P10 最小间隔\n(m)", float(s_fixed["clearance_p10"]), float(s_ours["clearance_p10"])),
               ("平均用时\n(s)", float(s_fixed["time_mean"]), float(s_ours["time_mean"])),
               ("最大偏离\n(m)", float(s_fixed["dev_max_mean"]), float(s_ours["dev_max_mean"]))]
    x = np.arange(len(metrics))
    ax[2].bar(x - 0.18, [m[1] for m in metrics], 0.36, label="固定阈值", color="#9bb3c9")
    ax[2].bar(x + 0.18, [m[2] for m in metrics], 0.36, label="动态阈值(本文)", color="#1e5f8e")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax[2].set_title("(c) 30 次蒙特卡洛指标对比")
    ax[2].legend(fontsize=8)
    ax[2].grid(axis="y", alpha=0.3)
    for xi, m in zip(x, metrics):
        ax[2].text(xi - 0.18, m[1] + 0.03 * max(m[1], m[2]), f"{m[1]:.2f}", ha="center", fontsize=7)
        ax[2].text(xi + 0.18, m[2] + 0.03 * max(m[1], m[2]), f"{m[2]:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_closed_loop.png"))
    plt.close(fig)


def fig5_end_to_end():
    rows = read_csv(os.path.join(RES, "exp5_end_to_end_summary.csv"))
    order = [("perfect", "normal"), ("baseline", "normal"), ("ours", "normal"),
             ("baseline", "compound"), ("ours", "compound"),
             ("baseline", "lidar_outlier"), ("ours", "lidar_outlier")]
    name = {"perfect": "真值", "baseline": "基线", "ours": "本文"}
    scen_cn = {"normal": "正常", "compound": "复合退化", "lidar_outlier": "LiDAR野值"}
    sel = [next(r for r in rows if r["loc_mode"] == m and r["scenario"] == s) for m, s in order]
    x = np.arange(len(sel))
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.6))
    ax[0].bar(x - 0.18, [float(r["success_rate"]) for r in sel], 0.36, color="#2e7d5b", label="成功率")
    ax[0].bar(x + 0.18, [float(r["collision_rate"]) for r in sel], 0.36, color="#d64545", label="碰撞率")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"{name[m]}\n{scen_cn[s]}" for m, s in order], fontsize=7.2)
    ax[0].set_ylim(0, 1.18)
    ax[0].legend(fontsize=8, loc="lower left")
    ax[0].set_title("(a) 闭环任务成功率 / 碰撞率（20 seeds）")
    ax[0].grid(axis="y", alpha=0.3)
    for xi, r in zip(x, sel):
        ax[0].text(xi - 0.18, float(r["success_rate"]) + 0.02, f"{float(r['success_rate']):.2f}", ha="center", fontsize=6.8)
        ax[0].text(xi + 0.18, float(r["collision_rate"]) + 0.02, f"{float(r['collision_rate']):.2f}", ha="center", fontsize=6.8)
    ax[1].bar(x, [float(r["loc_rmse_mean"]) for r in sel], 0.55, color="#1e5f8e")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"{name[m]}\n{scen_cn[s]}" for m, s in order], fontsize=7.2)
    ax[1].set_ylabel("机载定位误差 RMSE (m)")
    ax[1].set_title("(b) 闭环中的实际定位误差")
    ax[1].grid(axis="y", alpha=0.3)
    for xi, r in zip(x, sel):
        ax[1].text(xi, float(r["loc_rmse_mean"]) + 0.02, f"{float(r['loc_rmse_mean']):.2f}", ha="center", fontsize=7)
    for mode, color, ls in [("perfect", "#2e7d5b", "-"), ("ours", "#1e5f8e", "-"), ("baseline", "#d64545", "--")]:
        path = os.path.join(RES, f"exp5_traj_{mode}.csv")
        if not os.path.exists(path):
            continue
        tr = read_csv(path)
        ax[2].plot([float(r["x"]) for r in tr], [float(r["y"]) for r in tr],
                   color=color, ls=ls, lw=1.6, label={"perfect": "真值位姿", "ours": "健康度自适应(本文)",
                                                           "baseline": "固定R基线"}[mode])
    ax[2].axhline(1.38, color="#666", lw=1.0)
    ax[2].axhline(-1.38, color="#666", lw=1.0)
    ax[2].set_ylim(-1.9, 1.9)
    ax[2].set_xlabel("x (m)")
    ax[2].set_ylabel("y (m)")
    ax[2].set_title("(c) 复合退化场景代表轨迹（seed=1）")
    ax[2].legend(fontsize=7.5, loc="lower right")
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_end_to_end.png"))
    plt.close(fig)


def fig6_pred_ablation():
    rows = read_csv(os.path.join(RES, "exp6_pred_closed_loop_summary.csv"))
    labels, pred, ok = [], [], []
    for r in rows:
        labels.append(f"{'IMM' if r['pred_model'] == 'imm' else 'CV'}\n{'动态阈值' if r['method'] == 'ours' else '固定阈值'}")
        pred.append(float(r["pred1_rmse_mean"]))
        ok.append(float(r["success_rate"]))
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0))
    ax[0].bar(x, pred, 0.5, color=["#9bb3c9", "#1e5f8e"][::1] * 2)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labels, fontsize=8.5)
    ax[0].set_ylabel("1 s 开环预测 RMSE (m)")
    ax[0].set_title("(a) 闭环中动态航迹 1 s 预测误差（30 seeds）")
    ax[0].grid(axis="y", alpha=0.3)
    for xi, v in zip(x, pred):
        ax[0].text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax[1].bar(x, ok, 0.5, color=["#9bb3c9", "#1e5f8e"] * 2)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(labels, fontsize=8.5)
    ax[1].set_ylim(0.9, 1.02)
    ax[1].set_ylabel("任务成功率")
    ax[1].set_title("(b) 任务级指标（匀速行人场景）")
    ax[1].grid(axis="y", alpha=0.3)
    for xi, v in zip(x, ok):
        ax[1].text(xi, v + 0.002, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_pred_ablation.png"))
    plt.close(fig)


def fig7_mission():
    rows = read_csv(os.path.join(RES, "exp7_mission_tsp.csv"))
    ns = sorted({int(r["n_targets"]) for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.2))
    for m, color, label in [("nn", "#9bb3c9", "最近邻"), ("2opt", "#1e5f8e", "最近邻+2-opt"),
                            ("exact", "#d98b2b", "精确解(Held-Karp)")]:
        xs, ys = [], []
        for n in ns:
            r = next((r for r in rows if int(r["n_targets"]) == n and r["method"] == m), None)
            if r is None:
                continue
            xs.append(n)
            ys.append(float(r["tour_len_mean"]))
        if xs:
            ax[0].plot(xs, ys, "o-", color=color, lw=1.8, ms=5, label=label)
    ax[0].set_xlabel("任务点数")
    ax[0].set_ylabel("单机访问航程 (m)")
    ax[0].set_title("(a) TSP 访问顺序：航程随规模变化（20 seeds）")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    uav = read_csv(os.path.join(RES, "exp7_multi_uav.csv"))
    single = float(np.mean([float(r["single_uav_len"]) for r in uav]))
    eq = float(np.mean([float(r["equal_split_makespan"]) for r in uav]))
    dp = float(np.mean([float(r["minmax_split_makespan"]) for r in uav]))
    bars = [single / 3.0, eq, dp]
    names = ["理想下界\n(单机/3)", "按节点数均分", "DP min-max\n(本文)"]
    b = ax[1].bar(range(3), bars, 0.55, color=["#c9d6e2", "#9bb3c9", "#1e5f8e"])
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels(names, fontsize=8.5)
    ax[1].set_ylabel("多机 makespan（最大单机航程, m）")
    ax[1].set_title("(b) 3 机任务分配：n=20 任务点")
    ax[1].grid(axis="y", alpha=0.3)
    for bi, v in zip(b, bars):
        ax[1].text(bi.get_x() + bi.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_mission.png"))
    plt.close(fig)


def fig8_mot():
    rows = read_csv(os.path.join(RES, "exp8_mot_summary.csv"))
    g = next(r for r in rows if r["kind"] == "greedy")
    bt = next(r for r in rows if r["kind"] == "bytetrack")
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.0))
    keys = [("mota", "MOTA"), ("idf1", "IDF1"), ("recall", "召回率"), ("precision", "精确率")]
    x = np.arange(len(keys))
    ax[0].bar(x - 0.18, [float(g[k]) for k, _ in keys], 0.36, label="单阶段贪婪基线", color="#9bb3c9")
    ax[0].bar(x + 0.18, [float(bt[k]) for k, _ in keys], 0.36, label="ByteTrack 两阶段(本文)", color="#1e5f8e")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([n for _, n in keys], fontsize=9)
    ax[0].set_ylim(0, 1.12)
    ax[0].set_title("(a) 合成遮挡场景跟踪指标（10 seeds）")
    ax[0].legend(fontsize=8)
    ax[0].grid(axis="y", alpha=0.3)
    for xi, (k, _) in zip(x, keys):
        ax[0].text(xi - 0.18, float(g[k]) + 0.02, f"{float(g[k]):.2f}", ha="center", fontsize=7.5)
        ax[0].text(xi + 0.18, float(bt[k]) + 0.02, f"{float(bt[k]):.2f}", ha="center", fontsize=7.5)
    ax[1].bar([0, 1], [float(g["idsw"]), float(bt["idsw"])], 0.5, color=["#9bb3c9", "#1e5f8e"])
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["单阶段贪婪基线", "ByteTrack 两阶段(本文)"], fontsize=9)
    ax[1].set_ylabel("平均 ID switches / 序列")
    ax[1].set_title("(b) 身份保持（ID 切换次数）")
    ax[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate([float(g["idsw"]), float(bt["idsw"])]):
        ax[1].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_mot.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1_fusion()
    fig2_imm()
    fig3_memory()
    fig4_closed_loop()
    fig5_end_to_end()
    fig6_pred_ablation()
    fig7_mission()
    fig8_mot()
    print("figures written to", FIG)
