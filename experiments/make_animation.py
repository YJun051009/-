#!/usr/bin/env python3
"""生成闭环仿真演示动画（GIF）：同场景下“固定阈值基线 vs 本文动态阈值”并行对比。

输出：
    docs/figures/demo_closed_loop.gif

录制内容：城市街道静态建筑（来自 maps/city_test/city_map.txt）、动态行人（真值）、
两种方法的无人机真实轨迹、机载定位估计位置（空心圆）、跟踪到的动态航迹（三角）、
实时安全裕度与轨迹偏离度曲线。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))
from uav_autonomy.sim import ClosedLoopSim  # noqa: E402
from uav_autonomy.world import load_city_map, street_corridor  # noqa: E402

FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(FIG, "demo_closed_loop.gif")

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 1
REC_DT = 0.1


def record(method):
    """运行一次闭环仿真并逐 0.1s 录制状态（不改动 sim.py 的控制逻辑）。"""
    sim = ClosedLoopSim(method=method, seed=SEED, loc_mode="ours", loc_scenario="compound")
    frames = []
    obst_snaps = []
    track_snaps = []
    next_rec = 0.0
    while not sim.done:
        sim.step()
        if sim.t >= next_rec - 1e-9:
            next_rec += REC_DT
            frames.append(dict(
                t=sim.t, x=float(sim.p[0]), y=float(sim.p[1]),
                xh=float(sim.p_hat[0]), yh=float(sim.p_hat[1]),
                margin=float(sim.coordinator.margin),
                dev=float(sim.devs[-1]) if sim.devs else 0.0,
                n_tracks=len(sim.tracker.confirmed()),
                collision=bool(sim.collision),
            ))
            obst_snaps.append([
                (float(ob.pos(sim.t)[0]), float(ob.pos(sim.t)[1]), float(ob.radius))
                for ob in sim.obstacles if ob.active(sim.t)
            ])
            cur_tracks = []
            for tr in sim.tracker.confirmed():
                pos, vel = tr.state()
                cur_tracks.append((float(pos[0]), float(pos[1]), float(vel[1])))
            track_snaps.append(cur_tracks)
    return dict(method=method, frames=frames, obst=obst_snaps, tracks=track_snaps,
                metrics=sim.metrics())


def main():
    boxes = load_city_map()
    x_min, x_max, y_lo, y_hi = street_corridor(boxes)
    recs = [record("fixed"), record("ours")]
    n_frames = max(len(r["frames"]) for r in recs)

    fig = plt.figure(figsize=(9.6, 5.4), dpi=100)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.4, 1.0], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- 静态场景 ----
    for b in boxes:
        ax.add_patch(Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0,
                               facecolor="#d9dee5", edgecolor="#8b96a3", lw=0.8, zorder=1))
    ax.axhline(y_hi, color="#666", lw=0.7, ls=":")
    ax.axhline(y_lo, color="#666", lw=0.7, ls=":")
    ax.set_xlim(x_min - 1.0, x_max + 1.0)
    ax.set_ylim(-5.6, 5.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("城市街道闭环仿真：动态行人避障（seed=%d，定位退化场景 compound）" % SEED, fontsize=11)
    ax.grid(alpha=0.25)

    colors = {"fixed": "#9bb3c9", "ours": "#1e5f8e"}
    labels = {"fixed": "固定阈值 0.35 m（基线）", "ours": "动态阈值协调器（本文）"}
    trail_lines, head_dots, est_dots, track_sc, collision_marks = {}, {}, {}, {}, {}
    for r in recs:
        m = r["method"]
        trail_lines[m], = ax.plot([], [], color=colors[m], lw=2.0, label=labels[m], zorder=4)
        est_dots[m], = ax.plot([], [], "o", ms=6, mfc="none", mec=colors[m], mew=1.1, zorder=5)
        head_dots[m], = ax.plot([], [], "o", ms=8, color=colors[m], zorder=6)
        collision_marks[m], = ax.plot([], [], "X", ms=13, color="#d64545", zorder=7)
    track_sc = ax.scatter([], [], marker="^", s=26, facecolor="none", edgecolor="#e3772a",
                          linewidths=1.1, zorder=6, label="跟踪航迹（IMM）")
    obst_sc = ax.scatter([], [], s=90, color="#d62728", zorder=5, label="动态行人（真值）")
    hud = ax.text(0.012, 0.97, "", transform=ax.transAxes, va="top", fontsize=8.6,
                  bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbb", alpha=0.9))
    ax.legend(loc="lower right", fontsize=7.6, ncol=2, framealpha=0.92)

    ax2.set_xlim(0, max(max(r["frames"][-1]["t"] for r in recs), 1.0))
    ax2.set_ylim(0, 0.75)
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("m / dev (m)")
    ax2.set_title("安全裕度 margin（实线）与轨迹偏离度 dev（虚线）", fontsize=9)
    ax2.grid(alpha=0.25)
    margin_lines = {m: ax2.plot([], [], color=colors[m], lw=1.4)[0] for m in colors}
    dev_lines = {m: ax2.plot([], [], color=colors[m], lw=1.0, ls="--", alpha=0.8)[0] for m in colors}

    def update(k):
        for r in recs:
            m = r["method"]
            fr = r["frames"]
            n = min(k + 1, len(fr))
            xs = [f["x"] for f in fr[:n]]
            ys = [f["y"] for f in fr[:n]]
            trail_lines[m].set_data(xs, ys)
            head_dots[m].set_data([fr[n - 1]["x"]], [fr[n - 1]["y"]])
            est_dots[m].set_data([fr[n - 1]["xh"]], [fr[n - 1]["yh"]])
            if any(f["collision"] for f in fr[:n]):
                c = next(f for f in fr if f["collision"])
                collision_marks[m].set_data([c["x"]], [c["y"]])
            else:
                collision_marks[m].set_data([], [])
            margin_lines[m].set_data([f["t"] for f in fr[:n]], [f["margin"] for f in fr[:n]])
            dev_lines[m].set_data([f["t"] for f in fr[:n]], [f["dev"] for f in fr[:n]])
        # 障碍物与航迹快照（取当前帧时间最近的记录）
        kk = min(k, n_frames - 1)
        all_ob, all_tr = [], []
        for r in recs:
            j = min(kk, len(r["obst"]) - 1)
            all_ob.extend(r["obst"][j])
            all_tr.extend(r["tracks"][j])
        if all_ob:
            arr = np.array(all_ob)
            obst_sc.set_offsets(arr[:, :2])
            obst_sc.set_sizes((arr[:, 2] * 260) ** 1.25)
        else:
            obst_sc.set_offsets(np.zeros((0, 2)))
        if all_tr:
            track_sc.set_offsets(np.array(all_tr)[:, :2])
        else:
            track_sc.set_offsets(np.zeros((0, 2)))
        # HUD
        t_now = max(r["frames"][min(kk, len(r["frames"]) - 1)]["t"] for r in recs)
        lines = [f"t = {t_now:5.1f} s"]
        for r in recs:
            fr = r["frames"][min(kk, len(r["frames"]) - 1)]
            tag = "基线" if r["method"] == "fixed" else "本文"
            state = "碰撞" if any(f["collision"] for f in r["frames"][:kk + 1]) else "飞行中"
            lines.append(f"{tag}: m={fr['margin']:.2f} dev={fr['dev']:.2f} "
                         f"tracks={fr['n_tracks']} {state}")
        hud.set_text("\n".join(lines))
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, interval=100, blit=False)
    anim.save(OUT, writer=PillowWriter(fps=12), dpi=100)
    plt.close(fig)
    print("saved", OUT, f"({os.path.getsize(OUT) / 1024:.0f} KiB, {n_frames} frames)")


if __name__ == "__main__":
    main()
