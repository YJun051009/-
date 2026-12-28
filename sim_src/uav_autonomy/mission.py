"""多目标任务全局规划（TSP 访问顺序 + 多机任务分配）。

- 访问顺序：最近邻（Nearest Neighbor）构造 + 2-opt 局部搜索，
  小规模（n ≤ 16）提供 Held-Karp 动态规划精确解作为对照；
- 多机分配：在单机最优（2-opt）环路的基础上，用 DP 做 min-max 分段
  （最小化各机最大航程 = makespan），作为多机协同的全局任务分配层；
- 距离：默认欧氏距离，也支持直接对自定义距离矩阵求解（如含禁飞区绕行代价）。

说明：本模块是全局任务层，输出各机访问序列；局部轨迹由 planner.py 的 B 样条优化器生成。
"""
from __future__ import annotations

import numpy as np


def pairwise_dist(points):
    p = np.asarray(points, float)
    d = p[:, None, :] - p[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def path_length(order, D):
    return float(sum(D[order[i], order[i + 1]] for i in range(len(order) - 1)))


def nearest_neighbor(D, start=0):
    """最近邻构造：从 start 出发访问所有节点一次（不返回起点）。"""
    n = D.shape[0]
    unvisited = set(range(n)) - {start}
    order = [start]
    while unvisited:
        cur = order[-1]
        nxt = min(unvisited, key=lambda j: D[cur, j])
        order.append(nxt)
        unvisited.remove(nxt)
    return order


def two_opt(order, D, max_iter=1000):
    """2-opt 局部搜索：反复反转路径片段直到无改进（开放路径，不返回起点）。"""
    best = list(order)
    improved = True
    it = 0
    n = len(best)
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = best[i - 1], best[i]
                c = best[j]
                d = best[j + 1] if j + 1 < n else None
                old = D[a, b] + (D[c, d] if d is not None else 0.0)
                new = D[a, c] + (D[b, d] if d is not None else 0.0)
                if new < old - 1e-9:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
                    break
            if improved:
                break
    return best


def held_karp(D, start=0):
    """Held-Karp 精确解（开放路径：不要求回到起点）。返回 (顺序, 长度)。"""
    n = D.shape[0]
    if n > 16:
        raise ValueError("held_karp 仅适用于小规模（n<=16）")
    INF = 1e18
    dp = np.full((1 << n, n), INF)
    parent = np.full((1 << n, n), -1, dtype=int)
    dp[1 << start, start] = 0.0
    for mask in range(1 << n):
        if not (mask >> start) & 1:
            continue
        row = dp[mask]
        if np.all(row >= INF):
            continue
        for last in range(n):
            cur = float(row[last])
            if cur >= INF:
                continue
            for nxt in range(n):
                if (mask >> nxt) & 1:
                    continue
                nm = mask | (1 << nxt)
                val = cur + D[last, nxt]
                if val < dp[nm, nxt]:
                    dp[nm, nxt] = val
                    parent[nm, nxt] = last
    full = (1 << n) - 1
    last = int(np.argmin(dp[full]))
    best = float(dp[full, last])
    order = []
    mask, cur = full, last
    while cur != -1:
        order.append(cur)
        prev = parent[mask, cur]
        mask ^= (1 << cur)
        cur = int(prev)
    order.reverse()
    assert order[0] == start
    return order, best


def split_minmax(order, D, k):
    """把单机访问序列分成 k 段（每段连续、非空），最小化最长一段的航程（makespan）。"""
    n = len(order)
    k = min(k, n)
    seg = np.zeros((n, n))      # seg[i, j] = 段 [i, j] 的航程（段内节点依次访问）
    for i in range(n):
        for j in range(i + 1, n):
            seg[i, j] = seg[i, j - 1] + D[order[j - 1], order[j]]
    INF = 1e18
    # f[c][j] = 前 j 个节点分给 c 台机时的最小“最大航程”
    f = np.full((k + 1, n + 1), INF)
    cut = np.zeros((k + 1, n + 1), dtype=int)
    f[0][0] = 0.0
    for c in range(1, k + 1):
        for j in range(1, n + 1):
            for i in range(j):
                if f[c - 1][i] >= INF:
                    continue
                cost = max(f[c - 1][i], seg[i, j - 1])
                if cost < f[c][j]:
                    f[c][j] = cost
                    cut[c][j] = i
    routes = []
    j, c = n, k
    while c > 0:
        i = int(cut[c][j])
        routes.append(order[i:j])
        j, c = i, c - 1
    routes.reverse()
    return routes, float(f[k][n])


def plan_routes(points, n_uav=1, method="2opt"):
    """一站式接口：points[0] 为起点（基地），返回 {"routes": [...], "makespan": float}。"""
    D = pairwise_dist(points)
    order = nearest_neighbor(D, start=0)
    if method in ("2opt", "exact"):
        order = two_opt(order, D)
    if method == "exact":
        order, _ = held_karp(D, start=0)
    if n_uav <= 1:
        return dict(routes=[order], makespan=path_length(order, D))
    routes, makespan = split_minmax(order, D, n_uav)
    return dict(routes=routes, makespan=makespan)
