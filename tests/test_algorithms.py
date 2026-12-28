"""单元测试：覆盖 fusion / imm / coordinator / planner / sim / mission / tracking / hashmap。

运行：
    python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim_src"))

from uav_autonomy import fusion, imm, mission, tracking, hashmap  # noqa: E402
from uav_autonomy.coordinator import DynamicThresholdCoordinator, FixedThreshold  # noqa: E402
from uav_autonomy.planner import bspline_basis, LocalPlanner  # noqa: E402
from uav_autonomy.world import load_city_map, street_corridor  # noqa: E402


class TestFusion(unittest.TestCase):
    def test_health_monotonic(self):
        h = fusion.SensorHealthTracker(window=10, kappa=2.5, h_min=0.05)
        self.assertEqual(h.health(), 1.0)
        for _ in range(10):
            h.push(1.0)
        self.assertAlmostEqual(h.health(), 1.0, places=6)
        for _ in range(10):
            h.push(20.0)
        self.assertLess(h.health(), 0.2)
        R_scaled, hh = h.inflate(np.eye(3) * 0.01)
        self.assertTrue(np.allclose(R_scaled, np.eye(3) * 0.01 / max(hh, h.h_min)))

    def test_outlier_gated(self):
        x0 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        f1 = fusion.ESIKF(x0, np.eye(6) * 0.01, 0.05)
        h = fusion.SensorHealthTracker()
        z = np.array([0.05, 0.0, 0.0])
        R = np.eye(3) * 0.01
        self.assertTrue(fusion.update_with_health(f1, z, R, h, "ours"))
        x_before = f1.x.copy()
        # 大野值：应被 NIS 门控拒收，状态基本不变
        self.assertFalse(fusion.update_with_health(f1, np.array([50.0, 0.0, 0.0]), R, h, "ours"))
        self.assertLess(np.linalg.norm(f1.x[:3] - x_before[:3]), 1e-6)
        # 基线没有门控：直接吃下野值
        f2 = fusion.ESIKF(x0, np.eye(6) * 0.01, 0.05)
        hb = fusion.SensorHealthTracker()
        self.assertTrue(fusion.update_with_health(f2, np.array([50.0, 0.0, 0.0]), R, hb, "baseline"))
        self.assertGreater(np.linalg.norm(f2.x[:3] - x_before[:3]), 1.0)

    def test_degraded_outlier_better_than_baseline(self):
        r_b = fusion.run_fusion("lidar_outlier", seed=0, T=15.0, method="baseline")
        r_o = fusion.run_fusion("lidar_outlier", seed=0, T=15.0, method="ours")
        self.assertLess(r_o["rmse"], r_b["rmse"])


class TestIMM(unittest.TestCase):
    def test_imm_beats_cv_on_maneuver_target(self):
        r_imm = imm.run_prediction_experiment("IMM", seed=0, T=20.0, horizon_s=1.0)
        r_cv = imm.run_prediction_experiment("CV", seed=0, T=20.0, horizon_s=1.0)
        e_imm = np.sqrt(np.nanmean(r_imm["pred_err"] ** 2))
        e_cv = np.sqrt(np.nanmean(r_cv["pred_err"] ** 2))
        self.assertLess(e_imm, e_cv)

    def test_imm_tracks_cv_target(self):
        filt = imm.IMM(0.1, omega=0.7, q=0.2, meas_sigma=0.1, x_meas=np.array([0.0, 0.0]))
        rng = np.random.default_rng(0)
        for k in range(1, 60):
            filt.predict()
            filt.update(np.array([1.0 * k * 0.1, 0.0]) + rng.normal(0, 0.05, 2))
        x4, _ = filt.combined_state()
        self.assertAlmostEqual(float(np.sum(filt.mu)), 1.0, places=6)
        self.assertGreater(float(np.max(filt.mu)), 0.25)   # 至少不退化回均匀分布
        self.assertAlmostEqual(float(x4[2]), 1.1, delta=0.25)   # vx ≈ 1 m/s
        self.assertLess(abs(float(x4[1])), 0.1)


class TestCoordinator(unittest.TestCase):
    def test_bounds_and_direction(self):
        c = DynamicThresholdCoordinator(margin_min=0.2, margin_max=0.6, d_ref=0.35)
        prev = c.margin
        for _ in range(30):
            m = c.update(0.0)
        self.assertGreaterEqual(m, 0.2)
        self.assertLess(abs(m - 0.2), 0.05)
        for _ in range(30):
            m = c.update(1.0)
        self.assertLessEqual(m, 0.6)
        self.assertGreater(m, 0.55)
        self.assertGreater(m, prev)
        f = FixedThreshold(0.35)
        self.assertEqual(f.update(5.0), 0.35)


class TestPlanner(unittest.TestCase):
    def test_bspline_basis_partition_of_unity(self):
        B = bspline_basis(np.linspace(0, 3, 40), 0.42, 9)
        self.assertTrue(np.allclose(B.sum(axis=1), 1.0))
        self.assertTrue(np.all(B >= 0))

    def test_plan_stays_in_corridor(self):
        boxes = load_city_map()
        corridor = street_corridor(boxes)
        x_min, x_max, y_lo, y_hi = corridor
        planner = LocalPlanner(boxes, corridor)
        p = np.array([5.0, 0.3])
        v = np.array([1.0, 0.0])
        traj = planner.plan(0.0, p, v, goal_x=x_max - 2.0, margin=0.35, n_iter=12, lr=0.01)
        self.assertTrue(np.all(traj.P[:, 1] >= y_lo) and np.all(traj.P[:, 1] <= y_hi))
        q, _ = traj.eval(0.5)
        self.assertLess(abs(q[1]), y_hi)
        self.assertGreater(q[0], p[0])


class TestMission(unittest.TestCase):
    def test_hungarian_vs_bruteforce(self):
        import itertools
        rng = np.random.default_rng(0)
        for _ in range(20):
            C = rng.normal(size=(4, 5))
            pairs = tracking.linear_sum_assignment(C)
            cost = sum(C[i, j] for i, j in pairs)
            best = min(sum(C[i, perm[i]] for i in range(4))
                       for perm in itertools.permutations(range(5), 4))
            self.assertAlmostEqual(cost, best, places=9)
            self.assertEqual(len({i for i, _ in pairs}), 4)

    def test_held_karp_vs_bruteforce(self):
        import itertools
        rng = np.random.default_rng(1)
        for _ in range(5):
            D = mission.pairwise_dist(rng.uniform(0, 20, (7, 2)))
            order, best = mission.held_karp(D, 0)
            self.assertEqual(len(order), 7)
            self.assertEqual(order[0], 0)
            brute = min(mission.path_length([0] + list(p), D)
                        for p in itertools.permutations(range(1, 7)))
            self.assertAlmostEqual(best, brute, places=9)
            self.assertAlmostEqual(mission.path_length(order, D), best, places=9)

    def test_two_opt_not_worse_than_nn(self):
        rng = np.random.default_rng(2)
        for _ in range(10):
            D = mission.pairwise_dist(rng.uniform(0, 30, (15, 2)))
            nn = mission.nearest_neighbor(D, 0)
            op = mission.two_opt(nn, D)
            self.assertLessEqual(mission.path_length(op, D), mission.path_length(nn, D) + 1e-9)
            self.assertEqual(sorted(op), list(range(15)))

    def test_minmax_split(self):
        rng = np.random.default_rng(3)
        D = mission.pairwise_dist(rng.uniform(0, 30, (16, 2)))
        order = mission.two_opt(mission.nearest_neighbor(D, 0), D)
        routes, mk = mission.split_minmax(order, D, 3)
        self.assertEqual(len(routes), 3)
        flat = [n for r in routes for n in r]
        self.assertEqual(flat, order)
        worst = max(mission.path_length(r, D) for r in routes)
        self.assertAlmostEqual(worst, mk, places=9)
        res = mission.plan_routes(rng.uniform(0, 30, (16, 2)), n_uav=3)
        self.assertEqual(len(res["routes"]), 3)


class TestTracking(unittest.TestCase):
    def test_bytetrack_beats_greedy(self):
        gm, bm, gi, bi, gf, bf = [], [], [], [], [], []
        for seed in range(5):
            frames = tracking.make_mot_scenario(seed=seed)
            g = tracking.evaluate_mot(frames, tracking.GreedyTracker())
            b = tracking.evaluate_mot(frames, tracking.ByteTracker())
            gm.append(g["mota"]); bm.append(b["mota"])
            gi.append(g["idsw"]); bi.append(b["idsw"])
            gf.append(g["idf1"]); bf.append(b["idf1"])
        self.assertGreater(float(np.mean(bm)), float(np.mean(gm)))
        self.assertGreater(float(np.mean(bf)), float(np.mean(gf)))
        self.assertLess(float(np.mean(bi)), float(np.mean(gi)))

    def test_scenario_shape(self):
        frames = tracking.make_mot_scenario(seed=0, T=5.0)
        self.assertEqual(len(frames), 50)
        self.assertTrue(all(len(f["gt"]) == 6 for f in frames))


class TestHashMap(unittest.TestCase):
    def test_hash_vs_dense_agree(self):
        boxes = load_city_map()
        pts = []
        for b in boxes:
            xs = np.arange(b.x0, b.x1, 0.25)
            pts.append(np.stack([xs, np.full_like(xs, b.y0)], axis=1))
            pts.append(np.stack([xs, np.full_like(xs, b.y1)], axis=1))
        pts = np.vstack(pts)
        hm = hashmap.SpatialHashMap(0.25)
        hm.insert_points(pts)
        dg = hashmap.DenseGrid(-2, 40, -6, 6, 0.25)
        dg.insert_points(pts)
        self.assertEqual(hm.n_voxels, dg.n_voxels)
        rng = np.random.default_rng(0)
        for _ in range(200):
            p = [float(rng.uniform(0, 34)), float(rng.uniform(-1.4, 1.4))]
            self.assertEqual(hm.is_free(p, 0.3), dg.is_free(p, 0.3))
            dh, dd = hm.nearest_distance(p, 2.5), dg.nearest_distance(p, 2.5)
            if np.isfinite(dh) and np.isfinite(dd):
                self.assertLess(abs(dh - dd), 0.25)
            else:
                self.assertEqual(np.isfinite(dh), np.isfinite(dd))


class TestClosedLoopSmoke(unittest.TestCase):
    def test_short_run(self):
        from uav_autonomy.sim import ClosedLoopSim
        sim = ClosedLoopSim(method="ours", seed=0, T_max=3.0, loc_mode="ours",
                            loc_scenario="compound", pred_model="imm", pred_metric=True)
        m = sim.run()
        self.assertTrue(m["replans"] > 0)
        self.assertGreaterEqual(m["loc_rmse"], 0.0)
        self.assertLess(m["loc_rmse"], 1.0)

    def test_perfect_localization_zero_error(self):
        from uav_autonomy.sim import ClosedLoopSim
        sim = ClosedLoopSim(method="fixed", seed=0, T_max=2.0, loc_mode="perfect")
        m = sim.run()
        self.assertEqual(m["loc_rmse"], 0.0)
        self.assertEqual(m["loc_max"], 0.0)


if __name__ == "__main__":
    unittest.main()
