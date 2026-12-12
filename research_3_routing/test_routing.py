import unittest
from dataclasses import replace

import numpy as np

from .network import Config, Flow, build_beliefs, generate_episode
from .sim import evaluate, path_arrays, route_episode


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(horizon=12, flows_per_step=3.0)
        self.ep = generate_episode(1001, self.cfg)

    def test_split_sums_to_one_and_paths_valid(self):
        beliefs = build_beliefs(self.ep, 1001)
        for m in ("shortest", "ecmp", "widest", "belief-mean", "robust", "oracle", "sp-belief-mean"):
            for step in route_episode(self.ep, m, beliefs):
                for x, masks, props in step:
                    self.assertAlmostEqual(float(x.sum()), 1.0)
                    self.assertTrue((x >= 0).all())

    def test_single_domain_has_no_inter_links(self):
        ep = generate_episode(3, replace(self.cfg, domains=1))
        self.assertFalse(ep.topo.inter.any())

    def test_single_link_matches_research2_transfer_time(self):
        cfg = replace(self.cfg, domains=1, horizon=1, k_paths=1, queue_scale=0.0)
        ep = generate_episode(5, cfg)
        ep.bg[:] = 0.3
        flow = Flow(0, 1, 1e11, 1e5, "x")
        ep.flows = [[flow]]
        masks, props = path_arrays(ep.topo, flow, 1)
        self.assertEqual(int(masks[0].sum()), 1)
        r = evaluate(ep, [[(np.array([1.0]), masks, props)]], cfg)
        b_av = 0.7 * ep.topo.cap[masks[0]][0]
        self.assertAlmostEqual(r["delay_mean"], props[0] + flow.bits / b_av, places=6)

    def test_concurrent_flow_slows_second_flow(self):
        cfg = replace(self.cfg, domains=1, horizon=1, k_paths=1, queue_scale=0.0)
        ep = generate_episode(5, cfg)
        ep.bg[:] = 0.0
        f = Flow(0, 1, 5e11, 1e6, "x")
        ep.flows = [[f, f]]
        masks, props = path_arrays(ep.topo, f, 1)
        plan = (np.array([1.0]), masks, props)
        ep.flows = [[f]]
        solo = evaluate(ep, [[plan]], cfg)["delay_mean"]
        ep.flows = [[f, f]]
        both = evaluate(ep, [[plan, plan]], cfg)["delay_mean"]
        self.assertGreater(both, solo)

    def test_zoo_topology_loads_with_capacity_and_contiguous_domains(self):
        for name, k, n_nodes, n_edges in (("Abilene", 3, 11, 14), ("Geant2009", 4, 34, 52)):
            ep = generate_episode(1001, replace(self.cfg, topology=name, domains=k))
            t = ep.topo
            self.assertEqual((t.graph.number_of_nodes(), t.n_edges), (n_nodes, n_edges))
            self.assertTrue((t.cap > 0).all() and (t.prop > 0).all())
            self.assertEqual(len(set(t.domain.tolist())), k)
            self.assertTrue(t.inter.any())
            for step in ep.flows:
                for f in step:
                    self.assertNotEqual(f.src, f.dst)

    def test_oracle_and_prior_only_are_finite_under_shared_capacity(self):
        cfg = replace(self.cfg, horizon=24, flows_per_step=18.0)
        o, p = [], []
        for seed in range(1001, 1013):
            ep = generate_episode(seed, cfg)
            b = build_beliefs(ep, seed)
            o.append(evaluate(ep, route_episode(ep, "oracle", b, cfg), cfg)["ratio_p95"])
            p.append(evaluate(ep, route_episode(ep, "prior-only", b, cfg), cfg)["ratio_p95"])
        self.assertTrue(np.isfinite(o).all() and np.isfinite(p).all())

    def test_shared_bottleneck_splits_capacity(self):
        from .sim import flow_delay
        from .network import Flow
        cfg = replace(self.cfg, residual_floor=0.01)
        cap = np.array([10.0, 10.0])
        props = np.array([0.0, 0.0])
        flow = Flow(0, 1, 10.0, 100.0, "test")

        # Shared bottleneck edge 1 carries all 10 bits at 10 bit/s -> must take 1.0 s (not 0.5 s).
        shared_masks = np.array([[True, True], [False, True]])
        _, transfer_shared = flow_delay(cfg, cap, np.zeros(2), shared_masks, props,
                                        np.array([0.5, 0.5]), flow.bits)
        self.assertAlmostEqual(transfer_shared, 1.0, places=8)

        # Edge-disjoint paths split 50/50 -> each carries 5 bits at 10 bit/s -> must take 0.5 s (not 0.25 s).
        disjoint_masks = np.array([[True, False], [False, True]])
        _, transfer_disjoint = flow_delay(cfg, cap, np.zeros(2), disjoint_masks, props,
                                          np.array([0.5, 0.5]), flow.bits)
        self.assertAlmostEqual(transfer_disjoint, 0.5, places=8)

        # Unequal split 25/75 on disjoint edges -> slower branch carries 7.5 bits at 10 bit/s -> 0.75 s.
        _, transfer_unequal = flow_delay(cfg, cap, np.zeros(2), disjoint_masks, props,
                                         np.array([0.25, 0.75]), flow.bits)
        self.assertAlmostEqual(transfer_unequal, 0.75, places=8)

    def test_belief_matches_truth_when_fully_observed_and_fresh(self):
        cfg = replace(self.cfg, visibility=1.0, report_delay=0, obs_noise=0.0)
        ep = generate_episode(7, cfg)
        means, stds, seen = build_beliefs(ep, 7)
        self.assertTrue(np.allclose(means, np.clip(ep.bg, 0, 0.95)))


if __name__ == "__main__":
    unittest.main()
