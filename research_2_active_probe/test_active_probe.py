import unittest
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np
import torch

from research_2_active_probe.environment import (
    ActiveProbeEnv,
    PendingProbe,
    SyncVectorActiveProbeEnv,
    true_time_batch,
)
from research_2_active_probe.model import Config, fit_research_1_interface, true_time
from research_2_active_probe.ppo import PPOTrainer


def small_env(seed=3):
    cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16)
    return ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=seed)


class Research2Tests(unittest.TestCase):
    def test_probe_uses_delivery_state_and_resets_age(self):
        env = small_env()
        env.visible[:] = False
        env.pending = [PendingProbe(node=0, due=env.t, success=True, issued=env.t - 2)]
        env.age[0] = 5
        before = env.belief_mean[0].copy()
        env._deliver_probes()
        self.assertEqual(env.age[0], 0)
        self.assertFalse(np.allclose(before, env.belief_mean[0]))
        self.assertEqual(env.probe_successes, 1)

    def test_budget_is_hard_and_pending_nodes_are_masked(self):
        env = small_env()
        for _ in range(env.cfg.horizon):
            decision = env.decision()
            schedule = int(np.flatnonzero(decision.schedule_mask)[0])
            eligible = np.flatnonzero(decision.probe_mask[1:])
            probe = int(eligible[0] + 1) if eligible.size else 0
            _, _, done, _ = env.step(schedule, probe)
            self.assertLessEqual(env.probe_count, env.cfg.probe_budget)
            self.assertGreaterEqual(env.budget, 0)
            if done:
                break

    def test_policy_observation_does_not_change_when_only_hidden_load_is_changed(self):
        env = small_env()
        env.visible[:] = False
        decision_a = env.decision().observation.copy()
        env.load[:] = 0.90
        env.busy_until[:] = 99999.0
        decision_b = env.decision().observation.copy()
        np.testing.assert_allclose(decision_a, decision_b)

    def test_rank_mapping_contains_only_chance_admitted_nodes(self):
        env = small_env()
        decision = env.decision()
        self.assertEqual(len(np.unique(decision.ranking)), len(decision.ranking))
        self.assertTrue(np.all((decision.ranking >= 0) & (decision.ranking < env.cfg.nodes)))
        self.assertEqual(decision.schedule_mask[:env.cfg.nodes].sum(), len(decision.ranking))

    def test_reveal_flags_expose_hidden_state_and_queue(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16)
        frozen = fit_research_1_interface(samples=100)
        env = ActiveProbeEnv(cfg, frozen, seed=3, reveal_state=True, reveal_queue=True)
        plain = ActiveProbeEnv(cfg, frozen, seed=3)
        self.assertTrue(np.allclose(env.belief_mean, env._current_z()))
        self.assertFalse(np.allclose(plain.belief_mean, plain._current_z()))
        for _ in range(3):
            decision = env.decision()
            env.step(int(np.flatnonzero(decision.schedule_mask)[0]), 0,
                     current_decision=decision)
            self.assertTrue(np.allclose(env.belief_mean, env._current_z()))
            self.assertTrue(np.array_equal(env.planned_busy_until, env.busy_until))

    def test_vectorized_cvar_matches_scalar_definition(self):
        from research_2_active_probe.risk import upper_cvar
        from research_2_active_probe.run_risk_epsilon_frontier import sorted_cvar
        rng = np.random.default_rng(0)
        for n in (5, 37, 100):
            values = rng.exponential(size=(3, n))
            values[0, :n // 2] = 0.0
            expected = [upper_cvar(row, 0.8)[1] for row in values]
            self.assertTrue(np.allclose(sorted_cvar(values, 0.8), expected))

    def test_queued_local_has_finite_capacity_and_true_finish(self):
        frozen = fit_research_1_interface(samples=100)
        for mode in ("queued-observed", "queued-belief"):
            cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                         local_mode=mode)
            env = ActiveProbeEnv(cfg, frozen, seed=3)
            self.assertEqual(env.observation_size, cfg.nodes * 14 + 21)
            self.assertEqual(env.decision().observation.size, env.observation_size)
            local = cfg.nodes + 2
            finishes = []
            for _ in range(cfg.horizon):
                decision = env.decision()
                jid = env.queue[0] if env.queue else None
                if jid is not None and decision.schedule_mask[local]:
                    now = env.t * cfg.delta
                    start = max(now, env.local_busy_until)
                    service = cfg.local_slowdown * true_time(env._current_raw()[0],
                                                             env.tasks[jid])
                    if mode == "queued-observed":
                        # The admission check is exact for the observed host.
                        self.assertLessEqual(start + service - now,
                                             env.tasks[jid].deadline + 1e-6)
                    env.step(local, 0, current_decision=decision)
                    self.assertAlmostEqual(env.completion[jid], start + service)
                    finishes.append(env.completion[jid])
                else:
                    env.step(int(np.flatnonzero(decision.schedule_mask)[0]), 0,
                             current_decision=decision)
                if env.t >= cfg.horizon:
                    break
            # FIFO: successive local completions never overlap.
            self.assertEqual(finishes, sorted(finishes))

    def test_legacy_local_mode_is_default(self):
        self.assertEqual(Config().local_mode, "legacy")
        with self.assertRaises(ValueError):
            ActiveProbeEnv(Config(nodes=5, horizon=8, local_mode="bogus"),
                           fit_research_1_interface(samples=100), seed=1)

    def test_node_finish_features_match_admission_probability(self):
        frozen = fit_research_1_interface(samples=100)
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     local_mode="queued-observed", node_finish_features=True)
        env = ActiveProbeEnv(cfg, frozen, seed=3)
        decision = env.decision()
        self.assertEqual(decision.observation.size, cfg.nodes * 14 + 21 + 2 * cfg.nodes)
        task = env.tasks[env.queue[0]]
        p_feasible = decision.observation[-cfg.nodes:]
        threshold = 1.0 - cfg.chance_epsilon
        expected = set(np.flatnonzero(p_feasible >= threshold - 1e-6).tolist())
        self.assertEqual(set(env._candidate_nodes(task).tolist()), expected)
        median = decision.observation[-2 * cfg.nodes:-cfg.nodes]
        self.assertTrue(np.all((median >= 0.0) & (median <= 3.0)))

    def test_rank_slots_describe_the_node_each_action_places_on(self):
        frozen = fit_research_1_interface(samples=100)
        for features in (False, True):
            cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                         local_mode="queued-observed", node_finish_features=features,
                         ranked_observation=True, chance_epsilon=0.5)
            env = ActiveProbeEnv(cfg, frozen, seed=3)
            width = env._rank_slot_width()
            seen_candidates = False
            for _ in range(cfg.horizon):
                decision = env.decision()
                self.assertEqual(decision.observation.size, env.observation_size)
                slots = decision.observation[-cfg.nodes * width:].reshape(cfg.nodes, width)
                k = len(decision.ranking)
                seen_candidates |= k > 0
                self.assertTrue(np.all(slots[:k, 0] == 1.0))
                self.assertTrue(np.all(slots[k:] == 0.0))
                for slot, node in enumerate(decision.ranking):
                    # Columns 2..15 repeat the node-id row of the ranked node.
                    row = decision.observation[node * 14:(node + 1) * 14]
                    self.assertTrue(np.allclose(slots[slot, 2:16], row))
                    self.assertTrue(np.allclose(slots[slot, 2:11],
                                                env.belief_mean[node].astype(np.float32)))
                env.step(int(np.flatnonzero(decision.schedule_mask)[0]), 0,
                         current_decision=decision)
                if env.t >= cfg.horizon:
                    break
            self.assertTrue(seen_candidates)

    def test_pointer_head_scores_each_slot_from_its_own_features(self):
        from research_2_active_probe.ppo import ActorCritic, pointer_spec
        frozen = fit_research_1_interface(samples=100)
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     local_mode="queued-observed", node_finish_features=True,
                     ranked_observation=True, pointer_schedule_head=True)
        env = ActiveProbeEnv(cfg, frozen, seed=3)
        slots, width = pointer_spec(cfg, env)
        torch.manual_seed(0)
        model = ActorCritic(env.observation_size, cfg.action_count, cfg.probe_action_count,
                            recurrent=True, pointer=(slots, width))
        obs = torch.randn(1, 1, env.observation_size)
        logits = model(obs)[0]
        self.assertEqual(logits.shape[-1], cfg.action_count)
        # Changing slot 2 only changes its logit when the context is held fixed.
        context = model.memory(model.encoder(obs))[0]
        perturbed = obs.clone()
        start = env.observation_size - slots * width + 2 * width
        perturbed[..., start:start + width] += 1.0
        a = model._schedule_logits(obs, context)
        b = model._schedule_logits(perturbed, context)
        changed = (a - b).abs().squeeze() > 1e-7
        self.assertEqual(changed.nonzero().flatten().tolist(), [2])
        with self.assertRaises(ValueError):
            pointer_spec(replace(cfg, ranked_observation=False), env)

    def test_point_margin_only_shrinks_candidates(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=32)
        frozen = fit_research_1_interface(samples=100)
        previous = None
        for margin in (1.0, 2.0, 4.0, 16.0):
            env = ActiveProbeEnv(cfg, frozen, seed=7, admission_mode="point",
                                 point_margin=margin)
            candidates = set(env._candidate_nodes(env.tasks[0]).tolist())
            if previous is not None:
                self.assertLessEqual(candidates, previous)
            previous = candidates
        with self.assertRaises(ValueError):
            ActiveProbeEnv(cfg, frozen, seed=7, admission_mode="point", point_margin=0.5)

    def test_admission_modes_are_explicit_and_distinct(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=32)
        frozen = fit_research_1_interface(samples=100)
        chance = ActiveProbeEnv(cfg, frozen, seed=7, admission_mode="chance")
        point = ActiveProbeEnv(cfg, frozen, seed=7, admission_mode="point")
        none = ActiveProbeEnv(cfg, frozen, seed=7, admission_mode="none")
        self.assertEqual(chance.admission_mode, "chance")
        self.assertEqual(point.admission_mode, "point")
        self.assertEqual(none.admission_mode, "none")
        task = chance.tasks[0]
        chance_candidates = chance._candidate_nodes(task)
        point_candidates = point._candidate_nodes(task)
        none_candidates = none._candidate_nodes(task)
        self.assertEqual(len(none_candidates), cfg.nodes)
        self.assertLessEqual(len(chance_candidates), len(none_candidates))
        self.assertLessEqual(len(point_candidates), len(none_candidates))

    def test_admission_std_scale_changes_only_the_admission_rule(self):
        base = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=32,
                      node_finish_features=True)
        frozen = fit_research_1_interface(samples=100)
        plain = ActiveProbeEnv(base, frozen, seed=7, admission_mode="chance")
        scaled = ActiveProbeEnv(replace(base, admission_std_scale=3.0), frozen, seed=7,
                                admission_mode="chance")
        np.testing.assert_array_equal(plain.decision().observation, scaled.decision().observation)
        task = plain.tasks[0]
        np.testing.assert_array_equal(plain._candidate_nodes(task),
                                      ActiveProbeEnv(replace(base, admission_std_scale=1.0),
                                                     frozen, seed=7)._candidate_nodes(task))
        wide = plain._belief_feasibility(task, 3.0)[1]
        self.assertTrue(np.all(wide >= 0) and np.all(wide <= 1))
        self.assertEqual(plain._hard_probability(0, task, 1.0), plain._hard_probability(0, task))
        with self.assertRaises(ValueError):
            replace(base, admission_std_scale=0.0)

    def test_rejection_has_separate_cost_but_not_completion_violation(self):
        env = small_env()
        while True:
            _, _, done, metrics = env.step(env.cfg.nodes, 0)
            if done:
                break
        self.assertEqual(metrics["reject_rate"], 1.0)
        self.assertEqual(metrics["V_ep"], 0.0)
        self.assertEqual(metrics["ontime_rate_all"], 0.0)
        self.assertEqual(metrics["CVaR_task_all"], 1.0)
        self.assertEqual(metrics["V_ep_true"], 0.0)

    def test_cost_parts_sum_to_j0_and_split_probe_charge(self):
        env = small_env()
        done = False
        while not done:
            decision = env.decision()
            schedule = int(np.flatnonzero(decision.schedule_mask)[0])
            probe = int(np.flatnonzero(decision.probe_mask)[-1])
            _, _, done, metrics = env.step(schedule, probe)
        self.assertGreater(metrics["J0_probe"], 0.0)
        self.assertAlmostEqual(metrics["J0_probe"],
                               0.08 * metrics["probes"] / env.cfg.probe_budget)
        self.assertAlmostEqual(metrics["J0_service"] + metrics["J0_probe"], metrics["J0"])
        parts = sum(metrics[f"J0_{name}"] for name in
                    ("wait", "violation", "reject", "defer", "unserved"))
        self.assertAlmostEqual(parts, metrics["J0_service"])

    def test_default_arrival_process_is_one_task_per_step(self):
        env = small_env()
        self.assertEqual(len(env.tasks), env.cfg.horizon)
        np.testing.assert_array_equal(env.arrival_step, np.arange(env.cfg.horizon))
        self.assertEqual(env.queue, [0])

    def test_arrival_gap_creates_idle_steps_without_cost(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16, arrival_gap=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        self.assertEqual(len(env.tasks), 4)
        np.testing.assert_array_equal(env.arrival_step, [0, 2, 4, 6])
        self.assertEqual(env.queue, [0])
        decision, cost, _, _ = env.step(cfg.nodes, 0)  # reject the only task
        self.assertGreater(cost, 0.0)
        self.assertEqual(env.queue, [])
        # Idle step: the only legal action is defer and it costs nothing.
        np.testing.assert_array_equal(np.flatnonzero(decision.schedule_mask), [cfg.nodes + 1])
        decision, cost, _, _ = env.step(cfg.nodes + 1, 0)
        self.assertEqual(cost, 0.0)
        self.assertEqual(env.cost_parts["defer"], 0.0)
        self.assertEqual(env.queue, [1])

    def test_burst_queues_tasks_together_and_drains_one_per_step(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16, burst_size=4)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        np.testing.assert_array_equal(env.arrival_step, [0, 0, 0, 0, 4, 4, 4, 4])
        self.assertEqual(env.queue, [0, 1, 2, 3])
        env.step(cfg.nodes, 0)
        self.assertEqual(env.queue, [1, 2, 3])
        for _ in range(3):
            env.step(cfg.nodes, 0)
        self.assertEqual(env.queue, [4, 5, 6, 7])

    def test_deferred_task_keeps_waiting_and_is_priced(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16, arrival_gap=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        env.step(cfg.nodes + 1, 0)  # defer task 0
        self.assertEqual(env.queue, [0])
        self.assertAlmostEqual(env.cost_parts["defer"], 0.5 / 4)
        self.assertAlmostEqual(env.cost_parts["wait"], 1 / 4)
        env.step(cfg.nodes, 0)
        self.assertEqual(env.queue, [1])  # the next arrival at step 2 follows the backlog

    def test_costs_are_normalized_by_task_count_not_steps(self):
        for kwargs in ({}, {"arrival_gap": 2}, {"burst_size": 4}, {"arrival_gap": 2,
                                                                  "burst_size": 2}):
            cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16, **kwargs)
            env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
            done = False
            while not done:
                _, _, done, metrics = env.step(cfg.nodes if env.queue else cfg.nodes + 1, 0)
            self.assertAlmostEqual(metrics["J0_reject"], 8.0, msg=str(kwargs))
            self.assertEqual(metrics["reject_rate"], 1.0, msg=str(kwargs))
            self.assertEqual(metrics["unserved_rate"], 0.0, msg=str(kwargs))

    def test_task_records_measure_time_from_the_real_arrival(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16, arrival_gap=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        done = False
        while not done:
            decision = env.decision()
            action = 0 if decision.schedule_mask[0] else int(
                np.flatnonzero(decision.schedule_mask)[0])
            _, _, done, metrics = env.step(action, 0)
        for record, arrival in zip(env.task_records(), env.arrival_step * cfg.delta):
            if (env.rejected[record["task"]] or record["overflow"] or record["unserved"]):
                continue
            expected = max(env.completion[record["task"]] - arrival, 0.0)
            self.assertAlmostEqual(record["finish_time_true"], expected)
        self.assertAlmostEqual(metrics["ontime_rate_all"],
                               np.mean([r["ontime"] for r in env.task_records()]))

    def test_arrival_config_is_validated_and_sets_trace_window_size(self):
        with self.assertRaises(ValueError):
            Config(arrival_gap=0)
        with self.assertRaises(ValueError):
            Config(burst_size=0)
        with self.assertRaises(ValueError):
            Config(horizon=2, arrival_gap=3)
        cfg = Config(nodes=5, horizon=8, belief_samples=8, workload="alibaba-trace",
                     arrival_gap=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        self.assertEqual(len(env.tasks), 4)

    def test_true_completion_is_not_truncated_at_horizon(self):
        env = small_env()
        done = False
        while not done:
            decision = env.decision()
            schedule = 0 if decision.schedule_mask[0] else int(
                np.flatnonzero(decision.schedule_mask)[0])
            _, _, done, metrics = env.step(schedule, 0)
        horizon_time = env.cfg.horizon * env.cfg.delta
        records = env.task_records()
        for record in records:
            # The truncated time never exceeds the true time.
            self.assertLessEqual(record["finish_time"], record["finish_time_true"] + 1e-9)
            self.assertLessEqual(record["violation"], record["violation_true"] + 1e-9)
        arrivals = np.arange(env.cfg.horizon) * env.cfg.delta
        late_true = [r for r, a in zip(records, arrivals)
                     if not r["rejected"] and env.completion[r["task"]] > horizon_time]
        for record in late_true:
            self.assertGreater(record["finish_time_true"], record["finish_time"] - 1e-9)
        self.assertAlmostEqual(metrics["ontime_rate_all"],
                               np.mean([r["ontime"] for r in records]))
        self.assertGreaterEqual(metrics["V_ep_true"], metrics["V_ep"] - 1e-9)

    def test_infeasible_dispatch_counts_as_overflow(self):
        env = small_env()
        env.completion[:] = np.nan
        env.completion[0] = np.inf
        env.completion[1] = 10.0
        env.unserved[:] = False
        env.unserved[2:] = True
        arrivals = np.arange(env.cfg.horizon) * env.cfg.delta
        deadlines = np.array([task.deadline for task in env.tasks])
        outcome = env._true_outcomes(arrivals, deadlines, np.ones(env.cfg.horizon))
        self.assertTrue(outcome["overflow"][0])
        self.assertTrue(outcome["late"][0])
        self.assertFalse(outcome["overflow"][1])
        self.assertTrue(outcome["late"][2:].all())
        self.assertTrue(np.isfinite(outcome["violation"]).all())

    def test_probe_randomness_cannot_change_hidden_load_trace(self):
        env_a, env_b = small_env(11), small_env(11)
        env_a._issue_probe(1)
        for _ in range(4):
            env_a.t += 1
            env_b.t += 1
            env_a._update_hidden()
            env_b._update_hidden()
            np.testing.assert_allclose(env_a.load, env_b.load)

    def test_alibaba_calibrated_workload_is_deterministic_and_distinct(self):
        base = Config(nodes=5, horizon=8, belief_samples=16)
        frozen = fit_research_1_interface(samples=100)
        trace_a = ActiveProbeEnv(replace(base, workload="alibaba-trace"), frozen, seed=17)
        trace_b = ActiveProbeEnv(replace(base, workload="alibaba-trace"), frozen, seed=17)
        synthetic = ActiveProbeEnv(base, frozen, seed=17)
        trace_deadlines = np.array([task.deadline for task in trace_a.tasks])
        np.testing.assert_allclose(trace_deadlines,
                                   [task.deadline for task in trace_b.tasks])
        self.assertFalse(np.allclose(trace_deadlines,
                                     [task.deadline for task in synthetic.tasks]))

    def test_trace_blocks_are_disjoint_and_window_starts_do_not_overlap(self):
        from research_2_active_probe.model import trace_blocks, trace_row_count
        horizon = 8
        blocks = trace_blocks(horizon)
        self.assertEqual(blocks["train"][1], blocks["validation"][0])
        self.assertEqual(blocks["validation"][1], blocks["test"][0])
        for left, right in (("train", "validation"), ("validation", "test")):
            self.assertLessEqual(blocks[left][1], blocks[right][0])
        self.assertEqual(blocks["test"][1], trace_row_count())
        configs = [replace(Config(nodes=5, horizon=horizon, belief_samples=8,
                                  workload="alibaba-trace",
                                  trace_block_start=start, trace_block_end=end,
                                  trace_window_stride=horizon),
                          trace_block_name=name)
                   for name, (start, end) in blocks.items()]
        starts = []
        for cfg in configs:
            env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=0)
            starts.append((cfg.trace_block_name, env.tasks[0].deadline))
        self.assertEqual(len(starts), 3)

    def test_learned_probe_head_is_used_when_force_voi_is_false(self):
        from research_2_active_probe.ppo import LearnedPolicy
        cfg = Config(nodes=5, horizon=4, probe_budget=2, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(cfg, frozen, recurrent=True, seed=46)
        policy = LearnedPolicy(trainer.model, device="cpu", force_voi=False)
        decision = small_env(46).decision()
        schedule, probe = policy.act(decision)
        self.assertIn(schedule, np.flatnonzero(decision.schedule_mask))
        self.assertIn(probe, np.flatnonzero(decision.probe_mask))

    def test_matched_probe_quota_is_enforced_for_all_selectors(self):
        from research_2_active_probe.run_publication_experiment import run_detailed
        from research_2_active_probe.ppo import LearnedPolicy
        cfg = Config(nodes=5, horizon=16, probe_budget=8, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(cfg, frozen, recurrent=True, seed=47)
        for selector in ("random", "voi", "learned"):
            metrics, _ = run_detailed(
                LearnedPolicy(trainer.model), cfg, frozen, 47,
                probe_quota=4, probe_selector=selector
            )
            self.assertEqual(metrics["probes"], 4)

    def test_exact_probe_quota_masks_no_probe_during_training(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=4, probe_quota=4,
                     exact_probe_quota=True, belief_samples=8)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=48)
        for _ in range(4):
            decision = env.decision()
            self.assertFalse(bool(decision.probe_mask[0]))
            action = int(np.flatnonzero(decision.probe_mask)[0])
            schedule = int(np.flatnonzero(decision.schedule_mask)[0])
            decision, _, done, _ = env.step(schedule, action)
            if done:
                break
        self.assertEqual(env.probe_count, 4)
        if not done:
            self.assertTrue(bool(env.decision().probe_mask[0]))

    def test_same_seed_recreates_identical_gru_initialization(self):
        cfg = Config(nodes=5, horizon=4, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        left = PPOTrainer(cfg, frozen, recurrent=True, seed=83)
        right = PPOTrainer(cfg, frozen, recurrent=True, seed=83)
        for expected, actual in zip(left.model.parameters(), right.model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_voi_scores_align_with_probe_action_mask(self):
        env = small_env()
        decision = env.decision()
        eligible = np.flatnonzero(decision.probe_mask[1:])
        if eligible.size:
            self.assertTrue(np.all(decision.probe_scores[eligible] > 0.0))

    def test_vector_environment_matches_independent_lanes(self):
        cfg = Config(nodes=5, horizon=6, probe_budget=2, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        seeds = [31, 32, 33]
        vector = SyncVectorActiveProbeEnv(cfg, frozen, seeds)
        singles = [ActiveProbeEnv(cfg, frozen, seed) for seed in seeds]
        single_decisions = [env.reset(seed) for env, seed in zip(singles, seeds)]

        for _ in range(cfg.horizon):
            for got, expected in zip(vector.decisions, single_decisions):
                np.testing.assert_allclose(got.observation, expected.observation)
                np.testing.assert_array_equal(got.schedule_mask, expected.schedule_mask)
                np.testing.assert_array_equal(got.probe_mask, expected.probe_mask)
                np.testing.assert_array_equal(got.ranking, expected.ranking)
            schedule = np.array([np.flatnonzero(d.schedule_mask)[0]
                                 for d in vector.decisions])
            probe = np.zeros(len(seeds), dtype=int)
            next_vector, vector_cost, vector_done, vector_info = vector.step(schedule, probe)
            single_results = [env.step(int(sa), 0, current_decision=decision)
                              for env, sa, decision in zip(singles, schedule, single_decisions)]
            single_decisions = [result[0] for result in single_results]
            np.testing.assert_allclose(vector_cost, [result[1] for result in single_results])
            np.testing.assert_array_equal(vector_done, [result[2] for result in single_results])
            if vector_done.all():
                for got, expected in zip(vector_info, [result[3] for result in single_results]):
                    self.assertEqual(got.keys(), expected.keys())
                    for key in got:
                        self.assertAlmostEqual(got[key], expected[key], places=6)
                break
            vector.decisions = next_vector

    def test_batched_rollout_and_sequence_minibatches(self):
        cfg = Config(nodes=5, horizon=6, probe_budget=2, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(cfg, frozen, recurrent=True, seed=9)
        rollouts = trainer.collect_rollouts([41, 42, 43, 44])
        self.assertEqual(len(rollouts), 4)
        self.assertEqual(rollouts[0].observations.shape,
                         (cfg.horizon, 5 * 14 + 19))
        before = trainer.optimizer_steps
        result = trainer.update(rollouts, epochs=2, minibatch_episodes=2)
        self.assertEqual(trainer.optimizer_steps - before, 4)
        self.assertEqual(result["optimizer_steps_update"], 4)

    def test_total_environment_steps_control_training_budget(self):
        cfg = Config(nodes=5, horizon=4, probe_budget=1, belief_samples=8)
        trainer = PPOTrainer(cfg, fit_research_1_interface(samples=100),
                             recurrent=False, seed=10, risk_constraint=False)
        history = trainer.train(total_env_steps=32, episodes_per_update=4,
                                epochs=1, minibatch_episodes=2, verbose=False)
        self.assertEqual(len(history), 2)
        self.assertEqual(trainer.total_env_steps, 32)
        self.assertEqual(trainer.total_episodes, 8)
        self.assertEqual(trainer.optimizer_steps, 4)
        for field in ("approx_kl", "clip_fraction", "schedule_entropy",
                      "probe_entropy", "cost_value_loss", "risk_value_loss",
                      "cost_explained_variance", "risk_explained_variance",
                      "grad_norm", "env_steps_per_second"):
            self.assertIn(field, history[-1])

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        cfg = Config(nodes=5, horizon=4, probe_budget=1, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        original = PPOTrainer(cfg, frozen, recurrent=True, seed=12)
        original.train(total_env_steps=32, episodes_per_update=4,
                       epochs=1, minibatch_episodes=2, verbose=False,
                       restore_best=False)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "resume.pt"
            original.save(checkpoint)
            original.train(total_env_steps=64, episodes_per_update=4,
                           epochs=1, minibatch_episodes=2, verbose=False,
                           restore_best=False)

            resumed = PPOTrainer(cfg, frozen, recurrent=True, seed=12)
            resumed.restore(checkpoint)
            resumed.train(total_env_steps=64, episodes_per_update=4,
                          epochs=1, minibatch_episodes=2, verbose=False,
                          restore_best=False)
        self.assertEqual(resumed.total_env_steps, original.total_env_steps)
        self.assertEqual(resumed.total_episodes, original.total_episodes)
        self.assertEqual(resumed.optimizer_steps, original.optimizer_steps)
        self.assertEqual(resumed.update_count, original.update_count)
        for expected, actual in zip(original.model.parameters(), resumed.model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_vectorized_true_time_matches_scalar_formula(self):
        env = small_env(23)
        raw = env._current_raw()
        for task in env.tasks:
            expected = np.array([true_time(node, task) for node in raw])
            actual = true_time_batch(raw, task)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_vectorized_candidate_filter_matches_per_node_calculation(self):
        env = small_env(29)
        task = env.tasks[0]
        threshold = 1.0 - env.cfg.chance_epsilon
        expected = []
        for node in range(env.cfg.nodes):
            hard_probability = env._hard_probability(node, task)
            deadline_probability = np.mean(
                env._estimated_finish_samples(node, task) <= task.deadline
            )
            if min(hard_probability, deadline_probability) >= threshold:
                expected.append(node)
        np.testing.assert_array_equal(env._candidate_nodes(task), expected)

    def test_quantile_risk_head_is_sorted_and_has_diagnostic_loss(self):
        cfg = Config(nodes=5, horizon=6, probe_budget=2, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(cfg, frozen, recurrent=True, seed=44,
                             n_risk_quantiles=8)
        rollout = trainer.collect_rollouts([51, 52, 53, 54])
        observations = torch.as_tensor(np.stack([r.observations for r in rollout]),
                                       dtype=torch.float32)
        with torch.no_grad():
            *_, quantiles, _ = trainer.model(observations)
        self.assertEqual(quantiles.shape[-1], 8)
        self.assertTrue(torch.all(quantiles[..., 1:] >= quantiles[..., :-1]))
        result = trainer.update(rollout, epochs=1, minibatch_episodes=2)
        self.assertTrue(np.isfinite(result["risk_quantile_loss"]))
        self.assertTrue(np.isfinite(result["risk_replay_loss"]))
        self.assertGreaterEqual(result["risk_replay_size"], 1)

    def test_scalar_risk_mode_has_one_value_and_no_replay(self):
        cfg = Config(nodes=5, horizon=4, probe_budget=1, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(
            cfg, frozen, recurrent=True, seed=45, n_risk_quantiles=1,
            risk_quantile_weight=0.0, risk_replay_capacity=0,
            risk_replay_episodes=0, risk_replay_weight=0.0,
        )
        rollouts = trainer.collect_rollouts([55, 56, 57, 58])
        result = trainer.update(rollouts, epochs=1, minibatch_episodes=2)
        self.assertEqual(result["risk_replay_size"], 0)
        self.assertEqual(result["risk_replay_loss"], 0.0)

    def test_validator_requires_cvar_and_service_constraints(self):
        from research_2_active_probe.run_publication_experiment import make_validator
        cfg = Config(nodes=5, horizon=4, belief_samples=8, cvar_limit=1.0)
        frozen = fit_research_1_interface(samples=100)
        validator = make_validator(cfg, frozen, [61, 62], "cpu", True,
                                   max_reject_rate=0.0)
        result = validator(PPOTrainer(cfg, frozen, recurrent=True, seed=71).model)
        self.assertIn("reject_gap", result)
        self.assertIn("risk_gap", result)
        self.assertEqual(result["feasible"],
                         result["risk_gap"] == 0.0 and result["reject_gap"] == 0.0)

    def test_empirical_cvar_keeps_upper_tail_when_var_is_tied(self):
        from research_2_active_probe.run_baseline_experiment import upper_cvar
        var, cvar = upper_cvar([0.0] * 8 + [10.0, 20.0], 0.8)
        self.assertEqual(var, 0.0)
        self.assertAlmostEqual(cvar, 15.0)

    def test_ru_tail_cost_matches_fractional_empirical_cvar(self):
        from research_2_active_probe.risk import cvar_cost, upper_cvar
        for values in ([0.] * 8 + [10., 20.], [1., 2., 7., 12.], [0., 0., 0.]):
            for alpha in (.8, .9):
                eta, risk = upper_cvar(values, alpha)
                self.assertAlmostEqual(float(np.mean(cvar_cost(values, eta, alpha))), risk)
        self.assertEqual(upper_cvar([1., 100.], .9)[1], 100.)

    def test_dual_update_uses_cvar_and_unclipped_ru_targets(self):
        cfg = Config(nodes=5, horizon=4, belief_samples=8, cvar_limit=5.)
        trainer = PPOTrainer(cfg, fit_research_1_interface(samples=100), True,
                             seed=67, risk_warmup=0, lambda_lr=.1,
                             risk_scale=10., risk_target_cap=1.)
        template = trainer.rollout(67)
        rollouts = [replace(template, risk=risk) for risk in [0.] * 8 + [10., 20.]]
        result = trainer.update(rollouts, epochs=1, minibatch_episodes=10)
        self.assertAlmostEqual(result["cvar_batch"], 15.)
        self.assertAlmostEqual(result["risk_ru_target_mean"], 15.)
        self.assertAlmostEqual(result["lambda_R"], .1)
        self.assertEqual(result["tail_count"], 2)
        self.assertEqual(result["dual_update_eligible"], 1)

    def test_risk_baseline_pair_initialization_and_predual_update_match(self):
        cfg = Config(nodes=5, horizon=4, belief_samples=8, cvar_limit=1.)
        frozen = fit_research_1_interface(samples=100)
        baseline = PPOTrainer(cfg, frozen, True, seed=97, risk_constraint=False)
        constrained = PPOTrainer(replace(cfg, cvar_limit=8.), frozen, True, seed=97)
        for left, right in zip(baseline.model.parameters(), constrained.model.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertEqual(baseline.risk_target_cap, constrained.risk_target_cap)
        rollouts = baseline.collect_rollouts([101, 102])
        torch.manual_seed(123)
        baseline.update(rollouts, epochs=1, minibatch_episodes=2)
        torch.manual_seed(123)
        constrained.update(rollouts, epochs=1, minibatch_episodes=2)
        for left, right in zip(baseline.model.parameters(), constrained.model.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_restore_rejects_changed_risk_protocol(self):
        cfg = Config(nodes=5, horizon=4, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(cfg, frozen, True, seed=17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            trainer.save(path)
            changed = PPOTrainer(cfg, frozen, True, seed=17, lambda_lr=.02)
            with self.assertRaisesRegex(ValueError, "lambda_lr"):
                changed.restore(path)
            changed = PPOTrainer(replace(cfg, cvar_limit=.1), frozen, True, seed=17)
            with self.assertRaisesRegex(ValueError, "cvar_limit"):
                changed.restore(path)

    def test_probe_then_place_defers_for_a_probe_and_stops_waiting_in_time(self):
        from research_2_active_probe.run_node_headroom import ProbeThenPlace
        frozen = fit_research_1_interface(samples=100)
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     chance_epsilon=0.5, arrival_gap=2)
        found = None
        for seed in range(40):
            env = ActiveProbeEnv(cfg, frozen, seed=seed)
            policy = ProbeThenPlace(targets=1, slack_steps=-1e9)
            policy.env = env
            decision = env.decision()
            action, probe = policy.act(decision)
            if action == cfg.nodes + 1 and probe > 0:
                found = (env, policy, decision, action, probe)
                break
        self.assertIsNotNone(found, "no seed produced a probe-then-defer decision")
        env, policy, decision, action, probe = found
        self.assertIn(probe - 1, decision.ranking.tolist())
        head = env.queue[0]
        for _ in range(policy.max_wait + 1):
            decision, _, _, _ = env.step(action, probe, force_probe=True,
                                         current_decision=decision)
            if env.queue[:1] != [head]:
                break
            action, probe = policy.act(decision)
            if action != cfg.nodes + 1:
                break
            self.assertLessEqual(env.t - policy.since, policy.max_wait)
        # Either the task was placed or a new arrival stopped the waiting.
        self.assertLessEqual(env.t - policy.since, policy.max_wait + 1)

    def test_probe_then_place_does_not_defer_behind_a_backlog(self):
        from research_2_active_probe.run_node_headroom import ProbeThenPlace
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     chance_epsilon=0.5, burst_size=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        self.assertEqual(len(env.queue), 2)
        policy = ProbeThenPlace(targets=2, ahead=True, slack_steps=-1e9)
        policy.env = env
        action, probe = policy.act(env.decision())
        self.assertNotEqual(action, cfg.nodes + 1)
        self.assertEqual(probe, 0)

    def test_probe_ahead_only_probes_on_idle_steps(self):
        from research_2_active_probe.run_node_headroom import ProbeThenPlace
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16, arrival_gap=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        policy = ProbeThenPlace(targets=0, ahead=True)
        policy.env = env
        decision = env.decision()
        self.assertEqual(policy.act(decision)[1], 0)  # a task is waiting
        decision, _, _, _ = env.step(cfg.nodes, 0, current_decision=decision)
        self.assertEqual(env.queue, [])
        action, probe = policy.act(decision)
        self.assertEqual(action, cfg.nodes + 1)
        self.assertGreater(probe, 0)

    def test_true_fastest_override_picks_the_hindsight_best_candidate(self):
        from research_2_active_probe.run_node_headroom import NodeOverride
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     chance_epsilon=0.5)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)

        class First:
            def reset(self):
                pass

            def act(self, decision):
                return 0, 0

        policy = NodeOverride(First(), "true-fastest")
        policy.env = env
        decision = env.decision()
        self.assertGreater(len(decision.ranking), 1)
        action, _ = policy.act(decision)
        task = env.tasks[env.queue[0]]
        finish = true_time_batch(env._current_raw(), task)[decision.ranking]
        self.assertEqual(action, int(np.argmin(finish)))

    def test_headroom_episode_counts_are_consistent(self):
        from research_2_active_probe.run_node_headroom import ProbeThenPlace, run_episode
        frozen = fit_research_1_interface(samples=100)
        cfg = Config(nodes=5, horizon=12, probe_budget=3, belief_samples=16,
                     chance_epsilon=0.5, arrival_gap=2)
        result = run_episode(ProbeThenPlace(1, ahead=True), cfg, frozen, 5, force_probe=True)
        self.assertLessEqual(result["queued_placements"], result["placements"])
        self.assertLessEqual(result["probes"], cfg.probe_budget)
        self.assertLessEqual(result["placements"], cfg.task_count)

    def test_free_probe_targets_open_every_node_without_a_probe_in_flight(self):
        frozen = fit_research_1_interface(samples=100)
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16)
        restricted = ActiveProbeEnv(cfg, frozen, seed=3)
        restricted.step(cfg.nodes + 1, 0)
        mask = restricted.decision().probe_mask
        free = ActiveProbeEnv(replace(cfg, free_probe_targets=True), frozen, seed=3)
        free.step(cfg.nodes + 1, 0)
        free_mask = free.decision().probe_mask
        self.assertTrue(free_mask.all())
        self.assertTrue(np.all(free_mask >= mask))
        free.pending.append(PendingProbe(node=2, due=free.t + 2, success=True, issued=free.t))
        blocked = free.decision().probe_mask
        self.assertFalse(blocked[3])
        free.budget = 0
        self.assertFalse(free.decision().probe_mask[1:].any())

    def test_decision_slots_hold_time_until_the_last_slot(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     arrival_rate=2, decisions_per_step=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        self.assertEqual(len(env.tasks), 16)
        np.testing.assert_array_equal(env.arrival_step, np.repeat(np.arange(8), 2))
        self.assertEqual(env.queue, [0, 1])
        decision, _, _, _ = env.step(cfg.nodes + 1, 0)  # defer in the first slot
        self.assertEqual(env.t, 0)
        self.assertEqual(env.queue, [0, 1])
        self.assertEqual(env.cost_parts["wait"], 0.0)
        np.testing.assert_array_equal(np.flatnonzero(decision.probe_mask), [0])
        env.step(cfg.nodes + 1, 0)  # last slot ends the time step
        self.assertEqual(env.t, 1)
        self.assertAlmostEqual(env.cost_parts["wait"], 2 / 16)
        self.assertEqual(env.queue, [0, 1, 2, 3])

    def test_probes_are_issued_only_in_the_first_slot(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     arrival_rate=2, decisions_per_step=2)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        env.step(cfg.nodes, 1, force_probe=True)
        self.assertEqual(env.probe_count, 1)
        env.step(cfg.nodes, 2, force_probe=True)
        self.assertEqual(env.probe_count, 1)
        env.step(cfg.nodes, 0, random_probe=True)  # next time step, first slot
        self.assertEqual(env.probe_count, 2)

    def test_episode_has_a_fixed_number_of_decision_slots(self):
        cfg = Config(nodes=5, horizon=6, probe_budget=3, belief_samples=16,
                     arrival_gap=2, arrival_rate=3, decisions_per_step=3)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        calls, done = 0, False
        while not done:
            decision = env.decision()
            self.assertEqual(decision.observation.size, env.observation_size)
            action = cfg.nodes if env.queue else cfg.nodes + 1
            _, _, done, metrics = env.step(action, 0)
            calls += 1
        self.assertEqual(calls, cfg.horizon * cfg.decisions_per_step)
        self.assertAlmostEqual(metrics["J0_reject"], 8.0)

    def test_slot_feature_precedes_the_rank_slots(self):
        cfg = Config(nodes=5, horizon=8, probe_budget=3, belief_samples=16,
                     arrival_rate=2, decisions_per_step=2, local_mode="queued-observed",
                     node_finish_features=True, ranked_observation=True,
                     pointer_schedule_head=True)
        env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=3)
        base = replace(cfg, decisions_per_step=1)
        self.assertEqual(env.observation_size,
                         ActiveProbeEnv(base, env.frozen, seed=3).observation_size + 1)
        width = env._rank_slot_width()
        first = env.decision().observation
        env.step(cfg.nodes + 1, 0)
        second = env.decision().observation
        block = cfg.nodes * width
        before = env.observation_size - block - 1
        self.assertEqual(first[before], 0.0)
        self.assertEqual(second[before], 1.0)

    def test_trace_file_selects_the_replayed_rows(self):
        import csv
        from research_2_active_probe.model import trace_blocks
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["duration", "cpu", "memory",
                                                            "instances_num"])
                writer.writeheader()
                for i in range(100):
                    writer.writerow({"duration": 10 + i, "cpu": 1.0, "memory": 0.01,
                                     "instances_num": 1})
            blocks = trace_blocks(8, str(path))
            self.assertEqual(blocks["train"], (0, 60))
            self.assertEqual(blocks["test"], (80, 100))
            cfg = Config(nodes=4, horizon=8, belief_samples=8, workload="alibaba-trace",
                         trace_file=str(path), trace_block_start=80, trace_block_end=100)
            env = ActiveProbeEnv(cfg, fit_research_1_interface(samples=100), seed=0)
            durations = [10 + i for i in range(80, 100)]
            for task in env.tasks:
                self.assertTrue(any(task.deadline >= 2.0 * d - 1e-9 for d in durations))
            self.assertEqual(len(env.tasks), 8)

    def test_azure_conversion_filters_groups_and_matches_scale(self):
        import csv
        import sqlite3
        from research_2_active_probe.prepare_azure_trace import convert, load_jobs
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "trace.sqlite"
            con = sqlite3.connect(db)
            con.executescript(
                "create table vm(vmId integer, tenantId integer, vmTypeId integer, "
                "priority integer, starttime real, endtime real);"
                "create table vmType(id integer, vmTypeId integer, machineId integer, "
                "core real, memory real, hdd real, ssd real, nic real);")
            con.executemany("insert into vmType values (?,?,?,?,?,?,?,?)",
                            [(1, 0, 0, 0.05, 0.02, 0, 0, 0), (2, 1, 0, 0.25, 0.1, 0, 0, 0)])
            vms = []
            for i in range(200):  # one tenant per minute so that groups are singletons
                vms.append((i, i, i % 2, 0, i / 1440.0, i / 1440.0 + 0.01))
            vms.append((900, 5, 0, 0, -1.0, 0.5))            # started before collection
            vms.append((901, 6, 0, 0, 0.5, None))            # no recorded end
            vms.append((902, 7, 0, 0, 0.9, 0.9 + 0.01))      # two VMs of one tenant, same minute
            vms.append((903, 7, 0, 0, 0.9, 0.9 + 0.03))
            con.executemany("insert into vm values (?,?,?,?,?,?)", vms)
            con.commit()
            con.close()
            reference = {"duration": (12.5, 1.0, 3600.0), "cpu": (0.5, 0.4, 3.0),
                         "memory": (0.005, 0.0027, 0.07), "rows": 50}
            output = Path(directory) / "jobs.csv"
            summary = convert(db, output, reference)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), summary["rows"])
            self.assertLessEqual(len(rows), 50)
            starts = [float(r["submit_time"]) for r in rows]
            self.assertEqual(starts, sorted(starts))
            for row in rows:
                self.assertTrue(1.0 <= float(row["duration"]) <= 3600.0)
                self.assertTrue(0.4 <= float(row["cpu"]) <= 3.0)
                self.assertTrue(0.0027 <= float(row["memory"]) <= 0.07)
            jobs = load_jobs(db)
            self.assertEqual(len(jobs), 201)  # 200 singletons plus one two-VM job
            pair = [j for j in jobs if j[5] == 2]
            self.assertEqual(len(pair), 1)
            self.assertAlmostEqual(pair[0][2], 0.02 * 86400.0)  # mean of 0.01 and 0.03 days

    def test_restore_accepts_checkpoint_written_before_arrival_fields(self):
        cfg = Config(nodes=5, horizon=4, belief_samples=8)
        frozen = fit_research_1_interface(samples=100)
        trainer = PPOTrainer(cfg, frozen, True, seed=17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            trainer.save(path)
            checkpoint = torch.load(path, weights_only=False)
            for key in ("arrival_gap", "burst_size"):
                del checkpoint["config"][key]
            torch.save(checkpoint, path)
            PPOTrainer(cfg, frozen, True, seed=17).restore(path)
            with self.assertRaisesRegex(ValueError, "arrival_gap"):
                PPOTrainer(replace(cfg, arrival_gap=2), frozen, True, seed=17).restore(path)

    def test_frontier_cvar_interval_preserves_pairing(self):
        from research_2_active_probe.run_publication_experiment import frontier_cvar_intervals
        rows = []
        for seed in [1, 2]:
            for block in range(5):
                for method, shift in [("GRU-PPO", 2.), ("GRU-CVaR", 1.)]:
                    rows.append({"risk_reduction": .8, "model_seed": seed,
                                 "workload_seed": block, "method": method,
                                 "V_ep": seed + block + shift})
        result = frontier_cvar_intervals(rows, .8, draws=30)[0]
        self.assertAlmostEqual(result["delta_constrained_minus_baseline"], -1.)
        self.assertAlmostEqual(result["ci_low"], -1.)
        self.assertAlmostEqual(result["ci_high"], -1.)

    def test_published_feasibility_includes_rejection_cap(self):
        from research_2_active_probe.run_publication_experiment import constraint_summary
        rows = [{"method": "Proposed", "model_seed": 101, "V_ep": 0.,
                 "reject_rate": 1., "censor_rate": 0.} for _ in range(10)]
        result = constraint_summary(rows, .8, 1., max_reject_rate=.2)[0]
        self.assertEqual(result["risk_feasible"], 1)
        self.assertEqual(result["service_feasible"], 0)
        self.assertEqual(result["feasible"], 0)


if __name__ == "__main__":
    unittest.main()
