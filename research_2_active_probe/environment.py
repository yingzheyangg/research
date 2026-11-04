from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Config, FrozenResearch1, IDX, demand_anchor, generate_episode, hard_requirements, true_time
from .risk import upper_cvar


# Components of the per-step training cost J0, accumulated separately so that
# probe charges can be reported apart from service cost.
COST_PARTS = ("wait", "probe", "violation", "reject", "defer", "unserved")
# Dispatched tasks have a known true completion time.  Completions beyond this
# multiple of the decision horizon (including infeasible executions) and tasks
# never dispatched are treated as never completed and capped here.
DRAIN_FACTOR = 4.0
# Normalized violation assigned to a rejected task in the all-arrival tail
# metric; 1.0 equals finishing at twice the deadline.
REJECT_VIOLATION = 1.0
LOCAL_MODES = ("legacy", "queued-observed", "queued-belief")


@dataclass
class PendingProbe:
    node: int
    due: int
    success: bool
    issued: int


@dataclass
class Decision:
    observation: np.ndarray
    schedule_mask: np.ndarray
    probe_mask: np.ndarray
    ranking: np.ndarray
    probe_scores: np.ndarray


def true_time_batch(raw, task, eps=1e-12):
    """Vectorized equivalent of Research 1's scalar physical time model."""
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 9:
        raise ValueError("raw node states must have shape (samples, 9)")
    feasible = ((raw[:, IDX["m_av"]] >= task.mem_req)
                & (raw[:, IDX["d_av"]] >= task.disk_req))
    t_device = np.zeros(raw.shape[0], dtype=float)
    for work, name in ((task.work_cpu, "c_cpu"),
                       (task.work_gpu, "c_gpu"),
                       (task.work_npu, "c_npu")):
        if work > 0.0:
            feasible &= raw[:, IDX[name]] > 0.0
            t_device += work / (raw[:, IDX[name]] + eps)
    t_memory = task.mem_traffic / (raw[:, IDX["q_mem"]] + eps)
    t_compute = np.maximum(t_device, t_memory) + 0.3 * np.minimum(t_device, t_memory)
    throughput = np.minimum(raw[:, IDX["b_av"]], raw[:, IDX["q_net"]])
    t_transfer = (task.bits_in + task.bits_out) / (throughput + eps)
    t_io = task.io_mb / (raw[:, IDX["q_io"]] + eps)
    finish = t_transfer + np.maximum(t_compute, t_io) + 0.2 * np.minimum(t_compute, t_io)
    return np.where(feasible, finish, np.inf)


class ActiveProbeEnv:
    """Finite-horizon POMDP. Hidden truth is kept behind the Decision interface."""

    def __init__(self, cfg: Config, frozen: FrozenResearch1, seed: int = 0,
                 chance: bool = True, asymmetric: bool = True,
                 confidence_mode: str = "true", oracle: bool = False,
                 admission_mode: str | None = None, point_margin: float = 1.0,
                 reveal_state: bool = False, reveal_queue: bool = False):
        self.cfg = cfg
        self.frozen = frozen
        self.seed = seed
        if admission_mode is None:
            admission_mode = "chance" if chance else "none"
        if admission_mode not in {"chance", "point", "none"}:
            raise ValueError("admission_mode must be chance, point, or none")
        if not np.isfinite(point_margin) or point_margin < 1.0:
            raise ValueError("point_margin must be finite and at least 1")
        if cfg.local_mode not in LOCAL_MODES:
            raise ValueError(f"local_mode must be one of {LOCAL_MODES}")
        self.admission_mode = admission_mode
        # Point-estimate safety factor: admit only if margin * predicted
        # completion meets the deadline.  1.0 is the plain point estimate.
        self.point_margin = float(point_margin)
        self.chance = admission_mode != "none"
        self.asymmetric = asymmetric
        self.confidence_mode = confidence_mode
        self.oracle = oracle
        # Information-ceiling diagnostics.  reveal_state replaces the belief by
        # the current hidden node state before every decision (a perfect probe
        # of all nodes); reveal_queue replaces the planned queue by the true
        # one, which probes cannot observe.  The decision rule is unchanged.
        self.reveal_state = reveal_state
        self.reveal_queue = reveal_queue
        self.reset(seed)

    def reset(self, seed: int | None = None) -> Decision:
        if seed is not None:
            self.seed = seed
        self.hidden_rng = np.random.default_rng(self.seed + 101)
        self.observation_rng = np.random.default_rng(self.seed + 202)
        self.probe_rng = np.random.default_rng(self.seed + 303)
        self.base_raw, self.meta, self.tasks = generate_episode(self.seed, self.cfg)
        burst, gap = self.cfg.burst_size, self.cfg.arrival_gap
        slot = np.arange(len(self.tasks)) // self.cfg.arrival_rate
        self.arrival_step = (slot // burst) * burst * gap
        self._slot = 0  # decision slot within the current time step
        self.base_z = self.frozen.normalize(self.base_raw)
        self.t = 0
        self.load = np.clip(
            self.hidden_rng.uniform(self.cfg.load_level - 0.22,
                                    self.cfg.load_level + 0.20,
                                    self.cfg.nodes),
            0.02,
            0.90,
        )
        self.visible = self.hidden_rng.random(self.cfg.nodes) < self.cfg.visibility
        self.belief_mean = np.full_like(self.base_z, 0.5)
        self.belief_var = np.full_like(self.base_z, 0.18 ** 2)
        self.age = np.full(self.cfg.nodes, self.cfg.max_age, dtype=float)
        self.never_seen = np.ones(self.cfg.nodes, dtype=bool)
        self.pending: list[PendingProbe] = []
        self.budget = self.cfg.probe_budget
        self.busy_until = np.zeros(self.cfg.nodes)
        self.planned_busy_until = np.zeros(self.cfg.nodes)
        # Single local server; the host observes its own queue exactly.
        self.local_busy_until = 0.0
        self.local_admitted = self.local_late = 0
        self.queue: list[int] = []
        self.completion = np.full(len(self.tasks), np.nan)
        self.rejected = np.zeros(len(self.tasks), dtype=bool)
        self.probe_count = self.probe_successes = self.probe_failures = 0
        self.probe_delay_sum = 0.0
        self.misadmitted = self.admitted = 0
        self.invalid_observations = 0
        self.total_cost = 0.0
        self.cost_parts = dict.fromkeys(COST_PARTS, 0.0)
        self.unserved = np.zeros(len(self.tasks), dtype=bool)
        self._episode_violations = 0
        self._feasibility_cache = None
        self.belief_mae_sum = 0.0
        self.belief_mae_count = 0
        self._update_hidden(initial=True)
        self._observe_base()
        self._reveal()
        return self.decision()

    def _current_raw(self) -> np.ndarray:
        raw = self.base_raw.copy()
        factor = np.clip(1.0 - self.load[:, None], 0.08, 1.0)
        return raw * factor

    def _current_z(self) -> np.ndarray:
        return self.frozen.normalize(self._current_raw())

    def _update_hidden(self, initial: bool = False) -> None:
        if not initial:
            phase = 0.12 * np.sin(2 * np.pi * (self.t / max(self.cfg.horizon, 1)))
            shock = self.hidden_rng.normal(0.0, 0.075, self.cfg.nodes)
            self.load = np.clip(
                self.cfg.load_persistence * self.load
                + (1.0 - self.cfg.load_persistence) * (self.cfg.load_level + phase)
                + shock,
                0.02,
                0.92,
            )
            stay = self.hidden_rng.random(self.cfg.nodes) < self.cfg.mask_persistence
            redraw = self.hidden_rng.random(self.cfg.nodes) < self.cfg.visibility
            self.visible = np.where(stay, self.visible, redraw)

        # Predict the normalized resource belief without consulting hidden truth.
        self.belief_mean = 0.88 * self.belief_mean + 0.12 * (self.base_z * 0.65)
        self.belief_var = np.minimum(self.belief_var + 0.018 ** 2, 0.25)
        self.age = np.minimum(self.age + 1.0, self.cfg.max_age)

    def _kalman_update(self, nodes: np.ndarray, observations: np.ndarray, noise: float) -> None:
        if len(nodes) == 0:
            return
        obs_var = noise ** 2
        prior = self.belief_var[nodes]
        gain = prior / (prior + obs_var)
        self.belief_mean[nodes] += gain * (observations - self.belief_mean[nodes])
        self.belief_mean[nodes] = np.clip(self.belief_mean[nodes], 0.0, 1.0)
        self.belief_var[nodes] = np.maximum((1.0 - gain) * prior, 1e-6)
        self.age[nodes] = 0.0
        self.never_seen[nodes] = False

    def _observe_base(self) -> None:
        nodes = np.flatnonzero(self.visible)
        truth = self._current_z()[nodes]
        all_noise = self.observation_rng.normal(0.0, self.cfg.base_noise, self.base_z.shape)
        obs = truth + all_noise[nodes]
        self._kalman_update(nodes, obs, self.cfg.base_noise)

    def _deliver_probes(self) -> None:
        arriving = [p for p in self.pending if p.due == self.t]
        self.pending = [p for p in self.pending if p.due > self.t]
        for p in arriving:
            self.probe_delay_sum += p.due - p.issued
            if not p.success:
                self.probe_failures += 1
                continue
            # Response-time sampling: read X at delivery, not issue time.
            truth = self._current_z()[p.node]
            obs = truth + self.probe_rng.normal(0.0, self.cfg.probe_noise, truth.shape)
            self._kalman_update(np.array([p.node]), obs[None, :], self.cfg.probe_noise)
            self.probe_successes += 1

    def _local_finish(self, task, truth: bool = False) -> float:
        """Duration from now to local completion as seen by the admission check.

        ``truth`` forces the true local state; queued-observed always uses it.
        """
        now = self.t * self.cfg.delta
        if self.cfg.local_mode == "legacy" and not truth:
            samples = self._estimated_finish_samples(0, task)
            finite = samples[np.isfinite(samples)]
            return self.cfg.local_slowdown * float(np.median(finite)) if finite.size else np.inf
        if self.cfg.local_mode == "legacy":
            # Counterfactual true finish under the legacy formula.
            wait = max(self.busy_until[0] - now, 0.0)
            return self.cfg.local_slowdown * (wait + true_time(self._current_raw()[0], task))
        wait = max(self.local_busy_until - now, 0.0)
        if truth or self.cfg.local_mode == "queued-observed":
            return wait + self.cfg.local_slowdown * true_time(self._current_raw()[0], task)
        samples = self._estimated_finish_samples(0, task)
        queue_end = self.busy_until[0] if self.oracle else self.planned_busy_until[0]
        samples = samples - max(queue_end - now, 0.0)  # drop the remote node-0 queue
        finite = samples[np.isfinite(samples)]
        if not finite.size:
            return np.inf
        return wait + self.cfg.local_slowdown * float(np.median(finite))

    def _reveal(self) -> None:
        self._feasibility_cache = None
        if self.reveal_state:
            self.belief_mean = self._current_z().copy()
            self.belief_var = np.full_like(self.belief_var, self.cfg.probe_noise ** 2)
            self.age[:] = 0.0
            self.never_seen[:] = False
        if self.reveal_queue:
            self.planned_busy_until = self.busy_until.copy()

    def _confidence(self) -> np.ndarray:
        conf = np.exp(-self.age / 6.0) / (1.0 + 20.0 * self.belief_var.mean(axis=1))
        conf[self.never_seen] = 0.0
        if self.confidence_mode == "shuffled":
            return conf[np.random.default_rng(self.seed + 991).permutation(self.cfg.nodes)]
        return conf

    def _task_features(self, task) -> np.ndarray:
        theta = demand_anchor(task, self.frozen.ell, self.frozen.upper,
                              active=self.frozen.active)
        theta = np.nan_to_num(theta, nan=0.0)
        profile = np.zeros(4)
        profile[["cpu_batch", "gpu_train", "npu_infer", "data_etl"].index(task.profile)] = 1.0
        return np.concatenate([
            theta,
            profile,
            np.array([
                min(task.deadline / 6000.0, 2.0),
                min(task.bits_in / 3e11, 2.0),
                min(task.bits_out / 6e10, 2.0),
                min(len(self.queue) / 8.0, 2.0),
                self.budget / max(self.cfg.probe_budget, 1),
                self.t / max(self.cfg.horizon - 1, 1),
            ]),
        ])

    @property
    def observation_size(self) -> int:
        return (self.cfg.nodes * 14 + 19 + (0 if self.cfg.local_mode == "legacy" else 2)
                + (2 * self.cfg.nodes if self.cfg.node_finish_features else 0)
                + (1 if self.cfg.decisions_per_step > 1 else 0)
                + (self.cfg.nodes * self._rank_slot_width() if self.cfg.ranked_observation
                   else 0))

    def _rank_slot_width(self) -> int:
        # candidate flag + match loss + the 14-column node row
        # (+ predicted finish and P(feasible) with node_finish_features)
        return 2 + 14 + (2 if self.cfg.node_finish_features else 0)

    def _observation(self, task, ranking=None, loss=None) -> np.ndarray:
        mean = self._current_z() if self.oracle else self.belief_mean
        var = np.zeros_like(self.belief_var) if self.oracle else self.belief_var
        confidence = np.ones(self.cfg.nodes) if self.oracle else self._confidence()
        pending = np.zeros(self.cfg.nodes)
        for p in self.pending:
            pending[p.node] = min((p.due - self.t) / 3.0, 1.0)
        queue_end = self.busy_until if self.oracle else self.planned_busy_until
        wait_est = np.maximum(queue_end - self.t * self.cfg.delta, 0.0) / 1200.0
        node_rows = np.column_stack([
            mean,
            var.mean(axis=1),
            confidence,
            np.minimum(self.age / self.cfg.max_age, 1.0),
            pending,
            wait_est,
        ])
        obs = np.concatenate([node_rows.ravel(), self._task_features(task)])
        if self.cfg.local_mode != "legacy":
            now = self.t * self.cfg.delta
            local = np.array([
                min(max(self.local_busy_until - now, 0.0) / 1200.0, 2.0),
                min(self._local_finish(task) / max(task.deadline, 1e-9), 2.0),
            ])
            obs = np.concatenate([obs, local])
        if self.cfg.node_finish_features:
            # Belief-predicted completion (median, relative to the deadline)
            # and chance-feasibility probability for every node.
            samples, p_feasible = self._belief_feasibility(task)
            finite = np.where(np.isfinite(samples), samples, np.nan)
            with np.errstate(all="ignore"):
                median = np.nanmedian(finite, axis=1) / max(task.deadline, 1e-9)
            median = np.clip(np.nan_to_num(median, nan=3.0), 0.0, 3.0)
            obs = np.concatenate([obs, median, p_feasible])
        if self.cfg.decisions_per_step > 1:
            # Position within the step's decision slots; the rank slots below
            # must stay the last block of the observation.
            obs = np.concatenate([obs, [self._slot / (self.cfg.decisions_per_step - 1)]])
        if self.cfg.ranked_observation:
            ranking = np.array([], dtype=int) if ranking is None else np.asarray(ranking, int)
            columns = [node_rows]
            if self.cfg.node_finish_features:
                columns += [median[:, None], p_feasible[:, None]]
            per_node = np.column_stack(columns)
            loss = np.zeros(self.cfg.nodes) if loss is None else np.asarray(loss, float)
            slots = np.zeros((self.cfg.nodes, self._rank_slot_width()))
            if ranking.size:
                slots[:ranking.size, 0] = 1.0
                slots[:ranking.size, 1] = np.clip(np.nan_to_num(loss[ranking], nan=3.0,
                                                                posinf=3.0), 0.0, 3.0)
                slots[:ranking.size, 2:] = per_node[ranking]
            obs = np.concatenate([obs, slots.ravel()])
        assert obs.size == self.observation_size
        return obs.astype(np.float32)

    def _estimated_finish_samples(self, node: int, task, scale: float = 1.0) -> np.ndarray:
        n = self.cfg.belief_samples
        if self.oracle:
            z = np.repeat(self._current_z()[node][None, :], n, axis=0)
        else:
            rng = np.random.default_rng(self.seed * 100003 + self.t * 1009 + node * 17 + task.tid)
            z = rng.normal(self.belief_mean[node], np.sqrt(self.belief_var[node]) * scale,
                           (n, 9))
            z = np.clip(z, 0.001, 1.0)
        raw = self.frozen.denormalize(z)
        queue_end = self.busy_until[node] if self.oracle else self.planned_busy_until[node]
        wait = max(queue_end - self.t * self.cfg.delta, 0.0)
        return wait + true_time_batch(raw, task)

    def _hard_probability(self, node: int, task, scale: float = 1.0) -> float:
        if self.oracle:
            raw = self._current_raw()[node]
            kp, km = hard_requirements(task)
            return float(all(raw[IDX[k]] >= v for k, v in kp.items())
                         and all(raw[IDX[k]] <= v for k, v in km.items()))
        n = self.cfg.belief_samples
        rng = np.random.default_rng(self.seed * 100019 + self.t * 1013 + node * 19 + task.tid)
        z = rng.normal(self.belief_mean[node], np.sqrt(self.belief_var[node]) * scale, (n, 9))
        raw = self.frozen.denormalize(np.clip(z, 0.001, 1.0))
        kp, km = hard_requirements(task)
        ok = np.ones(n, dtype=bool)
        for k, v in kp.items():
            ok &= raw[:, IDX[k]] >= v
        for k, v in km.items():
            ok &= raw[:, IDX[k]] <= v
        return float(ok.mean())

    def _belief_feasibility(self, task, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Belief-sample finish times (incl. planned wait) and P(feasible) per node."""
        key = (self.t, task.tid, scale)
        if self._feasibility_cache is not None and self._feasibility_cache[0] == key:
            return self._feasibility_cache[1]
        n = self.cfg.belief_samples
        finish_z = np.empty((self.cfg.nodes, n, 9), dtype=float)
        hard_z = np.empty_like(finish_z)
        for node in range(self.cfg.nodes):
            finish_rng = np.random.default_rng(
                self.seed * 100003 + self.t * 1009 + node * 17 + task.tid
            )
            hard_rng = np.random.default_rng(
                self.seed * 100019 + self.t * 1013 + node * 19 + task.tid
            )
            mean, std = self.belief_mean[node], np.sqrt(self.belief_var[node]) * scale
            finish_z[node] = finish_rng.normal(mean, std, (n, 9))
            hard_z[node] = hard_rng.normal(mean, std, (n, 9))
        finish_raw = self.frozen.denormalize(np.clip(finish_z, 0.001, 1.0))
        hard_raw = self.frozen.denormalize(np.clip(hard_z, 0.001, 1.0))

        kp, km = hard_requirements(task)
        hard_ok = np.ones((self.cfg.nodes, n), dtype=bool)
        for name, value in kp.items():
            hard_ok &= hard_raw[:, :, IDX[name]] >= value
        for name, value in km.items():
            hard_ok &= hard_raw[:, :, IDX[name]] <= value
        hard_probability = hard_ok.mean(axis=1)

        finish = true_time_batch(finish_raw.reshape(-1, 9), task).reshape(self.cfg.nodes, n)
        wait = np.maximum(self.planned_busy_until - self.t * self.cfg.delta, 0.0)
        deadline_probability = (finish + wait[:, None] <= task.deadline).mean(axis=1)
        result = (finish + wait[:, None], np.minimum(hard_probability, deadline_probability))
        self._feasibility_cache = (key, result)
        return result

    def _candidate_nodes(self, task) -> np.ndarray:
        if self.admission_mode == "none":
            return np.arange(self.cfg.nodes)
        if self.admission_mode == "point":
            if self.oracle:
                raw = self._current_raw()
                queue_end = self.busy_until
            else:
                raw = self.frozen.denormalize(np.clip(self.belief_mean, 0.001, 1.0))
                queue_end = self.planned_busy_until
            kp, km = hard_requirements(task)
            hard_ok = np.ones(self.cfg.nodes, dtype=bool)
            for name, value in kp.items():
                hard_ok &= raw[:, IDX[name]] >= value
            for name, value in km.items():
                hard_ok &= raw[:, IDX[name]] <= value
            wait = np.maximum(queue_end - self.t * self.cfg.delta, 0.0)
            finish = true_time_batch(raw, task)
            return np.flatnonzero(hard_ok & (self.point_margin * (wait + finish)
                                             <= task.deadline))
        threshold = 1.0 - self.cfg.chance_epsilon
        if self.oracle:
            raw = self._current_raw()
            kp, km = hard_requirements(task)
            hard_ok = np.ones(self.cfg.nodes, dtype=bool)
            for name, value in kp.items():
                hard_ok &= raw[:, IDX[name]] >= value
            for name, value in km.items():
                hard_ok &= raw[:, IDX[name]] <= value
            wait = np.maximum(self.busy_until - self.t * self.cfg.delta, 0.0)
            deadline_ok = wait + true_time_batch(raw, task) <= task.deadline
            return np.flatnonzero(hard_ok & deadline_ok)

        return np.flatnonzero(
            self._belief_feasibility(task, self.cfg.admission_std_scale)[1] >= threshold)

    def _match_loss(self, task) -> np.ndarray:
        if self.oracle:
            return np.array([
                max(self.busy_until[node] - self.t * self.cfg.delta, 0.0)
                + true_time(self._current_raw()[node], task)
                for node in range(self.cfg.nodes)
            ])
        mean = self._current_z() if self.oracle else self.belief_mean
        theta = demand_anchor(task, self.frozen.ell, self.frozen.upper,
                              active=self.frozen.active)
        keys = [k for k in task.omega if np.isfinite(theta[IDX[k]])]
        frozen_w = np.array([self.frozen.weights[IDX[k]] for k in keys])
        frozen_w = frozen_w / frozen_w.sum() if frozen_w.sum() else np.full(len(keys), 1 / len(keys))
        loss = np.zeros(self.cfg.nodes)
        for wk, key in zip(frozen_w, keys):
            k = IDX[key]
            under = np.maximum(theta[k] - mean[:, k], 0.0)
            over = np.maximum(mean[:, k] - theta[k], 0.0)
            lm, lp = task.lam_minus[key], task.lam_plus[key]
            if not self.asymmetric:
                lm = lp = 0.5 * (lm + lp)
            loss += wk * (lm * under / max(theta[k], 1e-3)
                          + lp * over / max(1.0 - theta[k], 1e-3))
        return loss + 0.35 * (1.0 - self._confidence())

    def _voi(self, task, match=None) -> np.ndarray:
        uncertainty = np.sqrt(self.belief_var.mean(axis=1))
        urgency = np.clip(1.0 - task.deadline / 6000.0, 0.20, 1.0)
        never = self.never_seen.astype(float)
        match = self._match_loss(task) if match is None else match
        finite = match[np.isfinite(match)]
        floor = float(finite.min()) if finite.size else 0.0
        scale = max(float(finite.std()) if finite.size else 0.0, 0.25)
        relevance = np.exp(-np.maximum(match - floor, 0.0) / scale)
        return ((uncertainty + 0.10 * never) * (0.5 + urgency) * relevance
                - 1.0 / max(self.cfg.probe_budget, 1))

    def decision(self) -> Decision:
        if self.t < self.cfg.horizon:
            for jid in np.flatnonzero(self.arrival_step == self.t):
                if int(jid) not in self.queue and np.isnan(self.completion[jid]):
                    self.queue.append(int(jid))
        # Without a queued task the observation describes the latest arrival.
        arrived = int(np.sum(self.arrival_step <= self.t))
        task = self.tasks[self.queue[0]] if self.queue else self.tasks[max(arrived - 1, 0)]
        candidates = self._candidate_nodes(task) if self.queue else np.array([], dtype=int)
        loss = self._match_loss(task)
        ranking = candidates[np.lexsort((candidates, loss[candidates]))] if candidates.size else candidates

        schedule_mask = np.zeros(self.cfg.action_count, dtype=bool)
        schedule_mask[:len(ranking)] = True
        schedule_mask[self.cfg.nodes] = bool(self.queue)      # reject
        schedule_mask[self.cfg.nodes + 1] = bool(self.queue)  # defer
        local_finish = self._local_finish(task)
        schedule_mask[self.cfg.nodes + 2] = bool(self.queue) and local_finish <= task.deadline
        if not schedule_mask.any():
            schedule_mask[self.cfg.nodes + 1] = True

        voi = self._voi(task, loss)
        probe_mask = np.zeros(self.cfg.probe_action_count, dtype=bool)
        exact_active = (self.cfg.exact_probe_quota
                        and self.cfg.probe_quota is not None
                        and self.probe_count < self.cfg.probe_quota)
        probe_mask[0] = not exact_active
        if self.budget > 0 and (not exact_active or self.cfg.probe_quota is not None):
            blocked = {p.node for p in self.pending}
            for node in range(self.cfg.nodes):
                probe_mask[node + 1] = (node not in blocked
                                        and (exact_active or self.cfg.free_probe_targets
                                             or voi[node] > 0.0))
        if exact_active and not probe_mask[1:].any():
            probe_mask[0] = True
        if self._slot > 0:  # at most one probe per time step, in its first slot
            probe_mask[:] = False
            probe_mask[0] = True
        return Decision(self._observation(task, ranking, loss), schedule_mask, probe_mask,
                        ranking.copy(), voi.copy())

    def _issue_probe(self, probe_action: int, random_probe: bool = False) -> None:
        if random_probe and self.budget > 0:
            blocked = {p.node for p in self.pending}
            eligible = [n for n in range(self.cfg.nodes) if n not in blocked]
            probe_action = (int(self.probe_rng.choice(eligible)) + 1) if eligible else 0
        if probe_action <= 0 or self.budget <= 0:
            return
        node = probe_action - 1
        if any(p.node == node for p in self.pending):
            return
        delay = int(self.probe_rng.choice(np.arange(1, 4), p=self.cfg.probe_delays))
        success = bool(self.probe_rng.random() < self.cfg.probe_success)
        self.pending.append(PendingProbe(node, self.t + delay, success, self.t))
        self.budget -= 1
        self.probe_count += 1

    def step(self, schedule_action: int, probe_action: int,
             random_probe: bool = False, current_decision: Decision | None = None,
             force_probe: bool = False
             ) -> tuple[Decision | None, float, bool, dict]:
        decision = current_decision if current_decision is not None else self.decision()
        if not decision.schedule_mask[schedule_action]:
            raise ValueError("masked schedule action")
        if not random_probe and not force_probe and not decision.probe_mask[probe_action]:
            raise ValueError("masked probe action")
        if not self.oracle:
            self.belief_mae_sum += float(np.mean(np.abs(self.belief_mean - self._current_z())))
            self.belief_mae_count += 1
        if self._slot > 0:  # probes are issued only in the first slot of a time step
            probe_action, random_probe = 0, False
        self._issue_probe(probe_action, random_probe=random_probe)

        new_violation = rejected = deferred = 0
        if self.queue:
            jid = self.queue[0]
            task = self.tasks[jid]
            if schedule_action < len(decision.ranking):
                node = int(decision.ranking[schedule_action])
                now = self.t * self.cfg.delta
                raw = self._current_raw()[node]
                service = true_time(raw, task)
                start = max(now, self.busy_until[node])
                finish = start + service
                self.busy_until[node] = finish
                predicted_samples = self._estimated_finish_samples(node, task)
                finite_predictions = predicted_samples[np.isfinite(predicted_samples)]
                predicted_finish = (float(np.median(finite_predictions))
                                    if finite_predictions.size
                                    else self.cfg.horizon * self.cfg.delta)
                predicted_wait = max(self.planned_busy_until[node] - now, 0.0)
                predicted_service = max(predicted_finish - predicted_wait, 0.0)
                self.planned_busy_until[node] = min(
                    max(now, self.planned_busy_until[node]) + predicted_service,
                    2.0 * self.cfg.horizon * self.cfg.delta,
                )
                self.completion[jid] = finish
                self.queue.pop(0)
                self.admitted += 1
                oracle_bad = (not np.isfinite(service)) or (finish - now > task.deadline)
                self.misadmitted += int(oracle_bad)
                new_violation += int(oracle_bad)
            elif schedule_action == self.cfg.nodes:
                self.rejected[jid] = True
                self.completion[jid] = self.t * self.cfg.delta
                self.queue.pop(0)
                rejected = 1
            elif schedule_action == self.cfg.nodes + 1:
                deferred = 1
            elif self.cfg.local_mode == "legacy":  # unlimited capacity, belief finish
                now = self.t * self.cfg.delta
                service = self._local_finish(task)
                self.completion[jid] = now + service
                self.queue.pop(0)
                new_violation += int(service > task.deadline)
            else:  # single local server with a FIFO queue and true finish time
                now = self.t * self.cfg.delta
                service = self.cfg.local_slowdown * true_time(self._current_raw()[0], task)
                start = max(now, self.local_busy_until)
                finish = start + service
                if np.isfinite(service):
                    self.local_busy_until = finish
                self.completion[jid] = finish
                self.queue.pop(0)
                late = (not np.isfinite(service)) or (finish - now > task.deadline)
                self.local_admitted += 1
                self.local_late += int(late)
                new_violation += int(late)

        alive = int(np.sum(np.isnan(self.completion[self.arrival_step <= self.t])))
        count = max(len(self.tasks), 1)
        advance = self._slot + 1 >= self.cfg.decisions_per_step
        parts = {
            "wait": alive / count if advance else 0.0,  # charged once per time step
            "probe": 0.08 * int(probe_action > 0) / max(self.cfg.probe_budget, 1),
            "violation": 2.0 * new_violation / count,
            "reject": 8.0 * rejected / count,
            "defer": 0.5 * deferred / count,
        }
        cost = (parts["wait"] + parts["probe"] + parts["violation"]
                + parts["reject"] + parts["defer"])
        for name, value in parts.items():
            self.cost_parts[name] += value
        self._episode_violations += new_violation
        self.total_cost += cost

        if not advance:
            self._slot += 1
            return self.decision(), float(cost), False, {}
        self._slot = 0
        self.t += 1
        done = self.t >= self.cfg.horizon
        if done:
            unfinished = np.isnan(self.completion)
            # Unserved tasks never reached a node; their completion is unknown.
            self.unserved = unfinished.copy()
            self.completion[unfinished] = self.cfg.horizon * self.cfg.delta
            cost += 8.0 * float(unfinished.mean())
            self.total_cost += 8.0 * float(unfinished.mean())
            self.cost_parts["unserved"] += 8.0 * float(unfinished.mean())
            return None, float(cost), True, self.metrics()

        self._update_hidden()
        self._deliver_probes()
        self._observe_base()
        self._reveal()
        return self.decision(), float(cost), False, {}

    def metrics(self) -> dict:
        arrivals = self.arrival_step * self.cfg.delta
        horizon_time = self.cfg.horizon * self.cfg.delta
        effective_completion = np.minimum(self.completion, horizon_time)
        finish_time = np.maximum(effective_completion - arrivals, 0.0)
        deadlines = np.array([task.deadline for task in self.tasks])
        reference = np.array([
            min(true_time(self.base_raw[m], task) for m in range(self.cfg.nodes))
            for task in self.tasks
        ])
        admitted = ~self.rejected
        violation = np.maximum(finish_time - deadlines, 0.0) / (deadlines + 1e-9)
        violation[~admitted] = 0.0
        slowdown = finish_time[admitted] / (reference[admitted] + 1e-9)
        censored = admitted & (self.completion >= horizon_time)
        alpha = self.cfg.cvar_alpha
        var, task_cvar = upper_cvar(violation, alpha)
        outcome = self._true_outcomes(arrivals, deadlines, reference)
        _, cvar_true = upper_cvar(outcome["violation"], alpha)
        _, cvar_all = upper_cvar(outcome["violation_all"], alpha)
        served = outcome["admitted"]
        return {
            "J0": float(self.total_cost),
            "J0_service": float(self.total_cost - self.cost_parts["probe"]),
            "J0_probe": float(self.cost_parts["probe"]),
            **{f"J0_{name}": float(value) for name, value in self.cost_parts.items()
               if name != "probe"},
            "slowdown": float(np.mean(slowdown)) if slowdown.size else 0.0,
            "violation_rate": float(np.mean(finish_time[admitted] > deadlines[admitted]))
                              if admitted.any() else 0.0,
            "V_ep": float(violation.max(initial=0.0)),
            "VaR_task": var,
            "CVaR_task": task_cvar,
            "probes": self.probe_count,
            "probe_latency": self.probe_delay_sum / max(self.probe_successes + self.probe_failures, 1),
            "probe_failure_rate": self.probe_failures / max(self.probe_successes + self.probe_failures, 1),
            "probe_timeout_rate": len(self.pending) / max(self.probe_count, 1),
            "misadmission_rate": self.misadmitted / max(self.admitted, 1),
            "local_late_rate": self.local_late / max(self.local_admitted, 1),
            "misadmission_rate_all": (self.misadmitted + self.local_late)
                                     / max(self.admitted + self.local_admitted, 1),
            "censor_rate": float(censored.mean()),
            "reject_rate": float(self.rejected.mean()),
            "budget_fraction": self.probe_count / max(self.cfg.probe_budget, 1),
            "belief_mae": self.belief_mae_sum / max(self.belief_mae_count, 1),
            # True-completion metrics.  Dispatched tasks use their simulated
            # finish time instead of the horizon-truncated time; rejected tasks
            # count as not on time (ontime_rate_all) or as REJECT_VIOLATION
            # (CVaR_task_all).
            "ontime_rate_all": float(outcome["ontime"].mean()),
            "violation_rate_true": float(outcome["late"][served].mean())
                                   if served.any() else 0.0,
            "slowdown_true": float(np.mean(outcome["finish"][served]
                                           / (reference[served] + 1e-9)))
                             if served.any() else 0.0,
            "V_ep_true": float(outcome["violation"].max(initial=0.0)),
            "CVaR_task_true": cvar_true,
            "CVaR_task_all": cvar_all,
            "unserved_rate": float(self.unserved.mean()),
            "overflow_rate": float(outcome["overflow"].mean()),
            "post_horizon_rate": float(outcome["post_horizon"].mean()),
        }

    def _true_outcomes(self, arrivals, deadlines, reference) -> dict:
        """Per-task outcomes from the true completion time, capped at the drain limit."""
        horizon_time = self.cfg.horizon * self.cfg.delta
        cap = DRAIN_FACTOR * horizon_time
        admitted = ~self.rejected
        dispatched = admitted & ~self.unserved
        # Infeasible executions (inf) and very late finishes never complete.
        overflow = dispatched & ~(self.completion <= cap)
        completion = np.where(self.unserved | overflow, cap,
                              np.minimum(self.completion, cap))
        finish = np.maximum(completion - arrivals, 0.0)
        late = admitted & ((finish > deadlines) | self.unserved | overflow)
        violation = np.where(admitted, np.maximum(finish - deadlines, 0.0)
                             / (deadlines + 1e-9), 0.0)
        violation_all = np.where(admitted, violation, REJECT_VIOLATION)
        return {
            "admitted": admitted,
            "finish": finish,
            "late": late,
            "ontime": admitted & ~late,
            "violation": violation,
            "violation_all": violation_all,
            "overflow": overflow,
            "post_horizon": dispatched & ~overflow & (self.completion > horizon_time),
        }

    def task_records(self) -> list[dict]:
        arrivals = self.arrival_step * self.cfg.delta
        horizon_time = self.cfg.horizon * self.cfg.delta
        effective = np.minimum(self.completion, horizon_time)
        finish = np.maximum(effective - arrivals, 0.0)
        deadlines = np.array([task.deadline for task in self.tasks])
        reference = np.array([
            min(true_time(self.base_raw[m], task) for m in range(self.cfg.nodes))
            for task in self.tasks
        ])
        outcome = self._true_outcomes(arrivals, deadlines, reference)
        return [
            {
                "task": j,
                "profile": task.profile,
                "finish_time": float(finish[j]),
                "deadline": float(deadlines[j]),
                "slowdown": float(finish[j] / (reference[j] + 1e-9)),
                "violation": float(max(finish[j] - deadlines[j], 0.0)
                                   / (deadlines[j] + 1e-9)) if not self.rejected[j] else 0.0,
                "rejected": int(self.rejected[j]),
                "censored": int((not self.rejected[j]) and self.completion[j] >= horizon_time),
                "finish_time_true": float(outcome["finish"][j]),
                "violation_true": float(outcome["violation"][j]),
                "ontime": int(outcome["ontime"][j]),
                "unserved": int(self.unserved[j]),
                "overflow": int(outcome["overflow"][j]),
            }
            for j, task in enumerate(self.tasks)
        ]


class SyncVectorActiveProbeEnv:
    """Lock-step vector API over independent POMDP environments.

    Environment state remains isolated per lane. The vector layer batches policy
    inference while preserving the exact single-environment transition semantics.
    """

    def __init__(self, cfg, frozen, seeds, env_kwargs=None):
        self.cfg = cfg
        self.frozen = frozen
        self.seeds = [int(seed) for seed in seeds]
        if not self.seeds:
            raise ValueError("vector environment requires at least one seed")
        kwargs = env_kwargs or {}
        self.envs = [ActiveProbeEnv(cfg, frozen, seed, **kwargs) for seed in self.seeds]
        self.decisions = [env.reset(seed) for env, seed in zip(self.envs, self.seeds)]
        self.dones = np.zeros(len(self.envs), dtype=bool)

    @property
    def num_envs(self):
        return len(self.envs)

    def step(self, schedule_actions, probe_actions, random_probe=False):
        schedule_actions = np.asarray(schedule_actions, dtype=int)
        probe_actions = np.asarray(probe_actions, dtype=int)
        if schedule_actions.shape != (self.num_envs,) or probe_actions.shape != (self.num_envs,):
            raise ValueError("one schedule and probe action are required per environment")
        random_flags = (np.full(self.num_envs, bool(random_probe), dtype=bool)
                        if np.isscalar(random_probe)
                        else np.asarray(random_probe, dtype=bool))
        if random_flags.shape != (self.num_envs,):
            raise ValueError("random_probe must be scalar or one flag per environment")

        decisions, costs, infos = [], np.zeros(self.num_envs, dtype=np.float32), []
        for i, env in enumerate(self.envs):
            if self.dones[i]:
                decisions.append(None)
                infos.append({})
                continue
            decision, cost, done, info = env.step(
                int(schedule_actions[i]), int(probe_actions[i]), bool(random_flags[i]),
                current_decision=self.decisions[i],
            )
            decisions.append(decision)
            costs[i] = cost
            self.dones[i] = done
            infos.append(info)
        self.decisions = decisions
        return decisions, costs, self.dones.copy(), infos
