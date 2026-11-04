from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .environment import ActiveProbeEnv, Decision, SyncVectorActiveProbeEnv
from .model import Config, FrozenResearch1
from .risk import cvar_cost, upper_cvar


def pointer_spec(cfg: Config, env) -> tuple[int, int] | None:
    """(slots, width) of the rank-slot block when the pointer head is enabled."""
    if not getattr(cfg, "pointer_schedule_head", False):
        return None
    if not cfg.ranked_observation:
        raise ValueError("pointer_schedule_head requires ranked_observation")
    return cfg.nodes, env._rank_slot_width()


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, schedule_actions: int, probe_actions: int,
                 recurrent: bool = True, hidden_size: int = 64,
                 n_risk_quantiles: int = 16, risk_scale: float = 10.0,
                 cvar_alpha: float = 0.8, pointer: tuple[int, int] | None = None):
        super().__init__()
        # pointer = (rank slots, slot width); the slots are the last
        # slots * width observation entries.
        self.pointer = pointer
        self.recurrent = recurrent
        self.hidden_size = hidden_size
        self.n_risk_quantiles = int(n_risk_quantiles)
        self.risk_scale = float(risk_scale)
        self.cvar_alpha = float(cvar_alpha)
        if not np.isfinite(self.risk_scale) or self.risk_scale <= 0:
            raise ValueError("risk_scale must be positive and finite")
        if not 0.0 < self.cvar_alpha < 1.0:
            raise ValueError("cvar_alpha must be in (0, 1)")
        if self.n_risk_quantiles < 1:
            raise ValueError("n_risk_quantiles must be positive")
        self.encoder = nn.Sequential(nn.Linear(obs_size, 128), nn.Tanh())
        if recurrent:
            self.memory = nn.GRU(128, hidden_size, batch_first=True)
        else:
            self.memory = nn.Sequential(nn.Linear(128, hidden_size), nn.Tanh())
        if pointer is None:
            self.schedule_head = nn.Linear(hidden_size, schedule_actions)
        else:
            slots, width = pointer
            if schedule_actions != slots + 3:
                raise ValueError("pointer head expects rank slots plus three non-node actions")
            self.slot_scorer = nn.Sequential(nn.Linear(width + hidden_size, 64), nn.Tanh(),
                                             nn.Linear(64, 1))
            self.nonnode_head = nn.Linear(hidden_size, 3)
        self.probe_head = nn.Linear(hidden_size, probe_actions)
        self.cost_value = nn.Linear(hidden_size, 1)
        self.risk_quantiles = nn.Linear(hidden_size, self.n_risk_quantiles)
        self.risk_value = nn.Linear(hidden_size, 1)

    def _schedule_logits(self, observations, features):
        if self.pointer is None:
            return self.schedule_head(features)
        slots, width = self.pointer
        slot_obs = observations[..., -slots * width:].reshape(*observations.shape[:-1],
                                                              slots, width)
        context = features.unsqueeze(-2).expand(*features.shape[:-1], slots,
                                                features.shape[-1])
        scores = self.slot_scorer(torch.cat([slot_obs, context], dim=-1)).squeeze(-1)
        return torch.cat([scores, self.nonnode_head(features)], dim=-1)

    def forward(self, observations: torch.Tensor, hidden: torch.Tensor | None = None):
        encoded = self.encoder(observations)
        if self.recurrent:
            features, hidden = self.memory(encoded, hidden)
        else:
            features = self.memory(encoded)
            hidden = None
        quantiles = torch.sort(self.risk_quantiles(features), dim=-1).values * self.risk_scale
        # The scalar critic estimates the RU tail cost. Raw-risk quantiles
        # remain a separate auxiliary diagnostic, not the actor's baseline.
        risk_value = self.risk_value(features).squeeze(-1) * self.risk_scale
        return (self._schedule_logits(observations, features), self.probe_head(features),
                self.cost_value(features).squeeze(-1), risk_value,
                quantiles, hidden)


@dataclass
class Rollout:
    observations: np.ndarray
    schedule_masks: np.ndarray
    probe_masks: np.ndarray
    schedule_actions: np.ndarray
    probe_actions: np.ndarray
    log_probs: np.ndarray
    costs: np.ndarray
    cost_values: np.ndarray
    risk_values: np.ndarray
    risk: float


def _masked_distribution(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    # MPS can occasionally return a non-finite value after a long recurrent
    # rollout.  A NaN/Inf logit can make Categorical.sample return an index
    # that is not represented by the action mask.  Keep invalid actions at a
    # large negative value, and sanitize only non-finite *valid* logits.
    safe = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    safe = safe.masked_fill(~mask, -1e9)
    return Categorical(logits=safe)


def _masked_action(distribution: Categorical, mask: torch.Tensor) -> torch.Tensor:
    """Sample and enforce the action-mask invariant on every backend."""
    action = distribution.sample()
    valid = mask.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    if bool(torch.all(valid)):
        return action
    # This branch is primarily a safeguard for MPS sampling.  It is
    # deterministic and chooses the first valid action for affected lanes.
    fallback = mask.to(dtype=torch.int64).argmax(dim=-1)
    return torch.where(valid, action, fallback)


class PPOTrainer:
    RISK_CRITIC_VERSION = 4
    def __init__(self, cfg: Config, frozen: FrozenResearch1, recurrent: bool,
                 seed: int = 7, device: str = "cpu", risk_constraint: bool = True,
                 risk_warmup: int = 8, risk_multiplier_max: float = 1.0,
                 lambda_lr: float = 0.005, n_risk_quantiles: int = 16,
                 risk_quantile_weight: float = 0.15,
                 risk_replay_capacity: int = 256,
                 risk_replay_episodes: int = 16,
                 risk_replay_weight: float = 0.75,
                 risk_scale: float = 10.0,
                 risk_target_cap: float | None = None):
        self.cfg = cfg
        self.frozen = frozen
        self.recurrent = recurrent
        self.device = torch.device(device)
        torch.manual_seed(seed)
        sample_env = ActiveProbeEnv(cfg, frozen, seed)
        self.n_risk_quantiles = int(n_risk_quantiles)
        self.risk_quantile_weight = float(risk_quantile_weight)
        self.risk_replay_capacity = int(risk_replay_capacity)
        self.risk_replay_episodes = int(risk_replay_episodes)
        self.risk_replay_weight = float(risk_replay_weight)
        self.risk_scale = float(risk_scale)
        self.risk_target_cap = float(
            risk_target_cap if risk_target_cap is not None
            else float("inf")
        )
        if self.risk_replay_capacity < 0 or self.risk_replay_episodes < 0:
            raise ValueError("risk replay sizes must be non-negative")
        if (not np.isfinite(lambda_lr) or not np.isfinite(risk_multiplier_max)
                or lambda_lr <= 0 or risk_multiplier_max <= 0):
            raise ValueError("dual learning rate and multiplier cap must be positive")
        if np.isnan(self.risk_target_cap) or self.risk_target_cap <= 0:
            raise ValueError("auxiliary risk cap must be positive")
        self.model = ActorCritic(sample_env.observation_size, cfg.action_count,
                                 cfg.probe_action_count, recurrent,
                                 n_risk_quantiles=self.n_risk_quantiles,
                                 risk_scale=self.risk_scale,
                                 cvar_alpha=self.cfg.cvar_alpha,
                                 pointer=pointer_spec(cfg, sample_env)).to(self.device)
        self.base_lr = 3e-4
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.base_lr)
        # Entropy bonus; ``anneal_updates`` (opt-in) decays it and the
        # learning rate linearly to zero over that many updates.
        self.base_entropy_coef = 0.01
        self.entropy_coef = self.base_entropy_coef
        self.anneal_updates = None
        self.eta = cfg.cvar_limit
        self.risk_multiplier = 0.0
        self.risk_constraint = risk_constraint
        self.risk_warmup = risk_warmup
        self.risk_multiplier_max = risk_multiplier_max
        self.lambda_lr = lambda_lr
        self.update_count = 0
        self.total_episodes = 0
        self.total_env_steps = 0
        self.optimizer_steps = 0
        self.mask_fallbacks = 0
        self.best_update = None
        self.training_history = []
        self._best_score = float("inf")
        self._best_model_state = None
        self.risk_replay = []
        self.seed = seed

    @torch.no_grad()
    def collect_rollouts(self, seeds) -> list[Rollout]:
        seeds = [int(seed) for seed in seeds]
        vector_env = SyncVectorActiveProbeEnv(self.cfg, self.frozen, seeds)
        decisions = vector_env.decisions
        hidden = None
        observations, schedule_masks, probe_masks = [], [], []
        schedule_actions, probe_actions = [], []
        log_probs, costs, cost_values, risk_values = [], [], [], []
        infos = [{} for _ in seeds]

        while not vector_env.dones.all():
            obs_np = np.stack([decision.observation for decision in decisions])
            sm_np = np.stack([decision.schedule_mask for decision in decisions])
            pm_np = np.stack([decision.probe_mask for decision in decisions])
            obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(1)
            sm = torch.as_tensor(sm_np, dtype=torch.bool, device=self.device).unsqueeze(1)
            pm = torch.as_tensor(pm_np, dtype=torch.bool, device=self.device).unsqueeze(1)
            sl, pl, cv, rv, _, hidden = self.model(obs, hidden)
            sd, pd = _masked_distribution(sl, sm), _masked_distribution(pl, pm)
            sa, pa = _masked_action(sd, sm), _masked_action(pd, pm)
            log_prob = sd.log_prob(sa) + pd.log_prob(pa)

            # Final host-side invariant check.  This also protects the
            # environment from backend-specific asynchronous sampling quirks.
            sm_host = sm.squeeze(1).cpu().numpy()
            pm_host = pm.squeeze(1).cpu().numpy()
            sa_host = sa.squeeze(1).cpu().numpy()
            pa_host = pa.squeeze(1).cpu().numpy()
            for lane in range(len(seeds)):
                if not sm_host[lane, int(sa_host[lane])]:
                    sa_host[lane] = int(np.flatnonzero(sm_host[lane])[0])
                    self.mask_fallbacks += 1
                if not pm_host[lane, int(pa_host[lane])]:
                    pa_host[lane] = int(np.flatnonzero(pm_host[lane])[0])
                    self.mask_fallbacks += 1
            next_decisions, cost, _, step_infos = vector_env.step(
                sa_host, pa_host
            )

            observations.append(obs_np)
            schedule_masks.append(sm_np)
            probe_masks.append(pm_np)
            schedule_actions.append(sa_host)
            probe_actions.append(pa_host)
            log_probs.append(log_prob.squeeze(1).cpu().numpy())
            costs.append(cost)
            cost_values.append(cv.squeeze(1).cpu().numpy())
            risk_values.append(rv.squeeze(1).cpu().numpy())
            for i, info in enumerate(step_infos):
                if info:
                    infos[i] = info
            decisions = next_decisions

        arrays = {
            "observations": np.stack(observations, axis=1),
            "schedule_masks": np.stack(schedule_masks, axis=1),
            "probe_masks": np.stack(probe_masks, axis=1),
            "schedule_actions": np.stack(schedule_actions, axis=1),
            "probe_actions": np.stack(probe_actions, axis=1),
            "log_probs": np.stack(log_probs, axis=1).astype(np.float32),
            "costs": np.stack(costs, axis=1).astype(np.float32),
            "cost_values": np.stack(cost_values, axis=1).astype(np.float32),
            "risk_values": np.stack(risk_values, axis=1).astype(np.float32),
        }
        return [
            Rollout(**{name: values[i] for name, values in arrays.items()},
                    risk=float(infos[i]["V_ep"]))
            for i in range(len(seeds))
        ]

    def rollout(self, seed: int) -> Rollout:
        return self.collect_rollouts([seed])[0]

    def _gae(self, rewards: np.ndarray, values: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
        advantage = np.zeros_like(rewards, dtype=np.float32)
        running = 0.0
        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + gamma * next_value - values[t]
            running = delta + gamma * self.cfg.gae_lambda * running
            advantage[t] = running
        return advantage, advantage + values

    def _quantile_huber_loss(self, prediction: torch.Tensor,
                             target: torch.Tensor) -> torch.Tensor:
        """Quantile regression loss for the terminal-risk distribution."""
        prediction = prediction / self.risk_scale
        target = target / self.risk_scale
        taus = ((torch.arange(self.n_risk_quantiles, device=self.device, dtype=torch.float32)
                 + 0.5) / self.n_risk_quantiles).view(1, 1, -1, 1)
        td = target.unsqueeze(-2) - prediction.unsqueeze(-1)
        abs_td = td.abs()
        huber = torch.where(abs_td <= 1.0, 0.5 * td.square(), abs_td - 0.5)
        weight = torch.abs(taus - (td.detach() < 0).float())
        return (weight * huber).mean()

    def _append_risk_replay(self, rollouts, risks):
        if self.risk_replay_capacity == 0:
            return
        threshold = float(np.quantile(risks, self.cfg.cvar_alpha))
        for rollout, risk in zip(rollouts, risks):
            # Keep the entire rollout distribution.  Tail-only replay changes
            # the target distribution and makes a CVaR critic systematically
            # overestimate risk; tail episodes are sampled more often below.
            self.risk_replay.append((rollout.observations.astype(np.float32), float(risk),
                                     bool(risk >= threshold)))
        if len(self.risk_replay) > self.risk_replay_capacity:
            self.risk_replay = self.risk_replay[-self.risk_replay_capacity:]

    def _risk_replay_batch(self):
        if not self.risk_replay or self.risk_replay_episodes == 0:
            return None
        count = min(self.risk_replay_episodes, len(self.risk_replay))
        # Use a balanced body/tail replay batch.  The target remains the raw
        # episode risk, so this improves tail coverage without pretending that
        # the replay distribution itself is the deployment distribution.
        rng = np.random.default_rng(self.seed + self.update_count)
        tail = [i for i, entry in enumerate(self.risk_replay) if entry[2]]
        body = [i for i, entry in enumerate(self.risk_replay) if not entry[2]]
        half = count // 2
        chosen = []
        if tail:
            chosen.extend(rng.choice(tail, size=min(half, len(tail)), replace=False).tolist())
        if body:
            chosen.extend(rng.choice(body, size=min(count - len(chosen), len(body)),
                                     replace=False).tolist())
        if len(chosen) < count:
            remaining = [i for i in range(len(self.risk_replay)) if i not in set(chosen)]
            if remaining:
                chosen.extend(rng.choice(remaining, size=min(count - len(chosen), len(remaining)),
                                         replace=False).tolist())
        entries = [self.risk_replay[int(index)] for index in chosen]
        observations = torch.as_tensor(
            np.stack([entry[0] for entry in entries]), dtype=torch.float32, device=self.device
        )
        targets = []
        for entry in entries:
            risk = entry[1]
            terminal = float(np.clip(risk, 0.0, self.risk_target_cap))
            targets.append(np.full((observations.shape[1], self.n_risk_quantiles), terminal,
                                   dtype=np.float32))
        return observations, torch.as_tensor(np.stack(targets), dtype=torch.float32,
                                             device=self.device)

    def update(self, rollouts: list[Rollout], epochs: int = 4,
               clip: float = 0.2, minibatch_episodes: int | None = None) -> dict:
        self.update_count += 1
        risks = np.array([r.risk for r in rollouts])
        self._append_risk_replay(rollouts, risks)
        self.eta, cvar = upper_cvar(risks, self.cfg.cvar_alpha)
        tail_count = int(np.sum(risks > self.eta))
        # Ties at VaR occupy fractional tail mass. Count them explicitly as
        # diagnostics; do not mistake a large set of tied zeros for tail data.
        tail_mass = len(rollouts) * (1.0 - self.cfg.cvar_alpha)
        enough_tail = tail_mass >= 2 - 1e-12
        if self.risk_constraint and self.update_count > self.risk_warmup and enough_tail:
            normalized_gap = (cvar - self.cfg.cvar_limit) / self.risk_scale
            self.risk_multiplier = float(np.clip(
                self.risk_multiplier + self.lambda_lr * normalized_gap,
                0.0,
                self.risk_multiplier_max,
            ))

        observations = torch.as_tensor(np.stack([r.observations for r in rollouts]),
                                       dtype=torch.float32, device=self.device)
        schedule_masks = torch.as_tensor(np.stack([r.schedule_masks for r in rollouts]),
                                         dtype=torch.bool, device=self.device)
        probe_masks = torch.as_tensor(np.stack([r.probe_masks for r in rollouts]),
                                      dtype=torch.bool, device=self.device)
        schedule_actions = torch.as_tensor(np.stack([r.schedule_actions for r in rollouts]),
                                           dtype=torch.long, device=self.device)
        probe_actions = torch.as_tensor(np.stack([r.probe_actions for r in rollouts]),
                                        dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor(np.stack([r.log_probs for r in rollouts]),
                                        dtype=torch.float32, device=self.device)

        actor_advantages, cost_returns, risk_returns, risk_quantile_targets = [], [], [], []
        for rollout in rollouts:
            cost_adv, cost_ret = self._gae(rollout.costs, rollout.cost_values, self.cfg.gamma)
            risk_costs = np.zeros_like(rollout.costs)
            # Optimize the RU tail cost, not mean raw risk. No clipping is
            # applied here: clipping severe violations changes the constraint.
            risk_costs[-1] = float(cvar_cost(rollout.risk, self.eta, self.cfg.cvar_alpha))
            # Use full Monte Carlo risk returns: terminal CVaR concerns the
            # whole episode and must not be attenuated by GAE trace decay.
            risk_ret = np.full_like(risk_costs, risk_costs[-1])
            risk_adv = risk_ret - rollout.risk_values
            actor_advantages.append(-cost_adv - self.risk_multiplier * risk_adv / self.risk_scale)
            cost_returns.append(cost_ret)
            risk_returns.append(risk_ret)
            terminal_risk = np.clip(rollout.risk, 0.0, self.risk_target_cap)
            risk_quantile_targets.append(
                np.full((len(rollout.costs), self.n_risk_quantiles), terminal_risk,
                        dtype=np.float32)
            )
        advantages = torch.as_tensor(np.stack(actor_advantages), dtype=torch.float32,
                                     device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        cost_returns_t = torch.as_tensor(np.stack(cost_returns), dtype=torch.float32,
                                         device=self.device)
        risk_returns_t = torch.as_tensor(np.stack(risk_returns), dtype=torch.float32,
                                         device=self.device)
        risk_quantile_targets_t = torch.as_tensor(np.stack(risk_quantile_targets),
                                                  dtype=torch.float32, device=self.device)

        batch_size = len(rollouts)
        minibatch_episodes = min(batch_size, minibatch_episodes or batch_size)
        diagnostics = {name: [] for name in (
            "loss", "actor_loss", "cost_value_loss", "risk_value_loss",
            "risk_quantile_loss",
            "risk_replay_loss",
            "approx_kl", "clip_fraction", "schedule_entropy", "probe_entropy",
            "grad_norm",
        )}
        optimizer_steps_before = self.optimizer_steps
        for _ in range(epochs):
            order = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, minibatch_episodes):
                idx = order[start:start + minibatch_episodes]
                sl, pl, cv, rv, rq, _ = self.model(observations[idx])
                sd = _masked_distribution(sl, schedule_masks[idx])
                pd = _masked_distribution(pl, probe_masks[idx])
                new_log_probs = (sd.log_prob(schedule_actions[idx])
                                 + pd.log_prob(probe_actions[idx]))
                ratio = torch.exp(new_log_probs - old_log_probs[idx])
                log_ratio = new_log_probs - old_log_probs[idx]
                unclipped = ratio * advantages[idx]
                clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages[idx]
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                cost_value_loss = (cv - cost_returns_t[idx]).square().mean()
                risk_value_loss = ((rv - risk_returns_t[idx]) / self.risk_scale).square().mean()
                risk_quantile_loss = self._quantile_huber_loss(
                    rq, risk_quantile_targets_t[idx]
                )
                replay_batch = self._risk_replay_batch()
                if replay_batch is not None:
                    replay_obs, replay_targets = replay_batch
                    _, _, _, _, replay_quantiles, _ = self.model(replay_obs)
                    risk_replay_loss = self._quantile_huber_loss(replay_quantiles, replay_targets)
                else:
                    risk_replay_loss = torch.zeros((), device=self.device)
                critic_loss = (0.5 * cost_value_loss + 0.15 * risk_value_loss
                               + self.risk_quantile_weight * risk_quantile_loss
                               + self.risk_replay_weight * risk_replay_loss)
                schedule_entropy = sd.entropy().mean()
                probe_entropy = pd.entropy().mean()
                entropy = schedule_entropy + probe_entropy
                loss = actor_loss + critic_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                self.optimizer_steps += 1
                diagnostics["loss"].append(float(loss.item()))
                diagnostics["actor_loss"].append(float(actor_loss.item()))
                diagnostics["cost_value_loss"].append(float(cost_value_loss.item()))
                diagnostics["risk_value_loss"].append(float(risk_value_loss.item()))
                diagnostics["risk_quantile_loss"].append(float(risk_quantile_loss.item()))
                diagnostics["risk_replay_loss"].append(float(risk_replay_loss.item()))
                diagnostics["approx_kl"].append(float(((ratio - 1.0) - log_ratio).mean().item()))
                diagnostics["clip_fraction"].append(
                    float((torch.abs(ratio - 1.0) > clip).float().mean().item())
                )
                diagnostics["schedule_entropy"].append(float(schedule_entropy.item()))
                diagnostics["probe_entropy"].append(float(probe_entropy.item()))
                diagnostics["grad_norm"].append(float(grad_norm.item()))

        with torch.no_grad():
            _, _, final_cost_values, final_risk_values, final_risk_quantiles, _ = self.model(observations)

        def explained_variance(prediction, target):
            variance = torch.var(target, unbiased=False)
            if float(variance.item()) <= 1e-12:
                return float("nan")
            residual = torch.var(target - prediction, unbiased=False)
            return float((1.0 - residual / variance).item())

        means = {name: float(np.mean(values)) for name, values in diagnostics.items()}
        return {**means, "cvar_batch": float(cvar), "risk_gap": float(cvar - self.cfg.cvar_limit),
                "normalized_risk_gap": float((cvar - self.cfg.cvar_limit) /
                                               self.risk_scale),
                "eta": float(self.eta),
                "lambda_R": float(self.risk_multiplier), "tail_count": tail_count,
                "tail_mass": tail_mass, "dual_update_eligible": int(enough_tail),
                "risk_ru_target_mean": float(np.mean(cvar_cost(risks, self.eta, self.cfg.cvar_alpha))),
                "risk_mean": float(risks.mean()),
                "risk_target_cap": float(self.risk_target_cap),
                "risk_target_mean": float(np.mean(np.clip(
                    risks, 0.0, self.risk_target_cap))),
                "risk_target_clip_fraction": float(np.mean([
                    r > self.risk_target_cap
                    for r in risks
                ])),
                "cost_explained_variance": explained_variance(final_cost_values, cost_returns_t),
                "risk_explained_variance": explained_variance(final_risk_values, risk_returns_t),
                "risk_quantile_mean": float(final_risk_quantiles.mean().item()),
                "risk_quantile_tail_spread": float(
                    (final_risk_quantiles[..., -1] - final_risk_quantiles[..., 0]).mean().item()
                ),
                "risk_replay_size": len(self.risk_replay),
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "optimizer_steps_update": self.optimizer_steps - optimizer_steps_before}

    def train(self, updates: int | None = None, episodes_per_update: int = 64,
              verbose: bool = True, total_env_steps: int | None = None,
              epochs: int = 4, minibatch_episodes: int = 16,
              validate_fn=None, validate_every: int = 25,
              restore_best: bool = True, checkpoint_path=None,
              checkpoint_every: int = 25, on_update=None) -> list[dict]:
        if total_env_steps is not None:
            if total_env_steps <= 0:
                raise ValueError("total_env_steps must be positive")
            remaining_steps = max(total_env_steps - self.total_env_steps, 0)
            updates = math.ceil(remaining_steps / (episodes_per_update * self.cfg.horizon))
            if updates == 0:
                if self._best_model_state is not None and restore_best:
                    self.model.load_state_dict(self._best_model_state)
                return self.training_history
        if updates is None or updates <= 0:
            raise ValueError("updates or total_env_steps must define a positive training budget")
        if episodes_per_update <= 0 or minibatch_episodes <= 0:
            raise ValueError("rollout and minibatch sizes must be positive")

        started = perf_counter()
        for local_update in range(updates):
            base = self.seed * 100000 + self.total_episodes
            sample_started = perf_counter()
            rollouts = self.collect_rollouts(range(base, base + episodes_per_update))
            sample_seconds = perf_counter() - sample_started
            self.total_episodes += episodes_per_update
            self.total_env_steps += episodes_per_update * self.cfg.horizon
            if self.anneal_updates:
                frac = max(1.0 - self.update_count / self.anneal_updates, 0.0)
                for group in self.optimizer.param_groups:
                    group["lr"] = self.base_lr * max(frac, 0.02)
                self.entropy_coef = self.base_entropy_coef * frac
            update_started = perf_counter()
            update_metrics = self.update(
                rollouts, epochs=epochs, minibatch_episodes=minibatch_episodes
            )
            update_seconds = perf_counter() - update_started
            row = {
                "update": self.update_count,
                "episodes": self.total_episodes,
                "env_steps": self.total_env_steps,
                **update_metrics,
                "optimizer_steps": self.optimizer_steps,
                "mask_fallbacks": self.mask_fallbacks,
                "sample_seconds": sample_seconds,
                "update_seconds": update_seconds,
                "env_steps_per_second": episodes_per_update * self.cfg.horizon / sample_seconds,
                "elapsed_seconds": perf_counter() - started,
                "lr": self.optimizer.param_groups[0]["lr"],
                "entropy_coef": self.entropy_coef,
                "val_J0": np.nan,
                "val_CVaR": np.nan,
                "val_reject_rate": np.nan,
                "val_feasible": np.nan,
                "is_best": 0,
                "best_update": np.nan,
            }
            should_validate = (validate_fn is not None
                               and (self.update_count % validate_every == 0
                                    or local_update + 1 == updates))
            if should_validate:
                validation_started = perf_counter()
                validation = validate_fn(self.model)
                score = float(validation["selection_score"])
                row.update({"val_J0": float(validation["J0"]),
                            "val_CVaR": float(validation["CVaR"]),
                            "val_reject_rate": float(validation.get("reject_rate", np.nan)),
                            "validation_seconds": perf_counter() - validation_started,
                            "val_feasible": int(validation.get("feasible", False))})
                if score < self._best_score:
                    self._best_score = score
                    self._best_model_state = copy.deepcopy(self.model.state_dict())
                    self.best_update = self.update_count
                    row["is_best"] = 1
            else:
                row["validation_seconds"] = 0.0
            self.training_history.append(row)
            if on_update is not None:
                on_update(row, self)
            should_checkpoint = (checkpoint_path is not None
                                 and (self.update_count % checkpoint_every == 0
                                      or local_update + 1 == updates))
            if should_checkpoint:
                self.save(checkpoint_path)
            if verbose and ((local_update + 1) % max(1, updates // 5) == 0
                            or local_update == 0):
                print(f"  update {self.update_count:>4} steps={self.total_env_steps:>9} "
                      f"loss={row['loss']:.3f} "
                      f"risk={row['risk_mean']:.3f} cvar={row['cvar_batch']:.3f} "
                      f"lambda={row['lambda_R']:.3f}")
        if self._best_model_state is not None and restore_best:
            self.model.load_state_dict(self._best_model_state)
        for row in self.training_history:
            row["best_update"] = self.best_update if self.best_update is not None else np.nan
        return self.training_history

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "risk_critic_version": self.RISK_CRITIC_VERSION,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "eta": self.eta,
            "risk_multiplier": self.risk_multiplier,
            "risk_multiplier_max": self.risk_multiplier_max,
            "risk_constraint": self.risk_constraint,
            "lambda_lr": self.lambda_lr,
            "risk_warmup": self.risk_warmup,
            "seed": self.seed,
            "n_risk_quantiles": self.n_risk_quantiles,
            "risk_quantile_weight": self.risk_quantile_weight,
            "risk_replay_capacity": self.risk_replay_capacity,
            "risk_replay_episodes": self.risk_replay_episodes,
            "risk_replay_weight": self.risk_replay_weight,
            "risk_scale": self.risk_scale,
            "cvar_alpha": self.cfg.cvar_alpha,
            "risk_target_cap": self.risk_target_cap,
            "recurrent": self.recurrent,
            "config": self.cfg.__dict__,
            "total_episodes": self.total_episodes,
            "total_env_steps": self.total_env_steps,
            "optimizer_steps": self.optimizer_steps,
            "mask_fallbacks": self.mask_fallbacks,
            "update_count": self.update_count,
            "best_update": self.best_update,
            "best_score": self._best_score,
            "best_model": self._best_model_state,
            "risk_replay": self.risk_replay,
            "training_history": self.training_history,
            "torch_rng_state": torch.get_rng_state(),
        }
        if self.device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
            checkpoint["device_rng_state"] = torch.mps.get_rng_state()
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def restore(self, path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if bool(checkpoint["recurrent"]) != self.recurrent:
            raise ValueError("checkpoint recurrent architecture does not match trainer")
        if int(checkpoint.get("n_risk_quantiles", 1)) != self.n_risk_quantiles:
            raise ValueError("checkpoint quantile count does not match trainer")
        if int(checkpoint.get("risk_replay_capacity", self.risk_replay_capacity)) != self.risk_replay_capacity:
            raise ValueError("checkpoint risk replay capacity does not match trainer")
        if checkpoint.get("risk_critic_version", 1) != self.RISK_CRITIC_VERSION:
            raise ValueError("legacy risk critic checkpoint; retrain with risk critic v4")
        if float(checkpoint.get("risk_scale", self.risk_scale)) != self.risk_scale:
            raise ValueError("checkpoint risk scale does not match trainer")
        if float(checkpoint.get("cvar_alpha", self.cfg.cvar_alpha)) != self.cfg.cvar_alpha:
            raise ValueError("checkpoint cvar alpha does not match trainer")
        for key in self.cfg.__dict__:
            # Fields added after a checkpoint was written compare at their default.
            saved = checkpoint["config"].get(key, Config.__dataclass_fields__[key].default)
            if saved != self.cfg.__dict__.get(key):
                raise ValueError(f"checkpoint config mismatch: {key}")
        for key in ("risk_constraint", "lambda_lr", "risk_warmup", "seed",
                    "risk_multiplier_max", "risk_target_cap", "risk_replay_weight",
                    "risk_quantile_weight", "risk_replay_episodes"):
            if checkpoint.get(key) != getattr(self, key):
                raise ValueError(f"checkpoint optimizer protocol mismatch: {key}")
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.eta = float(checkpoint["eta"])
        self.risk_multiplier = float(checkpoint["risk_multiplier"])
        self.total_episodes = int(checkpoint.get("total_episodes", 0))
        self.total_env_steps = int(checkpoint.get("total_env_steps", 0))
        self.optimizer_steps = int(checkpoint.get("optimizer_steps", 0))
        self.mask_fallbacks = int(checkpoint.get("mask_fallbacks", 0))
        self.update_count = int(checkpoint.get("update_count", 0))
        self.best_update = checkpoint.get("best_update")
        self._best_score = float(checkpoint.get("best_score", float("inf")))
        self._best_model_state = checkpoint.get("best_model")
        self.risk_replay = list(checkpoint.get("risk_replay", []))
        self.training_history = list(checkpoint.get("training_history", []))
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if (self.device.type == "mps" and "device_rng_state" in checkpoint
                and hasattr(torch.mps, "set_rng_state")):
            torch.mps.set_rng_state(checkpoint["device_rng_state"])


class LearnedPolicy:
    def __init__(self, model: ActorCritic, device: str = "cpu", greedy: bool = True,
                 force_voi: bool = False):
        self.model = model
        self.device = torch.device(device)
        self.greedy = greedy
        self.force_voi = force_voi
        self.hidden = None

    def reset(self) -> None:
        self.hidden = None

    @torch.no_grad()
    def act(self, decision: Decision, force_probe: bool = False) -> tuple[int, int]:
        obs = torch.as_tensor(decision.observation, device=self.device).view(1, 1, -1)
        sm = torch.as_tensor(decision.schedule_mask, device=self.device).view(1, 1, -1)
        pm = torch.as_tensor(decision.probe_mask, device=self.device).view(1, 1, -1)
        sl, pl, _, _, _, self.hidden = self.model(obs, self.hidden)
        if self.greedy:
            sa = int(sl.masked_fill(~sm, -1e9).argmax(-1).item())
            pa = int(pl.masked_fill(~pm, -1e9).argmax(-1).item())
        else:
            sa = int(_masked_distribution(sl, sm).sample().item())
            pa = int(_masked_distribution(pl, pm).sample().item())
        if force_probe:
            eligible = np.flatnonzero(decision.probe_mask[1:])
            pa = int(eligible[np.argmax(pl.detach().cpu().numpy().reshape(-1)[eligible + 1])]) + 1 \
                if eligible.size else 0
        if self.force_voi:
            eligible = np.flatnonzero(decision.probe_mask[1:])
            pa = (int(eligible[np.argmax(decision.probe_scores[eligible])]) + 1
                  if eligible.size else 0)
        return sa, pa
