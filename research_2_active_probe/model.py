from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import csv

import numpy as np

from research_1_metric import core as research_1_core
from research_1_metric import scenario as research_1_scenario


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    nodes: int = 10
    horizon: int = 48
    delta: float = 60.0
    visibility: float = 0.45
    mask_persistence: float = 0.82
    load_persistence: float = 0.86
    load_level: float = 0.35
    probe_budget: int = 12
    probe_quota: int | None = None
    exact_probe_quota: bool = False
    probe_success: float = 0.86
    probe_delays: tuple[float, ...] = (0.55, 0.30, 0.15)
    base_noise: float = 0.10
    probe_noise: float = 0.025
    belief_samples: int = 48
    chance_epsilon: float = 0.15
    gamma: float = 0.99
    gae_lambda: float = 0.95
    cvar_alpha: float = 0.80
    cvar_limit: float = 0.35
    max_age: int = 12
    workload: str = "synthetic"
    # Trace windows are restricted to this half-open row interval.  Keeping
    # the interval in the config makes train/validation/test separation
    # explicit and reproducible instead of relying on seed arithmetic.
    trace_block_start: int = 0
    trace_block_end: int | None = None
    trace_block_name: str = "default"
    trace_window_stride: int = 0
    # Replay file (absolute, or relative to this package) in the Alibaba jobs
    # schema; None selects the Alibaba file shipped with CloudSimPy.
    trace_file: str | None = None
    # Local execution semantics.  "legacy" reproduces the original runs: local
    # has unlimited capacity and its finish time is the belief estimate that
    # also opens the action, so it is never late.  "queued-observed" is a
    # single local server with its own FIFO queue, true finish times and an
    # admission check on the true local state (the host knows itself).
    # "queued-belief" uses the same server but admits on the node-0 belief.
    local_mode: str = "legacy"
    local_slowdown: float = 1.75
    # Append per-node belief-predicted completion and feasibility probability
    # to the observation (what the min-predicted-finish heuristic reads).
    node_finish_features: bool = False
    # Append a rank-slot block: slot k holds the features of the node that
    # schedule action k places on (decision.ranking[k]), so the schedule head
    # sees the node it selects.  Node-id rows are kept for the probe head,
    # whose actions are indexed by node id.
    ranked_observation: bool = False
    # Pointer-style schedule head over the rank slots (requires
    # ranked_observation): a shared MLP scores every slot from its features
    # and the recurrent context; local/reject/defer keep a linear head.
    pointer_schedule_head: bool = False
    # Arrival process.  ``horizon`` is the number of decision steps.  Task j
    # arrives at step (j // burst_size) * burst_size * arrival_gap, so the
    # defaults (one task per step) reproduce the original environment.  With
    # arrival_gap > 1 or burst_size > 1 there are steps without a task, which
    # makes deferring a task (for example until a probe returns) affordable.
    arrival_gap: int = 1
    burst_size: int = 1
    # Tasks that arrive together in every arrival slot, and decision slots per
    # time step (a step ends after that many controller calls, whether or not a
    # task is waiting).  Scaling both with the node count keeps the per-node
    # load fixed; the defaults reproduce one task and one decision per step.
    arrival_rate: int = 1
    decisions_per_step: int = 1
    # Let the probe head target any node without a probe in flight, instead of
    # only nodes with positive hand-written value of information.
    free_probe_targets: bool = False
    # Belief standard deviations are multiplied by this factor when the chance
    # admission rule samples feasibility; the observation always uses 1.0.
    admission_std_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.admission_std_scale > 0:
            raise ValueError("admission_std_scale must be positive")
        if min(self.arrival_gap, self.burst_size, self.arrival_rate,
               self.decisions_per_step) < 1:
            raise ValueError("arrival_gap, burst_size, arrival_rate and decisions_per_step "
                             "must be at least 1")
        if self.horizon // self.arrival_gap < 1:
            raise ValueError("horizon must cover at least one arrival")

    @property
    def task_count(self) -> int:
        return (self.horizon // self.arrival_gap) * self.arrival_rate

    @property
    def action_count(self) -> int:
        return self.nodes + 3  # rank placements, reject, defer, local

    @property
    def probe_action_count(self) -> int:
        return self.nodes + 1  # no-probe plus one node


@dataclass
class FrozenResearch1:
    ell: np.ndarray
    upper: np.ndarray
    active: np.ndarray
    weights: np.ndarray
    train_seed: int

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        return research_1_core.normalize(raw, self.ell, self.upper, active=self.active)

    def denormalize(self, z: np.ndarray) -> np.ndarray:
        return self.ell + np.clip(z, 0.0, 1.0) * (self.upper - self.ell)


def fit_research_1_interface(seed: int = 20260901, samples: int = 600) -> FrozenResearch1:
    """Fit research-I quantities on an independent window, then freeze them."""
    rng = np.random.default_rng(seed)
    raw, _ = research_1_scenario.generate_nodes(samples, rng)
    public = research_1_scenario.public_mask(
        {"archetype": np.array(["balanced"] * samples), "size": np.ones(samples)},
        rng,
        ratio=0.8,
        mode="random",
    )
    ell, upper, active = research_1_core.fit_bounds(raw[public])
    z = research_1_core.normalize(raw[public], ell, upper, active=active)
    weights, _ = research_1_core.compute_weights(z, active, method="game")
    return FrozenResearch1(ell, upper, active, weights, seed)


ALIBABA_TRACE = (WORKSPACE_ROOT / "CloudSimPy" / "playground" / "Non_DAG" / "jobs_files"
                 / "jobs.csv")


def trace_path(trace_file: str | None = None) -> Path:
    if trace_file is None:
        return ALIBABA_TRACE
    path = Path(trace_file)
    return path if path.is_absolute() else Path(__file__).resolve().parent / path


@lru_cache(maxsize=4)
def _trace_rows(trace_file: str | None = None) -> tuple[dict, ...]:
    with trace_path(trace_file).open(newline="", encoding="utf-8") as handle:
        return tuple(csv.DictReader(handle))


def trace_row_count(trace_file: str | None = None) -> int:
    """Return the number of rows in the replay trace."""
    return len(_trace_rows(trace_file))


def trace_blocks(horizon: int, trace_file: str | None = None) -> dict[str, tuple[int, int]]:
    """Return deterministic, non-overlapping row blocks for trace replay.

    Blocks are disjoint at the raw trace row level, so no task window can
    overlap a window drawn from another split.  The small minimum block size
    check catches accidental use with an unusually long horizon.
    """
    total = trace_row_count(trace_file)
    train_end = int(total * 0.60)
    validation_end = int(total * 0.80)
    blocks = {
        "train": (0, train_end),
        "validation": (train_end, validation_end),
        "test": (validation_end, total),
    }
    for name, (start, end) in blocks.items():
        if end - start < horizon:
            raise ValueError(f"trace block {name!r} is shorter than horizon={horizon}")
    return blocks


def _trace_calibrated_tasks(seed: int, cfg: Config, rng) -> list:
    """Map an Alibaba trace window onto the Research-I physical task schema.

    The trace supplies relative duration, CPU, memory and parallelism. Accelerator
    class and network/I/O composition remain the Research-I task profile, because
    the public trace has no synchronized GPU/NPU/network measurements.
    """
    rows = _trace_rows(cfg.trace_file)
    block_start = int(cfg.trace_block_start)
    block_end = len(rows) if cfg.trace_block_end is None else int(cfg.trace_block_end)
    if not (0 <= block_start < block_end <= len(rows)):
        raise ValueError(
            f"invalid trace block [{block_start}, {block_end}) for {len(rows)} rows"
        )
    count = cfg.task_count
    stride = int(cfg.trace_window_stride) or count
    if stride < count:
        raise ValueError("trace_window_stride must be zero or at least the task count")
    window_count = 1 + (block_end - block_start - count) // stride
    if window_count <= 0:
        raise ValueError("trace block must contain at least one complete episode window")
    start = block_start + (int(seed) % window_count) * stride
    window = rows[start:start + count]
    tasks = research_1_scenario.generate_tasks(count, rng, mix="mixed")
    for task, row in zip(tasks, window):
        duration = max(float(row["duration"]), 0.1)
        cpu = max(float(row["cpu"]), 0.05)
        memory = max(float(row["memory"]), 1e-4)
        instances = max(int(row["instances_num"]), 1)
        duration_scale = float(np.clip(duration / 80.0, 0.20, 5.0))
        parallel_scale = float(np.clip(np.log1p(instances) / 3.0, 0.35, 2.5))
        work_scale = duration_scale * np.sqrt(cpu) * np.sqrt(parallel_scale)
        for name in ("work_cpu", "work_gpu", "work_npu", "mem_traffic"):
            setattr(task, name, getattr(task, name) * work_scale)
        task.bits_in *= parallel_scale
        task.bits_out *= parallel_scale
        task.io_mb *= parallel_scale
        task.mem_req *= float(np.clip(memory / 0.01, 0.5, 2.5))
        task.deadline = max(task.deadline * np.sqrt(duration_scale), 2.0 * duration)
    return tasks


def generate_episode(seed: int, cfg: Config):
    rng = np.random.default_rng(seed)
    raw, meta = research_1_scenario.generate_nodes(cfg.nodes, rng)
    if cfg.workload == "synthetic":
        tasks = research_1_scenario.generate_tasks(cfg.task_count, rng, mix="mixed")
    elif cfg.workload == "alibaba-trace":
        tasks = _trace_calibrated_tasks(seed, cfg, rng)
    else:
        raise ValueError(f"unknown workload: {cfg.workload!r}")
    return raw, meta, tasks


INDICATORS = research_1_scenario.INDICATORS
IDX = research_1_scenario.IDX
true_time = research_1_scenario.true_time
hard_requirements = research_1_scenario.hard_requirements
demand_anchor = research_1_core.demand_anchor
