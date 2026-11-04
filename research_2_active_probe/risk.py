"""Shared empirical upper-tail risk definitions for training and evaluation."""

import numpy as np


def upper_cvar(values, alpha: float) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    if values.size == 0:
        return 0.0, 0.0
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("risk observations must be a finite one-dimensional array")
    ordered = np.sort(values)
    mass = (1 - alpha) * len(values)
    full = int(np.floor(mass))
    fraction = mass - full
    total = float(ordered[-full:].sum()) if full else 0.0
    if fraction > 0 and full < len(values):
        total += fraction * float(ordered[-full - 1])
    index = min(len(values) - 1, max(0, int(np.ceil(alpha * len(values))) - 1))
    return float(ordered[index]), float(total / mass)


def cvar_cost(values, eta: float, alpha: float):
    """RU terminal cost; eta is fixed within each policy update."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    return eta + np.maximum(np.asarray(values, dtype=float) - eta, 0.0) / (1 - alpha)
