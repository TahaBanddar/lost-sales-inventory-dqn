"""Shared constants, evaluation protocols, and seeding utilities."""

from __future__ import annotations

import numpy as np
import torch

PROBLEM_CONSTANTS = {
    "lam": 5.0,
    "h": 1.0,
    "p_main": 9.0,
    "p_verify": 4.0,
    "q_max": 10,
    "x_max": 30,
    "episode_len": 500,
}

PROTOCOL_CONFIG = {
    "tune": {"seed": 100, "n_periods": 30_000, "n_reps": 2, "burn_in": 0},
    "val": {"seed": 777, "n_periods": 20_000, "n_reps": 2, "burn_in": 0},
    "test": {"seed": 2026, "n_periods": 100_000, "n_reps": 5, "burn_in": 0},
}

ZIPKIN_BENCHMARK_P4 = {1: 4.04, 2: 4.40, 3: 4.60, 4: 4.73}


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
