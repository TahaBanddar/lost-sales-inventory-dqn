"""Classical heuristic baselines and CRN evaluation wrappers."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from hw2kit.inventory import (
    base_stock_policy,
    capped_base_stock_policy,
    evaluate_policy as _official_evaluate_policy,
)

from .config import PROBLEM_CONSTANTS, PROTOCOL_CONFIG


def evaluate_policy(*args, **kwargs) -> Dict[str, Any]:
    """Wrap `hw2kit.inventory.evaluate_policy` to return a structured metrics dictionary."""
    result = _official_evaluate_policy(*args, **kwargs)
    n_reps = int(kwargs.get("n_reps", 5))
    if kwargs.get("return_batches", False):
        (mean_cost, se_cost), batches = result
        batches_arr = np.asarray(batches, dtype=np.float64).ravel()
        std_cost = float(np.std(batches_arr, ddof=1)) if n_reps > 1 else 0.0
        return {
            "mean_cost": float(mean_cost),
            "se_cost": float(se_cost),
            "std_cost": std_cost,
            "batches": batches_arr,
        }
    mean_cost, se_cost = result
    std_cost = float(se_cost) * np.sqrt(n_reps) if n_reps > 1 else 0.0
    return {
        "mean_cost": float(mean_cost),
        "se_cost": float(se_cost),
        "std_cost": std_cost,
    }


def tune_base_stock(
    L: int,
    p: float = 9.0,
    s_grid: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Grid-search optimal target inventory position `S` on the tuning split."""
    if s_grid is None:
        s_grid = list(range(0, 10 * (L + 1) + 5))

    best_s = None
    best_tune_mean = float("inf")
    best_tune_se = 0.0
    grid_history = []
    tune_cfg = PROTOCOL_CONFIG["tune"]

    for s_level in s_grid:
        policy = base_stock_policy(S=s_level, q_max=PROBLEM_CONSTANTS["q_max"])
        result = evaluate_policy(policy, L=L, p=p, **tune_cfg)
        mean_cost = float(result["mean_cost"])
        se_cost = float(result["se_cost"])
        grid_history.append((int(s_level), mean_cost, se_cost))
        if mean_cost < best_tune_mean:
            best_s = int(s_level)
            best_tune_mean = mean_cost
            best_tune_se = se_cost

    return {
        "L": L,
        "p": p,
        "best_S": best_s,
        "tune_mean": best_tune_mean,
        "tune_se": best_tune_se,
        "policy": base_stock_policy(best_s) if best_s is not None else None,
        "grid_history": grid_history,
    }


def tune_capped_base_stock(
    L: int,
    p: float = 9.0,
    s_grid: Optional[List[int]] = None,
    cap_grid: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Grid-search optimal `(S, cap)` pair for the capped base-stock policy on the tuning split."""
    if s_grid is None:
        s_grid = list(range(0, 10 * (L + 1) + 5))
    if cap_grid is None:
        cap_grid = list(range(1, 11))

    best_params = (None, None)
    best_tune_mean = float("inf")
    best_tune_se = 0.0
    grid_history = []
    tune_cfg = PROTOCOL_CONFIG["tune"]

    for s_level in s_grid:
        for cap in cap_grid:
            policy = capped_base_stock_policy(
                S=s_level, cap=cap, q_max=PROBLEM_CONSTANTS["q_max"]
            )
            result = evaluate_policy(policy, L=L, p=p, **tune_cfg)
            mean_cost = float(result["mean_cost"])
            se_cost = float(result["se_cost"])
            grid_history.append((int(s_level), int(cap), mean_cost, se_cost))
            if mean_cost < best_tune_mean:
                best_params = (int(s_level), int(cap))
                best_tune_mean = mean_cost
                best_tune_se = se_cost

    best_s, best_cap = best_params
    return {
        "L": L,
        "p": p,
        "best_S": best_s,
        "best_cap": best_cap,
        "tune_mean": best_tune_mean,
        "tune_se": best_tune_se,
        "policy": capped_base_stock_policy(best_s, best_cap) if best_s is not None else None,
        "grid_history": grid_history,
    }


def paired_crn_comparison(
    policy_a: Callable[[np.ndarray], int],
    policy_b: Callable[[np.ndarray], int],
    L: int,
    p: float = 9.0,
    seed: int = 2026,
    n_periods: int = 100_000,
    n_reps: int = 5,
) -> Dict[str, Any]:
    """Compare two policies under Common Random Numbers (CRN) and compute paired SE."""
    kwargs = {
        "L": L,
        "p": p,
        "seed": seed,
        "n_periods": n_periods,
        "n_reps": n_reps,
        "burn_in": 0,
        "return_batches": True,
    }
    result_a = evaluate_policy(policy_a, **kwargs)
    result_b = evaluate_policy(policy_b, **kwargs)
    batches_a = np.asarray(result_a["batches"], dtype=np.float64)
    batches_b = np.asarray(result_b["batches"], dtype=np.float64)
    diffs = batches_a - batches_b
    return {
        "mean_cost_a": float(np.mean(batches_a)),
        "se_cost_a": float(np.std(batches_a, ddof=1) / np.sqrt(n_reps)) if n_reps > 1 else 0.0,
        "mean_cost_b": float(np.mean(batches_b)),
        "se_cost_b": float(np.std(batches_b, ddof=1) / np.sqrt(n_reps)) if n_reps > 1 else 0.0,
        "diff_mean": float(np.mean(diffs)),
        "diff_se": float(np.std(diffs, ddof=1) / np.sqrt(n_reps)) if n_reps > 1 else 0.0,
        "diffs": diffs,
        "batches_a": batches_a,
        "batches_b": batches_b,
    }
