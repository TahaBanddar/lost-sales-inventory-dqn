"""Exact tabular MDP construction, Relative/Discounted Value Iteration, and policy evaluation."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.stats as stats


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute the weighted median of 1D values under non-negative weights."""
    values = np.asarray(values, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / float(weights.sum())
    return float(values[order[np.searchsorted(cumulative, 0.5, side="left")]])


def build_truncated_poisson(
    lam: float = 5.0,
    tail_tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build truncated Poisson demand support `[0..d_max]` with tail probability merged at `d_max`."""
    d_max = 0
    while float(stats.poisson.sf(d_max - 1, lam)) >= tail_tol:
        d_max += 1
    d_vals = np.arange(d_max + 1, dtype=np.int64)
    prob_d = np.empty(d_max + 1, dtype=np.float64)
    if d_max > 0:
        prob_d[:-1] = stats.poisson.pmf(np.arange(d_max), lam)
    prob_d[-1] = 1.0 - float(np.sum(prob_d[:-1]))
    prob_d[-1] += 1.0 - float(np.sum(prob_d))
    return d_vals, prob_d


class TabularInventoryMDP:
    """Exact tabular representation of the Lost-Sales Inventory MDP for lead time `L <= 4`."""

    def __init__(
        self,
        L: int,
        p: float = 9.0,
        h: float = 1.0,
        lam: float = 5.0,
        q_max: int = 10,
        x_max: int = 30,
        tail_tol: float = 1e-7,
    ):
        assert 1 <= L <= 4, f"Exact tabular DP is intended for L <= 4 (got L={L})."
        self.L = int(L)
        self.p = float(p)
        self.h = float(h)
        self.lam = float(lam)
        self.q_max = int(q_max)
        self.x_max = int(x_max)
        self.n_actions = self.q_max + 1

        self.dims = (self.x_max + 1,) + (self.q_max + 1,) * (self.L - 1)
        self.n_states = int(np.prod(self.dims))
        self.strides = np.cumprod((1,) + self.dims[::-1][:-1])[::-1].astype(np.int64)

        self.d_vals, self.prob_d = build_truncated_poisson(self.lam, tail_tol=tail_tol)
        self.d_max = int(self.d_vals[-1])

        grid = np.indices(self.dims, dtype=np.int64)
        self.states = grid.reshape(self.L, -1).T.copy()
        self.c_bar = self._build_expected_cost()
        self._build_transitions()

    def state_to_index(self, state: np.ndarray) -> np.ndarray:
        """Convert state array `(..., L)` to flat state index in `[0, n_states - 1]`."""
        return np.tensordot(np.asarray(state, dtype=np.int64), self.strides, axes=([-1], [0]))

    def index_to_state(self, idx: int) -> np.ndarray:
        """Convert flat index `idx` to raw state vector of length `L`."""
        return self.states[idx].copy()

    def _build_expected_cost(self) -> np.ndarray:
        x = np.arange(self.x_max + 1, dtype=np.float64)[:, None]
        d = self.d_vals.astype(np.float64)[None, :]
        costs = self.h * np.maximum(x - d, 0.0) + self.p * np.maximum(d - x, 0.0)
        c_x = costs @ self.prob_d
        return c_x[self.states[:, 0]].astype(np.float64)

    def _build_transitions(self) -> None:
        x = self.states[:, 0]
        d = self.d_vals
        if self.L == 1:
            x_next = np.minimum(
                np.maximum(x[:, None, None] - d[None, None, :], 0)
                + np.arange(self.n_actions)[None, :, None],
                self.x_max,
            )
            self.next_idx_L1 = x_next.astype(np.int64)
            self.base_next_idx = None
            self.base_group_idx = None
        else:
            x_next = np.minimum(
                np.maximum(x[:, None] - d[None, :], 0) + self.states[:, 1, None],
                self.x_max,
            )
            base_idx = x_next.astype(np.int64) * self.strides[0]
            for old_coord in range(2, self.L):
                base_idx += self.states[:, old_coord, None] * self.strides[old_coord - 1]
            self.base_next_idx = base_idx.astype(np.int64)
            self.base_group_idx = (self.base_next_idx // self.n_actions).astype(np.int64)
            self.next_idx_L1 = None

    def next_state_index(self, state_idx: int, action: int, demand_index: int) -> int:
        state_idx, action, demand_index = int(state_idx), int(action), int(demand_index)
        if self.L == 1:
            return int(self.next_idx_L1[state_idx, action, demand_index])
        return int(self.base_next_idx[state_idx, demand_index] + action)

    def expected_next_value(self, V: np.ndarray) -> np.ndarray:
        """Compute `E_D[V(s_{t+1}) | s_t = s, q_t = a]` of shape `(n_states, n_actions)`."""
        V = np.asarray(V, dtype=np.float64)
        if self.L == 1:
            return V[self.next_idx_L1] @ self.prob_d
        v_grouped = V.reshape(-1, self.n_actions)
        result = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        for demand_idx, probability in enumerate(self.prob_d):
            if probability > 0.0:
                result += probability * v_grouped[self.base_group_idx[:, demand_idx]]
        return result


def run_relative_value_iteration(
    mdp: TabularInventoryMDP,
    tol: float = 1e-9,
    max_iter: int = 10_000,
    ref_state_idx: int = 0,
) -> Dict[str, Any]:
    """Vectorized Relative Value Iteration (RVI) for exact average cost `g*` and policy `pi*`."""
    t0 = time.perf_counter()
    h_val = np.zeros(mdp.n_states, dtype=np.float64)
    g_star = 0.0
    span = float("inf")

    for it in range(1, max_iter + 1):
        q_cost = mdp.c_bar[:, None] + mdp.expected_next_value(h_val)
        th = np.min(q_cost, axis=1)
        g_star = float(th[ref_state_idx])
        h_new = th - g_star
        diff = h_new - h_val
        span = float(np.max(diff) - np.min(diff))
        h_val = h_new
        if span < tol:
            break
    else:
        raise RuntimeError(
            f"Relative value iteration did not converge in {max_iter} iterations; span={span:.3e}"
        )

    q_cost = mdp.c_bar[:, None] + mdp.expected_next_value(h_val)
    pi_star = np.argmin(q_cost, axis=1).astype(np.int64)
    return {
        "g_star": g_star,
        "h_star": h_val,
        "Q_cost_star": q_cost,
        "pi_star": pi_star,
        "iterations": it,
        "span": span,
        "runtime_sec": time.perf_counter() - t0,
    }


def run_discounted_value_iteration(
    mdp: TabularInventoryMDP,
    gamma: float = 0.99,
    tol: float = 1e-9,
    max_iter: int = 50_000,
) -> Dict[str, Any]:
    """Vectorized Discounted Value Iteration (reward `r = -cost` convention)."""
    t0 = time.perf_counter()
    v_val = np.zeros(mdp.n_states, dtype=np.float64)

    for it in range(1, max_iter + 1):
        q_val = -mdp.c_bar[:, None] + gamma * mdp.expected_next_value(v_val)
        v_new = np.max(q_val, axis=1)
        residual = float(np.max(np.abs(v_new - v_val)))
        v_val = v_new
        if residual < tol:
            break
    else:
        raise RuntimeError(
            f"Discounted value iteration did not converge in {max_iter} iterations; residual={residual:.3e}"
        )

    q_val = -mdp.c_bar[:, None] + gamma * mdp.expected_next_value(v_val)
    v_val = np.max(q_val, axis=1)
    pi_gamma = np.argmax(q_val, axis=1).astype(np.int64)
    q_sorted = np.sort(q_val, axis=1)
    action_gap = q_sorted[:, -1] - q_sorted[:, -2]

    return {
        "gamma": gamma,
        "Q_star": q_val,
        "V_star": v_val,
        "pi_star": pi_gamma,
        "action_gap": action_gap,
        "iterations": it,
        "runtime_sec": time.perf_counter() - t0,
    }


def build_policy_transition_matrix(
    mdp: TabularInventoryMDP,
    pi_table: np.ndarray,
) -> sp.csr_matrix:
    """Build sparse row-stochastic Markov transition matrix induced by deterministic `pi_table`."""
    pi_table = np.asarray(pi_table, dtype=np.int64)
    state_ids = np.arange(mdp.n_states, dtype=np.int64)
    if mdp.L == 1:
        next_states = mdp.next_idx_L1[state_ids, pi_table, :]
    else:
        next_states = mdp.base_next_idx + pi_table[:, None]
    n_demands = len(mdp.prob_d)
    row_ids = np.repeat(state_ids, n_demands)
    col_ids = np.asarray(next_states, dtype=np.int64).reshape(-1)
    probabilities = np.broadcast_to(mdp.prob_d, (mdp.n_states, n_demands)).reshape(-1)
    mat = sp.csr_matrix((probabilities, (row_ids, col_ids)), shape=(mdp.n_states, mdp.n_states))
    mat.sum_duplicates()
    return mat


def compute_stationary_distribution(
    mdp: TabularInventoryMDP,
    pi_table: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 20_000,
) -> Tuple[np.ndarray, float]:
    """Compute stationary distribution `mu` and exact average cost `g^pi` via power iteration."""
    p_transpose = build_policy_transition_matrix(mdp, pi_table).transpose().tocsr()
    mu = np.zeros(mdp.n_states, dtype=np.float64)
    initial_state = np.zeros(mdp.L, dtype=np.int64)
    initial_state[0] = 10
    mu[int(mdp.state_to_index(initial_state))] = 1.0

    error = float("inf")
    for _ in range(max_iter):
        mu_next = np.asarray(p_transpose @ mu, dtype=np.float64).ravel()
        mu_next /= float(mu_next.sum())
        error = float(np.sum(np.abs(mu_next - mu)))
        mu = mu_next
        if error < tol:
            break
    else:
        raise RuntimeError(
            f"Stationary distribution did not converge in {max_iter} iterations; L1 error={error:.3e}"
        )
    return mu, float(np.dot(mu, mdp.c_bar))


def evaluate_tabular_policy_discounted(
    mdp: TabularInventoryMDP,
    pi_table: np.ndarray,
    gamma: float = 0.99,
    tol: float = 1e-9,
    max_iter: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact `V^pi_gamma(s)` and `Q^pi_gamma(s, a)` for a deterministic tabular policy."""
    pi_table = np.asarray(pi_table, dtype=np.int64)
    p_pi = build_policy_transition_matrix(mdp, pi_table)
    v_pi = np.zeros(mdp.n_states, dtype=np.float64)
    residual = float("inf")
    for _ in range(max_iter):
        v_new = -mdp.c_bar + gamma * (p_pi @ v_pi)
        residual = float(np.max(np.abs(v_new - v_pi)))
        v_pi = v_new
        if residual < tol:
            break
    else:
        raise RuntimeError(
            f"Discounted policy evaluation did not converge in {max_iter} iterations; residual={residual:.3e}"
        )
    q_pi = -mdp.c_bar[:, None] + gamma * mdp.expected_next_value(v_pi)
    return v_pi, q_pi


def analyze_policy_monotonicity(
    mdp: TabularInventoryMDP,
    pi_table: np.ndarray,
) -> Dict[str, Any]:
    """Check coordinate-wise monotonicity, `[-1, 0]` slope bounds, and pipeline-age sensitivities."""
    assert mdp.L == 4, "Monotonicity analysis expects L = 4."
    q_grid = pi_table.reshape(mdp.dims)
    axis_names = [
        "on_hand_inventory",
        "oldest_pipeline_order",
        "middle_pipeline_order",
        "newest_pipeline_order",
    ]
    results: Dict[str, Any] = {}
    sensitivities = []
    for axis, name in enumerate(axis_names):
        differences = np.diff(q_grid, axis=axis).astype(np.float64)
        sensitivity = float(np.mean(np.abs(differences)))
        sensitivities.append(sensitivity)
        results[name] = {
            "nonincreasing": bool(np.all(differences <= 0)),
            "slope_in_minus1_0": bool(np.all((differences >= -1) & (differences <= 0))),
            "mean_absolute_sensitivity": sensitivity,
            "min_difference": float(np.min(differences)),
            "max_difference": float(np.max(differences)),
            "nonincreasing_violation_count": int(np.count_nonzero(differences > 0)),
            "slope_bound_violation_count": int(np.count_nonzero((differences < -1) | (differences > 0))),
        }
    results["sensitivity_order_matches_theory"] = bool(
        all(sensitivities[i] >= sensitivities[i + 1] for i in range(3))
    )
    results["axis_sensitivities"] = dict(zip(axis_names, sensitivities))
    return results
