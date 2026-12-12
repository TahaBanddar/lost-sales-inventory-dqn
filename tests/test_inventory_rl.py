"""Unit and integration tests for Exact DP, n-step replay, reward centering, and DQN."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hw2kit.inventory import transition
from inventory_rl.config import ZIPKIN_BENCHMARK_P4
from inventory_rl.dp import (
    TabularInventoryMDP,
    evaluate_tabular_policy_discounted,
    run_discounted_value_iteration,
    run_relative_value_iteration,
)
from inventory_rl.dqn import (
    NStepReplayBuffer,
    compute_k_step_centered_reward,
    make_cumulative_config,
    train_dqn_agent,
)


def test_vectorized_transitions_match_kit() -> None:
    mdp = TabularInventoryMDP(L=3, p=9.0)
    rng = np.random.default_rng(42)
    for _ in range(50):
        idx = int(rng.integers(0, mdp.n_states))
        s = mdp.index_to_state(idx)
        q = int(rng.integers(0, mdp.n_actions))
        d = int(rng.integers(0, mdp.d_max + 1))
        s_next_kit = transition(s, q, d, mdp.x_max)
        assert mdp.next_state_index(idx, q, d) == int(mdp.state_to_index(s_next_kit))


def test_zipkin_relative_value_iteration_benchmarks() -> None:
    for lead_time, g_published in ZIPKIN_BENCHMARK_P4.items():
        mdp = TabularInventoryMDP(L=lead_time, p=4.0)
        res = run_relative_value_iteration(mdp, tol=1e-9)
        assert abs(res["g_star"] - g_published) < 0.01


def test_discounted_vi_bellman_residual_and_policy_eval() -> None:
    mdp = TabularInventoryMDP(L=2, p=9.0)
    vi_res = run_discounted_value_iteration(mdp, gamma=0.95, tol=1e-10)
    q_star, v_star, pi_star = vi_res["Q_star"], vi_res["V_star"], vi_res["pi_star"]
    _, q_pi = evaluate_tabular_policy_discounted(mdp, pi_star, gamma=0.95, tol=1e-10)
    bellman_res = np.max(np.abs(q_star - (-mdp.c_bar[:, None] + 0.95 * mdp.expected_next_value(v_star))))
    assert bellman_res < 1e-8
    assert np.max(np.abs(q_pi - q_star)) < 1e-7


def test_n_step_truncation_flush() -> None:
    buf = NStepReplayBuffer(capacity=100, state_dim=2, n_step=4, gamma=0.99)
    dummy_s = np.zeros(2, dtype=np.float32)
    for step_i in range(5):
        buf.push(dummy_s, action=1, reward=-2.0, next_state=dummy_s + 1.0, truncated=(step_i == 4))
    assert len(buf) == 5
    assert buf.k_steps[:5].tolist() == [4, 4, 3, 2, 1]
    assert len(buf.n_step_queue) == 0


def test_reward_centering_k_step_shift() -> None:
    gamma, r_bar, kappa = 0.99, -5.2, 10.0
    raw_ret = torch.tensor([-12.0, -35.0], dtype=torch.float32)
    k_vec = torch.tensor([1, 3], dtype=torch.int64)
    uncentered = compute_k_step_centered_reward(raw_ret, k_vec, gamma, r_bar=0.0, kappa=kappa)
    centered = compute_k_step_centered_reward(raw_ret, k_vec, gamma, r_bar=r_bar, kappa=kappa)
    actual_shift = (centered - uncentered).numpy()
    expected_shift = np.array([-r_bar * (1.0 - gamma ** k) / (kappa * (1.0 - gamma)) for k in (1, 3)])
    assert np.allclose(actual_shift, expected_shift, atol=1e-6)


def test_dqn_smoke_training_step() -> None:
    cfg = make_cumulative_config("F", L=2, p=9.0)
    cfg.total_steps = 200
    cfg.eval_interval = 200
    cfg.learning_starts = 50
    cfg.batch_size = 16
    out = train_dqn_agent(cfg, seed=0)
    assert out["last_step"] == 200
    assert len(out["training_losses"]) > 0
