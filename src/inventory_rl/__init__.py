"""Exact Dynamic Programming and Deep Q-Network agents for Lost-Sales Inventory Control."""

from .baselines import evaluate_policy, paired_crn_comparison, tune_base_stock, tune_capped_base_stock
from .config import PROBLEM_CONSTANTS, PROTOCOL_CONFIG, ZIPKIN_BENCHMARK_P4, set_global_seed
from .dp import (
    TabularInventoryMDP,
    analyze_policy_monotonicity,
    build_policy_transition_matrix,
    build_truncated_poisson,
    compute_stationary_distribution,
    evaluate_tabular_policy_discounted,
    run_discounted_value_iteration,
    run_relative_value_iteration,
    weighted_median,
)
from .dqn import (
    DQNAgent,
    DQNConfig,
    NStepReplayBuffer,
    QNetwork,
    compute_exact_value_diagnostics,
    compute_k_step_centered_reward,
    make_cumulative_config,
    preprocess_state,
    probe_rare_high_inventory_states,
    train_dqn_agent,
)

__all__ = [
    "PROBLEM_CONSTANTS",
    "PROTOCOL_CONFIG",
    "ZIPKIN_BENCHMARK_P4",
    "set_global_seed",
    "evaluate_policy",
    "tune_base_stock",
    "tune_capped_base_stock",
    "paired_crn_comparison",
    "build_truncated_poisson",
    "TabularInventoryMDP",
    "run_relative_value_iteration",
    "run_discounted_value_iteration",
    "build_policy_transition_matrix",
    "compute_stationary_distribution",
    "evaluate_tabular_policy_discounted",
    "analyze_policy_monotonicity",
    "weighted_median",
    "preprocess_state",
    "QNetwork",
    "NStepReplayBuffer",
    "DQNConfig",
    "make_cumulative_config",
    "compute_k_step_centered_reward",
    "DQNAgent",
    "compute_exact_value_diagnostics",
    "probe_rare_high_inventory_states",
    "train_dqn_agent",
]
