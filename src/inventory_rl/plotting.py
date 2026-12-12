"""Visualization utilities for DP scaling, validation curves, and policy structure."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .dp import TabularInventoryMDP


def plot_dp_scaling(
    scaling_rows: List[Dict[str, Any]],
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot exact DP state-space growth and RVI runtime with L=8 extrapolation."""
    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    measured_l = [r["L"] for r in scaling_rows[:4]]
    measured_states = [r["states"] for r in scaling_rows[:4]]
    measured_times = [r["runtime_sec"] for r in scaling_rows[:4]]

    ax1.plot(measured_l, measured_states, marker="o", label="Measured states")
    if len(scaling_rows) > 4:
        ax1.plot(
            [scaling_rows[3]["L"], scaling_rows[4]["L"]],
            [scaling_rows[3]["states"], scaling_rows[4]["states"]],
            linestyle="--",
            marker="o",
            label="L=8 state-count extrapolation",
        )
    ax1.set_yscale("log")
    ax1.set_xlabel("Lead time L")
    ax1.set_ylabel("Number of states (log scale)")

    ax2 = ax1.twinx()
    ax2.plot(measured_l, measured_times, marker="s", label="Measured RVI time")
    if len(scaling_rows) > 4:
        ax2.plot(
            [scaling_rows[3]["L"], scaling_rows[4]["L"]],
            [scaling_rows[3]["runtime_sec"], scaling_rows[4]["runtime_sec"]],
            linestyle=":",
            marker="s",
            label="L=8 runtime extrapolation",
        )
    ax2.set_ylabel("RVI runtime (s)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax1.set_title("Exact DP scaling for p=9 (L=8 is extrapolated)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_policy_structure_comparison(
    mdp: TabularInventoryMDP,
    pi_star: np.ndarray,
    pi_learned: Optional[np.ndarray] = None,
    mu_star: Optional[np.ndarray] = None,
    fixed_recent_orders: Tuple[int, int] = (4, 4),
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot 2D slices of optimal policy `q*`, learned DQN policy, and log visitation frequency."""
    assert mdp.L == 4, "Policy slice plot expects L = 4."
    q2_fix, q1_fix = fixed_recent_orders
    pi_star_grid = pi_star.reshape(mdp.dims)[:, :, q2_fix, q1_fix]

    n_cols = 1 + (1 if pi_learned is not None else 0) + (1 if mu_star is not None else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.5 * n_cols, 4.6), constrained_layout=True)
    if n_cols == 1:
        axes = [axes]

    im0 = axes[0].imshow(pi_star_grid.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=10)
    axes[0].set_title(f"Optimal Policy $q^*(x_t, q_{{t-3}})$ ($q_{{t-2}}={q2_fix}, q_{{t-1}}={q1_fix}$)")
    axes[0].set_xlabel("On-hand Inventory $x_t$")
    axes[0].set_ylabel("Oldest Pipeline Order $q_{t-3}$")
    fig.colorbar(im0, ax=axes[0], label="Order Quantity")

    col_idx = 1
    if pi_learned is not None:
        pi_hat_grid = pi_learned.reshape(mdp.dims)[:, :, q2_fix, q1_fix]
        im1 = axes[col_idx].imshow(pi_hat_grid.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=10)
        axes[col_idx].set_title("Learned DQN Policy $\\hat{q}(x_t, q_{t-3})$")
        axes[col_idx].set_xlabel("On-hand Inventory $x_t$")
        axes[col_idx].set_ylabel("Oldest Pipeline Order $q_{t-3}$")
        fig.colorbar(im1, ax=axes[col_idx], label="Order Quantity")
        col_idx += 1

    if mu_star is not None:
        mu_slice = mu_star.reshape(mdp.dims)[:, :, q2_fix, q1_fix]
        log_mu = np.log10(np.maximum(mu_slice, 1e-12))
        im2 = axes[col_idx].imshow(log_mu.T, origin="lower", aspect="auto", cmap="magma")
        axes[col_idx].set_title("Log10 Visitation Frequency $\\log_{10} \\mu^{\\pi^*}(s)$")
        axes[col_idx].set_xlabel("On-hand Inventory $x_t$")
        axes[col_idx].set_ylabel("Oldest Pipeline Order $q_{t-3}$")
        fig.colorbar(im2, ax=axes[col_idx], label="$\\log_{10} \\mu(s)$")

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_validation_curve(
    variant: str,
    lead_time: int,
    steps: np.ndarray,
    mean_curve: np.ndarray,
    sd_curve: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot validation average cost curve with optional ±1 SD band."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(steps, mean_curve, marker="o", label=f"{variant}, L={lead_time}")
    if sd_curve is not None:
        ax.fill_between(
            steps,
            mean_curve - sd_curve,
            mean_curve + sd_curve,
            alpha=0.2,
            label="±1 SD across seeds",
        )
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Validation average cost")
    ax.set_title(f"Validation curve: {variant}, L={lead_time}")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)
