"""Unified DQN agent supporting Configs A–F, n-step replay, diagnostics, and probing."""

from __future__ import annotations

import copy
import os
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hw2kit.inventory import LostSalesEnv

from .baselines import evaluate_policy
from .config import PROTOCOL_CONFIG, set_global_seed
from .dp import TabularInventoryMDP, evaluate_tabular_policy_discounted


def preprocess_state(
    state: np.ndarray,
    L: int,
    use_ip_feature: bool = False,
) -> np.ndarray:
    """Normalize raw state `s` by 10, optionally appending `IP_t / (10 * L)`."""
    state = np.asarray(state, dtype=np.float32)
    s_norm = state / 10.0
    if not use_ip_feature:
        return s_norm.astype(np.float32, copy=False)
    ip_norm = np.sum(state, axis=-1, keepdims=True, dtype=np.float32) / (10.0 * L)
    return np.concatenate((s_norm, ip_norm), axis=-1).astype(np.float32, copy=False)


class QNetwork(nn.Module):
    """Two-layer 128-unit ReLU MLP supporting standard and Dueling Q-heads."""

    def __init__(
        self,
        input_dim: int,
        n_actions: int = 11,
        hidden_dim: int = 128,
        dueling: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.n_actions = n_actions
        self.dueling = dueling

        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        if self.dueling:
            self.value_head = nn.Linear(hidden_dim, 1)
            self.advantage_head = nn.Linear(hidden_dim, n_actions)
        else:
            self.q_head = nn.Linear(hidden_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        if not self.dueling:
            return self.q_head(h)
        value = self.value_head(h)
        advantage = self.advantage_head(h)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class NStepReplayBuffer:
    """Circular replay buffer with an n-step sliding window that flushes partial returns on truncation."""

    def __init__(
        self,
        capacity: int = 200_000,
        state_dim: int = 4,
        n_step: int = 1,
        gamma: float = 0.99,
    ):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.n_step = int(n_step)
        self.gamma = float(gamma)

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.raw_n_returns = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.k_steps = np.zeros(self.capacity, dtype=np.int64)

        self.ptr = 0
        self.size = 0
        self.n_step_queue: deque = deque()

    def _store_transition(
        self,
        s: np.ndarray,
        a: int,
        raw_ret: float,
        s_next: np.ndarray,
        k: int,
    ) -> None:
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.raw_n_returns[self.ptr] = raw_ret
        self.next_states[self.ptr] = s_next
        self.k_steps[self.ptr] = k
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _flush_oldest(self, k: int) -> None:
        window = list(self.n_step_queue)[:k]
        raw_return = sum((self.gamma ** i) * item[2] for i, item in enumerate(window))
        self._store_transition(window[0][0], window[0][1], raw_return, window[-1][3], k)
        self.n_step_queue.popleft()

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        truncated: bool,
    ) -> None:
        """Append a 1-step transition and flush `n_step` (or all partial `k`-step on truncation)."""
        self.n_step_queue.append(
            (
                np.asarray(state, dtype=np.float32).copy(),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32).copy(),
            )
        )
        if len(self.n_step_queue) >= self.n_step:
            self._flush_oldest(self.n_step)
        if truncated:
            while self.n_step_queue:
                self._flush_oldest(len(self.n_step_queue))

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return {
            "states": torch.from_numpy(self.states[idxs]),
            "actions": torch.from_numpy(self.actions[idxs]),
            "raw_returns": torch.from_numpy(self.raw_n_returns[idxs]),
            "next_states": torch.from_numpy(self.next_states[idxs]),
            "k_steps": torch.from_numpy(self.k_steps[idxs]),
        }

    def __len__(self) -> int:
        return self.size


@dataclass
class DQNConfig:
    """Hyperparameters and cumulative ablation flags for Configs A–F."""

    name: str = "A"
    L: int = 4
    p: float = 9.0

    double_dqn: bool = False
    reward_centering: bool = False
    kappa: float = 1.0
    dueling: bool = False
    n_step: int = 1
    use_ip_feature: bool = False
    use_ema: bool = False
    ema_tau: float = 0.999

    hidden_dim: int = 128
    lr: float = 3e-4
    batch_size: int = 128
    buffer_capacity: int = 200_000
    gamma: float = 0.99
    eta_rbar: float = 1e-3
    max_grad_norm: float = 10.0
    target_update_freq: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000
    learning_starts: int = 5_000
    total_steps: int = 200_000
    eval_interval: int = 20_000


def make_cumulative_config(variant: str, L: int = 4, p: float = 9.0) -> DQNConfig:
    """Build cumulative DQN configuration (`A` through `F`) for lead time `L`."""
    variant = variant.upper().strip()
    assert variant in {"A", "B", "C", "D", "E", "F"}, f"Unknown variant: {variant}"

    budgets = {2: (150_000, 15_000), 4: (200_000, 20_000), 8: (300_000, 30_000)}
    total_steps, eval_interval = budgets.get(L, (200_000, 20_000))

    cfg = DQNConfig(
        name=variant,
        L=L,
        p=p,
        total_steps=total_steps,
        eval_interval=eval_interval,
    )
    if variant in {"B", "C", "D", "E", "F"}:
        cfg.double_dqn = True
    if variant in {"C", "D", "E", "F"}:
        cfg.reward_centering = True
        cfg.kappa = 10.0
    if variant in {"D", "E", "F"}:
        cfg.dueling = True
    if variant in {"E", "F"}:
        cfg.n_step = L + 1
    if variant == "F":
        cfg.use_ip_feature = True
        cfg.use_ema = True
        cfg.lr = 1e-4
        cfg.batch_size = 256
    return cfg


def compute_k_step_centered_reward(
    raw_k_return: torch.Tensor,
    k_steps: torch.Tensor,
    gamma: float,
    r_bar: float,
    kappa: float,
) -> torch.Tensor:
    """Compute centered and scaled k-step return `(raw_k_return - r_bar * (1 - gamma^k) / (1 - gamma)) / kappa`."""
    k_float = k_steps.to(dtype=raw_k_return.dtype)
    gamma_t = torch.as_tensor(gamma, dtype=k_float.dtype, device=k_float.device)
    geometric_sum = (1.0 - torch.pow(gamma_t, k_float)) / (1.0 - gamma)
    return (raw_k_return - float(r_bar) * geometric_sum) / float(kappa)


class DQNAgent:
    """Unified DQN agent covering vanilla DQN, Double DQN, centering, Dueling, n-step, and EMA."""

    def __init__(self, cfg: DQNConfig, seed: int = 0):
        self.cfg = cfg
        self.seed = seed
        set_global_seed(seed)

        self.input_dim = cfg.L + (1 if cfg.use_ip_feature else 0)
        self.n_actions = 11

        self.online_net = QNetwork(self.input_dim, self.n_actions, cfg.hidden_dim, dueling=cfg.dueling)
        self.target_net = copy.deepcopy(self.online_net)
        self.target_net.eval()

        self.ema_net = copy.deepcopy(self.online_net) if cfg.use_ema else None
        if self.ema_net is not None:
            self.ema_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=cfg.lr)
        self.buffer = NStepReplayBuffer(
            capacity=cfg.buffer_capacity,
            state_dim=self.input_dim,
            n_step=cfg.n_step,
            gamma=cfg.gamma,
        )

        self.r_bar: float = 0.0
        self.env_steps: int = 0
        self.grad_steps: int = 0

    def epsilon_by_step(self, step: int) -> float:
        frac = min(1.0, float(step) / float(self.cfg.eps_decay_steps))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def update_r_bar(self, reward: float) -> None:
        if self.cfg.reward_centering:
            self.r_bar += self.cfg.eta_rbar * (float(reward) - self.r_bar)

    @torch.no_grad()
    def select_action(self, raw_state: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode:
            if np.random.rand() < self.epsilon_by_step(self.env_steps):
                return int(np.random.randint(0, self.n_actions))

        feat = preprocess_state(raw_state, self.cfg.L, self.cfg.use_ip_feature)
        x_tensor = torch.from_numpy(feat).unsqueeze(0)
        net = self.ema_net if (eval_mode and self.ema_net is not None) else self.online_net
        return int(torch.argmax(net(x_tensor), dim=-1).item())

    def update_step(self) -> float:
        batch = self.buffer.sample(self.cfg.batch_size)
        states = batch["states"]
        actions = batch["actions"]
        raw_returns = batch["raw_returns"]
        next_states = batch["next_states"]
        k_steps = batch["k_steps"]

        q_pred = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            centering_mean = self.r_bar if self.cfg.reward_centering else 0.0
            reward_component = compute_k_step_centered_reward(
                raw_returns, k_steps, self.cfg.gamma, centering_mean, self.cfg.kappa
            )
            if self.cfg.double_dqn:
                next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                q_next = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                q_next = self.target_net(next_states).max(dim=1).values
            discounts = torch.pow(self.cfg.gamma, k_steps.to(dtype=torch.float32))
            y_target = reward_component + discounts * q_next

        loss = F.smooth_l1_loss(q_pred, y_target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.grad_steps += 1

        if self.grad_steps % self.cfg.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
            self.target_net.eval()

        if self.ema_net is not None:
            with torch.no_grad():
                for ema_p, online_p in zip(self.ema_net.parameters(), self.online_net.parameters()):
                    ema_p.mul_(self.cfg.ema_tau).add_(online_p, alpha=1.0 - self.cfg.ema_tau)

        return float(loss.detach().item())

    @torch.no_grad()
    def predict_q_rescaled(self, raw_states: np.ndarray) -> np.ndarray:
        """Rescale learned Q-values back to uncentered/unscaled reward units."""
        raw_states = np.asarray(raw_states, dtype=np.float32)
        if raw_states.ndim == 1:
            raw_states = raw_states[None, :]
        features = preprocess_state(raw_states, self.cfg.L, self.cfg.use_ip_feature)
        net = self.ema_net if self.ema_net is not None else self.online_net
        q_net = net(torch.from_numpy(features)).cpu().numpy()
        offset = self.r_bar / (1.0 - self.cfg.gamma) if self.cfg.reward_centering else 0.0
        return (self.cfg.kappa * q_net + offset).astype(np.float64)

    def to_tabular_policy(self, mdp: TabularInventoryMDP) -> np.ndarray:
        """Materialize greedy policy over all tabular MDP states."""
        return np.argmax(self.predict_q_rescaled(mdp.states), axis=1).astype(np.int64)

    def make_callable_policy(self) -> Callable[[np.ndarray], int]:
        return lambda s: self.select_action(np.asarray(s, dtype=np.float32), eval_mode=True)

    def snapshot(self, seed: int) -> Dict[str, Any]:
        return {
            "online_net": copy.deepcopy(self.online_net.state_dict()),
            "target_net": copy.deepcopy(self.target_net.state_dict()),
            "ema_net": copy.deepcopy(self.ema_net.state_dict()) if self.ema_net is not None else None,
            "r_bar": float(self.r_bar),
            "grad_steps": int(self.grad_steps),
            "env_steps": int(self.env_steps),
            "config": asdict(self.cfg),
            "seed": int(seed),
        }

    def load_snapshot(self, snapshot: Dict[str, Any]) -> None:
        self.online_net.load_state_dict(snapshot["online_net"])
        self.target_net.load_state_dict(snapshot["target_net"])
        if self.ema_net is not None and snapshot.get("ema_net") is not None:
            self.ema_net.load_state_dict(snapshot["ema_net"])
        self.r_bar = float(snapshot["r_bar"])
        self.grad_steps = int(snapshot["grad_steps"])
        self.env_steps = int(snapshot["env_steps"])


def compute_exact_value_diagnostics(
    agent: DQNAgent,
    mdp: TabularInventoryMDP,
    Q_star: np.ndarray,
    pi_star: np.ndarray,
    mu_star: np.ndarray,
    gamma: float = 0.99,
) -> Dict[str, float]:
    """Compute exact action agreement, advantage MAE, regret, and self-overestimation under `mu_star`."""
    q_hat = np.asarray(agent.predict_q_rescaled(mdp.states), dtype=np.float64)
    pi_hat = np.argmax(q_hat, axis=1).astype(np.int64)
    _, q_pi_hat = evaluate_tabular_policy_discounted(mdp, pi_hat, gamma=gamma)
    a_hat = q_hat - np.max(q_hat, axis=1, keepdims=True)
    a_star = Q_star - np.max(Q_star, axis=1, keepdims=True)
    state_ids = np.arange(mdp.n_states)
    weights = np.asarray(mu_star, dtype=np.float64)
    optimal_actions = Q_star >= np.max(Q_star, axis=1, keepdims=True) - 1e-9

    return {
        "action_agreement": float(np.sum(weights * (pi_hat == pi_star))),
        "tie_aware_action_agreement": float(np.sum(weights * optimal_actions[state_ids, pi_hat])),
        "advantage_mae": float(np.sum(weights[:, None] * np.abs(a_hat - a_star)) / mdp.n_actions),
        "mean_regret": float(np.sum(weights * (Q_star[state_ids, pi_star] - Q_star[state_ids, pi_hat]))),
        "self_overestimation": float(np.sum(weights * (q_hat[state_ids, pi_hat] - q_pi_hat[state_ids, pi_hat]))),
    }


def probe_rare_high_inventory_states(
    policy_fn: Callable[[np.ndarray], int],
    L: int = 8,
    x_range: Tuple[int, int] = (25, 30),
    n_random_pipelines: int = 50,
    seed: int = 0,
) -> Dict[str, Any]:
    """Probe out-of-distribution / rarely visited high on-hand inventory states `x_t in [25, 30]`."""
    rng = np.random.default_rng(seed)
    records = []
    for x_val in range(x_range[0], x_range[1] + 1):
        for label, pipe in [
            ("empty_pipeline", np.zeros(L - 1, dtype=np.int64)),
            ("low_pipeline_2", np.full(L - 1, 2, dtype=np.int64)),
            ("med_pipeline_5", np.full(L - 1, 5, dtype=np.int64)),
            ("high_pipeline_8", np.full(L - 1, 8, dtype=np.int64)),
        ]:
            s = np.concatenate([[x_val], pipe])
            records.append({"x": x_val, "pattern": label, "ip": int(s.sum()), "q_pred": int(policy_fn(s))})
        for _ in range(n_random_pipelines):
            pipe = rng.integers(0, 11, size=L - 1, dtype=np.int64)
            s = np.concatenate([[x_val], pipe])
            records.append({"x": x_val, "pattern": "random", "ip": int(s.sum()), "q_pred": int(policy_fn(s))})

    orders = np.array([r["q_pred"] for r in records])
    return {
        "mean_order_in_high_x": float(np.mean(orders)),
        "max_order_in_high_x": int(np.max(orders)),
        "nonzero_order_fraction": float(np.mean(orders > 0)),
        "records": records,
    }


def train_dqn_agent(
    cfg: DQNConfig,
    seed: int = 0,
    save_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Train DQN, select checkpoint strictly on validation, and retain both best and final snapshots."""
    agent = DQNAgent(cfg, seed=seed)
    env = LostSalesEnv(L=cfg.L, p=cfg.p, seed=seed)
    obs, _ = env.reset(seed=seed)

    eval_history = []
    best_val_cost = float("inf")
    best_ckpt_state = None
    best_ckpt_step = 0
    training_losses = []
    validation_cfg = PROTOCOL_CONFIG["val"]

    for step in range(1, cfg.total_steps + 1):
        state = np.asarray(obs, dtype=np.float32)
        action = agent.select_action(state, eval_mode=False)
        next_obs, reward, _, truncated, _ = env.step(action)
        agent.update_r_bar(reward)

        state_features = preprocess_state(state, cfg.L, cfg.use_ip_feature)
        next_features = preprocess_state(np.asarray(next_obs, dtype=np.float32), cfg.L, cfg.use_ip_feature)
        agent.buffer.push(state_features, action, float(reward), next_features, truncated=bool(truncated))

        agent.env_steps = step
        if step >= cfg.learning_starts and len(agent.buffer) >= cfg.batch_size:
            training_losses.append(agent.update_step())

        obs = env.reset()[0] if truncated else next_obs

        if step % cfg.eval_interval == 0 or step == cfg.total_steps:
            val_result = evaluate_policy(agent.make_callable_policy(), L=cfg.L, p=cfg.p, **validation_cfg)
            val_cost = float(val_result["mean_cost"])
            eval_history.append(
                {
                    "step": int(step),
                    "validation_mean_cost": val_cost,
                    "validation_se_cost": float(val_result["se_cost"]),
                }
            )
            if val_cost < best_val_cost:
                best_val_cost = val_cost
                best_ckpt_step = step
                best_ckpt_state = agent.snapshot(seed)

    last_ckpt_state = agent.snapshot(seed)
    final_step = int(last_ckpt_state["env_steps"])
    if best_ckpt_state is not None:
        agent.load_snapshot(best_ckpt_state)
    env.close()

    validation_costs = np.asarray([e["validation_mean_cost"] for e in eval_history], dtype=np.float64)
    oscillation_all = float(np.mean(np.abs(np.diff(validation_costs)))) if validation_costs.size > 1 else 0.0
    second_half = validation_costs[max(0, validation_costs.size // 2 - 1) :]
    oscillation_second_half = float(np.mean(np.abs(np.diff(second_half)))) if second_half.size > 1 else 0.0

    best_checkpoint_path = None
    last_checkpoint_path = None
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        stem = f"config_{cfg.name}_L{cfg.L}_seed{seed}"
        best_checkpoint_path = os.path.join(save_dir, f"best_{stem}.pt")
        last_checkpoint_path = os.path.join(save_dir, f"last_{stem}.pt")
        torch.save(best_ckpt_state, best_checkpoint_path)
        torch.save(last_ckpt_state, last_checkpoint_path)

    return {
        "agent": agent,
        "best_checkpoint_state": best_ckpt_state,
        "last_checkpoint_state": last_ckpt_state,
        "eval_history": eval_history,
        "training_losses": training_losses,
        "best_validation_cost": float(best_val_cost),
        "best_step": int(best_ckpt_step),
        "last_step": final_step,
        "oscillation_all": oscillation_all,
        "oscillation_second_half": oscillation_second_half,
        "best_checkpoint_path": best_checkpoint_path,
        "last_checkpoint_path": last_checkpoint_path,
    }
