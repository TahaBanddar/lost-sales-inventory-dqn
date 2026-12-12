# Lost-Sales Inventory Control with Lead Time: Exact DP & Cumulative DQN

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A from-scratch **Exact Dynamic Programming** and **Deep Q-Network (DQN)** benchmark suite for stochastic lost-sales inventory control with replenishment lead time $L \in \{1, 2, 3, 4, 8\}$ (Zipkin's testbed). The repository pairs exact tabular solutions—Relative Value Iteration (RVI), Discounted Value Iteration, and exact stationary Markov-chain evaluation—with a cumulative ablation ladder of six DQN variants (`Configs A–F`) implemented cleanly in PyTorch without external RL frameworks.

---

## Problem Formulation

A single-echelon warehouse serves i.i.d. stochastic demand $D_t \sim \mathrm{Poisson}(\lambda)$ with $\lambda = 5$. Replenishment orders arrive after a deterministic lead time of $L$ periods, and unmet demand is **lost** (no backlogging). At each period $t$:

1. The order placed $L$ periods ago arrives, updating on-hand stock $x_t$.
2. The controller observes the state $s_t = (x_t, q_{t-L+1}, \dots, q_{t-1}) \in \{0,\dots,30\} \times \{0,\dots,10\}^{L-1}$ and places an order $q_t \in \{0, 1, \dots, 10\}$ (11 discrete actions).
3. Demand $D_t$ is realized and the single-period cost is incurred:
   $$c_t = h\,(x_t - D_t)^+ + p\,(D_t - x_t)^+, \qquad h = 1,\; p = 9.$$
4. Next state transitions via $x_{t+1} = \min\big((x_t - D_t)^+ + q_{t-L+1},\, 30\big)$, shifting the pipeline queue and appending $q_t$.

The objective is to minimize the long-run average cost $g^\pi = \lim_{T\to\infty} \frac{1}{T}\mathbb{E}^\pi\big[\sum_{t<T} c_t\big]$ (using reward $r_t = -c_t$). Training episodes in `LostSalesEnv` run for 500 periods with random initial states and time-limit truncation only (no terminal states).

### Evaluation Protocol & Data Splits

| Split | Seed(s) | Horizon | Usage |
| :--- | :--- | :--- | :--- |
| **Tuning** | `100` (2 reps) | $30{,}000$ periods | Grid-searching Base-Stock $S$ and Capped Base-Stock $(S, r)$ |
| **Validation** | `777` (2 reps) | $20{,}000$ periods | Selecting DQN checkpoints & plotting learning curves |
| **Test (CRN)** | `2026..2030` (5 reps) | $100{,}000$ periods | Final evaluation with Common Random Numbers & paired differences |
| **Exact ($L \le 4$)** | Deterministic | Full state space | Exact stationary distribution $\mu^\pi$ via sparse power iteration |

---

## Cumulative DQN Architecture (`Configs A–F`)

A single unified `DQNAgent` builds all six cumulative configurations via configuration flags:

| Config | Variant | Cumulative Modification |
| :---: | :--- | :--- |
| **A** | Vanilla DQN | Standard $y^{\mathrm{DQN}}$ target, $\bar r = 0$, $\kappa = 1$, normalized input $s/10$, $n = 1$ |
| **B** | + Double DQN | Decoupled action selection & target evaluation $y^{\mathrm{DDQN}}$ |
| **C** | + Reward Centering & Scaling | Online average-reward centering $\bar r \leftarrow \bar r + 10^{-3}(r_t - \bar r)$ and scale $\kappa = 10$ |
| **D** | + Dueling Head | $Q(s,a) = V(s) + A(s,a) - \frac{1}{|\mathcal{A}|}\sum_b A(s,b)$ |
| **E** | + $n$-Step Returns | Sliding-window $n = L + 1$ returns with truncation flushing for partial $k < n$ steps |
| **F** | Full | Appended inventory-position feature $\mathrm{IP}_t/(10L)$, EMA eval policy ($\tau_{\mathrm{ema}} = 0.999$), $\mathrm{lr}=10^{-4}$, batch $256$ |

Shared training hyperparameters: 2-layer 128-unit ReLU MLP, Adam ($\mathrm{lr}=3\times 10^{-4}$ for A–E), replay capacity $2\times 10^5$, Huber loss, gradient norm clip $10$, hard target update every $1{,}000$ gradient steps, linear $\varepsilon$ decay $1.0 \to 0.05$ over $5\times 10^4$ steps, $\gamma = 0.99$. Budgets: $1.5\times 10^5$ steps ($L=2$), $2\times 10^5$ ($L=4$), $3\times 10^5$ ($L=8$).

---

## Key Results

### 1. Exact Dynamic Programming Benchmarks

- **Zipkin ($p=4$) Reproduction:** Relative Value Iteration exactly reproduces published benchmarks for $L \in \{1, 2, 3, 4\}$: `4.0407`, `4.3953`, `4.5987`, `4.7285` (published: `4.04`, `4.40`, `4.60`, `4.73`).
- **Optimal Average Cost ($p=9$):**

| Lead Time $L$ | States $\|\mathcal{S}\| = 31\cdot 11^{L-1}$ | RVI Iterations | Runtime (s) | Optimal Cost $g^\ast$ |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 31 | 17 | 0.001 | **5.4382** |
| **2** | 341 | 25 | 0.040 | **6.0936** |
| **3** | 3,751 | 31 | 0.219 | **6.5314** |
| **4** | 41,261 | 50 | 8.785 | **6.8359** |
| **8** *(extrapolated)* | 604,102,301 | ~98 | ~252,103 | *Intractable (~337.6 GiB)* |

- **Discounted vs. Average Cost ($L=4, p=9$):** As $\gamma \to 1$, the $\gamma$-optimal policy converges smoothly toward the average-cost optimum ($\gamma = 0.80 \to 6.8701$, $0.90 \to 6.8494$, $0.95 \to 6.8396$, $0.99 \to 6.8360$), while $|\max_a Q^\ast_\gamma|$ scales as $g^\ast/(1-\gamma)$ (`34.35` to `683.60`) and the weighted median action gap grows from `0.0574` to `0.1376`.

<p align="center">
  <img src="results/dp_scaling_L1_L4_L8_estimate.png" alt="Exact DP Scaling L=1..4 and L=8 extrapolation" width="72%">
</p>

### 2. Heuristic Baselines vs. Cumulative DQN ($L=4$, 3 Seeds: `{0, 1, 2}`)

- **Classical Heuristics ($L=4$):** Base-Stock ($S^\ast = 28$) achieves `7.2714 ± 0.0101` on CRN test (`7.2964` tune); Capped Base-Stock ($S^\ast = 29, r^\ast = 5$) achieves `6.9160 ± 0.0164` (`6.9476` tune).
- **Cumulative DQN ($L=4$, Mean $\pm$ SD across 3 seeds):**

| Config | Validation Mean $\pm$ SD | Selected Test Mean $\pm$ SD | Last Test Mean $\pm$ SD |
| :---: | :---: | :---: | :---: |
| **A** (DQN) | `7.0574 ± 0.0390` | `7.0075 ± 0.0342` | `7.1438 ± 0.0836` |
| **B** (+ Double DQN) | `7.0438 ± 0.0583` | `6.9916 ± 0.0437` | `7.2571 ± 0.1353` |
| **C** (+ Centering & $\kappa=10$) | `7.0214 ± 0.0268` | **`6.9684 ± 0.0207`** | `7.7142 ± 0.5665` |
| **D** (+ Dueling) | `7.0227 ± 0.0696` | `6.9781 ± 0.0538` | `7.3635 ± 0.2070` |
| **E** (+ $n$-step $n=5$) | `7.0272 ± 0.0485` | `6.9890 ± 0.0435` | `7.0369 ± 0.0657` |
| **F** (Full: IP + EMA + $\mathrm{lr}=10^{-4}$) | `7.0974 ± 0.0702` | `7.0584 ± 0.0664` | `7.1064 ± 0.0517` |

- **Value Diagnostics & Insights ($L=4$):**
  - **Reward Centering & Scaling (`B` $\to$ `C`)** dramatically suppresses Q-value overestimation (from `403–624` in original reward units down to `30–123`) by removing the large negative DC offset $g^\ast / (1-\gamma) \approx -684$ and matching Huber loss scale.
  - **$n$-Step Returns (`D` $\to$ `E`)** cut late-training validation oscillation sharply (from `0.23–0.48` down to `0.06–0.13`), bringing `last_test` within `0.05` of `selected_test`, because $n = L + 1 = 5$ bridges the $L$-period delay before an order impacts cost.
  - **Horizon & Delay Ablations (Seed 0, $L=4$):** Reducing $n=5 \to 3$ (`F_n3`) improves selected test cost to `6.9462` (`1.56%` gap vs. $g^\ast$), and $\gamma=0.95$ (`F_gamma095`) reaches `6.9506` (`1.60%` gap) with lower training oscillation (`0.0325`) due to shorter effective horizon.
  - **Scaling to $L=2$ and $L=8$:** At $L=2$, Config `F` attains `6.2685 ± 0.0697` (vs. `6.1230` capped base-stock, `6.0936` exact DP). At $L=8$ (where exact DP requires ~604M states), Config `F` attains `7.7002 ± 0.0620`, outperforming standard Base-Stock (`8.3305`) by `0.630` while trailing the tuned Capped Base-Stock (`7.5560`, paired CRN difference `+0.079` to `+0.202` across seeds) partly due to residual positive ordering in rarely visited high-inventory states ($x_t \in [25, 30]$).

<p align="center">
  <img src="results/policy_structure_F_L4.png" alt="Optimal vs Learned DQN Policy Structure and Visitation Frequency" width="95%">
</p>

---

## Repository Structure

```text
lost-sales-inventory-dqn/
├── hw2kit/                     # Simulation environment & official CRN evaluation protocol
│   ├── __init__.py
│   └── inventory.py            # LostSalesEnv, transition(), evaluate_policy(), base-stock heuristics
├── src/inventory_rl/           # Modular DP & DQN implementation
│   ├── __init__.py
│   ├── config.py               # Problem constants, evaluation splits, deterministic seeding
│   ├── baselines.py            # Grid-search tuning & paired CRN comparison
│   ├── dp.py                   # Truncated Poisson, TabularInventoryMDP, RVI, Discounted VI, monotonicity
│   ├── dqn.py                  # QNetwork (standard/dueling), NStepReplayBuffer, DQNAgent, diagnostics
│   ├── plotting.py             # DP scaling, validation curves, and 2D policy slice visualizations
│   └── experiments.py          # Unified smoke & full experiment pipeline
├── scripts/
│   └── run_experiments.py      # CLI entrypoint (--mode smoke|full)
├── tests/
│   └── test_inventory_rl.py    # Unit & smoke tests (transitions, Zipkin DP, Bellman residual, n-step, centering)
├── notebooks/
│   └── Q1_DQN.ipynb            # Interactive notebook with full saved outputs
├── results/                    # Precomputed benchmarks, figures, JSON/CSV summaries, and .pt checkpoints
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Getting Started

### Installation

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Run Unit Tests

```bash
pytest -v
```

### Run Experiments

```bash
# Fast end-to-end smoke check (DP + short Config A & F runs)
python scripts/run_experiments.py --mode smoke --output-dir results_smoke

# Full 3-seed benchmark protocol (reproduces all tables, plots, and checkpoints)
python scripts/run_experiments.py --mode full --output-dir results
```

---

## License

This project is released under the [MIT License](LICENSE).
