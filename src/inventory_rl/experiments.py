"""Experiment orchestration for Exact DP, Heuristic Baselines, and Cumulative DQN (smoke or full)."""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hw2kit.inventory import capped_base_stock_policy

from .baselines import evaluate_policy, tune_base_stock, tune_capped_base_stock
from .config import PROTOCOL_CONFIG
from .dp import (
    TabularInventoryMDP,
    analyze_policy_monotonicity,
    compute_stationary_distribution,
    run_discounted_value_iteration,
    run_relative_value_iteration,
    weighted_median,
)
from .dqn import (
    DQNAgent,
    compute_exact_value_diagnostics,
    make_cumulative_config,
    probe_rare_high_inventory_states,
    train_dqn_agent,
)
from .plotting import (
    plot_dp_scaling,
    plot_policy_structure_comparison,
    plot_validation_curve,
)


def _save_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _evaluate_checkpoint(
    agent: DQNAgent, L: int, p: float, return_batches: bool = False
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    res = evaluate_policy(
        agent.make_callable_policy(), L=L, p=p, return_batches=return_batches, **PROTOCOL_CONFIG["test"]
    )
    record = {
        "mean_cost": float(res["mean_cost"]),
        "se_cost": float(res["se_cost"]),
        "std_cost": float(res["std_cost"]),
    }
    batches = np.asarray(res["batches"], dtype=np.float64) if return_batches else None
    return record, batches


def run_experiments(
    mode: str = "full",
    results_dir: str = "results",
    show_plots: bool = False,
) -> Dict[str, Any]:
    """Run Exact DP, Base-Stock tuning, and DQN experiments (`mode='smoke'` or `'full'`)."""
    assert mode in {"smoke", "full"}, f"Unsupported mode: {mode}"
    checkpoint_dir = os.path.join(results_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1. Exact DP benchmarks
    dp_lead_times = [1, 2, 3, 4] if mode == "full" else [1, 2, 4]
    mdp_cache: Dict[int, TabularInventoryMDP] = {}
    rvi_cache: Dict[int, Dict[str, Any]] = {}
    for l_dp in dp_lead_times:
        mdp_dp = TabularInventoryMDP(L=l_dp, p=9.0)
        rvi_dp = run_relative_value_iteration(mdp_dp)
        mdp_cache[l_dp] = mdp_dp
        rvi_cache[l_dp] = rvi_dp
        print(
            f"RVI p=9, L={l_dp}: g*={rvi_dp['g_star']:.6f}; "
            f"states={mdp_dp.n_states:,}; iterations={rvi_dp['iterations']}; "
            f"runtime={rvi_dp['runtime_sec']:.2f}s"
        )

    mdp4 = mdp_cache[4]
    mu_star_avg_l4, g_star_avg_l4 = compute_stationary_distribution(mdp4, rvi_cache[4]["pi_star"])
    pi_star_l4_table = rvi_cache[4]["pi_star"]

    pi_star_l4_sim = evaluate_policy(
        lambda s: int(pi_star_l4_table[int(mdp4.state_to_index(np.asarray(s, dtype=np.int64)))]),
        L=4,
        p=9.0,
        **PROTOCOL_CONFIG["test"],
    )
    exact_dp_sim_check = {
        "exact_stationary_average_cost": float(g_star_avg_l4),
        "simulation_mean_cost": float(pi_star_l4_sim["mean_cost"]),
        "simulation_se_cost": float(pi_star_l4_sim["se_cost"]),
        "simulation_minus_exact": float(pi_star_l4_sim["mean_cost"] - g_star_avg_l4),
    }
    _save_json(os.path.join(results_dir, "exact_dp_simulation_check_L4.json"), exact_dp_sim_check)

    gammas = [0.80, 0.90, 0.95, 0.99] if mode == "full" else [0.95, 0.99]
    discounted_benchmarks = {}
    discounted_q_star_99 = pi_star_gamma_99 = mu_star_gamma_99 = None
    for gamma in gammas:
        vi = run_discounted_value_iteration(mdp4, gamma=gamma)
        mu_gamma, avg_cost_gamma = compute_stationary_distribution(mdp4, vi["pi_star"])
        row = {
            "gamma": float(gamma),
            "average_cost_of_discounted_optimal_policy": float(avg_cost_gamma),
            "mean_abs_max_Q_on_visited_states": float(np.dot(mu_gamma, np.abs(vi["V_star"]))),
            "weighted_median_action_gap": weighted_median(vi["action_gap"], mu_gamma),
            "iterations": int(vi["iterations"]),
            "runtime_sec": float(vi["runtime_sec"]),
        }
        discounted_benchmarks[str(gamma)] = row
        if abs(gamma - 0.99) < 1e-12:
            discounted_q_star_99, pi_star_gamma_99, mu_star_gamma_99 = vi["Q_star"], vi["pi_star"], mu_gamma

    # DP scaling & L=8 extrapolation
    scaling_rows = []
    for l_dp in dp_lead_times:
        mdp_dp, res_dp = mdp_cache[l_dp], rvi_cache[l_dp]
        transition_bytes = (
            mdp_dp.next_idx_L1.nbytes if l_dp == 1
            else mdp_dp.base_next_idx.nbytes + mdp_dp.base_group_idx.nbytes
        )
        working_bytes = (
            mdp_dp.states.nbytes + mdp_dp.c_bar.nbytes + transition_bytes
            + 2 * mdp_dp.n_states * mdp_dp.n_actions * 8
        )
        scaling_rows.append(
            {
                "L": l_dp,
                "states": int(mdp_dp.n_states),
                "rvi_iterations": int(res_dp["iterations"]),
                "runtime_sec": float(res_dp["runtime_sec"]),
                "runtime_per_state_iteration_sec": float(
                    res_dp["runtime_sec"] / max(1, mdp_dp.n_states * res_dp["iterations"])
                ),
                "g_star": float(res_dp["g_star"]),
                "memory_estimate_gib": float(working_bytes / (1024 ** 3)),
                "estimate_type": "measured array sizes plus Bellman working arrays",
            }
        )

    if mode == "full":
        n8 = 31 * (11 ** 7)
        demand_support_size = int(len(mdp4.d_vals))
        iterations_fit = np.polyfit(
            np.array([2, 3, 4], dtype=np.float64),
            np.array([rvi_cache[L]["iterations"] for L in [2, 3, 4]], dtype=np.float64),
            1,
        )
        predicted_iterations_l8 = max(1, int(round(np.polyval(iterations_fit, 8))))
        per_state_iter = [
            rvi_cache[L]["runtime_sec"] / max(1, mdp_cache[L].n_states * rvi_cache[L]["iterations"])
            for L in [2, 3, 4]
        ]
        bytes_l8 = n8 * 8 * 8 + 2 * n8 * demand_support_size * 8 + n8 * 8 + 2 * n8 * 11 * 8
        scaling_rows.append(
            {
                "L": 8,
                "states": int(n8),
                "rvi_iterations": int(predicted_iterations_l8),
                "runtime_sec": float(np.median(per_state_iter) * n8 * predicted_iterations_l8),
                "runtime_per_state_iteration_sec": float(np.median(per_state_iter)),
                "g_star": None,
                "memory_estimate_gib": float(bytes_l8 / (1024 ** 3)),
                "estimate_type": "extrapolated lower-bound working set; not an allocation test",
            }
        )
        plot_dp_scaling(
            scaling_rows, save_path=os.path.join(results_dir, "dp_scaling_L1_L4_L8_estimate.png"), show=show_plots
        )

    # 2. Classical heuristic baselines
    baseline_lead_times = [2, 4, 8] if mode == "full" else [4]
    baseline_by_l: Dict[int, Any] = {}
    for l_base in baseline_lead_times:
        base = tune_base_stock(L=l_base, p=9.0)
        capped = tune_capped_base_stock(L=l_base, p=9.0)
        base_test = evaluate_policy(base["policy"], L=l_base, p=9.0, **PROTOCOL_CONFIG["test"])
        capped_test = evaluate_policy(capped["policy"], L=l_base, p=9.0, **PROTOCOL_CONFIG["test"])
        baseline_by_l[l_base] = {
            "base_stock": {
                "S": int(base["best_S"]),
                "tuning_mean_cost": float(base["tune_mean"]),
                "tuning_se_cost": float(base["tune_se"]),
                "test_mean_cost": float(base_test["mean_cost"]),
                "test_se_cost": float(base_test["se_cost"]),
                "grid_history": base["grid_history"],
            },
            "capped_base_stock": {
                "S": int(capped["best_S"]),
                "cap": int(capped["best_cap"]),
                "tuning_mean_cost": float(capped["tune_mean"]),
                "tuning_se_cost": float(capped["tune_se"]),
                "test_mean_cost": float(capped_test["mean_cost"]),
                "test_se_cost": float(capped_test["se_cost"]),
                "grid_history": capped["grid_history"],
            },
        }
    _save_json(os.path.join(results_dir, "baseline_results.json"), baseline_by_l)

    # 3. DQN jobs
    jobs: List[Dict[str, Any]] = []
    if mode == "full":
        for seed in (0, 1, 2):
            for variant in ["A", "B", "C", "D", "E", "F"]:
                jobs.append({"variant": variant, "L": 4, "seed": seed, "label": variant, "ablation": None})
            jobs.append({"variant": "F", "L": 2, "seed": seed, "label": "F", "ablation": None})
            jobs.append({"variant": "F", "L": 8, "seed": seed, "label": "F", "ablation": None})
        jobs.extend(
            [
                {"variant": "F", "L": 4, "seed": 0, "label": "F_n3", "ablation": "n_step_3"},
                {"variant": "F", "L": 4, "seed": 0, "label": "F_gamma095", "ablation": "gamma_0.95"},
            ]
        )
    else:
        for variant in ["A", "F"]:
            jobs.append({"variant": variant, "L": 4, "seed": 0, "label": variant, "ablation": None})

    records = []
    f_l4_candidates = []
    for job in jobs:
        variant, l_run, seed = job["variant"], int(job["L"]), int(job["seed"])
        cfg = make_cumulative_config(variant, L=l_run, p=9.0)
        cfg.name = job["label"]
        if mode == "smoke":
            cfg.total_steps = 2_000
            cfg.eval_interval = 1_000
            cfg.learning_starts = 500
            cfg.eps_decay_steps = 1_500
        if job["ablation"] == "n_step_3":
            cfg.n_step = 3
        elif job["ablation"] == "gamma_0.95":
            cfg.gamma = 0.95

        label = f"{job['label']}_L{l_run}_seed{seed}"
        t0 = time.time()
        trained = train_dqn_agent(cfg, seed=seed, save_dir=checkpoint_dir)
        agent = trained["agent"]

        need_batches = variant == "F" and l_run == 8 and job["ablation"] is None
        sel_rec, sel_batches = _evaluate_checkpoint(agent, l_run, 9.0, return_batches=need_batches)
        agent.load_snapshot(trained["last_checkpoint_state"])
        last_rec, last_batches = _evaluate_checkpoint(agent, l_run, 9.0, return_batches=need_batches)
        agent.load_snapshot(trained["best_checkpoint_state"])

        record: Dict[str, Any] = {
            "config": variant,
            "run_label": job["label"],
            "ablation": job["ablation"],
            "L": l_run,
            "seed": seed,
            "total_steps": int(cfg.total_steps),
            "best_step": int(trained["best_step"]),
            "last_step": int(trained["last_step"]),
            "best_validation_cost": float(trained["best_validation_cost"]),
            "selected_checkpoint_test": sel_rec,
            "last_checkpoint_test": last_rec,
            "oscillation_all": float(trained["oscillation_all"]),
            "oscillation_second_half": float(trained["oscillation_second_half"]),
            "n_gradient_updates": int(len(trained["training_losses"])),
            "runtime_sec": float(time.time() - t0),
            "best_checkpoint_path": trained["best_checkpoint_path"],
            "last_checkpoint_path": trained["last_checkpoint_path"],
            "eval_history": trained["eval_history"],
        }

        if l_run in mdp_cache:
            _, exact_sel = compute_stationary_distribution(mdp_cache[l_run], agent.to_tabular_policy(mdp_cache[l_run]))
            agent.load_snapshot(trained["last_checkpoint_state"])
            _, exact_last = compute_stationary_distribution(mdp_cache[l_run], agent.to_tabular_policy(mdp_cache[l_run]))
            agent.load_snapshot(trained["best_checkpoint_state"])
            g_opt = rvi_cache[l_run]["g_star"]
            record["selected_checkpoint_exact_average_cost"] = float(exact_sel)
            record["optimal_average_cost_benchmark"] = float(g_opt)
            record["selected_checkpoint_optimality_gap_percent"] = float(100.0 * (exact_sel / g_opt - 1.0))
            record["last_checkpoint_exact_average_cost"] = float(exact_last)
            record["last_checkpoint_optimality_gap_percent"] = float(100.0 * (exact_last / g_opt - 1.0))

        if l_run == 4 and job["ablation"] is None:
            record["exact_value_diagnostics"] = compute_exact_value_diagnostics(
                agent, mdp4, discounted_q_star_99, pi_star_gamma_99, mu_star_gamma_99, gamma=0.99
            )

        if need_batches and 8 in baseline_by_l:
            cap_entry = baseline_by_l[8]["capped_base_stock"]
            cap_policy = capped_base_stock_policy(cap_entry["S"], cap_entry["cap"])
            cap_test = evaluate_policy(cap_policy, L=8, p=9.0, return_batches=True, **PROTOCOL_CONFIG["test"])
            cap_batches = np.asarray(cap_test["batches"], dtype=np.float64)
            sel_diffs = sel_batches - cap_batches
            last_diffs = last_batches - cap_batches
            record["paired_crn_vs_best_capped_baseline"] = {
                "baseline_S": int(cap_entry["S"]),
                "baseline_cap": int(cap_entry["cap"]),
                "baseline_test_mean_cost": float(cap_test["mean_cost"]),
                "selected_checkpoint_difference_mean": float(np.mean(sel_diffs)),
                "selected_checkpoint_difference_se": float(np.std(sel_diffs, ddof=1) / np.sqrt(len(sel_diffs))),
                "last_checkpoint_difference_mean": float(np.mean(last_diffs)),
                "last_checkpoint_difference_se": float(np.std(last_diffs, ddof=1) / np.sqrt(len(last_diffs))),
            }
            record["high_inventory_probe"] = {
                "dqn_selected": probe_rare_high_inventory_states(agent.make_callable_policy(), L=8, seed=seed),
                "best_capped_baseline": probe_rare_high_inventory_states(cap_policy, L=8, seed=seed),
            }

        if variant == "F" and l_run == 4 and job["ablation"] is None:
            f_l4_candidates.append(
                {
                    "validation_cost": float(trained["best_validation_cost"]),
                    "seed": seed,
                    "config": cfg,
                    "snapshot": trained["best_checkpoint_state"],
                }
            )

        _save_json(os.path.join(results_dir, f"evaluation_{label}.json"), record)
        records.append(record)
        _save_json(os.path.join(results_dir, "training_summary.json"), records)

    if f_l4_candidates:
        best_f4 = min(f_l4_candidates, key=lambda item: item["validation_cost"])
        best_f4_agent = DQNAgent(best_f4["config"], seed=best_f4["seed"])
        best_f4_agent.load_snapshot(best_f4["snapshot"])
        pi_f4 = best_f4_agent.to_tabular_policy(mdp4)
        _save_json(
            os.path.join(results_dir, "policy_monotonicity_L4.json"),
            {
                "optimal_average_cost_policy": analyze_policy_monotonicity(mdp4, rvi_cache[4]["pi_star"]),
                "best_validation_selected_F_policy": analyze_policy_monotonicity(mdp4, pi_f4),
            },
        )
        plot_policy_structure_comparison(
            mdp4,
            rvi_cache[4]["pi_star"],
            pi_f4,
            mu_star_avg_l4,
            save_path=os.path.join(results_dir, "policy_structure_F_L4.png"),
            show=show_plots,
        )

    summary_fields = [
        "config", "run_label", "ablation", "L", "seed", "total_steps", "best_step", "last_step",
        "best_validation_cost", "selected_checkpoint_test", "last_checkpoint_test",
        "selected_checkpoint_exact_average_cost", "last_checkpoint_exact_average_cost", "runtime_sec",
    ]
    with open(os.path.join(results_dir, "training_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for row in records:
            flat = dict(row)
            flat["selected_checkpoint_test"] = json.dumps(flat["selected_checkpoint_test"])
            flat["last_checkpoint_test"] = json.dumps(flat["last_checkpoint_test"])
            writer.writerow({k: flat.get(k) for k in summary_fields})

    primary_groups = (
        [(v, 4) for v in ["A", "B", "C", "D", "E", "F"]] + [("F", 2), ("F", 8)]
        if mode == "full" else [("A", 4), ("F", 4)]
    )
    aggregate = []
    for variant, l_agg in primary_groups:
        subset = [r for r in records if r["config"] == variant and r["L"] == l_agg and r["ablation"] is None]
        if not subset:
            continue
        sel_vals = np.array([r["selected_checkpoint_test"]["mean_cost"] for r in subset], dtype=np.float64)
        last_vals = np.array([r["last_checkpoint_test"]["mean_cost"] for r in subset], dtype=np.float64)
        val_vals = np.array([r["best_validation_cost"] for r in subset], dtype=np.float64)
        ddof = 1 if len(subset) > 1 else 0
        aggregate.append(
            {
                "config": variant,
                "L": l_agg,
                "n_seeds": len(subset),
                "validation_mean": float(np.mean(val_vals)),
                "validation_sd": float(np.std(val_vals, ddof=ddof)),
                "selected_test_mean": float(np.mean(sel_vals)),
                "selected_test_sd_across_seeds": float(np.std(sel_vals, ddof=ddof)),
                "last_test_mean": float(np.mean(last_vals)),
                "last_test_sd_across_seeds": float(np.std(last_vals, ddof=ddof)),
            }
        )
        histories = [r["eval_history"] for r in subset]
        common_len = min(len(h) for h in histories)
        steps = np.asarray([histories[0][i]["step"] for i in range(common_len)])
        values = np.asarray([[h[i]["validation_mean_cost"] for i in range(common_len)] for h in histories], dtype=np.float64)
        plot_validation_curve(
            variant,
            l_agg,
            steps,
            values.mean(axis=0),
            values.std(axis=0, ddof=1) if len(subset) > 1 else None,
            save_path=os.path.join(results_dir, f"validation_curve_{variant}_L{l_agg}.png"),
            show=show_plots,
        )

    _save_json(os.path.join(results_dir, "main_configuration_mean_sd.json"), aggregate)
    _save_json(
        os.path.join(results_dir, "dynamic_programming_summary.json"),
        {
            "average_cost_benchmarks_p9": {
                str(L): {
                    "g_star": float(rvi_cache[L]["g_star"]),
                    "states": int(mdp_cache[L].n_states),
                    "iterations": int(rvi_cache[L]["iterations"]),
                    "runtime_sec": float(rvi_cache[L]["runtime_sec"]),
                }
                for L in rvi_cache
            },
            "discounted_L4": discounted_benchmarks,
            "stationary_average_cost_L4": float(g_star_avg_l4),
            "exact_dp_simulation_check_L4": exact_dp_sim_check,
            "state_space_runtime_memory_scaling": scaling_rows,
        },
    )
    return {"records": records, "aggregate": aggregate}
