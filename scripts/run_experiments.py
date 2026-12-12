#!/usr/bin/env python3
"""CLI entrypoint for Exact DP, Heuristic Baselines, and Cumulative DQN experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from inventory_rl.experiments import run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lost-Sales Inventory Control Exact DP & DQN experiments."
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="Execution mode: 'smoke' (fast sanity pipeline) or 'full' (official 3-seed benchmark).",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write checkpoints, plots, and JSON/CSV summaries.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display matplotlib figures interactively after saving.",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    run_experiments(mode=args.mode, results_dir=args.output_dir, show_plots=args.show_plots)


if __name__ == "__main__":
    main()
