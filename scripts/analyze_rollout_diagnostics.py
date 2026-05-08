#!/usr/bin/env python3
"""Lightweight diagnostic plots for rollout evaluation outputs.

Expected input is the `.npz` produced by `scripts/rollout_gnn_heat.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze rollout diagnostics NPZ.")
    parser.add_argument(
        "--rollout-npz",
        type=Path,
        required=True,
        help="Path to rollout_eval.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for diagnostic plots and summary JSON.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=1.0,
        help="Time-step value used for plotting x-axis.",
    )
    return parser.parse_args()


def _load_npz(path: Path) -> Dict[str, Any]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _safe_last(x: np.ndarray) -> float | None:
    if x.size == 0:
        return None
    val = float(x.reshape(-1)[-1])
    if not np.isfinite(val):
        return None
    return val


def main() -> None:
    args = _parse_args()
    payload = _load_npz(args.rollout_npz)

    out_dir = args.out_dir or (args.rollout_npz.parent / "rollout_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    mean_rmse = np.asarray(payload.get("mean_rmse", np.array([])), dtype=np.float64)
    mean_rel_l2 = np.asarray(payload.get("mean_rel_l2", np.array([])), dtype=np.float64)
    raw_horizon = payload.get("horizon", None)
    if raw_horizon is None:
        horizon = int(mean_rmse.size)
    else:
        horizon = int(np.asarray(raw_horizon).reshape(-1)[0])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if mean_rmse.size > 0 and mean_rel_l2.size > 0:
        steps = np.arange(1, mean_rmse.size + 1, dtype=np.float64)
        times = steps * float(args.dt)
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)
        axes[0].plot(times, mean_rmse, color="tab:blue", lw=2.0)
        axes[1].plot(times, mean_rel_l2, color="tab:orange", lw=2.0)
        axes[0].set_title("Mean RMSE")
        axes[1].set_title("Mean rel-L2")
        for ax in axes:
            ax.set_xlabel("time")
            ax.grid(alpha=0.3)
        fig.savefig(out_dir / "mean_error_curves.png", dpi=170)
        plt.close(fig)

    summary = {
        "rollout_npz": str(args.rollout_npz),
        "horizon": int(horizon),
        "final_mean_rmse": _safe_last(mean_rmse),
        "final_mean_rel_l2": _safe_last(mean_rel_l2),
        "num_samples": int(np.asarray(payload.get("sample_ids", np.array([]))).size),
    }

    with open(out_dir / "diagnostics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Diagnostics complete.")
    print(f"  out_dir: {out_dir}")
    print(f"  horizon: {summary['horizon']}")
    print(f"  final_mean_rmse: {summary['final_mean_rmse']}")
    print(f"  final_mean_rel_l2: {summary['final_mean_rel_l2']}")


if __name__ == "__main__":
    main()
