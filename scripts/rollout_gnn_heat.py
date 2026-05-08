#!/usr/bin/env python3
"""Autoregressive rollout evaluation for trained heat-equation GNN."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heat_data import exact_heat_spectral_step, load_heat_dataset
from gnn_heat import (
    build_model_from_config,
    predict_type_from_target_mode,
    resolve_device,
    save_json,
)
from input_features import (
    apply_state_minmax_minus1_1,
    append_position_channels,
    count_input_feature_channels,
    resolve_input_feature_cfg,
)


def _replace_nonfinite_with_nan(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    out[~np.isfinite(out)] = np.nan
    return out


def _nanmean_over_samples(arr: np.ndarray, horizon: int) -> np.ndarray:
    if arr.shape[0] == 0:
        return np.zeros((horizon,), dtype=np.float64)
    out = np.full((horizon,), np.nan, dtype=np.float64)
    for j in range(horizon):
        col = arr[:, j]
        finite = col[np.isfinite(col)]
        if finite.size > 0:
            out[j] = float(finite.mean())
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run autoregressive rollout evaluation.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to checkpoint_best.pt or checkpoint_last.pt from training.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional dataset path override. Defaults to checkpoint config path.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Optional rollout horizon override.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Optional number of test samples override.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output npz path for rollout curves.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help=(
            "Directory for rollout visualizations. "
            "Defaults to '<checkpoint_dir>/rollout_plots'."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable visualization generation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=("auto", "cpu", "cuda", "mps"),
        help=(
            "Optional device override for rollout inference. "
            "If omitted, uses the device stored in the checkpoint config."
        ),
    )
    return parser.parse_args()


def _rollout_one(
    *,
    model: torch.nn.Module,
    x0: torch.Tensor,
    edge_index: torch.Tensor,
    pos_nodes: torch.Tensor,
    nu: float,
    dt: float,
    Lx: float,
    Ly: float,
    nx: int,
    ny: int,
    horizon: int,
    device: torch.device,
    input_cfg,
) -> Dict[str, np.ndarray]:
    model.eval()
    x_pred = x0.clone().detach()
    x_true = x0.clone().detach()

    rmse = np.zeros((horizon,), dtype=np.float64)
    rel_l2 = np.zeros((horizon,), dtype=np.float64)
    pred_traj = np.zeros((horizon + 1, int(x0.shape[0])), dtype=np.float64)
    true_traj = np.zeros((horizon + 1, int(x0.shape[0])), dtype=np.float64)
    pred_traj[0] = x_pred.squeeze(-1).cpu().numpy().astype(np.float64)
    true_traj[0] = x_true.squeeze(-1).cpu().numpy().astype(np.float64)

    with torch.no_grad():
        for k in range(horizon):
            x_in = x_pred.to(device=device, dtype=torch.float32)
            ei = edge_index.to(device=device)
            x_model = append_position_channels(
                x_state=x_in,
                pos_nodes=pos_nodes,
                input_cfg=input_cfg,
                batch_size=None,
            )
            x_model = apply_state_minmax_minus1_1(
                x_model=x_model,
                input_cfg=input_cfg,
            )
            y = model.predict_state(x_model, ei, dt=dt)
            x_pred = y.detach().cpu()

            # Exact one-step state via spectral heat evolution.
            x_true_np = x_true.squeeze(-1).cpu().numpy().reshape(nx, ny)
            x_true_next = exact_heat_spectral_step(
                x_true_np,
                nu=nu,
                dt=dt,
                Lx=Lx,
                Ly=Ly,
            ).reshape(nx * ny)
            x_true = torch.from_numpy(x_true_next[:, None]).to(dtype=torch.float32)
            pred_traj[k + 1] = x_pred.squeeze(-1).cpu().numpy().astype(np.float64)
            true_traj[k + 1] = x_true.squeeze(-1).cpu().numpy().astype(np.float64)

            err = x_pred - x_true
            rmse[k] = math.sqrt(float(torch.mean(err * err).item()))
            rel_l2[k] = float(torch.norm(err).item() / max(torch.norm(x_true).item(), 1e-12))

    return {
        "rmse": rmse,
        "rel_l2": rel_l2,
        "pred_traj": pred_traj,
        "true_traj": true_traj,
    }


def _write_rollout_plots(
    *,
    plots_dir: Path,
    horizon: int,
    sample_ids: List[int],
    rmse_arr: np.ndarray,
    rel_l2_arr: np.ndarray,
    mean_rmse: np.ndarray,
    mean_rel_l2: np.ndarray,
    dt: float,
    nx: int,
    ny: int,
    sample_traj_id: int | None,
    sample_pred_traj: np.ndarray | None,
    sample_true_traj: np.ndarray | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)

    steps = np.arange(1, horizon + 1, dtype=np.int64)
    times = steps.astype(np.float64) * float(dt)

    # 1) Mean error curves + per-sample faint lines.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    ax0, ax1 = axes
    if rmse_arr.shape[0] > 0:
        for i in range(rmse_arr.shape[0]):
            ax0.plot(times, rmse_arr[i], color="tab:blue", alpha=0.15, lw=0.9)
            ax1.plot(times, rel_l2_arr[i], color="tab:orange", alpha=0.15, lw=0.9)
    ax0.plot(times, mean_rmse, color="tab:blue", lw=2.2, label="mean RMSE")
    ax1.plot(times, mean_rel_l2, color="tab:orange", lw=2.2, label="mean rel-L2")
    ax0.set_title("Rollout RMSE vs Time")
    ax1.set_title("Rollout Relative L2 vs Time")
    ax0.set_xlabel("time")
    ax1.set_xlabel("time")
    ax0.set_ylabel("RMSE")
    ax1.set_ylabel("rel-L2")
    ax0.grid(alpha=0.3)
    ax1.grid(alpha=0.3)
    ax0.legend(loc="upper left")
    ax1.legend(loc="upper left")
    fig.suptitle(
        f"Heat Rollout Error Curves | samples={len(sample_ids)} | horizon={horizon}",
        fontsize=11,
    )
    fig.savefig(plots_dir / "rollout_error_curves.png", dpi=160)
    plt.close(fig)

    # 2) Final-step error distribution.
    if rmse_arr.shape[0] > 0:
        fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
        ax20, ax21 = axes2
        final_rmse = rmse_arr[:, -1]
        final_rel = rel_l2_arr[:, -1]
        final_rmse_finite = final_rmse[np.isfinite(final_rmse)]
        final_rel_finite = final_rel[np.isfinite(final_rel)]
        if final_rmse_finite.size > 0:
            ax20.hist(
                final_rmse_finite,
                bins=min(20, max(5, len(final_rmse_finite))),
                color="tab:blue",
                alpha=0.75,
            )
        if final_rel_finite.size > 0:
            ax21.hist(
                final_rel_finite,
                bins=min(20, max(5, len(final_rel_finite))),
                color="tab:orange",
                alpha=0.75,
            )
        ax20.set_title("Final-Step RMSE Distribution")
        ax21.set_title("Final-Step rel-L2 Distribution")
        ax20.set_xlabel("RMSE at final step")
        ax21.set_xlabel("rel-L2 at final step")
        ax20.set_ylabel("count")
        ax21.set_ylabel("count")
        ax20.grid(alpha=0.25)
        ax21.grid(alpha=0.25)
        fig2.savefig(plots_dir / "rollout_final_error_hist.png", dpi=160)
        plt.close(fig2)

    # 3) Representative sample final-state comparison.
    if (
        sample_traj_id is not None
        and sample_pred_traj is not None
        and sample_true_traj is not None
    ):
        pred_last = _replace_nonfinite_with_nan(sample_pred_traj[-1].reshape(nx, ny))
        true_last = _replace_nonfinite_with_nan(sample_true_traj[-1].reshape(nx, ny))
        err_last = np.abs(pred_last - true_last)

        finite_ref = true_last[np.isfinite(true_last)]
        if finite_ref.size == 0:
            vmin, vmax = -1.0, 1.0
        else:
            vmin = float(np.min(finite_ref))
            vmax = float(np.max(finite_ref))
            if vmax <= vmin:
                eps = max(1e-6, abs(vmin) * 1e-6)
                vmin -= eps
                vmax += eps

        fig3, axes3 = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
        im0 = axes3[0].imshow(true_last, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
        im1 = axes3[1].imshow(pred_last, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
        im2 = axes3[2].imshow(err_last, origin="lower", cmap="magma")
        axes3[0].set_title("Exact Final State")
        axes3[1].set_title("Predicted Final State")
        axes3[2].set_title("|Error| Final State")
        for ax in axes3:
            ax.set_xlabel("y-index")
            ax.set_ylabel("x-index")
        fig3.colorbar(im0, ax=axes3[0], fraction=0.046, pad=0.04)
        fig3.colorbar(im1, ax=axes3[1], fraction=0.046, pad=0.04)
        fig3.colorbar(im2, ax=axes3[2], fraction=0.046, pad=0.04)
        fig3.suptitle(
            f"Representative Heat Rollout Sample | sample_id={sample_traj_id}",
            fontsize=11,
        )
        fig3.savefig(plots_dir / "rollout_sample_final_state.png", dpi=170)
        plt.close(fig3)


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    data_cfg = dict(cfg.get("data", {}))
    rollout_cfg = dict(cfg.get("rollout_eval", {}))
    target_mode = str(data_cfg.get("target_mode", "state")).strip().lower()

    cfg_model = dict(cfg.get("model", {}))
    cfg_model["predict_type"] = predict_type_from_target_mode(target_mode)
    cfg["model"] = cfg_model

    dataset_path = args.dataset or Path(data_cfg.get("dataset_path", "data/single_steps/heat_train.npz"))
    horizon = int(
        args.horizon
        if args.horizon is not None
        else rollout_cfg.get("horizon", 100)
    )
    num_samples = int(
        args.num_samples
        if args.num_samples is not None
        else rollout_cfg.get("num_test_samples", 16)
    )

    dset = load_heat_dataset(dataset_path, dtype=torch.float32)
    metadata = dset.metadata
    nx = int(metadata["nx"])
    ny = int(metadata["ny"])
    nu = float(metadata["nu"])
    dt = float(metadata["dt"])
    Lx = float(metadata["Lx"])
    Ly = float(metadata["Ly"])
    input_cfg = resolve_input_feature_cfg(cfg)
    if input_cfg.normalize_state_to_minus1_1:
        if input_cfg.state_min is None or input_cfg.state_max is None:
            raise ValueError(
                "input_features.normalize_state_to_minus1_1 is enabled, but "
                "state_min/state_max are missing from checkpoint config. "
                "Retrain with normalization enabled to persist these stats."
            )
        print(
            "[INFO] State normalization enabled: "
            f"range=[-1,1], state_min={float(input_cfg.state_min):.6e}, "
            f"state_max={float(input_cfg.state_max):.6e}, "
            f"clip={bool(input_cfg.normalize_clip)}",
            flush=True,
        )
    else:
        print("[INFO] State normalization disabled.", flush=True)

    split = ckpt.get("split_indices", {})
    test_idx = split.get("test", list(range(len(dset))))
    sample_ids = list(test_idx[: min(num_samples, len(test_idx))])

    device_pref = str(args.device if args.device is not None else cfg.get("device", "auto"))
    device = resolve_device(device_pref)
    in_channels = 1 + count_input_feature_channels(input_cfg)
    model = build_model_from_config(cfg, in_channels=in_channels).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    edge_index = dset.edge_index.detach().cpu().long()
    pos_nodes = dset.pos.detach().cpu()

    rmse_all: List[np.ndarray] = []
    rel_l2_all: List[np.ndarray] = []
    sample_traj_id: int | None = None
    sample_pred_traj: np.ndarray | None = None
    sample_true_traj: np.ndarray | None = None
    for sid in sample_ids:
        x0 = dset.x[int(sid)].detach().cpu()
        curves = _rollout_one(
            model=model,
            x0=x0,
            edge_index=edge_index,
            pos_nodes=pos_nodes,
            nu=nu,
            dt=dt,
            Lx=Lx,
            Ly=Ly,
            nx=nx,
            ny=ny,
            horizon=horizon,
            device=device,
            input_cfg=input_cfg,
        )
        rmse_all.append(curves["rmse"])
        rel_l2_all.append(curves["rel_l2"])
        if sample_traj_id is None:
            sample_traj_id = int(sid)
            sample_pred_traj = curves["pred_traj"]
            sample_true_traj = curves["true_traj"]

    rmse_arr_raw = np.stack(rmse_all, axis=0) if rmse_all else np.zeros((0, horizon))
    rel_l2_arr_raw = np.stack(rel_l2_all, axis=0) if rel_l2_all else np.zeros((0, horizon))
    rmse_arr = _replace_nonfinite_with_nan(rmse_arr_raw)
    rel_l2_arr = _replace_nonfinite_with_nan(rel_l2_arr_raw)

    mean_rmse = _nanmean_over_samples(rmse_arr, horizon)
    mean_rel_l2 = _nanmean_over_samples(rel_l2_arr, horizon)
    nonfinite_rmse_count = int(np.count_nonzero(~np.isfinite(rmse_arr_raw)))
    nonfinite_rel_count = int(np.count_nonzero(~np.isfinite(rel_l2_arr_raw)))

    out_npz = args.out
    if out_npz is None:
        out_npz = args.checkpoint.parent / "rollout_eval.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        sample_ids=np.array(sample_ids, dtype=np.int64),
        rmse_by_sample=rmse_arr,
        rel_l2_by_sample=rel_l2_arr,
        mean_rmse=mean_rmse,
        mean_rel_l2=mean_rel_l2,
        horizon=np.int64(horizon),
        sample_traj_id=np.int64(-1 if sample_traj_id is None else sample_traj_id),
        sample_pred_traj=np.array([]) if sample_pred_traj is None else sample_pred_traj,
        sample_true_traj=np.array([]) if sample_true_traj is None else sample_true_traj,
    )

    summary = {
        "checkpoint": str(args.checkpoint),
        "dataset": str(dataset_path),
        "device_requested": device_pref,
        "device_resolved": str(device),
        "num_samples": int(len(sample_ids)),
        "horizon": int(horizon),
        "model_in_channels": int(in_channels),
        "input_features": {
            "include_pos": bool(input_cfg.include_pos),
            "normalize_state_to_minus1_1": bool(
                input_cfg.normalize_state_to_minus1_1
            ),
            "normalize_clip": bool(input_cfg.normalize_clip),
            "state_min": (
                None if input_cfg.state_min is None else float(input_cfg.state_min)
            ),
            "state_max": (
                None if input_cfg.state_max is None else float(input_cfg.state_max)
            ),
        },
        "final_mean_rmse": (
            float(mean_rmse[-1]) if (mean_rmse.size > 0 and np.isfinite(mean_rmse[-1])) else None
        ),
        "final_mean_rel_l2": (
            float(mean_rel_l2[-1]) if (mean_rel_l2.size > 0 and np.isfinite(mean_rel_l2[-1])) else None
        ),
        "nonfinite_rmse_count": nonfinite_rmse_count,
        "nonfinite_rel_l2_count": nonfinite_rel_count,
        "out_npz": str(out_npz),
    }

    plots_dir = args.plots_dir
    if plots_dir is None:
        plots_dir = args.checkpoint.parent / "rollout_plots"
    if not args.no_plots:
        _write_rollout_plots(
            plots_dir=plots_dir,
            horizon=horizon,
            sample_ids=sample_ids,
            rmse_arr=rmse_arr,
            rel_l2_arr=rel_l2_arr,
            mean_rmse=mean_rmse,
            mean_rel_l2=mean_rel_l2,
            dt=dt,
            nx=nx,
            ny=ny,
            sample_traj_id=sample_traj_id,
            sample_pred_traj=sample_pred_traj,
            sample_true_traj=sample_true_traj,
        )
        summary["plots_dir"] = str(plots_dir)

    save_json(summary, args.checkpoint.parent / "rollout_eval_summary.json")

    print("Rollout evaluation complete.")
    print(f"  samples: {len(sample_ids)}")
    print(f"  horizon: {horizon}")
    print(f"  device: {device}")
    print(f"  out: {out_npz}")
    if not args.no_plots:
        print(f"  plots: {plots_dir}")
    if mean_rmse.size > 0 and np.isfinite(mean_rmse[-1]) and np.isfinite(mean_rel_l2[-1]):
        print(f"  final mean RMSE: {mean_rmse[-1]:.6e}")
        print(f"  final mean rel-L2: {mean_rel_l2[-1]:.6e}")
    else:
        print("  final mean metrics: non-finite (rollout divergence likely).")
    if (nonfinite_rmse_count > 0) or (nonfinite_rel_count > 0):
        print(
            f"  warning: non-finite values detected "
            f"(rmse={nonfinite_rmse_count}, rel_l2={nonfinite_rel_count})."
        )


if __name__ == "__main__":
    main()
