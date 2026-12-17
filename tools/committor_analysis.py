#!/usr/bin/env python3
"""Committor / transition-state analysis for a finished Gen-COMPAS iteration.

The workflow only ever scores the *generated* candidates with the VCN. This tool
scores the whole RiteWeight frame set instead, so the transition-state ensemble
can be located inside the physical trajectories and quantified:

  * q distribution over all frames (split by the A / B / M basin labels);
  * weighted free energy F(q) along the committor and the barrier height;
  * the transition-state ensemble (q ~ 0.5): weighted occupancy and structure.

Frame order is taken from the RiteWeight feature cache, whose rows are written
in the same ``used_pairs`` order as ``frame_weights.csv`` (verified against the
CA1-CA20 distance computed directly from the noh trajectories).

Usage:
    python -m tools.committor_analysis --iteration-dir <.../2nd.Iteration>
"""

from __future__ import annotations

import argparse
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch


# Committor interval that defines the transition-state ensemble (matches the
# 2 * q_variance window the workflow uses to select slicing targets).
TS_LO, TS_HI = 0.4, 0.6
K_B_KCAL = 0.0019872041  # kcal / (mol K)


def load_features(iteration_dir: str) -> np.ndarray:
    cache = os.path.join(iteration_dir, "riteweight", "features_internal_zmat.npz")
    with np.load(cache, mmap_mode="r") as handle:
        return handle["X"]


def score_committor(x: np.ndarray, model_path: str, batch_size: int) -> np.ndarray:
    model = torch.jit.load(model_path, map_location="cpu")
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            block = torch.tensor(x[start : start + batch_size], dtype=torch.float32)
            chunks.append(model(block).numpy().reshape(-1))
    return np.concatenate(chunks)


def weighted_free_energy(
    q: np.ndarray, weights: np.ndarray, temperature: float, n_bins: int
) -> pd.DataFrame:
    """F(q) = -kT ln P(q), with P built from RiteWeight frame weights."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(q, edges) - 1, 0, n_bins - 1)
    mass = np.bincount(index, weights=weights, minlength=n_bins)
    total = mass.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    with np.errstate(divide="ignore"):
        free_energy = -K_B_KCAL * temperature * np.log(mass / total)
    free_energy -= np.nanmin(free_energy)
    return pd.DataFrame({"q": centers, "weight_mass": mass, "F_kcal_per_mol": free_energy})


def describe_transition_state(
    q: np.ndarray, weights: np.ndarray, frames: pd.DataFrame
) -> Dict[str, float]:
    in_ts = (q >= TS_LO) & (q <= TS_HI)
    weight_sum = weights.sum()
    summary = {
        "n_frames": int(q.size),
        "ts_n_frames": int(in_ts.sum()),
        "ts_frame_fraction_pct": 100.0 * in_ts.mean(),
        "ts_weight_fraction_pct": 100.0 * weights[in_ts].sum() / weight_sum,
        "q_mean": float(q.mean()),
        "q_median": float(np.median(q)),
        "q_frac_A_basin_lt_0.05_pct": 100.0 * float((q < 0.05).mean()),
        "q_frac_B_basin_gt_0.95_pct": 100.0 * float((q > 0.95).mean()),
    }
    if in_ts.any():
        for column in ("end_to_end", "RMSD_to_folded", "RMSD_to_unfolded"):
            summary[f"ts_{column}_mean"] = float(frames.loc[in_ts, column].mean())
    return summary


def default_model_path(iteration_dir: str) -> str:
    candidates = sorted(
        name
        for name in os.listdir(os.path.join(iteration_dir, "models", "vcn"))
        if name.endswith(".pt") and "cpu" in name
    )
    if not candidates:
        raise FileNotFoundError(f"No CPU-exported VCN model under {iteration_dir}/models/vcn")
    return os.path.join(iteration_dir, "models", "vcn", candidates[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration-dir", required=True)
    parser.add_argument("--model", default=None, help="TorchScript VCN path")
    parser.add_argument("--temperature", type=float, default=290.0)
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=200000)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    iteration_dir = os.path.abspath(args.iteration_dir)
    out_dir = args.out_dir or os.path.join(iteration_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    model_path = args.model or default_model_path(iteration_dir)

    x = load_features(iteration_dir)
    frame_table = pd.read_csv(
        os.path.join(iteration_dir, "riteweight", "frame_weights.csv"),
        usecols=[
            "frame",
            "trajectory_id",
            "trajectory_frame",
            "end_to_end",
            "RMSD_to_folded",
            "RMSD_to_unfolded",
            "weight",
            "state",
        ],
    )
    if len(frame_table) != x.shape[0]:
        raise ValueError(
            f"Feature cache has {x.shape[0]} frames but frame_weights.csv has {len(frame_table)}."
        )
    if not np.array_equal(frame_table["frame"].to_numpy(), np.arange(len(frame_table))):
        raise ValueError("frame_weights.csv is not in RiteWeight frame order.")

    print(f"[INFO] Scoring {x.shape[0]} frames with {os.path.basename(model_path)} (CPU)")
    q = score_committor(x, model_path, args.batch_size)
    if not np.all(np.isfinite(q)):
        raise ValueError("Committor model produced non-finite values.")

    weights = frame_table["weight"].to_numpy(dtype=float)
    np.savez_compressed(os.path.join(out_dir, "committor.npz"), q=q.astype(np.float32))

    summary = describe_transition_state(q, weights, frame_table)
    pd.Series(summary).to_csv(os.path.join(out_dir, "transition_state_summary.csv"))

    fel = weighted_free_energy(q, weights, args.temperature, args.bins)
    fel.to_csv(os.path.join(out_dir, "free_energy_vs_committor.csv"), index=False)

    histogram = pd.DataFrame(
        {
            "q_bin_center": 0.5 * (np.linspace(0, 1, args.bins + 1)[:-1] + np.linspace(0, 1, args.bins + 1)[1:]),
            "count_all": np.histogram(q, bins=args.bins, range=(0, 1))[0],
            "count_state_A": np.histogram(q[frame_table["state"].to_numpy() == "A"], bins=args.bins, range=(0, 1))[0],
            "count_state_B": np.histogram(q[frame_table["state"].to_numpy() == "B"], bins=args.bins, range=(0, 1))[0],
            "count_state_M": np.histogram(q[frame_table["state"].to_numpy() == "M"], bins=args.bins, range=(0, 1))[0],
        }
    )
    histogram.to_csv(os.path.join(out_dir, "committor_histogram.csv"), index=False)

    ts_frame_table = frame_table.loc[(q >= TS_LO) & (q <= TS_HI)].copy()
    ts_frame_table["committor"] = q[(q >= TS_LO) & (q <= TS_HI)]
    ts_frame_table.to_csv(os.path.join(out_dir, "transition_state_ensemble.csv"), index=False)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].hist(q, bins=args.bins, range=(0, 1), color="0.35")
        axes[0].set_xlabel("committor q")
        axes[0].set_ylabel("frames")
        axes[0].set_title("committor distribution")
        axes[1].plot(fel["q"], fel["F_kcal_per_mol"], color="#b2182b")
        axes[1].set_xlabel("committor q")
        axes[1].set_ylabel("F (kcal/mol)")
        axes[1].set_title("weighted free energy along q")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "committor_summary.png"), dpi=200)
        plt.close(fig)
    except Exception as exc:  # plotting must never invalidate the numbers
        print(f"[WARN] skipped plot: {exc}")

    print("[OK] transition-state summary")
    for key, value in summary.items():
        print(f"     {key} = {value:.4f}" if isinstance(value, float) else f"     {key} = {value}")
    print(f"[OK] outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
