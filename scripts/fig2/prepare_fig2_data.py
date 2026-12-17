#!/usr/bin/env python3
"""Build the cached Fig. 2 inputs for one Gen-COMPAS iteration.

Everything the four panel scripts need about *this* Gen-COMPAS run is
recomputed here once and stored in ``<out-dir>/fig2_cache.npz``:

    q                 committor scored by the iteration's VCN model
    rmsd_ca           paper CV ``RMSD_CA``  (= RiteWeight ``RMSD_to_folded``)
    rmsd_hx           paper CV ``RMSD_hx``  (rebuilt from the Z-matrix cache)
    end_to_end        paper CV ``end_to_end``
    fel_weight        RiteWeight time-symmetric FEL weight
    weight            RiteWeight transition-origin weight
    trajectory_id     RiteWeight source-trajectory id
    trajectory_frame  frame index inside that source trajectory
    state             basin label (A / B / M)

The committor is evaluated on all frames of the RiteWeight feature cache, not
just on the generated candidates, so the projection covers the same physical
ensembles the paper plots.

Usage:
    python scripts/fig2/prepare_fig2_data.py [--iteration-dir ...]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_common as common  # noqa: E402


def score_committor(features, model_path: str, *, batch_size: int, device: str, chunk: int) -> np.ndarray:
    import torch

    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    model.to(device)

    total = features.shape[0]
    out = np.empty(total, dtype=np.float32)
    started = time.time()
    with torch.no_grad():
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            block = np.asarray(features[start:stop], dtype=np.float32)
            for sub in range(0, block.shape[0], batch_size):
                piece = block[sub:sub + batch_size]
                tensor = torch.tensor(piece, dtype=torch.float32, device=device)
                out[start + sub:start + sub + piece.shape[0]] = (
                    model(tensor).reshape(-1).cpu().numpy()
                )
            elapsed = time.time() - started
            rate = stop / max(elapsed, 1e-9)
            print(f"  scored {stop:>9d}/{total} frames  ({elapsed:6.1f}s, {rate/1e3:6.1f}k frames/s)",
                  flush=True)
    return out


def compute_helix_rmsd(features, ref_helix, chunk: int) -> np.ndarray:
    total = features.shape[0]
    out = np.empty(total, dtype=np.float32)
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        zmat = np.asarray(features[start:stop], dtype=np.float64)
        coords = common.reconstruct_ca(zmat)
        out[start:stop] = common.helix_rmsd(coords, ref_helix).astype(np.float32)
        print(f"  helix RMSD {stop:>9d}/{total}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--model", default=None, help="TorchScript VCN (defaults to the iteration's export)")
    parser.add_argument("--device", default="cuda:0", help="torch device for committor scoring")
    parser.add_argument("--batch-size", type=int, default=200_000)
    parser.add_argument("--chunk", type=int, default=500_000,
                        help="frames held in memory per block (feature cache is memory-mapped)")
    parser.add_argument("--force", action="store_true", help="recompute even if the cache exists")
    args = parser.parse_args()

    paths = common.resolve_paths(args)
    cache = paths["cache"]
    if os.path.isfile(cache) and not args.force:
        print(f"[skip] cache already present: {cache}  (use --force to rebuild)")
        return 0

    iteration_dir = paths["iteration_dir"]
    print(f"[info] iteration      : {iteration_dir}")
    print(f"[info] output cache   : {cache}")

    features = common.load_feature_cache(iteration_dir)
    frame_table = common.load_frame_table(iteration_dir)
    if len(frame_table) != features.shape[0]:
        raise SystemExit(
            f"feature cache has {features.shape[0]} frames but frame_weights.csv has {len(frame_table)}"
        )
    if features.shape[1] != common.N_ZMAT:
        raise SystemExit(f"unexpected feature dimension {features.shape[1]} (expected {common.N_ZMAT})")

    model_path = args.model or common.find_vcn_model(iteration_dir)
    print(f"[info] VCN model      : {model_path}")

    device = args.device
    try:
        import torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            print("[warn] CUDA unavailable, falling back to CPU")
            device = "cpu"
    except ImportError:
        raise SystemExit("PyTorch is required")

    print(f"[info] scoring {features.shape[0]} frames on {device}")
    q = score_committor(features, model_path, batch_size=args.batch_size, device=device, chunk=args.chunk)

    _, ref_helix = common.reference_ca(paths["example_dir"])
    print("[info] rebuilding C-alpha and computing the helix RMSD (CV RMSD_hx)")
    rmsd_hx = compute_helix_rmsd(features, ref_helix, chunk=args.chunk)

    payload = {
        "q": q,
        "rmsd_ca": frame_table[common.FRAME_TABLE_COLUMN["RMSD_CA"]].to_numpy(np.float32),
        "rmsd_hx": rmsd_hx,
        "end_to_end": frame_table[common.FRAME_TABLE_COLUMN["end_to_end"]].to_numpy(np.float32),
        "fel_weight": frame_table["fel_weight"].to_numpy(np.float32),
        "weight": frame_table["weight"].to_numpy(np.float32),
        "trajectory_id": frame_table["trajectory_id"].to_numpy(np.int32),
        "trajectory_frame": frame_table["trajectory_frame"].to_numpy(np.int32),
        "state": frame_table["state"].to_numpy(dtype="U1"),
        "iteration_dir": np.asarray(iteration_dir),
        "model": np.asarray(model_path),
    }
    np.savez_compressed(cache, **payload)
    print(f"[ok] wrote {cache}")

    print("[summary]")
    for name in ("q", "rmsd_ca", "rmsd_hx", "end_to_end"):
        values = payload[name]
        print(f"  {name:11s} min={values.min():9.4f} max={values.max():9.4f} mean={values.mean():9.4f}")
    print(f"  fel_weight>0: {100.0 * (payload['fel_weight'] > 0).mean():.1f}% of frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
