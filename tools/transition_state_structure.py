#!/usr/bin/env python3
"""Model-independent structural profile of the sampled ensembles.

The committor is learned, so the transition-state ensemble it selects can only be
trusted if the underlying structures are physically sensible. This tool measures
that directly from the RiteWeight diffusion trajectory, using descriptors that do
not involve the VCN at all:

  * ``Q``: fraction of the native heavy-atom contacts that are still formed;
  * ``Rg``: radius of gyration;
  * ``end_to_end``: CA1-CA20 distance in Angstrom.

Groups compared: the folded basin (label 0), the transition-state window
(q in [0.4, 0.6]) and the unfolded basin (label +1).

Usage:
    python -m tools.transition_state_structure --iteration-dir <.../2nd.Iteration>
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

# The RiteWeight diffusion DCD stores NAMD coordinates in Angstrom while mdtraj
# labels them as nanometers, so every length below is in those stored units.
NATIVE_CONTACT_CUTOFF = 4.5
MIN_SEQUENCE_SEPARATION = 4
CHUNK_FRAMES = 50000


def load_groups(iteration_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_table = pd.read_csv(
        os.path.join(iteration_dir, "riteweight", "frame_weights.csv"),
        usecols=["frame", "RMSD_to_folded", "label", "state"],
    )
    committor = np.load(os.path.join(iteration_dir, "analysis", "committor.npz"))["q"]
    if len(frame_table) != committor.size:
        raise ValueError("Frame table and committor array disagree on the frame count.")
    return committor.astype(float), frame_table["label"].to_numpy(), frame_table["RMSD_to_folded"].to_numpy()


def pick_reference(rmsd_to_folded: np.ndarray) -> int:
    return int(np.argmin(rmsd_to_folded))


def native_pairs(topology, reference_xyz: np.ndarray) -> np.ndarray:
    """Heavy-atom pairs that are in contact in the reference and far in sequence."""
    residues = np.array([atom.residue.index for atom in topology.atoms])
    separation = np.abs(residues[:, None] - residues[None, :])
    distances = np.linalg.norm(reference_xyz[:, None, :] - reference_xyz[None, :, :], axis=-1)
    mask = (distances < NATIVE_CONTACT_CUTOFF) & (separation >= MIN_SEQUENCE_SEPARATION)
    return np.argwhere(np.triu(mask, k=1))


def sample_indices(candidates: np.ndarray, limit: int) -> np.ndarray:
    if candidates.size <= limit:
        return candidates
    return candidates[np.linspace(0, candidates.size - 1, limit).astype(int)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration-dir", required=True)
    parser.add_argument("--per-group", type=int, default=3000)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--export-ts-dir",
        default=None,
        help="Also pick transition-state candidates from the generated conformers "
        "by native-contact content and write them as PDBs into this directory.",
    )
    parser.add_argument("--ts-q-lo", type=float, default=0.30)
    parser.add_argument("--ts-q-hi", type=float, default=0.60)
    parser.add_argument("--n-ts", type=int, default=50)
    args = parser.parse_args()

    import mdtraj as md

    iteration_dir = os.path.abspath(args.iteration_dir)
    out_dir = args.out_dir or os.path.join(iteration_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    q, label, rmsd_to_folded = load_groups(iteration_dir)
    dcd_path = os.path.join(iteration_dir, "riteweight", "diffusion_training.dcd")
    top_path = os.path.join(iteration_dir, "riteweight", "diffusion_training.pdb")

    groups = {
        "folded_basin": sample_indices(np.flatnonzero(label == 0), args.per_group),
        "transition_state": sample_indices(np.flatnonzero((q >= 0.4) & (q <= 0.6)), args.per_group),
        "unfolded_basin": sample_indices(np.flatnonzero(label == 1), args.per_group),
    }
    wanted = np.unique(np.concatenate(list(groups.values())))
    group_of = {int(frame): name for name, frames in groups.items() for frame in frames}

    reference_frame = pick_reference(rmsd_to_folded)
    topology = md.load(top_path).topology
    ca_indices = topology.select("protein and name CA")
    with md.open(dcd_path) as handle:
        handle.seek(reference_frame)
        reference_xyz = handle.read(1)[0][0]
    pairs = native_pairs(topology, reference_xyz)

    print(f"[INFO] native contacts: {len(pairs)} pairs | reference frame {reference_frame}")

    # Single streaming pass over the trajectory, keeping only the requested frames.
    records = []
    wanted_set = set(int(f) for f in wanted)
    cursor = 0
    with md.open(dcd_path) as handle:
        while True:
            xyz, _, _ = handle.read(CHUNK_FRAMES)
            if xyz.shape[0] == 0:
                break
            local = [i for i in range(xyz.shape[0]) if cursor + i in wanted_set]
            for i in local:
                frame_xyz = xyz[i]
                distances = np.linalg.norm(frame_xyz[pairs[:, 0]] - frame_xyz[pairs[:, 1]], axis=1)
                records.append(
                    {
                        "frame": cursor + i,
                        "group": group_of[cursor + i],
                        "Q_native_contacts": float((distances < NATIVE_CONTACT_CUTOFF).mean()),
                        "Rg": float(np.sqrt(((frame_xyz - frame_xyz.mean(axis=0)) ** 2).sum(axis=1).mean())),
                        "end_to_end": float(np.linalg.norm(frame_xyz[ca_indices[0]] - frame_xyz[ca_indices[-1]])),
                        "RMSD_to_folded": float(rmsd_to_folded[cursor + i]),
                        "committor": float(q[cursor + i]),
                    }
                )
            cursor += xyz.shape[0]
            if cursor >= q.size:
                break

    table = pd.DataFrame.from_records(records)
    table.to_csv(os.path.join(out_dir, "structure_profile_frames.csv"), index=False)

    summary = table.groupby("group").agg(
        n=("frame", "size"),
        Q_native_mean=("Q_native_contacts", "mean"),
        Q_native_std=("Q_native_contacts", "std"),
        Rg_mean=("Rg", "mean"),
        end_to_end_mean=("end_to_end", "mean"),
        RMSD_to_folded_mean=("RMSD_to_folded", "mean"),
        committor_mean=("committor", "mean"),
    )
    summary.to_csv(os.path.join(out_dir, "structure_profile_summary.csv"))
    print(summary.round(3).to_string())

    # Optional model-free transition-state selection from the generated conformers.
    # The committor window q ~ 0.5 is only meaningful when the VCN is calibrated;
    # native-contact content is a descriptor that does not depend on the VCN.
    if args.export_ts_dir:
        generated = md.load(os.path.join(iteration_dir, "generated", "candidates.dcd"), top=top_path)
        generated_xyz = generated.xyz * 10.0  # sampler writes nm, RiteWeight DCD is Angstrom
        generated_distances = np.linalg.norm(
            generated_xyz[:, pairs[:, 0]] - generated_xyz[:, pairs[:, 1]], axis=2
        )
        generated_q = (generated_distances < NATIVE_CONTACT_CUTOFF).mean(axis=1)
        generated_rg = np.sqrt(
            ((generated_xyz - generated_xyz.mean(axis=1, keepdims=True)) ** 2).sum(-1).mean(1)
        )
        generated_e2e = np.linalg.norm(
            generated_xyz[:, ca_indices[0]] - generated_xyz[:, ca_indices[-1]], axis=1
        )
        generated_table = pd.DataFrame(
            {
                "candidate": np.arange(generated.n_frames),
                "Q_native_contacts": generated_q,
                "Rg": generated_rg,
                "end_to_end": generated_e2e,
            }
        )
        generated_table.to_csv(os.path.join(out_dir, "generated_conformers_profile.csv"), index=False)
        print(
            "\ngenerated conformers: Q mean %.3f median %.3f range %.3f..%.3f"
            % (generated_q.mean(), np.median(generated_q), generated_q.min(), generated_q.max())
        )

        band = np.flatnonzero((generated_q >= args.ts_q_lo) & (generated_q <= args.ts_q_hi))
        if band.size == 0:
            raise ValueError(
                f"No generated conformer has Q in [{args.ts_q_lo}, {args.ts_q_hi}]."
            )
        picked = sample_indices(band, args.n_ts)
        os.makedirs(args.export_ts_dir, exist_ok=True)
        for rank, index in enumerate(picked, start=1):
            generated[index].save_pdb(os.path.join(args.export_ts_dir, f"ts_{rank:03d}.pdb"))
        generated[picked].save_dcd(os.path.join(args.export_ts_dir, "ts_candidates.dcd"))
        pd.DataFrame(
            {
                "pdb": [f"ts_{rank:03d}.pdb" for rank in range(1, picked.size + 1)],
                "candidate": picked,
                "Q_native_contacts": generated_q[picked],
                "Rg": generated_rg[picked],
                "end_to_end": generated_e2e[picked],
            }
        ).to_csv(os.path.join(args.export_ts_dir, "ts_candidates.csv"), index=False)
        print(
            "[OK] %d structure-selected TS candidates (Q %.2f..%.2f) written to %s"
            % (picked.size, args.ts_q_lo, args.ts_q_hi, args.export_ts_dir)
        )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order = ["folded_basin", "transition_state", "unfolded_basin"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for axis, column, title in zip(
            axes,
            ["Q_native_contacts", "Rg", "end_to_end"],
            ["native contacts Q", "Rg (stored nm)", "CA1-CA20 (stored nm)"],
        ):
            axis.boxplot(
                [table.loc[table.group == name, column] for name in order],
                tick_labels=order,
                showfliers=False,
            )
            axis.set_title(title)
            axis.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "structure_profile.png"), dpi=200)
        plt.close(fig)
    except Exception as exc:
        print(f"[WARN] skipped plot: {exc}")

    print(f"[OK] structure profile written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
