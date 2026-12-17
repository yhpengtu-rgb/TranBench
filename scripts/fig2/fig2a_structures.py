#!/usr/bin/env python3
"""Fig. 2A - representative Trp-cage structures in the folded, transition and
unfolded states, with the alpha-helix and the end-to-end distance highlighted.

Four frames are picked from the cached CVs:

    folded                     frame with the smallest RMSD to folded.pdb
    transition (helix-first)   committor closest to 0.5 on the helix-first route
    transition (collapse-first)  the same on the collapse-first route
    unfolded                   frame with the largest RMSD to folded.pdb

The transition region carries **two** transition states, not one: the paper
reports a bifurcated Trp-cage mechanism with a helix-first and a collapse-first
route, each with its own separatrix.  The two routes are separated here by
:func:`fig2_common.transition_route_split`, the same split panel D uses.

Each structure is written as a PDB whose alpha-helix C-alpha atoms carry
B-factor 1.0 (0.0 elsewhere) so a viewer can select
``name CA and bfactor > 0.5``.  All four are also drawn as three-dimensional
C-alpha traces from the fully solvated source trajectory (waters/ions stripped,
periodic images unwrapped along the chain), at one shared view angle and scale so
they can be compared directly.

Usage:
    python scripts/fig2/fig2a_structures.py [--iteration-dir ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_common as common  # noqa: E402

#: RiteWeight consumes a hydrogen-free trajectory ("Unbiased.noh.<X>.dcd"); the
#: solvated all-atom trajectory of the same NAMD job is "unbias.<X>.dcd".
_NOH_MARKER = "Unbiased.noh."


def load_cache(cache_path: str) -> dict:
    if not os.path.isfile(cache_path):
        raise SystemExit(
            f"missing cache {cache_path}\n"
            f"run: python {os.path.relpath(__file__)} first"
        )
    with np.load(cache_path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def source_trajectories(iteration_dir: str) -> list:
    """Return the RiteWeight source list (``dcd``/``colvars`` per trajectory)."""
    path = os.path.join(iteration_dir, "riteweight", "features_internal_zmat.npz")
    with np.load(path, mmap_mode="r") as handle:
        meta = json.loads(str(handle["meta"]))
    return meta["sources"]


def solvated_path(noh_dcd: str) -> str:
    directory, name = os.path.split(noh_dcd)
    if _NOH_MARKER in name:
        name = name.replace(_NOH_MARKER, "unbias.")
    else:
        # fall back: any "noh" token
        name = name.replace(".noh", "")
    return os.path.join(directory, name)


#: panel order, and the label drawn above each structure
PANELS = tuple((name, common.STRUCTURE_LABEL[name]) for name in common.REPRESENTATIVE_FRAMES)


def unwrap_protein(xyz: np.ndarray, topo, box: np.ndarray) -> np.ndarray:
    """Unwrap a single protein frame by making the C-alpha chain continuous."""
    ca = topo.select("name CA")
    residue_of_atom = np.array([atom.residue.index for atom in topo.atoms])

    chain = xyz[ca].copy()
    for index in range(1, len(ca)):
        delta = chain[index] - chain[index - 1]
        chain[index:] -= np.round(delta / box) * box

    shifts = chain - xyz[ca]
    unwrapped = xyz.copy()
    for atom_index, residue_index in enumerate(residue_of_atom):
        unwrapped[atom_index] += shifts[residue_index]
    return unwrapped


def write_pdb(path: str, xyz: np.ndarray, topo, remarks: list) -> None:
    lines = list(remarks)
    for serial, atom in enumerate(topo.atoms, start=1):
        residue = atom.residue
        helix = atom.name == "CA" and residue.index in common.HELIX_INDICES
        element = atom.element.symbol if atom.element is not None else "C"
        lines.append(
            f"ATOM  {serial:5d} {atom.name:^4s} {residue.name:>3s} A{residue.resSeq:4d}    "
            f"{xyz[serial - 1, 0]:8.3f}{xyz[serial - 1, 1]:8.3f}{xyz[serial - 1, 2]:8.3f}"
            f"{1.0:6.2f}{1.0 if helix else 0.0:6.2f}          {element:>2s}"
        )
    lines.append("END")
    with open(path, "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--topology", default=None,
                        help="all-atom topology of the solvated system "
                             "(default: <example-dir>/NAMD_inputs/TOP_files/input.psf)")
    parser.add_argument("--folded-frame", type=int, default=None)
    parser.add_argument("--transition-frame-helix-first", type=int, default=None)
    parser.add_argument("--transition-frame-collapse-first", type=int, default=None)
    parser.add_argument("--unfolded-frame", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the k-means that splits the two transition routes")
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import mdtraj as md

    paths = common.resolve_paths(args)
    out_dir = paths["out_dir"]
    cache = load_cache(paths["cache"])

    picked = common.representative_frames(paths["cache"], args.seed)
    for name, override in (("folded", args.folded_frame),
                           ("transition_helix_first", args.transition_frame_helix_first),
                           ("transition_collapse_first", args.transition_frame_collapse_first),
                           ("unfolded", args.unfolded_frame)):
        if override is not None:
            picked[name] = int(override)
    print(f"[info] representative frames: {picked}")

    topology_path = args.topology or os.path.join(
        paths["example_dir"], "NAMD_inputs", "TOP_files", "input.psf")
    if not os.path.isfile(topology_path):
        raise SystemExit(f"solvated topology not found: {topology_path}")
    full_topology = md.load_topology(topology_path)
    protein = full_topology.select("protein")

    sources = source_trajectories(paths["iteration_dir"])

    # ------------------------------------------------------------ load frames
    structures = []
    for name, label in PANELS:
        frame = picked[name]
        trajectory_id = int(cache["trajectory_id"][frame])
        trajectory_frame = int(cache["trajectory_frame"][frame])

        noh_dcd = sources[trajectory_id]["dcd"]
        dcd = solvated_path(noh_dcd)
        if not os.path.isfile(dcd):
            raise SystemExit(f"solvated trajectory not found: {dcd}\n"
                             f"(derived from {noh_dcd})")

        traj = md.load(dcd, top=topology_path, atom_indices=protein, frame=trajectory_frame)
        xyz_nm = unwrap_protein(traj.xyz[0], traj.topology, traj.unitcell_lengths[0])
        xyz = xyz_nm * 10.0  # Angstrom
        ca_xyz = xyz[traj.topology.select("name CA")]

        # ``d_raw`` is the physical chain end-to-end distance of the unwrapped
        # structure; ``end_to_end`` is the colvars CV reported by the paper and
        # used by panels B-D, which applies the minimum-image convention and is
        # therefore capped at the box diagonal (~36 A for this system).
        record = {
            "name": name,
            "label": label,
            "frame": frame,
            "trajectory_id": trajectory_id,
            "trajectory_frame": trajectory_frame,
            "dcd": os.path.basename(dcd),
            "xyz": xyz,
            "ca": ca_xyz,
            "d_raw": float(np.linalg.norm(ca_xyz[-1] - ca_xyz[0])),
            "end_to_end": float(cache["end_to_end"][frame]),
            "q": float(cache["q"][frame]),
            "rmsd_ca": float(cache["rmsd_ca"][frame]),
            "rmsd_hx": float(cache["rmsd_hx"][frame]),
        }
        structures.append(record)
        print(f"[info] {name:26s} frame={frame} traj={trajectory_id} tframe={trajectory_frame} "
              f"q={record['q']:.3f} RMSD_CA={record['rmsd_ca']:.2f} A "
              f"RMSD_hx={record['rmsd_hx']:.2f} A "
              f"end_to_end(CV)={record['end_to_end']:.1f} A "
              f"end_to_end(unwrapped)={record['d_raw']:.1f} A")

        write_pdb(
            os.path.join(out_dir, f"fig2A_{name}.pdb"), xyz, traj.topology,
            remarks=[
                "REMARK Gen-COMPAS Fig. 2A representative structure",
                f"REMARK state={name} iteration={os.path.basename(paths['iteration_dir'])}",
                f"REMARK source_trajectory={record['dcd']} frame={trajectory_frame}",
                f"REMARK RMSD_CA={record['rmsd_ca']:.3f} "
                f"end_to_end(CV)={record['end_to_end']:.3f} q={record['q']:.6f}",
                f"REMARK end_to_end of the unwrapped chain (not the colvars CV)={record['d_raw']:.3f}",
                "REMARK alpha-helix C-alpha atoms (residues 2-8) carry bfactor 1.0; select with:",
                "REMARK   name CA and bfactor > 0.5",
            ],
        )

    # ------------------------------------------------------------- draw them
    # All four structures share one bounding sphere and one view angle, so they
    # can be compared directly - that is what makes the two transition states
    # readable side by side instead of each one filling its own axes.
    center = np.array([record["ca"].mean(axis=0) for record in structures]).mean(axis=0)
    radius = max(float(np.abs(record["ca"] - center).max()) for record in structures) * 1.1

    figure = plt.figure(figsize=(17, 5.0))
    for column, record in enumerate(structures, start=1):
        axis = figure.add_subplot(1, len(structures), column, projection="3d")
        ca_xyz = record["ca"] - center

        for index in range(len(ca_xyz) - 1):
            in_helix = index in common.HELIX_INDICES or (index + 1) in common.HELIX_INDICES
            axis.plot(ca_xyz[index:index + 2, 0], ca_xyz[index:index + 2, 1],
                      ca_xyz[index:index + 2, 2],
                      color="#d62728" if in_helix else "0.65", lw=2.4,
                      solid_capstyle="round")
        axis.scatter(ca_xyz[[0, -1], 0], ca_xyz[[0, -1], 1], ca_xyz[[0, -1], 2],
                     s=40, color="black", depthshade=False)
        axis.plot(ca_xyz[[0, -1], 0], ca_xyz[[0, -1], 1], ca_xyz[[0, -1], 2],
                  "k--", lw=1.0, alpha=0.6)

        axis.set_xlim(-radius, radius)
        axis.set_ylim(-radius, radius)
        axis.set_zlim(-radius, radius)
        axis.set_box_aspect((1, 1, 1))
        axis.view_init(elev=20, azim=-60)
        axis.set_axis_off()
        axis.set_title(f"{record['label']}\n"
                       f"RMSD$_{{\\rm CA}}$={record['rmsd_ca']:.2f} A, "
                       f"RMSD$_{{\\rm hx}}$={record['rmsd_hx']:.2f} A\n"
                       f"q={record['q']:.2f}, d={record['end_to_end']:.1f} A", fontsize=9)

    figure.suptitle("Fig. 2A  Representative Trp-cage structures "
                    "(C-alpha trace, alpha-helix in red, dashed line = end-to-end distance)")
    figure.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.02, wspace=0.02)
    target = os.path.join(out_dir, "fig2A_structures.png")
    figure.savefig(target, dpi=paths["dpi"])
    plt.close(figure)
    print(f"[ok] wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
