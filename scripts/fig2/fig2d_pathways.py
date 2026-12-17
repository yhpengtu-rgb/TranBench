#!/usr/bin/env python3
"""Fig. 2D - normalized collective variables and committor along the two
competing folding pathways.

    fig2D_pathways.png            the two pathways published with the paper
                                  (Source Data sheet D)
    fig2D_pathways_this_run.png   the same kind of profile derived from *this*
                                  Gen-COMPAS run, by splitting the
                                  transition-region frames into a helix-first
                                  and a collapse-first route

Conventions
-----------
* The reaction coordinate runs from 0 (unfolded) to 1 (folded).  For the paper
  panels this is the published ``pcv``; for this run it is the RMSD_CA progress
  variable.
* Every CV is min-max normalized onto the shared axis limits of
  :mod:`fig2_common` and *flipped* so that 1 means native-like.  All CVs are
  therefore on one scale: rising curves mean "becoming native".

Usage:
    python scripts/fig2/fig2d_pathways.py [--iteration-dir ...]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_common as common  # noqa: E402

CV_ORDER = ("RMSD_CA", "RMSD_hx", "end_to_end")
CV_COLORS = {"RMSD_CA": "0.25", "RMSD_hx": "#1f77b4", "end_to_end": "#2ca02c"}
COMMITTOR_COLOR = "#d62728"


def draw_profile(axis, coordinate, records, committor, title):
    """Normalized CVs (left axis) and committor (right axis) versus progress."""
    for name in CV_ORDER:
        axis.plot(coordinate, records[name], color=CV_COLORS[name], lw=2.0, label=name)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("reaction coordinate  (0 = unfolded, 1 = folded)")
    axis.set_ylabel("normalized CV  (1 = native-like)")

    twin = axis.twinx()
    twin.plot(coordinate, committor, color=COMMITTOR_COLOR, lw=2.0, ls="--", label="committor q")
    twin.set_ylim(-0.02, 1.02)
    twin.set_ylabel("committor q")

    handles_left, labels_left = axis.get_legend_handles_labels()
    handles_right, labels_right = twin.get_legend_handles_labels()
    axis.legend(handles_left + handles_right, labels_left + labels_right,
                loc="center right", fontsize=8, framealpha=0.9)
    axis.set_title(title, fontsize=10)


def paper_figure(out_dir, source_data_dir, dpi):
    import matplotlib.pyplot as plt

    published = common.load_source_paths(source_data_dir)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for axis, number in zip(axes, (1, 2)):
        record = published[number]
        normalized = {name: common.native_normalized(record[name], name) for name in CV_ORDER}
        draw_profile(axis, record["pcv"], normalized, record["committor"],
                     f"Fig. 2D  {common.PATHWAY_NAMES[number]}")
    figure.suptitle("Fig. 2D  normalized CVs and committor along the published pathways")
    figure.tight_layout()
    target = os.path.join(out_dir, "fig2D_pathways.png")
    figure.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {target}")


def route_profile(split, cluster, bins):
    """Mean normalized CVs and committor versus RMSD_CA progress for one route."""
    mask = split["assignment"] == cluster
    if mask.sum() < 100:
        return None
    # 0 = unfolded, 1 = folded
    progress = common.native_normalized(split["values"]["RMSD_CA"][mask], "RMSD_CA")

    edges = np.linspace(0.0, 1.0, bins + 1)
    coordinate = 0.5 * (edges[:-1] + edges[1:])
    digitized = np.clip(np.digitize(progress, edges) - 1, 0, bins - 1)
    populated = np.array([bool(np.any(digitized == b)) for b in range(bins)])

    records = {}
    for name in CV_ORDER:
        column = split["values"][name][mask]
        binned = np.array([
            column[digitized == b].mean() if np.any(digitized == b) else np.nan
            for b in range(bins)
        ])
        records[name] = common.native_normalized(binned, name)
    committor = split["q"][mask]
    q_profile = np.array([
        committor[digitized == b].mean() if np.any(digitized == b) else np.nan
        for b in range(bins)
    ])
    return (coordinate[populated],
            {name: records[name][populated] for name in CV_ORDER},
            q_profile[populated],
            int(mask.sum()))


def this_run_figure(out_dir, cache_path, bins, dpi, seed):
    import matplotlib.pyplot as plt

    split = common.transition_route_split(cache_path, seed)
    routes = []
    for label, cluster in (("helix-first", split["helix_cluster"]),
                           ("collapse-first", 1 - split["helix_cluster"])):
        profile = route_profile(split, cluster, bins)
        if profile is None:
            continue
        coordinate, records, committor, frames = profile
        routes.append((label, coordinate, records, committor))
        print(f"[info] {label:14s} {frames} frames")

    if not routes:
        print("[warn] no pathways could be derived from this run")
        return

    figure, axes = plt.subplots(1, len(routes), figsize=(6.5 * len(routes), 4.8), squeeze=False)
    for axis, (label, coordinate, records, committor) in zip(axes[0], routes):
        draw_profile(axis, coordinate, records, committor, f"Fig. 2D  {label} (this run)")
    figure.suptitle("Fig. 2D  normalized CVs and committor along pathways derived from this run")
    figure.tight_layout()
    target = os.path.join(out_dir, "fig2D_pathways_this_run.png")
    figure.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-this-run", action="store_true",
                        help="only draw the published pathways")
    args = parser.parse_args()

    paths = common.resolve_paths(args)
    paper_figure(paths["out_dir"], paths["source_data_dir"], paths["dpi"])
    if not args.skip_this_run:
        if not os.path.isfile(paths["cache"]):
            raise SystemExit(f"missing cache {paths['cache']} - run prepare_fig2_data.py first")
        this_run_figure(paths["out_dir"], paths["cache"], args.bins, paths["dpi"], args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
