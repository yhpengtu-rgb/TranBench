#!/usr/bin/env python3
"""Fig. 2C - free-energy landscapes on the three collective-variable pairs.

Two figures are produced:

    fig2C_fel.png   Gen-COMPAS (this run, RiteWeight ``fel_weight``) above the
                    DESRES landscape from the paper Source Data
    fig2C_fel_paper_gencompas.png
                    the Gen-COMPAS landscape published with the paper, so the
                    three landscapes can be compared side by side

All panels share one free-energy cap (``--fel-max``, default 5 kcal/mol) so the
shapes are directly comparable; bins above the cap - including the large
unsampled regions - are left white.

Every panel is also annotated with the four representative structures of panel A
- the folded state, both transition states and the unfolded state - so the
mechanism can be located on the landscape.

Usage:
    python scripts/fig2/fig2c_fel.py [--iteration-dir ...]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_common as common  # noqa: E402


def weighted_fel(x, y, weights, *, x_name, y_name, bins, temperature, fel_max):
    """Weighted 2D FEL on the shared axis limits."""
    xlim, ylim = common.LIMITS[x_name], common.LIMITS[y_name]
    histogram, _, _ = np.histogram2d(x, y, bins=bins, range=[xlim, ylim], weights=weights)
    free_energy = common.free_energy_from_histogram(histogram, temperature)
    return np.ma.masked_invalid(np.where(free_energy > fel_max, np.nan, free_energy))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--fel-max", type=float, default=5.0,
                        help="free-energy cap in kcal/mol shared by every panel")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the k-means that splits the two transition routes")
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    paths = common.resolve_paths(args)
    out_dir = paths["out_dir"]
    if not os.path.isfile(paths["cache"]):
        raise SystemExit(f"missing cache {paths['cache']} - run prepare_fig2_data.py first")

    with np.load(paths["cache"], allow_pickle=False) as handle:
        values = {
            "RMSD_CA": handle["rmsd_ca"].astype(np.float64),
            "RMSD_hx": handle["rmsd_hx"].astype(np.float64),
            "end_to_end": handle["end_to_end"].astype(np.float64),
        }
        weights = handle["fel_weight"].astype(np.float64)
    if not np.any(weights > 0):
        raise SystemExit("cache holds no positive FEL weights")
    weights = weights / weights.sum()
    print(f"[info] weighted FEL from {values['RMSD_CA'].size} frames "
          f"({100.0 * (weights > 0).mean():.1f}% with non-zero weight)")

    frames = common.representative_frames(paths["cache"], args.seed)
    print(f"[info] marking representative frames: {frames}")

    # ------------------------------------------------- Gen-COMPAS + DESRES rows
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for column, pair in enumerate(common.CV_PAIRS):
        x_name, y_name = pair

        axis = axes[0, column]
        grid = weighted_fel(values[x_name], values[y_name], weights, x_name=x_name, y_name=y_name,
                            bins=args.bins, temperature=paths["temperature"], fel_max=args.fel_max)
        centers_x = np.linspace(*common.LIMITS[x_name], args.bins + 1)
        centers_y = np.linspace(*common.LIMITS[y_name], args.bins + 1)
        centers_x = 0.5 * (centers_x[:-1] + centers_x[1:])
        centers_y = 0.5 * (centers_y[:-1] + centers_y[1:])
        X, Y = np.meshgrid(centers_x, centers_y, indexing="ij")
        image = common.contour_pmf(axis, X, Y, grid, f_max=args.fel_max)
        common.draw_structure_markers(axis, frames, values, x_name, y_name)
        common.style_axis(axis, x_name, y_name)
        axis.set_title(f"Gen-COMPAS, this run ({os.path.basename(paths['iteration_dir'])})", fontsize=10)

        axis = axes[1, column]
        record = common.load_source_pmf(paths["source_data_dir"], "DESRES", pair)
        Xd, Yd, Fd = common.pmf_to_grid(record)
        common.contour_pmf(axis, Xd, Yd, Fd, f_max=args.fel_max)
        common.draw_structure_markers(axis, frames, values, x_name, y_name)
        common.style_axis(axis, x_name, y_name)
        axis.set_title("DESRES (208 us, paper Source Data)", fontsize=10)

        if column == 0:
            axes[0, column].set_ylabel("Gen-COMPAS\n" + common.AXIS_LABEL[y_name])
            axes[1, column].set_ylabel("DESRES\n" + common.AXIS_LABEL[y_name])

    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0.0, args.fel_max), cmap="turbo"),
        ax=axes, shrink=0.9, pad=0.015)
    colorbar.set_label(f"free energy ({common.PMF_UNIT}), capped at {args.fel_max:g}")
    # anchored below the axes so it cannot cover the axis labels; bbox_inches="tight"
    # grows the canvas to include it
    figure.legend(handles=common.structure_legend_handles(), loc="lower center",
                  bbox_to_anchor=(0.5, -0.015), ncol=4, frameon=False, fontsize=9)
    figure.suptitle("Fig. 2C  Free-energy landscapes (white = above cap or unsampled)")
    figure.savefig(os.path.join(out_dir, "fig2C_fel.png"), dpi=paths["dpi"], bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {os.path.join(out_dir, 'fig2C_fel.png')}")

    # ------------------------------------------- published Gen-COMPAS landscape
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, pair in zip(axes, common.CV_PAIRS):
        record = common.load_source_pmf(paths["source_data_dir"], "GenCOMPAS", pair)
        X, Y, F = common.pmf_to_grid(record)
        common.contour_pmf(axis, X, Y, F, f_max=args.fel_max)
        common.draw_structure_markers(axis, frames, values, *pair)
        common.style_axis(axis, *pair)
        axis.set_title("paper Gen-COMPAS (594 ns)", fontsize=10)
    figure.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0.0, args.fel_max), cmap="turbo"),
        ax=axes, shrink=0.85, pad=0.015).set_label(f"free energy ({common.PMF_UNIT})")
    figure.legend(handles=common.structure_legend_handles(), loc="lower center",
                  bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False, fontsize=9)
    figure.suptitle("Fig. 2C  Gen-COMPAS landscape published with the paper")
    figure.savefig(os.path.join(out_dir, "fig2C_fel_paper_gencompas.png"),
                   dpi=paths["dpi"], bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {os.path.join(out_dir, 'fig2C_fel_paper_gencompas.png')}")

    # ------------------------------------------------------------------ report
    print("[summary] sampled free-energy range, RMSD_CA vs end_to_end")
    print("          (the Source Data workbooks store a ~397 kcal/mol filler in the "
          "unsampled bins,\n           so only bins below 50 kcal/mol are reported here)")
    this_run = weighted_fel(values["RMSD_CA"], values["end_to_end"], weights,
                            x_name="RMSD_CA", y_name="end_to_end", bins=args.bins,
                            temperature=paths["temperature"], fel_max=np.inf)
    for label, data in (
        ("this run", np.asarray(this_run)),
        ("DESRES", common.pmf_to_grid(
            common.load_source_pmf(paths["source_data_dir"], "DESRES",
                                   ("RMSD_CA", "end_to_end")))[2]),
        ("paper Gen-COMPAS", common.pmf_to_grid(
            common.load_source_pmf(paths["source_data_dir"], "GenCOMPAS",
                                   ("RMSD_CA", "end_to_end")))[2]),
    ):
        finite = np.asarray(data, dtype=np.float64)
        finite = finite[np.isfinite(finite) & (finite < 50.0)]
        print(f"  {label:16s} 0 - {finite.max():6.2f} kcal/mol over {finite.size} bins")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
