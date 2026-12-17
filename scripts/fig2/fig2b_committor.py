#!/usr/bin/env python3
"""Fig. 2B - learned committor projected onto the three collective variables.

Three views are produced:

    fig2B_committor.png       the three 2D projections
    fig2B_committor_3d.png    the full 3D CV space
    fig2B_committor_paper.png the projections of the published Source Data
                              committor grid, for direct comparison

In every view the two transition pathways published with the paper
(Source Data sheet D) are overlaid, and both ends of each pathway are marked:
a circle for the pcv=0 end and a square for the pcv=1 end.  The two pathways
share those endpoints exactly, so they are drawn as concentric markers - a
filled disc for pathway 1 inside an unfilled ring for pathway 2 - which keeps
both visible at the same position.

The 3D view is drawn with matplotlib.  Because mplot3d sorts whole artists by a
single representative depth, the cloud and the pathways are cut into depth slabs
and painted back to front, which approximates the per-pixel occlusion a real 3D
renderer would give (see the README).  The endpoint markers join those slabs, so
they are occluded by the cloud in front of them just like the line ends they sit
on.  The default camera (``--elev 5 --azim 90``) is picked so that neither end is
buried in the dense part of the cloud.

Usage:
    python scripts/fig2/fig2b_committor.py [--iteration-dir ...]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_common as common  # noqa: E402


def matplotlib_legend_handles(published):
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], color=common.PATHWAY_COLORS[number], lw=3.5,
               label=common.PATHWAY_NAMES[number])
        for number in sorted(published)
    ]


#: marker per end of a pathway: circle for the pcv=0 end, square for pcv=1
ENDPOINT_MARKER = {"start": "o", "end": "s"}
ENDPOINT_ROW = {"start": 0, "end": -1}


def endpoint_style(number):
    """Face/edge/size for a pathway's endpoint markers.

    The two published pathways share both endpoints exactly, so they are drawn
    as concentric markers rather than on top of each other: pathway 1 is a
    filled disc with a black rim, pathway 2 a larger, unfilled ring in its own
    colour.  A white or any other opaque face would hide pathway 1 completely.
    """
    if number == 1:
        return {"facecolor": common.PATHWAY_COLORS[number], "edgecolor": "black",
                "linewidths": 1.6, "s": 150}
    return {"facecolor": "none", "edgecolor": common.PATHWAY_COLORS[number],
            "linewidths": 2.0, "s": 330}


def endpoint_legend_handles():
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], linestyle="none", marker=ENDPOINT_MARKER[key], markersize=9,
               markerfacecolor="0.35", markeredgecolor="black", markeredgewidth=1.2,
               label=f"pathway {key}")
        for key in ("start", "end")
    ]


def draw_endpoints_2d(axis, published, x_name, y_name):
    for number, record in published.items():
        style = endpoint_style(number)
        for key, row in ENDPOINT_ROW.items():
            axis.scatter(record[x_name][row], record[y_name][row],
                         marker=ENDPOINT_MARKER[key], zorder=50, **style)


def endpoint_xyz(published):
    """The ``(number, key, xyz)`` of every marked pathway end."""
    return [
        (number, key, np.array([record["RMSD_CA"][row], record["RMSD_hx"][row],
                                record["end_to_end"][row]]))
        for number, record in published.items()
        for key, row in ENDPOINT_ROW.items()
    ]


def draw_endpoint_marker(axis, number, key, xyz, zorder):
    axis.scatter([xyz[0]], [xyz[1]], [xyz[2]], marker=ENDPOINT_MARKER[key],
                 depthshade=False, zorder=zorder, **endpoint_style(number))


def draw_endpoints_3d(axis, published, zorder):
    for number, key, xyz in endpoint_xyz(published):
        draw_endpoint_marker(axis, number, key, xyz, zorder)


def render_3d_matplotlib(target, args, q, values, index_3d, published, dpi):
    """Render the 3D CV space with matplotlib, approximating depth interleaving."""
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.view_init(elev=args.elev, azim=args.azim)
    if hasattr(axis, "computed_zorder"):
        axis.computed_zorder = False
    else:
        print("[warn] matplotlib is too old for computed_zorder; depth ordering is fixed")

    axis.set_xlim(*common.LIMITS["RMSD_CA"])
    axis.set_ylim(*common.LIMITS["RMSD_hx"])
    axis.set_zlim(*common.LIMITS["end_to_end"])
    axis.set_xlabel(common.AXIS_LABEL["RMSD_CA"])
    axis.set_ylabel(common.AXIS_LABEL["RMSD_hx"])
    axis.set_zlabel(common.AXIS_LABEL["end_to_end"])

    cloud = np.column_stack([values["RMSD_CA"][index_3d], values["RMSD_hx"][index_3d],
                             values["end_to_end"][index_3d]]).astype(np.float64)
    paths_xyz = {
        number: np.column_stack([record["RMSD_CA"], record["RMSD_hx"], record["end_to_end"]]
                                ).astype(np.float64)
        for number, record in published.items()
    }

    if args.interleave_depth:
        # Larger projected tz means farther from the camera (calibrated against
        # Axes3D's own computed_zorder sorting), so slabs are painted in
        # descending tz order and the nearest slab ends up on top.
        from mpl_toolkits.mplot3d import proj3d

        projection = axis.get_proj()

        def depth_of(points):
            return proj3d.proj_transform(points[:, 0], points[:, 1], points[:, 2], projection)[2]

        cloud_depth = depth_of(cloud)
        edges = np.linspace(cloud_depth.min(), cloud_depth.max(), args.depth_slabs + 1)
        cloud_slab = np.clip(np.digitize(cloud_depth, edges) - 1, 0, args.depth_slabs - 1)

        path_slabs = {}
        for number, xyz in paths_xyz.items():
            vertex_depth = depth_of(xyz)
            segment_depth = 0.5 * (vertex_depth[:-1] + vertex_depth[1:])
            path_slabs[number] = np.clip(np.digitize(segment_depth, edges) - 1,
                                         0, args.depth_slabs - 1)

        # The endpoint markers take the same depth ordering as the pathway
        # segments, so a marker is occluded by the cloud in front of it exactly
        # like the line that ends there.
        endpoints = endpoint_xyz(published)
        endpoint_slabs = [
            int(np.clip(np.digitize(depth_of(xyz[None, :]), edges)[0] - 1, 0,
                        args.depth_slabs - 1))
            for _, _, xyz in endpoints
        ]

        scatter = None
        for slab in range(args.depth_slabs - 1, -1, -1):
            base = 10 + 2 * (args.depth_slabs - slab)
            inside = cloud_slab == slab
            if inside.any():
                scatter = axis.scatter(cloud[inside, 0], cloud[inside, 1], cloud[inside, 2],
                                       c=q[index_3d][inside], cmap="coolwarm", s=2,
                                       alpha=args.alpha_3d, vmin=0.0, vmax=1.0,
                                       linewidths=0, rasterized=True, zorder=base)
            for number, xyz in paths_xyz.items():
                for segment in np.flatnonzero(path_slabs[number] == slab):
                    axis.plot(xyz[segment:segment + 2, 0], xyz[segment:segment + 2, 1],
                              xyz[segment:segment + 2, 2],
                              color=common.PATHWAY_COLORS[number], lw=3.5,
                              solid_capstyle="round", zorder=base + 1)
            for (number, key, xyz), slab_of in zip(endpoints, endpoint_slabs):
                if slab_of == slab:
                    draw_endpoint_marker(axis, number, key, xyz, base + 3)
        if scatter is None:
            scatter = axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=q[index_3d],
                                   cmap="coolwarm", s=2, alpha=args.alpha_3d,
                                   vmin=0.0, vmax=1.0, linewidths=0, rasterized=True)
        print(f"[info] depth-interleaved rendering with {args.depth_slabs} slabs")
    else:
        scatter = axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=q[index_3d],
                               cmap="coolwarm", s=2, alpha=args.alpha_3d,
                               vmin=0.0, vmax=1.0, linewidths=0, rasterized=True, zorder=1)
        for number, xyz in paths_xyz.items():
            axis.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=common.PATHWAY_COLORS[number],
                      lw=3.5, zorder=10, solid_capstyle="round")
        draw_endpoints_3d(axis, published, zorder=20)

    axis.set_title(f"Fig. 2B  committor in the three-CV space "
                   f"({index_3d.size} frames, alpha={args.alpha_3d:g})")
    axis.legend(handles=matplotlib_legend_handles(published) + endpoint_legend_handles(),
                loc="upper left", fontsize=8)
    figure.colorbar(scatter, ax=axis, shrink=0.6, pad=0.1).set_label("committor q")
    figure.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {target}  (matplotlib)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    parser.add_argument("--samples", type=int, default=200_000,
                        help="frames drawn in the 2D scatters (0 = all)")
    parser.add_argument("--samples-3d", type=int, default=100_000,
                        help="frames drawn in the 3D view (0 = same as --samples)")
    parser.add_argument("--alpha-3d", type=float, default=0.3,
                        help="point opacity in the 3D view; kept below 1 so occluded "
                             "pathway segments stay visible through the cloud")
    parser.add_argument("--interleave-depth", action=argparse.BooleanOptionalAction, default=True,
                        help="cut the cloud and the pathways into depth slabs so they are "
                             "interleaved like a real 3D viewer (default); --no-interleave-depth "
                             "draws the pathways on top of the whole cloud")
    parser.add_argument("--depth-slabs", type=int, default=24,
                        help="number of depth slabs used by --interleave-depth")
    parser.add_argument("--elev", type=float, default=5.0,
                        help="camera elevation of the 3D view.  The default keeps the "
                             "unfolded endpoint out of the dense part of the cloud so "
                             "both pathway markers stay visible")
    parser.add_argument("--azim", type=float, default=90.0,
                        help="camera azimuth of the 3D view (see --elev)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    paths = common.resolve_paths(args)
    out_dir = paths["out_dir"]
    if not os.path.isfile(paths["cache"]):
        raise SystemExit(f"missing cache {paths['cache']} - run prepare_fig2_data.py first")

    with np.load(paths["cache"], allow_pickle=False) as handle:
        q = handle["q"]
        values = {
            "RMSD_CA": handle["rmsd_ca"],
            "RMSD_hx": handle["rmsd_hx"],
            "end_to_end": handle["end_to_end"],
        }
    count = q.size
    if args.samples and args.samples < count:
        index = np.random.default_rng(args.seed).choice(count, args.samples, replace=False)
    else:
        index = np.arange(count)
    print(f"[info] {index.size} of {count} frames drawn")

    published = common.load_source_paths(paths["source_data_dir"])

    # ---------------------------------------------------------------- 2D views
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for axis, (x_name, y_name) in zip(axes, common.CV_PAIRS):
        scatter = axis.scatter(values[x_name][index], values[y_name][index],
                               c=q[index], cmap="coolwarm", s=2, alpha=0.25,
                               vmin=0.0, vmax=1.0, linewidths=0, rasterized=True)
        for number, record in published.items():
            axis.plot(record[x_name], record[y_name],
                      color=common.PATHWAY_COLORS[number], lw=2.5,
                      label=common.PATHWAY_NAMES[number])
        draw_endpoints_2d(axis, published, x_name, y_name)
        common.style_axis(axis, x_name, y_name)
        axis.set_title("Gen-COMPAS (this run)", fontsize=10)
        axis.legend(handles=axis.get_legend_handles_labels()[0] + endpoint_legend_handles(),
                    loc="best", fontsize=8, framealpha=0.9)
    colorbar = figure.colorbar(scatter, ax=axes, shrink=0.85, pad=0.015)
    colorbar.set_label("committor q")
    figure.suptitle("Fig. 2B  Committor projected onto the collective variables "
                    "(paper pathways overlaid)")
    figure.savefig(os.path.join(out_dir, "fig2B_committor.png"),
                   dpi=paths["dpi"], bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {os.path.join(out_dir, 'fig2B_committor.png')}")

    # ------------------------------------------------------------------ 3D view
    count_3d = args.samples_3d
    if count_3d and count_3d < count:
        index_3d = np.random.default_rng(args.seed + 1).choice(count, count_3d, replace=False)
    else:
        index_3d = index
    print(f"[info] {index_3d.size} of {count} frames drawn in the 3D view")

    target_3d = os.path.join(out_dir, "fig2B_committor_3d.png")
    render_3d_matplotlib(target_3d, args, q, values, index_3d, published, paths["dpi"])

    # ----------------------------------------------------- published committor
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for axis, pair in zip(axes, common.CV_PAIRS):
        record = common.load_source_committor(paths["source_data_dir"], pair)
        x_name, y_name = pair
        mask = np.isfinite(record["q"])
        scatter = axis.scatter(record["x"][mask], record["y"][mask], c=record["q"][mask],
                               cmap="coolwarm", s=26, vmin=0.0, vmax=1.0,
                               edgecolors="none")
        for number, pathway in published.items():
            axis.plot(pathway[x_name], pathway[y_name],
                      color=common.PATHWAY_COLORS[number], lw=2.5,
                      label=common.PATHWAY_NAMES[number])
        draw_endpoints_2d(axis, published, x_name, y_name)
        common.style_axis(axis, x_name, y_name)
        axis.set_title("paper Source Data (DESRES frames)", fontsize=10)
        axis.legend(handles=axis.get_legend_handles_labels()[0] + endpoint_legend_handles(),
                    loc="best", fontsize=8, framealpha=0.9)
    figure.colorbar(scatter, ax=axes, shrink=0.85, pad=0.015).set_label("committor q")
    figure.suptitle("Fig. 2B  reference committor from the paper Source Data")
    figure.savefig(os.path.join(out_dir, "fig2B_committor_paper.png"),
                   dpi=paths["dpi"], bbox_inches="tight")
    plt.close(figure)
    print(f"[ok] wrote {os.path.join(out_dir, 'fig2B_committor_paper.png')}")

    # ------------------------------------------------------------------ report
    print("[summary] committor statistics (this run)")
    print(f"  q mean   = {q.mean():.4f}")
    print(f"  q median = {np.median(q):.4f}")
    print(f"  frames with 0.4 <= q <= 0.6 : {100.0 * ((q >= 0.4) & (q <= 0.6)).mean():.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
