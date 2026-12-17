"""Shared helpers for the Fig. 2 reproduction scripts (Trp-cage demo).

The scripts in this directory rebuild panels A-D of Fig. 2 of Gen-COMPAS
(*Breaking the Timescale Barrier: Generative Discovery of Conformational
Free-Energy Landscapes and Transition Pathways*, Nature 2026 /
arXiv:2510.24979) from a finished Gen-COMPAS iteration, and overlay the
reference data published with that paper (DESRES PMF / committor and the two
paper pathways).

CV naming
---------
The paper and this repository use different names for the same three
collective variables:

    paper (Source Data)      this repository (colvars / RiteWeight)
    --------------------     --------------------------------------
    RMSD_CA                  RMSD_to_folded   (all 20 C-alpha, vs folded.pdb)
    RMSD_hx                  RMSD_helix       (C-alpha of residues 2-8)
    end_to_end               end_to_end

``RMSD_CA``/``end_to_end`` are read directly from the RiteWeight frame table;
``RMSD_helix`` is not stored there and is rebuilt from the internal Z-matrix
feature cache (see :func:`reconstruct_ca`).

Every script defaults to the newest ``*th.Iteration`` directory found under
``examples/0.DEMO_Trp-cage/workflow_output``.  Override with ``--iteration-dir``.
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Physics / figure constants
# --------------------------------------------------------------------------

KB_KCAL_PER_MOL_K = 0.00198720425864083
DEFAULT_TEMPERATURE_K = 290.0

#: C-alpha of residues 2-8 define the alpha-helix CV (paper ``RMSD_hx``).
HELIX_RESIDUES = tuple(range(2, 9))
#: zero-based indices of the atoms above inside the 20-C-alpha selection
HELIX_INDICES = np.array([residue - 1 for residue in HELIX_RESIDUES])

N_CA = 20
#: internal Z-matrix features = 3N - 6
N_ZMAT = 3 * N_CA - 6

#: consistent plot ranges (Angstrom)
LIMITS = {
    "RMSD_CA": (0.0, 14.0),
    "RMSD_hx": (0.0, 4.8),
    "end_to_end": (3.0, 36.0),
}

AXIS_LABEL = {
    "RMSD_CA": r"RMSD$_{\rm CA}$ ($\mathrm{\AA}$)",
    "RMSD_hx": r"RMSD$_{\rm hx}$ ($\mathrm{\AA}$)",
    "end_to_end": r"end-to-end distance ($\mathrm{\AA}$)",
}

#: column of the RiteWeight frame table for each paper CV
FRAME_TABLE_COLUMN = {
    "RMSD_CA": "RMSD_to_folded",
    "RMSD_hx": None,  # rebuilt from the feature cache
    "end_to_end": "end_to_end",
}

CV_PAIRS = [
    ("RMSD_CA", "end_to_end"),
    ("RMSD_CA", "RMSD_hx"),
    ("RMSD_hx", "end_to_end"),
]

_ORIGIN_PREFIX = {"DESRES": "desres", "GenCOMPAS": "gencompas"}
_PAIR_SUFFIX = {
    ("RMSD_CA", "end_to_end"): "rmsd_ca_end_to_end",
    ("RMSD_CA", "RMSD_hx"): "rmsd_ca_hx",
    ("RMSD_hx", "end_to_end"): "rmsd_hx_end_to_end",
}

SOURCE_COMMITTOR_STEM = {
    ("RMSD_CA", "RMSD_hx"): "Committor_RMSD_CA_RMSD_hx",
    ("RMSD_CA", "end_to_end"): "Committor_RMSD_CA_end_to_end",
    ("RMSD_hx", "end_to_end"): "Committor_RMSD_hx_end_to_end",
}

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "0.DEMO_Trp-cage")
DEFAULT_SOURCE_DIR = os.path.join(os.path.dirname(__file__), "data", "fig2_source_data")

PATHWAY_NAMES = {1: "pathway 1 (helix-first)", 2: "pathway 2 (collapse-first)"}
#: orange-yellow and green, chosen to stand out against the blue-red committor cloud
PATHWAY_COLORS = {1: "#FFA500", 2: "#2CA02C"}


# --------------------------------------------------------------------------
# Path resolution
# --------------------------------------------------------------------------

def find_latest_iteration(example_dir: str) -> str:
    """Return the highest-numbered ``<n>th.Iteration`` directory."""
    pattern = os.path.join(example_dir, "workflow_output", "*th.Iteration")
    candidates = []
    for path in glob.glob(pattern):
        match = re.search(r"(\d+)(?:st|nd|rd|th)\.Iteration$", path)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No *th.Iteration directory under {example_dir}/workflow_output")
    return sorted(candidates)[-1][1]


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach the path arguments every Fig. 2 script understands."""
    parser.add_argument("--example-dir", default=DEFAULT_EXAMPLE_DIR,
                        help="Trp-cage example directory (defaults to examples/0.DEMO_Trp-cage)")
    parser.add_argument("--iteration-dir", default=None,
                        help="iteration to analyse (defaults to the newest one)")
    parser.add_argument("--source-data-dir", default=DEFAULT_SOURCE_DIR,
                        help="directory holding the paper Source Data CSV files")
    parser.add_argument("--out-dir", default=None,
                        help="output directory (defaults to <iteration-dir>/analysis/fig2)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE_K,
                        help="temperature in K used for free-energy conversion")
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def resolve_paths(args) -> dict:
    example_dir = os.path.abspath(args.example_dir)
    iteration_dir = os.path.abspath(args.iteration_dir) if args.iteration_dir else find_latest_iteration(example_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(iteration_dir, "analysis", "fig2")
    os.makedirs(out_dir, exist_ok=True)
    return {
        "example_dir": example_dir,
        "iteration_dir": iteration_dir,
        "source_data_dir": os.path.abspath(args.source_data_dir),
        "out_dir": out_dir,
        "cache": os.path.join(out_dir, "fig2_cache.npz"),
        "temperature": float(args.temperature),
        "dpi": int(args.dpi),
    }


# --------------------------------------------------------------------------
# Gen-COMPAS run data
# --------------------------------------------------------------------------

def load_feature_cache(iteration_dir: str):
    """Memory-map the RiteWeight internal-coordinate feature matrix."""
    path = os.path.join(iteration_dir, "riteweight", "features_internal_zmat.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"RiteWeight feature cache not found: {path}")
    handle = np.load(path, mmap_mode="r")
    return handle["X"]


def load_frame_table(iteration_dir: str):
    """Read the RiteWeight frame table (CVs + weights + labels)."""
    import pandas as pd

    path = os.path.join(iteration_dir, "riteweight", "frame_weights.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"RiteWeight frame table not found: {path}")
    return pd.read_csv(path)


def find_vcn_model(iteration_dir: str) -> str:
    """Locate the TorchScript VCN exported by ``train_committor``."""
    model_dir = os.path.join(iteration_dir, "models", "vcn")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"No VCN model directory: {model_dir}")
    names = [name for name in os.listdir(model_dir) if name.endswith(".pt")]
    preferred = sorted(name for name in names if "cpu" in name and "best" in name)
    fallback = sorted(names)
    chosen = preferred or fallback
    if not chosen:
        raise FileNotFoundError(f"No TorchScript VCN checkpoint under {model_dir}")
    return os.path.join(model_dir, chosen[-1])


def reconstruct_ca(zmat: np.ndarray) -> np.ndarray:
    """Rebuild C-alpha coordinates from the fixed-anchor internal coordinates.

    ``zmat`` follows ``vcn.zmatrix.get_minimal_internal_coordinates``: two
    distances and one angle anchor the first three atoms, then every later atom
    ``k`` contributes ``distance(a0, ak)``, ``angle(a1, a0, ak)`` and
    ``dihedral(a2, a1, a0, ak)``.

    The reconstruction is not aligned to any reference frame, so RMSDs must be
    computed after a Kabsch superposition (:func:`helix_rmsd`).

    Returns an ``(n_frames, 20, 3)`` array in the same length unit as the
    features (nanometres).
    """
    z = np.asarray(zmat, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != N_ZMAT:
        raise ValueError(f"Expected an (n, {N_ZMAT}) Z-matrix, got {z.shape}")

    n_frames = z.shape[0]
    coords = np.zeros((n_frames, N_CA, 3), dtype=np.float64)
    coords[:, 1, 0] = z[:, 0]
    coords[:, 2, 0] = z[:, 1] * np.cos(z[:, 2])
    coords[:, 2, 1] = z[:, 1] * np.sin(z[:, 2])

    distances, angles, dihedrals = z[:, 3:20], z[:, 20:37], z[:, 37:54]
    for k in range(3, N_CA):
        r, theta, phi = distances[:, k - 3], angles[:, k - 3], dihedrals[:, k - 3]
        coords[:, k, 0] = r * np.cos(theta)
        coords[:, k, 1] = r * np.sin(theta) * np.cos(phi)
        coords[:, k, 2] = -r * np.sin(theta) * np.sin(phi)
    return coords


def reference_ca(example_dir: str):
    """C-alpha coordinates of ``folded.pdb`` and its alpha-helix subset (nm)."""
    import mdtraj as md

    path = os.path.join(example_dir, "NAMD_inputs", "folded.pdb")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Folded reference structure not found: {path}")
    traj = md.load(path)
    ca = traj.topology.select("name CA")
    xyz = traj.xyz[0][ca]
    return xyz, xyz[HELIX_INDICES]


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Batched Kabsch-aligned RMSD between ``(n, m, 3)`` and ``(m, 3)`` arrays."""
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mobile = mobile - mobile.mean(axis=1, keepdims=True)
    target = target - target.mean(axis=0, keepdims=True)

    covariance = np.einsum("fni,nj->fij", mobile, target)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", u, vt)))
    correction = np.zeros((mobile.shape[0], 3, 3))
    correction[:, 0, 0] = 1.0
    correction[:, 1, 1] = 1.0
    correction[:, 2, 2] = sign
    rotation = np.einsum("fij,fjk,fkl->fil", u, correction, vt)
    aligned = np.einsum("fni,fij->fnj", mobile, rotation)
    return np.sqrt(((aligned - target) ** 2).sum(axis=(1, 2)) / mobile.shape[1])


def helix_rmsd(coords: np.ndarray, ref_helix: np.ndarray) -> np.ndarray:
    """Alpha-helix C-alpha RMSD in Angstrom from reconstructed coordinates (nm)."""
    helix_nm = np.asarray(coords)[:, HELIX_INDICES, :]
    return kabsch_rmsd(helix_nm * 10.0, np.asarray(ref_helix) * 10.0)


# --------------------------------------------------------------------------
# Paper Source Data
# --------------------------------------------------------------------------

def _read_named_csv(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Source Data file not found: {path}")
    return np.genfromtxt(path, delimiter=",", names=True)


def load_source_pmf(source_data_dir: str, origin: str, pair) -> dict:
    """Load one paper PMF grid (``origin`` in {'DESRES', 'GenCOMPAS'})."""
    if origin not in _ORIGIN_PREFIX:
        raise ValueError(f"Unknown PMF origin: {origin!r}")
    stem = f"pmf_{_ORIGIN_PREFIX[origin]}_{_PAIR_SUFFIX[tuple(pair)]}"
    path = os.path.join(source_data_dir, "C", stem + ".csv")
    data = _read_named_csv(path)
    x_name, y_name = pair
    return {"x": data[x_name], "y": data[y_name], "pmf": data["PMF"],
            "x_name": x_name, "y_name": y_name, "origin": origin, "path": path}


def load_source_committor(source_data_dir: str, pair) -> dict:
    """Load the paper committor projection for a CV pair (Source Data sheet B)."""
    path = os.path.join(source_data_dir, "B", SOURCE_COMMITTOR_STEM[tuple(pair)] + ".csv")
    data = _read_named_csv(path)
    x_name, y_name = pair
    return {"x": data[x_name], "y": data[y_name], "q": data["committor"],
            "x_name": x_name, "y_name": y_name, "path": path}


def load_source_paths(source_data_dir: str) -> dict:
    """Load the two published transition pathways (Source Data sheet D)."""
    paths = {}
    for index in (1, 2):
        path = os.path.join(
            source_data_dir, "D",
            f"trp-cage_paths_compact_RMSD_CA_RMSD_hx_string_components_path{index}.csv",
        )
        data = _read_named_csv(path)
        paths[index] = {"pcv": data["pcv"], "RMSD_CA": data["RMSD_CA"], "RMSD_hx": data["RMSD_hx"],
                        "end_to_end": data["end_to_end"], "committor": data["committor"],
                        "path": path}
    return paths


def load_source_desres_committor(source_data_dir: str) -> dict:
    """DESRES reference committor, and Gen-COMPAS committor scored on DESRES frames."""
    out = {}
    for key, name in (("reference", "desres_reference_committor"),
                      ("gencompas_on_desres", "desres_predicted_from_GenCOMPAS_committor")):
        out[key] = _read_named_csv(os.path.join(source_data_dir, "E", name + ".csv"))
    return out


# --------------------------------------------------------------------------
# Small plotting helpers
# --------------------------------------------------------------------------

def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if not hi > lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def pmf_to_grid(record: dict):
    """Return ``(X, Y, F)`` 2-D arrays for a flat Source Data PMF record."""
    x, y, f = (np.asarray(record[key], dtype=np.float64) for key in ("x", "y", "pmf"))
    xu, yu = np.unique(x), np.unique(y)
    if xu.size * yu.size != x.size:
        raise ValueError("Source Data PMF is not a complete rectangular grid")
    grid = np.full((xu.size, yu.size), np.nan)
    grid[np.searchsorted(xu, x), np.searchsorted(yu, y)] = f
    X, Y = np.meshgrid(xu, yu, indexing="ij")
    return X, Y, grid


def contour_pmf(axis, X, Y, F, *, f_max: float, levels: int = 21, cmap: str = "turbo"):
    """Draw a capped PMF contour with unsampled / high bins left white."""
    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad("white")
    masked = np.ma.masked_invalid(np.where(F > f_max, np.nan, F))
    return axis.contourf(X, Y, masked, levels=np.linspace(0.0, f_max, levels), cmap=colormap)


def style_axis(axis, x_name: str, y_name: str) -> None:
    axis.set_xlabel(AXIS_LABEL[x_name])
    axis.set_ylabel(AXIS_LABEL[y_name])
    if x_name in LIMITS:
        axis.set_xlim(*LIMITS[x_name])
    if y_name in LIMITS:
        axis.set_ylim(*LIMITS[y_name])


#: paper units for the Source Data PMF columns are kcal/mol (inferred from the
#: Gen-COMPAS landscape, whose populated range 0-5 kcal/mol matches the
#: repository's own FEL_estimate output).
PMF_UNIT = "kcal/mol"


def free_energy_from_histogram(histogram: np.ndarray, temperature: float) -> np.ndarray:
    """``F = -kT ln P`` in kcal/mol, shifted so that the minimum is zero."""
    probability = np.asarray(histogram, dtype=np.float64)
    total = probability.sum()
    if total <= 0:
        raise ValueError("Empty histogram")
    probability = probability / total
    with np.errstate(divide="ignore"):
        free_energy = -KB_KCAL_PER_MOL_K * temperature * np.log(probability)
    finite = np.isfinite(free_energy)
    free_energy[finite] -= free_energy[finite].min()
    return free_energy


def native_normalized(values, name: str) -> np.ndarray:
    """Min-max normalize onto the shared limits and flip so that native == 1."""
    lower, upper = LIMITS[name]
    scaled = np.clip((np.asarray(values, dtype=np.float64) - lower) / (upper - lower), 0.0, 1.0)
    return 1.0 - scaled


#: frames counted as the transition region, i.e. away from both basins
TRANSITION_Q = (0.2, 0.8)


def transition_route_split(cache_path: str, seed: int = 0, sample_limit: int = 200_000) -> dict:
    """Split the transition region into its two competing folding routes.

    The paper's Trp-cage mechanism is bifurcated, so the transition region holds
    *two* transition states rather than one: a helix-first route that nucleates
    the alpha-helix before consolidating the core, and a collapse-first route
    that hydrophobically collapses first and forms the helix later.  The
    descriptors are exactly those two features - how helical the chain already
    is, and how far it has already collapsed.

    Returns the per-frame route assignment (``-1`` outside the transition
    region), the cluster index of the helix-first route, the committor and the
    cached CVs.
    """
    from sklearn.cluster import KMeans

    with np.load(cache_path, allow_pickle=False) as handle:
        q = handle["q"].astype(np.float64)
        values = {
            "RMSD_CA": handle["rmsd_ca"].astype(np.float64),
            "RMSD_hx": handle["rmsd_hx"].astype(np.float64),
            "end_to_end": handle["end_to_end"].astype(np.float64),
        }

    helical = native_normalized(values["RMSD_hx"], "RMSD_hx")
    collapsed = native_normalized(values["end_to_end"], "end_to_end")

    transition = (q > TRANSITION_Q[0]) & (q < TRANSITION_Q[1])
    index = np.flatnonzero(transition)
    if index.size < 1000:
        raise SystemExit("too few transition-region frames to define pathways")

    sample = index
    if index.size > sample_limit:
        sample = np.random.default_rng(seed).choice(index, sample_limit, replace=False)
    features = np.stack([helical[sample], collapsed[sample]], axis=1)
    centers = KMeans(n_clusters=2, random_state=seed, n_init=10).fit(features).cluster_centers_

    descriptors = np.stack([helical[transition], collapsed[transition]], axis=1)
    labels = np.argmin(((descriptors[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
    assignment = np.full(q.size, -1, dtype=np.int8)
    assignment[transition] = labels

    return {
        "assignment": assignment,
        "helix_cluster": int(np.argmax(centers[:, 0])),
        "q": q,
        "values": values,
    }


#: the representative structures of panel A, in the order they are drawn
REPRESENTATIVE_FRAMES = (
    "folded",
    "transition_helix_first",
    "transition_collapse_first",
    "unfolded",
)

STRUCTURE_LABEL = {
    "folded": "folded",
    "transition_helix_first": "transition state (helix-first)",
    "transition_collapse_first": "transition state (collapse-first)",
    "unfolded": "unfolded",
}

#: marker per representative structure, shared by panel A and the map panels
STRUCTURE_MARKER = {
    "folded": "o",
    "transition_helix_first": "^",
    "transition_collapse_first": "v",
    "unfolded": "s",
}


def representative_frames(cache_path: str, seed: int = 0) -> dict:
    """Frame of the folded state, both transition states and the unfolded state.

    Shared by panel A, which draws these frames, and the free-energy maps, which
    mark them, so both always refer to the same four conformations.
    """
    with np.load(cache_path, allow_pickle=False) as handle:
        q = handle["q"].astype(np.float64)
        rmsd_ca = handle["rmsd_ca"].astype(np.float64)

    split = transition_route_split(cache_path, seed)
    picked = {
        "folded": int(np.argmin(rmsd_ca)),
        "unfolded": int(np.argmax(rmsd_ca)),
    }
    for key, cluster in (("transition_helix_first", split["helix_cluster"]),
                         ("transition_collapse_first", 1 - split["helix_cluster"])):
        members = np.flatnonzero(split["assignment"] == cluster)
        if members.size == 0:
            raise SystemExit(f"no frames assigned to the {key} route")
        picked[key] = int(members[np.argmin(np.abs(q[members] - 0.5))])
    return picked


def draw_structure_markers(axis, frames: dict, values: dict, x_name: str, y_name: str) -> None:
    """Mark the representative structures on a map projected onto ``x_name``/``y_name``.

    Each marker is a black disc inside a white halo, which keeps it legible on
    both a saturated part of the colour map and the white bins that the panels
    leave for unsampled or above-cap regions - the transition states routinely
    fall in the latter, where a white marker would simply disappear.
    """
    for name in REPRESENTATIVE_FRAMES:
        frame = frames[name]
        x, y = values[x_name][frame], values[y_name][frame]
        marker = STRUCTURE_MARKER[name]
        axis.scatter(x, y, marker=marker, s=280, facecolor="none",
                     edgecolor="white", linewidths=3.5, zorder=49)
        axis.scatter(x, y, marker=marker, s=110, facecolor="black",
                     edgecolor="white", linewidths=1.2, zorder=50)


def structure_legend_handles() -> list:
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], linestyle="none", marker=STRUCTURE_MARKER[name], markersize=9,
               markerfacecolor="black", markeredgecolor="white", markeredgewidth=1.2,
               label=STRUCTURE_LABEL[name])
        for name in REPRESENTATIVE_FRAMES
    ]
