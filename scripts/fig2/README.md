# Fig. 2 reproduction - Trp-cage demo

Scripts that rebuild Fig. 2 (panels A-D) of

> *Breaking the Timescale Barrier: Generative Discovery of Conformational
> Free-Energy Landscapes and Transition Pathways*, Nature 2026 -
> [10.1038/s41586-026-11025-1](https://www.nature.com/articles/s41586-026-11025-1),
> [arXiv:2510.24979](https://arxiv.org/abs/2510.24979)

from a finished Gen-COMPAS iteration, and that overlay the reference data
published with that paper (the DESRES free-energy landscapes, the committor
projections and the two transition pathways).

## Quick start

```bash
# from the repository root, with the Gen-COMPAS environment active
PYTHON=.venv/bin/python bash scripts/fig2/run_all.sh \
    --iteration-dir examples/0.DEMO_Trp-cage/workflow_output/6th.Iteration
```

`run_all.sh` forwards every argument to each panel script, except `--force`
which it passes only to `prepare_fig2_data.py` (the only script that accepts it).
Without `--iteration-dir` the newest `*th.Iteration` under
`examples/0.DEMO_Trp-cage/workflow_output` is used and all output goes to
`<iteration-dir>/analysis/fig2/`.

Individual steps:

```bash
python scripts/fig2/prepare_fig2_data.py  --iteration-dir ...   # cache CVs + committor
python scripts/fig2/fig2a_structures.py   --iteration-dir ...   # panel A
python scripts/fig2/fig2b_committor.py    --iteration-dir ...   # panel B
python scripts/fig2/fig2c_fel.py          --iteration-dir ...   # panel C
python scripts/fig2/fig2d_pathways.py     --iteration-dir ...   # panel D
```

## Scripts

| script | purpose | main outputs |
| --- | --- | --- |
| `prepare_fig2_data.py` | scores the whole RiteWeight frame set with the iteration's VCN and rebuilds the alpha-helix RMSD; writes `fig2_cache.npz` | `fig2_cache.npz` |
| `fig2a_structures.py` | representative folded / two transition-state / unfolded structures | `fig2A_structures.png`, `fig2A_{folded,transition_helix_first,transition_collapse_first,unfolded}.pdb` |
| `fig2b_committor.py` | learned committor projected onto the three CVs, 2D and 3D, with the published pathways overlaid and both endpoints marked | `fig2B_committor.png`, `fig2B_committor_3d.png`, `fig2B_committor_paper.png` |
| `fig2c_fel.py` | weighted free-energy landscapes: this run vs DESRES, plus the landscape published with the paper; the panel A structures are marked on every panel | `fig2C_fel.png`, `fig2C_fel_paper_gencompas.png` |
| `fig2d_pathways.py` | normalized CVs and committor along the two pathways | `fig2D_pathways.png`, `fig2D_pathways_this_run.png` |
| `download_fig2_source_data.py` | fetches the paper Source Data and unpacks it; probes the historical DESRES endpoints | `data/fig2_source_data/**`, `data/41586_2026_11025_MOESM4_ESM.xlsx` |
| `fig2_common.py` | shared paths, CV naming, Z-matrix reconstruction, plotting helpers | - |

Common options accepted by every panel script (via `fig2_common.add_common_arguments`):

| option | default | meaning |
| --- | --- | --- |
| `--example-dir` | `examples/0.DEMO_Trp-cage` | Trp-cage example directory |
| `--iteration-dir` | newest `*th.Iteration` | iteration to analyse |
| `--out-dir` | `<iteration-dir>/analysis/fig2` | where figures are written |
| `--source-data-dir` | `scripts/fig2/data/fig2_source_data` | paper Source Data CSVs |
| `--temperature` | `290.0` | temperature for `F = -kT ln P` |
| `--dpi` | `200` | figure resolution |

Panel-specific extras, panel B: `--samples`, `--samples-3d`, `--alpha-3d`,
`--depth-slabs`, `--interleave-depth`, `--elev`, `--azim`, `--seed`; panel C:
`--bins`, `--fel-max`, `--seed`; panel D: `--bins`, `--seed`, `--skip-this-run`;
panel A: `--folded-frame`, `--transition-frame-helix-first`,
`--transition-frame-collapse-first`, `--unfolded-frame`, `--topology`, `--seed`.


## Collective variables

The paper and this repository name the same three CVs differently:

| paper (Source Data) | this repository |
| --- | --- |
| `RMSD_CA` | `RMSD_to_folded` - all 20 C-alpha vs `folded.pdb`, read from the RiteWeight frame table |
| `RMSD_hx` | `RMSD_helix` - C-alpha of residues 2-8; **not** stored by RiteWeight, rebuilt from the internal Z-matrix feature cache |
| `end_to_end` | `end_to_end` - read from the RiteWeight frame table |

`RMSD_hx` is recovered by inverting
`vcn.zmatrix.get_minimal_internal_coordinates` (fixed-anchor internal
coordinates, 3N-6 = 54 features for 20 C-alpha atoms) and taking a
Kabsch-aligned RMSD of residues 2-8. Reconstructing rather than re-reading the
trajectories keeps the panel scripts cheap enough to run on the full frame set.

## DESRES data

Fig. 2C compares Gen-COMPAS against the 208 us Trp-cage trajectory of
Lindorff-Larsen et al., *Science* 334, 517 (2011).

**The DESRES Anton trajectory itself could not be downloaded.**
`download_fig2_source_data.py --try-desres` re-probes the historical endpoints;
as of this writing every candidate either returns HTTP 404
(`downloads/download_trajectory_folding.cgi`, `..._fastfolding.cgi`,
`..._proteinfolding.cgi`, `.../downloads/`) or redirects to the generic
`/resources.html` page, which no longer lists the fast-folding release. The
release also required accepting DESRES terms behind a form, so it was never
mirrored in a directly fetchable form.

What *is* used instead, and is arguably the more appropriate reference for a
figure-level reproduction, is the **official Source Data Fig. 2** published with
the Nature article. That workbook contains the DESRES landscapes already
projected onto exactly the CVs the figure shows:

* `data/fig2_source_data/C/pmf_desres_rmsd_ca_end_to_end.csv` (and the `_ca_hx`
  and `_hx_end_to_end` variants) - DESRES PMF, 100x100 grid
* `data/fig2_source_data/C/pmf_gencompas_*` - the Gen-COMPAS PMF published with
  the paper, i.e. the target of this reproduction
* `data/fig2_source_data/B/Committor_*` - the Gen-COMPAS committor evaluated on
  DESRES configurations and projected onto the CV pairs (the paper's panel B);
  `E/desres_reference_committor.csv` is the DESRES first-arrival committor
* `data/fig2_source_data/D/*_path{1,2}.csv` - the two published pathways used by
  panel D

Because the Source Data already contains every projection the figure needs, the
DESRES trajectory itself is not required to reproduce panels B-D. Only a future
re-derivation of the CVs from raw coordinates would need it.

To refresh them:

```bash
python scripts/fig2/download_fig2_source_data.py --force --try-desres
```

### Units of the Source Data PMF columns

The workbook columns are labelled only `PMF`. They are **kcal/mol**: the
Supplementary Information reports every Gen-COMPAS barrier and end-state
difference in kcal/mol (for example "5-6 kcal/mol" and "DeltaG_AB < 1 kcal/mol"),
and the Gen-COMPAS landscape's populated range of 0-5 kcal/mol matches the
`F_max: 5.0` of the repository's own `FEL_estimate` configuration. Both grids
store a roughly 397 kcal/mol filler in the unsampled bins, which is why every
panel masks values above `--fel-max` (default 5 kcal/mol) to white.

## Conventions and caveats

* **Reaction coordinate direction.** In panel D, 0 = unfolded and 1 = folded.
  For the published pathways this is the paper's `pcv`; for `fig2D_pathways_this_run.png`
  it is the `RMSD_CA` progress variable. Every CV is min-max normalized onto the
  shared limits of `fig2_common.LIMITS` and flipped so that 1 means native-like.
* **The `_this_run` pathways are derived, not published.** Transition-region
  frames (`0.2 < q < 0.8`) are split with k-means into a helix-first and a
  collapse-first route using the native-normalized helix and end-to-end CVs as
  descriptors. This mirrors the bifurcated mechanism the paper reports; it is not
  the paper's own path-finding algorithm.
* **Panel A shows two transition states, not one.** The paper's Trp-cage
  mechanism is bifurcated - "early helix nucleation followed by core
  consolidation" against "hydrophobic collapse ... with helix formation lagging
  behind" - so the transition region contains two separatrices rather than a
  single one, and `fig2A_structures.png` carries one representative structure per
  route. Both are picked as the frame with `q` closest to 0.5 inside its own
  cluster of the same `fig2_common.transition_route_split` used by panel D, and
  the panel titles carry `RMSD_hx` precisely because that is what separates them:
  on the delivered figure both transition states sit at `q = 0.50` and
  `d ~ 20 A`, but the helix-first one has already formed its helix
  (`RMSD_hx = 1.21 A`) whereas the collapse-first one has not
  (`RMSD_hx = 3.48 A`).
* **Panel C marks those same four structures.** `fig2C_fel.png` (both rows) and
  `fig2C_fel_paper_gencompas.png` carry one marker per representative structure -
  circle = folded, up/down triangle = the two transition states, square =
  unfolded - at their coordinates in each CV pair, so the mechanism can be read
  off the landscape. The frames come from `fig2_common.representative_frames`,
  the identical selection panel A draws, so the two panels cannot drift apart.
  On the DESRES and paper-Gen-COMPAS panels the markers show where *this run's*
  conformations fall on those reference landscapes.
* **`fig2C_fel.png` is a like-for-like overlay of two different samplings.** The
  top row is the weighted FEL of this run's cumulative RiteWeight sampling; the
  bottom row is DESRES from the Source Data. Both are drawn with the same
  `--fel-max`, but the DESRES landscape is far better sampled (208 us) and
  therefore reaches much deeper wells and higher barriers (up to ~47 kcal/mol in
  populated bins at the 100x100 grid).
* **The end-to-end CV is a minimum-image distance.** Colvars computes it with the
  periodic minimum image, so it saturates at the box diagonal. For this system
  (`~41.7 A` box) that cap is `sqrt(3)/2 * L ~ 36 A`, exactly the maximum seen in
  both the paper Source Data and this run. Panel A therefore labels `d` with the
  colvars CV but records the physical unwrapped end-to-end distance in the PDB
  `REMARK` lines.
* **The 3D panel interleaves the cloud and the pathways by depth.**
  `mplot3d` is not a depth-buffer renderer: it sorts *whole artists* by a single
  representative depth, so a point cloud and a polyline can only ever be entirely
  in front of, or entirely behind, each other. Left to itself the cloud wins and
  the pathways disappear; switching the sorting off makes the pathways cover the
  cloud instead. Neither is what a 3D viewer shows, so `fig2B_committor_3d.png`
  (`--interleave-depth`, default on) cuts both the cloud and the pathways into
  `--depth-slabs` shells and paints them back to front. The ordering follows
  `Axes3D`'s own convention, calibrated against `computed_zorder=True`: a larger
  projected depth means farther from the camera, so farther slabs are painted
  first.

  Because occlusion is only approximated, the cloud is drawn semi-transparent
  (`--alpha-3d`, default 0.3) so occluded pathway segments still show through as
  tinted colour. The trade-off, measured on the delivered figure (100 000 points,
  24 slabs; pixels of near-pure pathway colour, against 10 907 when the pathways
  are drawn on top):

  | `--alpha-3d` | crisp pathway pixels | cloud coverage |
  | --- | --- | --- |
  | 1.0 (solid) | 2 579 (24%) | 9.7% |
  | **0.3 (default)** | **3 068 (28%)** | **8.4%** |
  | 0.1 | 5 075 (47%) | 5.1% |

  Use `--no-interleave-depth` for the physically-incorrect but maximally legible
  version with the pathways always on top.
* **Both ends of every pathway are marked.** A circle marks the `pcv = 0`
  (unfolded) end and a square the `pcv = 1` (folded) end, in the pathway's own
  colour, so the direction of travel is readable in every panel and in the 3D
  view. The two published pathways share both endpoints to within `1e-7` in all
  three CVs, so the markers would sit exactly on top of each other. They are
  therefore drawn as *concentric* markers rather than one covering the other:
  pathway 1 is a filled disc with a black rim and pathway 2 a larger, unfilled
  ring in its own colour. A white or otherwise opaque face would hide pathway 1
  completely. In the 3D view the markers are drawn *inside their own depth slab*
  rather than pinned on top, so the cloud in front of them hides them exactly as
  it hides the line ends they sit on. Because the `pcv = 0` endpoint is unfolded
  and therefore sits in a very crowded part of the CV space, the camera is not
  the mplot3d default: `--elev 5 --azim 90` keeps both ends out of the dense
  core so both markers stay visible. Measured on the delivered figure, with and
  without the markers at the same seed, the default camera leaves 12 776 cloud
  points in front of the `pcv = 0` marker within one marker radius (it is then
  invisible, 14 pixels changed), against 1 598 for the shipped view, where both
  markers change ~2 100-2 400 pixels each. Both ends stay legible in the three
  2D panels, which have no depth.
* **Force field.** These results come from the demo's charmm36m setup. The
  absolute folded/unfolded free-energy difference is therefore not expected to
  match the charmm22* reference of the paper.

## Outputs

`<iteration-dir>/analysis/fig2/` holds only what these scripts write:

```
fig2_cache.npz                 cached CVs + committor for every frame (~130 MB)
fig2A_structures.png           panel A
fig2A_{folded,transition_helix_first,transition_collapse_first,unfolded}.pdb
fig2B_committor.png            panel B (2D projections)
fig2B_committor_3d.png         panel B (3D view)
fig2B_committor_paper.png      panel B from the paper Source Data
fig2C_fel.png                  panel C (this run vs DESRES)
fig2C_fel_paper_gencompas.png  panel C from the paper Source Data
fig2D_pathways.png             panel D (published pathways)
fig2D_pathways_this_run.png    panel D (pathways derived from this run)
```
