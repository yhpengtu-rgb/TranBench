#!/usr/bin/env bash
# Reproduce every Fig. 2 panel for one Gen-COMPAS iteration.
#
#   scripts/fig2/run_all.sh [--iteration-dir DIR] [--out-dir DIR] [...] [--force]
#
# Every argument except --force is forwarded unchanged to each script; --force
# only applies to prepare_fig2_data.py, which is the sole script that owns it.
# See scripts/fig2/README.md.  Set PYTHON to pick a specific interpreter.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

passthrough=()
force=""
for argument in "$@"; do
    case "${argument}" in
        --force) force="--force" ;;
        *) passthrough+=("${argument}") ;;
    esac
done

echo "== Fig. 2 pipeline =================================================="
echo "python      : ${PYTHON}"
echo "script dir  : ${HERE}"
echo "cache force : ${force:-no}"

"${PYTHON}" "${HERE}/prepare_fig2_data.py" ${force} ${passthrough[@]+"${passthrough[@]}"}
"${PYTHON}" "${HERE}/fig2a_structures.py" ${passthrough[@]+"${passthrough[@]}"}
"${PYTHON}" "${HERE}/fig2b_committor.py" ${passthrough[@]+"${passthrough[@]}"}
"${PYTHON}" "${HERE}/fig2c_fel.py" ${passthrough[@]+"${passthrough[@]}"}
"${PYTHON}" "${HERE}/fig2d_pathways.py" ${passthrough[@]+"${passthrough[@]}"}

echo "== done ============================================================="
