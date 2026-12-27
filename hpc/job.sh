#!/bin/bash -l
# Slurm runs this copy from its spool. Use the submitted physical project path.
set -eo pipefail
umask 077
stage=$1
cd "$2"
echo "Job $SLURM_JOB_ID on $(hostname) in $(pwd -P) at $(date -Is)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLBACKEND=Agg
# One private cache per job prevents concurrent font-cache writes on shared storage.
cache=$(mktemp -d "${TMPDIR:-/tmp}/bucex110.XXXXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export MPLCONFIGDIR="$cache"
if [[ -n "${BUCEX_PYTHON:-}" ]]; then
    python_bin="$BUCEX_PYTHON"
else
    if ! type module >/dev/null 2>&1; then
        echo 'No module function. Use a VSC login environment or set BUCEX_PYTHON.' >&2
        exit 2
    fi
    module purge
    module load cluster/skiddo
    module load "${BUCEX_SCIPY:-SciPy-bundle/2025.06-gfbf-2025a}"
    module load "${BUCEX_MPL:-matplotlib/3.10.3-gfbf-2025a}"
    module list
    python_bin=$(command -v python3)
fi
set -u
export PYTHONPATH="$PWD/src:$PWD:$PWD/hpc/vendor${PYTHONPATH:+:$PYTHONPATH}"
"$python_bin" -u -m hpc.worker "$stage"
echo "Completed $stage at $(date -Is)"
