#!/usr/bin/env bash
# From the activated Python environment, run "bash run_paper.sh smoke" or "bash run_paper.sh paper".
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
action=${1:-smoke}
root=${OUTPUT:-results}
jobs=${JOBS:-1}
workers=${WORKERS:-4}
if [[ $# -gt 1 ]]; then
    echo "Use JOBS=2 WORKERS=4 bash run_paper.sh paper" >&2
    exit 2
fi
python - <<'PY'
from pathlib import Path
import bucex as bx
import matplotlib
from research.configuration import load_config
from research.data import load_summaries
cfg = load_config()
d = load_summaries(cfg["data"]["source"])
if bx.__version__ != '1.0.1' or Path(bx.__file__).resolve().parent != Path('src/bucex').resolve():
    raise SystemExit('Expected the local BUCEX 1.0.1 sources.')
print(f"BUCEX {bx.__version__} | {len(d)} seasons {d.index[0].date()} to {d.index[-1].date()} | slope update {cfg['slope_update']}")
PY

build_manuscript() {
    python -m research.regenerate_paper --run "$root/main/$1" --root "$root" \
        --out "$root/manuscript/$1" --require-all
}

case "$action" in
    smoke|pilot)
        python -m research.main --profile "$action" --workers "$workers" --output "$root/main/$action"
        python -m research.check_fit "$root/main/$action"
        ;;
    plan)
        python -m research.paper --profile paper --jobs "$jobs" --workers "$workers" --output "$root" --dry-run
        ;;
    paper|final)
        python -m research.paper --profile "$action" --jobs "$jobs" --workers "$workers" --output "$root"
        build_manuscript "$action"
        ;;
    figures) build_manuscript paper ;;
    figures-final) build_manuscript final ;;
    *)
        echo "Usage: bash run_paper.sh [smoke|pilot|plan|paper|final|figures|figures-final]" >&2
        exit 2
        ;;
esac
