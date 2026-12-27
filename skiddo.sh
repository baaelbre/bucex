#!/usr/bin/env bash
# Run only this small controller on the login node.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
exec python3 -S hpc/submit.py "$@"
