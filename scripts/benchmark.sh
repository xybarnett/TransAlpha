#!/usr/bin/env bash
# Fit every registered model, keeping one output directory per model.
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: $0 DATA_ROOT PROFILE OUTPUT_ROOT" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
names=$("${PYTHON:-python}" -m transalpha models)
mapfile -t models <<< "$names"
exec "$here/run.sh" "$@" "${models[@]}"
