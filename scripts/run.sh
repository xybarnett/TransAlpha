#!/usr/bin/env bash
# Corrected run for a single profile and one or more models.
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: $0 DATA_ROOT PROFILE OUTPUT_ROOT [MODEL ...]" >&2
    exit 2
fi
data=$1
profile=$2
output=$3
shift 3
if (( $# == 0 )); then set -- transalpha; fi
for model in "$@"; do
    "${PYTHON:-python}" -m transalpha run --data "$data" --profile "$profile" --model "$model" \
        --out "$output/$model" --device "${DEVICE:-auto}" --epochs "${EPOCHS:-10}" --purge-bars "${PURGE_BARS:-32}"
done
