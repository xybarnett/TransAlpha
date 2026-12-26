#!/usr/bin/env bash
# One worker per selected device. Each worker runs its models sequentially.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help ]]; then
    echo "Usage: [MODELS=gru,dlinear] [DEVICES=cuda:0,cuda:1] scripts/benchmark.sh [run options]"
    exit 0
fi

if [[ -n ${MODELS:-} ]]; then
    IFS=',' read -ra models <<< "$MODELS"
else
    names=$("${PYTHON:-python}" -m transalpha models)
    mapfile -t models <<< "$names"
fi

if [[ -z ${DEVICES:-} ]]; then
    for model in "${models[@]}"; do
        "$here/run.sh" "$@" --model "$model"
    done
    exit 0
fi

IFS=',' read -ra devices <<< "$DEVICES"
workers=()
for i in "${!devices[@]}"; do
    (
        for ((j=i; j<${#models[@]}; j+=${#devices[@]})); do
            "$here/run.sh" "$@" --model "${models[j]}" --device "${devices[i]}"
        done
    ) &
    workers+=("$!")
done
status=0
for pid in "${workers[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
