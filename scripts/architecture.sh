#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" -m transalpha architecture "$@"
