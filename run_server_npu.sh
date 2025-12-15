#!/usr/bin/env bash
set -euo pipefail

if [[ -f "${HOME}/Ascend/ascend-toolkit/set_env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${HOME}/Ascend/ascend-toolkit/set_env.sh"
fi

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8080}"

exec python -m uvicorn hf_deploy.api:app --host "${HOST}" --port "${PORT}"
