#!/usr/bin/env bash
set -euo pipefail

echo "[1/5] Python"
python -V
python -c "import sys; print(sys.executable)"

echo
echo "[2/5] Ascend Toolkit"
if [[ -f "${HOME}/Ascend/ascend-toolkit/set_env.sh" ]]; then
  echo "found: ${HOME}/Ascend/ascend-toolkit/set_env.sh"
else
  echo "missing: ${HOME}/Ascend/ascend-toolkit/set_env.sh"
fi

echo
echo "[3/5] libhccl.so"
python - <<'PY'
import ctypes
try:
    ctypes.CDLL("libhccl.so")
    print("libhccl: OK")
except Exception as e:
    print("libhccl: FAIL:", repr(e))
PY

echo
echo "[4/5] torch_npu / torch.npu"
python - <<'PY'
try:
    import torch_npu  # noqa: F401
    import torch
    ok = hasattr(torch, "npu") and torch.npu.is_available()
    print("torch:", torch.__version__)
    print("torch.npu.is_available:", ok)
    if ok:
        print("torch.npu.device_count:", torch.npu.device_count())
except Exception as e:
    print("torch_npu import/init: FAIL:", repr(e))
PY

echo
echo "[5/5] Local model paths"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
embed="${repo_root}/../models/Qwen/Qwen3-Embedding-0___6B"
rerank="${repo_root}/../models/Qwen/Qwen3-Reranker-0___6B"
echo "embed:  ${embed}  exists=$(test -d "${embed}" && echo true || echo false)"
echo "rerank: ${rerank}  exists=$(test -d "${rerank}" && echo true || echo false)"

echo
echo "[Done] env_check"
