from __future__ import annotations

import importlib.util
import os
from functools import lru_cache


def _prepend_ld_library_path(paths: list[str]) -> None:
    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = [p for p in current.split(":") if p]
    to_add = []
    for p in paths:
        if not p:
            continue
        if p in current_parts or p in to_add:
            continue
        to_add.append(p)
    if not to_add:
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join(to_add + current_parts)


def _maybe_add_ascend_hccl_libs() -> None:
    """
    解决 torch_npu 导入时找不到 libhccl.so 的常见问题：
    Ascend Toolkit 有些版本把 libhccl.so 放在 `.../latest/x86_64-linux/lib64/`，
    但默认的 LD_LIBRARY_PATH 里只有 `.../latest/lib64/`。
    """

    home = os.path.expanduser("~")
    toolkit = os.environ.get("ASCEND_TOOLKIT_HOME") or os.path.join(home, "Ascend", "ascend-toolkit", "latest")

    candidates = [
        os.path.join(toolkit, "x86_64-linux", "lib64"),
        os.path.join(toolkit, "hccl", "lib64"),
        os.path.join(toolkit, "fwkacllib", "lib64"),
        os.path.join(toolkit, "compiler", "lib64"),
        os.path.join(toolkit, "atc", "lib64"),
        os.path.join(toolkit, "lib64"),
    ]

    existing = []
    for d in candidates:
        if os.path.isdir(d):
            existing.append(d)

    # 仅在我们确实能定位到 libhccl.so 时才追加，避免污染环境变量
    hccl_paths = [d for d in existing if os.path.exists(os.path.join(d, "libhccl.so"))]
    if hccl_paths:
        _prepend_ld_library_path(hccl_paths)


def _maybe_disable_torch_backend_autoload() -> None:
    # 当 torch-npu 安装但环境缺少 libhccl.so 时，PyTorch/Transformers 导入会直接失败。
    # 仅在用户未显式设置时，做一个保守的默认值。
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") is not None:
        return
    if importlib.util.find_spec("torch_npu") is None:
        return
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


def _patch_transformers_torch_npu_detection() -> None:
    """
    Transformers 4.51.0 的 is_torch_npu_available() 在 torch_npu 导入失败时会抛异常，
    进而导致某些模型(例如 qwen3)导入失败。这里把它补丁成“失败则 False”。
    """

    try:
        import transformers.utils.import_utils as import_utils
    except Exception:
        return

    if not hasattr(import_utils, "is_torch_npu_available"):
        return

    @lru_cache()
    def safe_is_torch_npu_available(check_device: bool = False) -> bool:
        if not getattr(import_utils, "_torch_available", True):
            return False
        if importlib.util.find_spec("torch_npu") is None:
            return False

        try:
            import torch  # noqa: F401
            import torch_npu  # noqa: F401
        except Exception:
            return False

        if check_device:
            try:
                _ = torch.npu.device_count()
                return bool(torch.npu.is_available())
            except Exception:
                return False

        return hasattr(torch, "npu") and bool(torch.npu.is_available())

    try:
        import_utils.is_torch_npu_available.cache_clear()  # type: ignore[attr-defined]
    except Exception:
        pass

    import_utils.is_torch_npu_available = safe_is_torch_npu_available  # type: ignore[assignment]

    try:
        import transformers.utils as utils

        utils.is_torch_npu_available = safe_is_torch_npu_available  # type: ignore[attr-defined]
    except Exception:
        pass


def configure_runtime() -> None:
    _maybe_add_ascend_hccl_libs()
    _maybe_disable_torch_backend_autoload()
    # backend autoload 关闭后，若环境本身可用则显式 import 以启用 torch.npu
    try:
        if importlib.util.find_spec("torch_npu") is not None:
            import torch_npu  # noqa: F401
    except Exception:
        pass
    _patch_transformers_torch_npu_detection()
