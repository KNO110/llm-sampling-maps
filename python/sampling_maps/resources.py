"""Optional single-device memory observations. Fall back to the system CLI."""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def _device():
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() != 1:
            return None
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
    except pynvml.NVMLError:
        return None


def memory(allow_cli=False):
    """Return (free, used, total) device bytes, or None for unknown / multi-GPU."""
    device = _device()
    if device:
        api, handle = device
        try:
            m = api.nvmlDeviceGetMemoryInfo(handle)
            return m.free, m.used, m.total
        except api.NVMLError:
            return None
    if allow_cli and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free,memory.used,memory.total",
                    "--format=csv,nounits,noheader",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
            if len(out.splitlines()) == 1:
                return tuple(int(i) * (1 << 20) for i in out.strip().split(","))
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return None
