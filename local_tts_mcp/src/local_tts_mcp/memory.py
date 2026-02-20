"""
Check remaining vRAM (GPU) or RAM (CPU) before loading model.
Platform-specific: CUDA, MPS (macOS), or system RAM.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


def get_remaining_vram_mb() -> int | None:
    """Return remaining (free) GPU vRAM in MB, or None if no GPU / unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        # PyTorch 2.0+ on CUDA: mem_get_info returns (free, total)
        if hasattr(torch.cuda, "mem_get_info"):
            try:
                free, _ = torch.cuda.mem_get_info()
                return free // (1024 * 1024)
            except Exception:
                pass
        # pynvml: optional, gives accurate free memory
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            pynvml.nvmlShutdown()
            return info.free // (1024 * 1024)
        except Exception:
            pass
        # Fallback: total - allocated (approximate remaining)
        device = torch.cuda.current_device()
        total = torch.cuda.get_device_properties(device).total_memory
        allocated = torch.cuda.memory_allocated(device)
        return (int(total) - int(allocated)) // (1024 * 1024)
    except Exception as e:
        logger.debug("get_remaining_vram_mb failed: %s", e)
        return None


def get_remaining_ram_mb() -> int:
    """Return remaining (available) system RAM in MB."""
    try:
        import psutil
        return int(psutil.virtual_memory().available / (1024 * 1024))
    except Exception as e:
        logger.debug("get_remaining_ram_mb failed: %s", e)
        return 0


def check_remaining_memory(
    device: str,
    model: str,
    min_vram_mb: int | None,
    min_ram_mb: int | None,
) -> tuple[bool, str]:
    """
    Check if remaining vRAM (GPU) or RAM (CPU) is sufficient.
    Returns (ok, message).
    """
    from .settings import DEFAULT_MIN_RAM_MB, DEFAULT_MIN_VRAM_MB

    if device in ("cuda", "gpu"):
        required = min_vram_mb or DEFAULT_MIN_VRAM_MB.get(model, 12 * 1024)
        remaining = get_remaining_vram_mb()
        if remaining is None:
            return False, "Could not query remaining GPU vRAM (CUDA not available or query failed)."
        if remaining < required:
            return False, (
                f"Insufficient remaining vRAM to load {model}: "
                f"required {required} MB, remaining {remaining} MB."
            )
        return True, f"Remaining vRAM: {remaining} MB (required {required} MB)."
    else:
        required = min_ram_mb or DEFAULT_MIN_RAM_MB
        remaining = get_remaining_ram_mb()
        if remaining < required:
            return False, (
                f"Insufficient remaining RAM to load {model} on CPU: "
                f"required {required} MB, remaining {remaining} MB."
            )
        return True, f"Remaining RAM: {remaining} MB (required {required} MB)."
