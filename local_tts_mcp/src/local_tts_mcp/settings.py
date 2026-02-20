"""
MCP Kani TTS settings schema and loader.

Schema: device, model, idle_timeout_minutes, check_vram, optional min_vram_mb / min_ram_mb.
Config loaded from env (MCP_KANI_TTS_CONFIG_PATH) or default path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# Default path for settings JSON (in user's home or next to server)
DEFAULT_CONFIG_PATHS = [
    Path(os.environ.get("MCP_KANI_TTS_CONFIG_PATH", "")),
    Path.home() / ".config" / "local_tts_mcp" / "settings.json",
    Path(__file__).resolve().parent.parent.parent / "settings.json",
]

DeviceType = Literal["cpu", "gpu", "auto"]
ModelType = Literal["kani-tts-370m", "kani-tts-370m-mlx", "kani-tts-370m-expo2025-osaka-ja"]


@dataclass
class Settings:
    """MCP Kani TTS settings (from JSON or env)."""

    device: DeviceType = "auto"
    model: ModelType = "kani-tts-370m"
    idle_timeout_minutes: int = 5
    check_vram: bool = True
    min_vram_mb: int | None = None  # None = use default per model
    min_ram_mb: int | None = None   # for CPU path
    language: str | None = None
    speaker: str = "katie"
    output_format: str = "wav"
    log_verbosity: int = 1  # 0=no logging, 1=full, 2=minimal (server start/closed, raw/decoded text, file generated)
    debug_log_path: str | None = None  # When set, log to this file with [yyyy-MM-dd HH:mm:ss.ffffff] prefix per line
    output_dir: str | None = None  # When set, save each generated WAV to this directory and log/return path
    play_audio: bool = True  # When True, automatically play the generated WAV file once in the background

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        """Load settings from JSON file. First existing path wins."""
        if path and path.exists():
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        for p in DEFAULT_CONFIG_PATHS:
            if p and p.exists():
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
                return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        return cls()

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "model": self.model,
            "idle_timeout_minutes": self.idle_timeout_minutes,
            "check_vram": self.check_vram,
            "min_vram_mb": self.min_vram_mb,
            "min_ram_mb": self.min_ram_mb,
            "language": self.language,
            "speaker": self.speaker,
            "output_format": self.output_format,
            "log_verbosity": self.log_verbosity,
            "debug_log_path": self.debug_log_path,
            "output_dir": self.output_dir,
            "play_audio": self.play_audio,
        }


# Per-model default minimum remaining memory (MB)
DEFAULT_MIN_VRAM_MB = {
    "kani-tts-370m": 12 * 1024,      # 12GB for GPU
    "kani-tts-370m-mlx": 8 * 1024,   # 8GB unified (Apple Silicon)
    "kani-tts-370m-expo2025-osaka-ja": 12 * 1024,  # Japanese 370m, same as 370m
}
DEFAULT_MIN_RAM_MB = 8 * 1024  # 8GB for CPU
