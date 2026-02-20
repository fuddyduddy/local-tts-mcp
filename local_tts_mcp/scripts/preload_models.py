#!/usr/bin/env python3
"""
Pre-download Kani TTS and NeMo codec (and dependencies like WavLM) so the first
text_to_speech call from Jan completes within the client timeout.

Run once from the project folder (with venv activated):
  python scripts/preload_models.py

Or: python -m local_tts_mcp.scripts.preload_models
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running without installing (from local_tts_mcp folder)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from local_tts_mcp.backend import TTSBackend
from local_tts_mcp.settings import Settings


def main() -> None:
    config_path = os.environ.get("LOCAL_TTS_MCP_CONFIG_PATH")
    settings = Settings.load(Path(config_path) if config_path else None)
    print("Pre-loading Kani TTS + NeMo codec (this may download models on first run)...")
    backend = TTSBackend(settings)
    ok, err = backend.ensure_loaded()
    if ok:
        print("Models loaded successfully. First text_to_speech call from Jan should be fast.")
    else:
        print("Load failed:", err, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
