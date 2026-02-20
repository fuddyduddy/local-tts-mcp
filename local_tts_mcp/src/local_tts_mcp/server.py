"""
MCP server for Kani TTS: exposes text_to_speech tool.
Runs over stdio by default (for Jan / MCP clients).
"""

from __future__ import annotations

import base64
import logging
import os
import platform
import re
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# When running as a stdio subprocess (e.g. Jan), pipes can cause SIGPIPE if the parent
# closes. Ignore SIGPIPE so we don't exit when writing to stdout after client disconnect.
try:
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
except AttributeError:
    pass  # Windows has no SIGPIPE

# Reduce pipe noise: no tqdm, quiet transformers
if os.environ.get("MCP_KANI_TTS_TRANSPORT", "stdio") == "stdio":
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# Optional: use only local cache (no Hugging Face API calls). Set LOCAL_TTS_MCP_OFFLINE=1
# when models are already in ~/.cache/huggingface/hub to avoid any network requests.
if os.environ.get("LOCAL_TTS_MCP_OFFLINE") == "1":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

from mcp.server.fastmcp import FastMCP

from .backend import TTSBackend
from .log_util import set_log_verbosity, setup_debug_log_file, log_minimal, log_full
from .settings import Settings

# Load settings once at module load (from env or default paths)
_config_path = os.environ.get("LOCAL_TTS_MCP_CONFIG_PATH")
_settings = Settings.load(Path(_config_path) if _config_path else None)
set_log_verbosity(_settings.log_verbosity)
if _settings.log_verbosity == 0:
    logging.getLogger("local_tts_mcp").setLevel(logging.CRITICAL)
elif _settings.log_verbosity == 2:
    # Suppress third-party DEBUG/INFO/WARNING when minimal logging is requested
    _quiet = logging.WARNING
    _silent = logging.ERROR  # Suppress WARNING as well for noisy libraries
    logging.getLogger("mcp.server.lowlevel.server").setLevel(_quiet)
    logging.getLogger("asyncio").setLevel(_quiet)
    logging.getLogger("numexpr.utils").setLevel(_quiet)
    logging.getLogger("matplotlib").setLevel(_quiet)
    logging.getLogger("nv_one_logger").setLevel(_silent)
    logging.getLogger("graphviz").setLevel(_quiet)
    logging.getLogger("datasets").setLevel(_quiet)
    logging.getLogger("numba").setLevel(_quiet)
    # NeMo warnings (Megatron, setup_training_data, setup_validation_data, etc.)
    for _nemo_log in ("nemo", "nemo_logger", "nemo_logging"):
        logging.getLogger(_nemo_log).setLevel(_silent)
    # PyTorch elastic "Redirects are currently not supported in Windows or MacOs"
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(_silent)

# Optional: debug log to file (each line prefixed with [yyyy-MM-dd HH:mm:ss.ffffff])
_debug_log = os.environ.get("LOCAL_TTS_MCP_DEBUG_LOG") or _settings.debug_log_path
if _debug_log:
    setup_debug_log_file(_debug_log)


def _redirect_stderr_for_stdio() -> None:
    """
    When running over stdio, redirect stderr so libraries (NeMo, matplotlib, etc.)
    do not write to the pipe. If the parent (e.g. Jan) does not read stderr,
    writes can cause BrokenPipeError / SIGPIPE and the process exits ("Transport closed").
    """
    if os.environ.get("MCP_KANI_TTS_TRANSPORT", "stdio") != "stdio":
        return
    target = _debug_log or os.devnull
    try:
        if target is os.devnull:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")
        else:
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            sys.stderr = open(target, "a", encoding="utf-8")
    except OSError:
        pass  # keep original stderr if redirect fails


# Redirect stderr before any logging so the default handler doesn't write to the pipe
_redirect_stderr_for_stdio()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
if _debug_log:
    log_minimal(logger, logging.INFO, "Debug logging to file: %s", _debug_log)

_backend = TTSBackend(_settings)

mcp = FastMCP("Kani TTS")


def _log_tts_input(stage: str, s: str, max_log_chars: int = 2000) -> None:
    """Log TTS input text for debugging (minimal verbosity); truncate very long strings in the log."""
    n = len(s)
    if n <= max_log_chars:
        log_minimal(logger, logging.INFO, "TTS input (%s), length=%d: %s", stage, n, s)
    else:
        log_minimal(
            logger, logging.INFO,
            "TTS input (%s), length=%d (showing first %d): %s [...]",
            stage, n, max_log_chars, s[:max_log_chars],
        )


def _play_audio_file(file_path: str) -> None:
    """
    Play an audio file once in the background (non-blocking).
    Supports macOS (afplay), Linux (paplay/aplay), and Windows (start/powershell).
    """
    if not file_path or not Path(file_path).exists():
        return
    system = platform.system()
    try:
        if system == "Darwin":  # macOS
            subprocess.Popen(["afplay", file_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Linux":
            # Try paplay (PulseAudio) first, fallback to aplay (ALSA)
            try:
                subprocess.Popen(["paplay", file_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                subprocess.Popen(["aplay", file_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Windows":
            # Use start command to play in background
            subprocess.Popen(["start", "/B", file_path], shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        # Silently fail if audio player is not available
        pass


def _decode_unicode_escapes(s: str) -> str:
    """
    Decode JSON-style Unicode escapes (\\uXXXX, \\UXXXXXXXX) so text sent by the LLM
    as literal backslash-u sequences becomes actual characters (e.g. for Japanese).
    """
    def replace_escape(m: re.Match) -> str:
        return chr(int(m.group(1), 16))
    # \UXXXXXXXX (8 hex digits) first, then \uXXXX (4 hex)
    s = re.sub(r"\\U([0-9a-fA-F]{8})", replace_escape, s)
    s = re.sub(r"\\u([0-9a-fA-F]{4})", replace_escape, s)
    return s


@mcp.tool()
def text_to_speech(text: str, output_format: str = "wav") -> dict:
    """
    Convert text to speech using Kani TTS.
    Call this with the LLM's answer text (without think sections) to get audio.

    Args:
        text: The text to synthesize (e.g. the model's final answer).
        output_format: Output format: 'wav' (default) or 'base64'.

    Returns:
        Dict with 'success', 'error' (if failed), and either 'audio_base64' or 'message'.
    """
    if not text or not text.strip():
        return {"success": False, "error": "Text is empty."}
    raw = text.strip()
    # Log raw input from LLM for debugging (first 500 chars + length)
    _log_tts_input("raw", raw)
    # Decode JSON-style Unicode escapes (\uXXXX, \UXXXXXXXX) so LLM-sent escapes become real characters
    text = _decode_unicode_escapes(raw)
    _log_tts_input("after_unicode_escape", text)
    # Optional: cap length for safety (e.g. 10k chars)
    if len(text) > 10_000:
        return {"success": False, "error": "Text too long (max 10000 characters)."}

    # During load/synthesize, libraries must not write to stdout (MCP uses it for responses)
    _saved_stdout = sys.stdout
    try:
        if os.environ.get("MCP_KANI_TTS_TRANSPORT", "stdio") == "stdio":
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        try:
            wav_bytes, err = _backend.synthesize(text)
        finally:
            if os.environ.get("MCP_KANI_TTS_TRANSPORT", "stdio") == "stdio" and sys.stdout is not _saved_stdout:
                try:
                    sys.stdout.close()
                except OSError:
                    pass
                sys.stdout = _saved_stdout
    except Exception as e:
        if sys.stdout is not _saved_stdout:
            try:
                sys.stdout.close()
            except OSError:
                pass
            sys.stdout = _saved_stdout
        log_full(logger, logging.ERROR, "text_to_speech exception: %s", e, exc_info=True)
        return {"success": False, "error": f"Synthesis error: {e!s}"}

    if err:
        log_full(logger, logging.WARNING, "text_to_speech failed: %s", err)
        return {"success": False, "error": err}

    size_bytes = len(wav_bytes)
    saved_path: str | None = None
    output_dir = os.environ.get("MCP_KANI_TTS_OUTPUT_DIR") or _settings.output_dir
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        # Unique filename so concurrent calls don't overwrite
        name = f"tts_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.wav"
        saved_path = str(out_path / name)
        try:
            Path(saved_path).write_bytes(wav_bytes)
            log_minimal(
                logger, logging.INFO,
                "text_to_speech succeeded: size_bytes=%s, saved to %s",
                size_bytes,
                saved_path,
            )
            # Auto-play audio if enabled
            if _settings.play_audio:
                _play_audio_file(saved_path)
        except OSError as e:
            log_full(logger, logging.WARNING, "Could not save WAV to %s: %s", saved_path, e)
            saved_path = None
    else:
        log_minimal(
            logger, logging.INFO,
            "text_to_speech succeeded: size_bytes=%s (not saved to file; set output_dir or MCP_KANI_TTS_OUTPUT_DIR to save)",
            size_bytes,
        )

    if output_format == "base64":
        out = {
            "success": True,
            "audio_base64": base64.standard_b64encode(wav_bytes).decode("ascii"),
            "format": "wav",
        }
        if saved_path:
            out["file_path"] = saved_path
        return out
    out = {
        "success": True,
        "message": "Audio generated successfully.",
        "format": "wav",
        "size_bytes": size_bytes,
    }
    if saved_path:
        out["file_path"] = saved_path
    return out


def main() -> None:
    """Run the MCP server. Uses stdio by default for Jan/MCP clients."""
    log_minimal(logger, logging.INFO, "Kani TTS MCP server starting.")
    transport = os.environ.get("MCP_KANI_TTS_TRANSPORT", "stdio")
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
