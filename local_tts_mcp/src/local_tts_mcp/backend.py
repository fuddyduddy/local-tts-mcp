"""
TTS backend: Kani model lifecycle, remaining vRAM/RAM check, load/unload, synthesize.
- Load on first call; 5-minute idle unload; unload on shutdown.
- Model download on first use if not found (HuggingFace from_pretrained).
- Real synthesis: Kani 370m generates token IDs -> NeMo NanoCodec decodes -> WAV.
"""

from __future__ import annotations

import atexit
import logging
import struct
import threading
import time
from typing import Any

from .log_util import log_minimal, log_full
from .memory import check_remaining_memory
from .settings import Settings

logger = logging.getLogger(__name__)

# Model IDs for HuggingFace (download on first use if not cached)
MODEL_IDS = {
    "kani-tts-370m": "nineninesix/kani-tts-370m",
    "kani-tts-370m-mlx": "nineninesix/kani-tts-370m-MLX",
    "kani-tts-370m-expo2025-osaka-ja": "nineninesix/kani-tts-370m-expo2025-osaka-ja",
}

# Kani TTS token and codec constants (match kani-tts examples / notebook)
TOKENIZER_LENGTH = 64400
START_OF_TEXT = 1
END_OF_TEXT = 2
START_OF_SPEECH = TOKENIZER_LENGTH + 1
END_OF_SPEECH = TOKENIZER_LENGTH + 2
START_OF_HUMAN = TOKENIZER_LENGTH + 3
END_OF_HUMAN = TOKENIZER_LENGTH + 4
START_OF_AI = TOKENIZER_LENGTH + 5
END_OF_AI = TOKENIZER_LENGTH + 6
PAD_TOKEN = TOKENIZER_LENGTH + 7
AUDIO_TOKENS_START = TOKENIZER_LENGTH + 10
CODEBOOK_SIZE = 4032
SAMPLE_RATE = 22050
CODEC_MODEL_ID = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps"

# Generation defaults (match kani-tts basic example)
MAX_NEW_TOKENS = 1200
TEMPERATURE = 0.6
TOP_P = 0.95
REPETITION_PENALTY = 1.1
DEFAULT_SPEAKER = "katie"  # English; 370m supports katie, simon, jenny, etc.
# Model card: "Performance degrades with inputs exceeding 2000 tokens"; truncate to reduce nan/inf
MAX_SYNTHESIS_CHARS = 2000


def _log_synthesis_prompt(speaker: str, content: str, prompt: str, max_log_chars: int = 2000) -> None:
    """Log the exact prompt sent to the model for debugging (language/speaker)."""
    log_full(logger, logging.INFO, "Synthesis prompt: speaker=%r, content_length=%d", speaker, len(content))
    if len(prompt) <= max_log_chars:
        log_full(logger, logging.INFO, "Synthesis prompt full: %s", prompt)
    else:
        log_full(logger, logging.INFO, "Synthesis prompt (first %d chars): %s [...]", max_log_chars, prompt[:max_log_chars])


class TTSBackend:
    """Single backend instance: one model loaded at a time, 5-min idle, unload on exit."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model_holder: Any = None  # TTSGenerator or MLX equivalent
        self._last_activity: float = 0.0
        self._lock = threading.Lock()
        self._idle_timer: threading.Timer | None = None
        self._idle_minutes = max(1, settings.idle_timeout_minutes)
        atexit.register(self._unload_on_exit)

    def _unload_on_exit(self) -> None:
        """Unload model when the project (MCP server) is closed."""
        with self._lock:
            if self._model_holder is not None:
                log_minimal(logger, logging.INFO, "Unloading TTS model on shutdown (secure exit).")
                self._do_unload()

    def _do_unload(self) -> None:
        """Actually release model, codec, and clear holder."""
        if self._model_holder is None:
            return
        try:
            if hasattr(self._model_holder, "model"):
                del self._model_holder.model
            if hasattr(self._model_holder, "tokenizer"):
                del self._model_holder.tokenizer
            if hasattr(self._model_holder, "codec"):
                del self._model_holder.codec
        except Exception as e:
            log_full(logger, logging.WARNING, "Error during model unload: %s", e)
        self._model_holder = None
        self._cancel_idle_timer()

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _reset_idle_timer(self) -> None:
        """Reset 5-minute idle timer; call after each successful tool call."""
        self._last_activity = time.monotonic()
        self._cancel_idle_timer()
        self._idle_timer = threading.Timer(self._idle_minutes * 60.0, self._on_idle)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _on_idle(self) -> None:
        """Called after idle_minutes with no activity: unload model."""
        with self._lock:
            if self._model_holder is None:
                return
            elapsed = time.monotonic() - self._last_activity
            if elapsed >= self._idle_minutes * 60.0:
                log_full(logger, logging.INFO, "Unloading TTS model after %s minutes idle.", self._idle_minutes)
                self._do_unload()

    def _resolve_device(self) -> str:
        """Resolve device: cpu, gpu (cuda/mps), or auto."""
        s = self.settings.device
        if s == "cpu":
            return "cpu"
        try:
            import torch
            if s == "gpu" or s == "auto":
                if torch.cuda.is_available():
                    return "cuda"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    return "mps"
            return "cpu"
        except ImportError:
            return "cpu"

    def ensure_loaded(self) -> tuple[bool, str]:
        """
        Ensure model is loaded. Check remaining vRAM/RAM first; download if not found then load.
        Returns (success, error_message or empty string).
        """
        with self._lock:
            if self._model_holder is not None:
                self._reset_idle_timer()
                return True, ""

            device = self._resolve_device()
            model_name = self.settings.model

            if self.settings.check_vram:
                ok, msg = check_remaining_memory(
                    device,
                    model_name,
                    self.settings.min_vram_mb,
                    self.settings.min_ram_mb,
                )
                if not ok:
                    log_full(logger, logging.WARNING, "Memory check failed: %s", msg)
                    return False, msg
                log_full(logger, logging.INFO, "Memory check: %s", msg)

            # Load model (download on first use via HuggingFace)
            try:
                if model_name == "kani-tts-370m-mlx":
                    try:
                        # Apple Silicon MLX path: optional, can raise if mlx not installed
                        self._model_holder = self._load_kani_mlx()
                    except Exception as mlx_err:
                        # Fallback to PyTorch 370m when MLX is not available
                        log_full(
                            logger, logging.WARNING,
                            "kani-tts-370m-mlx unavailable (%s); falling back to kani-tts-370m (device=%s).",
                            mlx_err,
                            device,
                        )
                        self._model_holder = self._load_kani_370m(device, MODEL_IDS["kani-tts-370m"])
                else:
                    model_id = MODEL_IDS.get(model_name, model_name)
                    self._model_holder = self._load_kani_370m(device, model_id)
            except Exception as e:
                log_full(logger, logging.ERROR, "Failed to load model %s: %s", model_name, e, exc_info=True)
                err_msg = f"Model load failed: {e!s}"
                # WavLM (NeMo dependency) often fails when cache is incomplete (.incomplete blob)
                if "wavlm-base-plus" in err_msg and ("pytorch_model.bin" in err_msg or "model.safetensors" in err_msg):
                    err_msg += (
                        " The WavLM cache may be incomplete (e.g. interrupted download). "
                        "Remove the cache folder and re-download: "
                        "rm -rf ~/.cache/huggingface/hub/models--microsoft--wavlm-base-plus "
                        "then run without LOCAL_TTS_MCP_OFFLINE so it can download again."
                    )
                return False, err_msg

            self._reset_idle_timer()
            return True, ""

    def _load_kani_370m(self, device: str, model_id: str | None = None) -> Any:
        """Load Kani TTS (PyTorch) and NeMo NanoCodec. model_id: HuggingFace repo (default kani-tts-370m)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_id is None:
            model_id = MODEL_IDS["kani-tts-370m"]
        log_full(logger, logging.INFO, "Loading Kani TTS %s (device=%s); may download on first run.", model_id, device)

        if device == "cuda":
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map=None,
            )
            model = model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        log_full(logger, logging.INFO, "Kani TTS model loaded; loading NeMo NanoCodec next (this can take 1–3 minutes on first run).")

        log_full(logger, logging.INFO, "Loading NeMo NanoCodec %s (device=%s).", CODEC_MODEL_ID, device)
        from nemo.collections.tts.models import AudioCodecModel  # noqa: PLC0415
        codec = AudioCodecModel.from_pretrained(CODEC_MODEL_ID).eval()
        codec = codec.to(device)

        log_full(logger, logging.INFO, "NeMo NanoCodec loaded; TTS ready.")
        _model, _tokenizer, _codec, _device = model, tokenizer, codec, device
        class Holder:
            model = _model
            tokenizer = _tokenizer
            codec = _codec
            device = _device
        return Holder()

    def _load_kani_mlx(self) -> Any:
        """Load kani-tts-370m-mlx (Apple Silicon). Stub: raise if MLX not available."""
        try:
            import mlx_tts  # type: ignore  # optional
        except ImportError:
            raise RuntimeError(
                "kani-tts-370m-mlx requires MLX (e.g. kani-mlx). "
                "Install MLX dependencies for Apple Silicon."
            )
        # Placeholder: actual MLX load would go here
        raise RuntimeError("kani-tts-370m-mlx integration not yet implemented; use kani-tts-370m on this platform.")

    def synthesize(self, text: str) -> tuple[bytes, str]:
        """
        Synthesize speech from text. Returns (wav_bytes, error_message).
        If error_message is non-empty, wav_bytes may be empty.
        """
        ok, err = self.ensure_loaded()
        if not ok:
            return b"", err

        with self._lock:
            self._reset_idle_timer()

        try:
            if self._model_holder is None:
                return b"", "Model not loaded."
            holder = self._model_holder
            import torch  # noqa: PLC0415
            log_full(logger, logging.INFO, "Starting synthesis (generate + decode); may take 30–90 seconds.")
            # Truncate very long text to reduce numerical instability (model card: degrades above ~2000 tokens)
            content = text.strip()
            if len(content) > MAX_SYNTHESIS_CHARS:
                log_full(logger, logging.WARNING, "Truncating text from %s to %s characters for synthesis.", len(content), MAX_SYNTHESIS_CHARS)
                content = content[:MAX_SYNTHESIS_CHARS]
            # Prompt with speaker (370m expects "speaker: text"); use settings or default
            speaker = (self.settings.speaker or DEFAULT_SPEAKER).strip() or DEFAULT_SPEAKER
            prompt = f"{speaker}: {content}"
            # Log exact input to model for debugging (e.g. language/speaker mismatch)
            _log_synthesis_prompt(speaker, content, prompt)
            input_ids, attention_mask = _prepare_input(
                holder.tokenizer, prompt, holder.device
            )
            # Generate token IDs (including audio tokens between START_OF_SPEECH and END_OF_SPEECH)
            pad_id = getattr(holder.tokenizer, "pad_token_id", None) or PAD_TOKEN
            gen_kw: dict = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                eos_token_id=END_OF_AI,
                pad_token_id=pad_id,
            )
            with torch.inference_mode():
                try:
                    out = holder.model.generate(**gen_kw)
                except RuntimeError as e:
                    if "probability tensor" in str(e) and ("inf" in str(e) or "nan" in str(e)):
                        log_full(
                            logger, logging.WARNING,
                            "Sampling produced invalid probabilities; retrying with greedy decoding."
                        )
                        gen_kw["do_sample"] = False
                        gen_kw.pop("temperature", None)
                        gen_kw.pop("top_p", None)
                        out = holder.model.generate(**gen_kw)
                    else:
                        raise
            # Only the newly generated tokens (after input)
            input_len = input_ids.shape[1]
            generated_ids = out[0, input_len:].tolist()
            # Extract audio token range and decode with NeMo codec
            waveform = _tokens_to_waveform(
                generated_ids, holder.codec, holder.device
            )
            if waveform is None or waveform.size == 0:
                return b"", "No audio generated (no speech tokens in model output)."
            wav_bytes = _float32_to_wav_bytes(waveform, SAMPLE_RATE)
            return wav_bytes, ""
        except Exception as e:
            log_full(logger, logging.ERROR, "Synthesize failed: %s", e, exc_info=True)
            return b"", f"Synthesis failed: {e!s}"


def _prepare_input(tokenizer: Any, prompt: str, device: str) -> tuple[Any, Any]:
    """Build input_ids and attention_mask for Kani TTS (START_OF_HUMAN + text + END_OF_TEXT, END_OF_HUMAN)."""
    import torch  # noqa: PLC0415
    text_ids = tokenizer(prompt, return_tensors="pt").input_ids
    start_token = torch.tensor([[START_OF_HUMAN]], dtype=torch.int64)
    end_tokens = torch.tensor([[END_OF_TEXT, END_OF_HUMAN]], dtype=torch.int64)
    modified = torch.cat([start_token, text_ids, end_tokens], dim=1)
    modified = modified.to(device)
    attention_mask = torch.ones(
        1, modified.shape[1], dtype=torch.int64, device=device
    )
    return modified, attention_mask


def _tokens_to_waveform(
    generated_ids: list[int], codec: Any, device: str
) -> Any | None:
    """Extract audio tokens between START_OF_SPEECH and END_OF_SPEECH, decode with NeMo codec. Returns float32 numpy array or None."""
    import torch  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    try:
        start_idx = generated_ids.index(START_OF_SPEECH)
        end_idx = generated_ids.index(END_OF_SPEECH)
    except ValueError:
        return None
    if start_idx >= end_idx:
        return None
    audio_tokens = generated_ids[start_idx + 1 : end_idx]
    if len(audio_tokens) % 4 != 0:
        return None
    # Reshape to (num_frames, 4) and convert to nano codec format
    arr = np.array(audio_tokens, dtype=np.int64).reshape(-1, 4)
    # Subtract codebook offsets and AUDIO_TOKENS_START (match kani-tts player.get_nano_codes)
    offsets = np.array([CODEBOOK_SIZE * i for i in range(4)], dtype=np.int64)
    codes = arr - offsets - AUDIO_TOKENS_START
    if (codes < 0).any():
        return None
    # Shape (1, 4, num_frames) for NeMo decode
    codes_t = torch.tensor(codes.T, device=device).unsqueeze(0)
    len_t = torch.tensor([codes_t.shape[-1]], device=device)
    with torch.inference_mode():
        reconstructed, _ = codec.decode(tokens=codes_t, tokens_len=len_t)
    return reconstructed.cpu().numpy().squeeze()


def _float32_to_wav_bytes(samples: Any, sample_rate: int) -> bytes:
    """Convert float32 mono waveform (-1..1) to 16-bit WAV bytes."""
    import numpy as np  # noqa: PLC0415
    s = np.clip(samples, -1.0, 1.0)
    s = (s * 32767).astype(np.int16)
    data = s.tobytes()
    data_size = len(data)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE", b"fmt ", 16,
        1, 1, sample_rate, sample_rate * 2, 2, 16, b"data", data_size
    )
    return header + data
