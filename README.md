# MCP Local TTS — Spec and Instruction

This project is a PoC of MCP Local TTS server. Planned to be deployed locally  without relying online resources except downloading models and necessary modules for venv of python.

---

## 1. Tech stack

- **Current version:** 0.9.0
- **Python:** 3.10
- **MCP:** [FastMCP](https://github.com/jlowin/fastmcp) — stdio transport (subprocess, no HTTP).
- **TTS:** [Kani TTS](https://huggingface.co/nineninesix/kani-tts-370m) 370M (token generation) + [NVIDIA NeMo NanoCodec](https://huggingface.co/nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps) (token → WAV). Optional dependency: [WavLM Base Plus](https://huggingface.co/microsoft/wavlm-base-plus) (used by the codec).
- **Framework:** PyTorch 2.x (CUDA on Windows/Linux; CPU or MLX on Apple Silicon), Transformers 4.51+, NeMo Toolkit (TTS).
- **Platforms:** Windows, macOS, Linux.

The server exposes a single tool, `text_to_speech(text, output_format?)`, and runs as a **subprocess** started by Jan (or other MCP client). Communication is over **stdio** (pipes); there is no network port or URL. 

---

## 2. Instruction of use

1. **Install** the project (see **Installation** below) and create a `settings.json`.
2. **Configure Jan** with the MCP server entry (command, args, env) and set the **tool/timeout** to at least **180 seconds** (recommended **180 s**; see **Wait time** below).
3. In Jan, **enable** the MCP server. When a chat uses a model that calls the `text_to_speech` tool, Jan starts the `local_tts_mcp` process automatically.
4. The **first** tool call may take a long time (model + codec load and possibly download). Later calls are faster until the idle timeout (default 5 minutes) unloads the model.
5. **Optional:** Pre-download models with `python scripts/preload_models.py` so the first call from Jan can be faster.
6. **Optional:** Set `MCP_KANI_TTS_DEBUG_LOG` to a file path to capture logs when running as a Jan subprocess.

---

## 3. settings.json — details

The server loads settings from a JSON file. Path is given by **env** `MCP_KANI_TTS_CONFIG_PATH`, or it looks in `~/.config/local_tts_mcp/settings.json` or the project’s `settings.json`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| **device** | `"cpu"` \| `"gpu"` \| `"auto"` | `"auto"` | Use CPU, GPU (CUDA/MLX), or auto-detect. |
| **model** | string | `"kani-tts-370m"` | [kani-tts-370m](https://huggingface.co/nineninesix/kani-tts-370m) (multilingual), [kani-tts-370m-mlx](https://huggingface.co/nineninesix/kani-tts-370m-MLX) (Apple Silicon), or [kani-tts-370m-expo2025-osaka-ja](https://huggingface.co/nineninesix/kani-tts-370m-expo2025-osaka-ja) (Japanese). |
| **idle_timeout_minutes** | number | `5` | Minutes of inactivity before unloading the TTS model. |
| **check_vram** | boolean | `true` | If true, check remaining vRAM/RAM before loading and fail with a clear error if insufficient. |
| **min_vram_mb** | number \| null | `null` | Override minimum GPU memory (MB). `null` = use per-model default. |
| **min_ram_mb** | number \| null | `null` | Override minimum system RAM (MB) for CPU. Default 8192. |
| **language** | string \| null | `null` | Preferred language: `"en"`, `"de"`, `"zh"`, `"ko"`, `"ar"`, `"es"`, `"ja"`, etc. |
| **speaker** | string | `"katie"` | Voice ID (e.g. `katie`, `simon`, `mei`, `jenny`). |
| **output_format** | string | `"wav"` | Tool response format: `"wav"` or `"base64"`. |
| **log_verbosity** | `0` \| `1` \| `2` | `1` | `0` = no logging; `1` = full; `2` = minimal (server start, TTS input, success/saved path, shutdown unload). |
| **debug_log_path** | string \| null | `null` | When set, log to this file with timestamp prefix. Overridden by env `MCP_KANI_TTS_DEBUG_LOG` if set. |
| **output_dir** | string \| null | `null` | When set, each generated WAV is saved here; tool returns `file_path`. Overridden by env `MCP_KANI_TTS_OUTPUT_DIR` if set. |
| **play_audio** | boolean | `true` | When true, play the generated WAV once in the background after save (macOS: afplay; Linux: paplay/aplay; Windows: start). |

Example `settings.json`:

```json
{
  "device": "auto",
  "model": "kani-tts-370m",
  "idle_timeout_minutes": 5,
  "check_vram": true,
  "min_vram_mb": null,
  "min_ram_mb": null,
  "language": null,
  "speaker": "katie",
  "output_format": "wav",
  "log_verbosity": 1,
  "debug_log_path": null,
  "output_dir": "/path/to/tts/output",
  "play_audio": true
}
```

---

## 4. Jan AI GUI platform — JSON configuration

In Jan, MCP servers are configured via JSON. The structure you use (e.g. under a key like `local_tts_mcp`) may vary by Jan version; the following matches the format you provided.

**Example JSON for Jan (stdio, with env):**

```json
{
  "local_tts_mcp": {
    "active": false,
    "args": [
      "-m",
      "local_tts_mcp.server"
    ],
    "command": "/ABSOLUTE/PATH/TO/local_tts_mcp/venv/bin/python",
    "env": {
      "MCP_KANI_TTS_CONFIG_PATH": "/ABSOLUTE/PATH/TO/local_tts_mcp/settings.json",
      "MCP_KANI_TTS_DEBUG_LOG": "/ABSOLUTE/PATH/TO/local_tts_mcp/output_logs.txt",
      "MCP_KANI_TTS_OFFLINE": "1"
    },
    "type": "stdio"
  }
}
```

**Env vars in the example:**

- **MCP_KANI_TTS_CONFIG_PATH** — Path to your `settings.json`. Use your actual path.
- **MCP_KANI_TTS_DEBUG_LOG** — Optional. When set, server logs (including timestamps) go to this file. Useful because Jan does not show the subprocess console.
- **MCP_KANI_TTS_OFFLINE** — `"1"` = use only local Hugging Face cache (no Hub API). Use when models are already downloaded.

Replace paths with your own (e.g. your username and project path). On Windows, use `command` like `C:\\...\\local_tts_mcp\\venv\\Scripts\\python.exe` and backslash paths in `env`.

---

## 5. Attention for MCP users

- **First call is slow:** The first `text_to_speech` call loads the Kani model and NeMo codec (and may download WavLM). This can take **several minutes**. Increase the **tool/MCP timeout in Jan** (see below).
- **Timeout:** If the client timeout is too short, Jan may show "Transport closed" or time out while the server is still loading. Set the timeout to **at least 180 seconds**; 300 s is safer for a cold start.
- **Retry:** If the first call times out, try again once or twice. The model may have loaded; the next call can complete within the timeout.
- **Debug log:** When running under Jan, set `MCP_KANI_TTS_DEBUG_LOG` (or `debug_log_path` in settings) to a file so you can see load progress and errors.
- **Memory:** Ensure enough vRAM (e.g. 12 GB for 370m GPU) or RAM (e.g. 8 GB for CPU). Use `check_vram` and optional `min_vram_mb` / `min_ram_mb` in `settings.json`.
- **Unicode:** The tool accepts UTF-8 text. If the LLM sends escaped sequences (e.g. `\u3053\u3093`), the server decodes them; for best results the client should send real characters (e.g. こんにちは).
- **Closing the server:** Disable the MCP server in Jan, or quit Jan. The process and model are then unloaded.

---

## 6. Installation (modules, packages, models)

### 6.1 Project and Python dependencies

From the `local_tts_mcp` folder:

**Option A — Manual (recommended):**

```bash
cd local_tts_mcp
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate.bat
pip install -e .
```
 
**Option B — Script:**

- **macOS / Linux:** `chmod +x installation.sh` then `./installation.sh`
- **Windows:** run `installation.bat`

This installs the package and its dependencies (e.g. `mcp[cli]`, `torch`, `transformers`, `psutil`, `numpy`, `nemo-toolkit[tts]`). See `pyproject.toml` for exact versions.

### 6.2 Models (download on first use or pre-download)

Models are downloaded from Hugging Face on first use if not already in cache:

- Kani TTS: (currently support models)`nineninesix/kani-tts-370m`, `nineninesix/kani-tts-370m-MLX`, `nineninesix/kani-tts-370m-expo2025-osaka-ja`
- NeMo NanoCodec: `nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps`
- WavLM (used by codec): `microsoft/wavlm-base-plus`

**Pre-download (recommended):** Run once with the same venv you use for Jan:

```bash
cd local_tts_mcp
source venv/bin/activate
python scripts/preload_models.py
```

Or download manually via Hugging Face (see README / `docs/MANUAL_MODEL_DOWNLOAD.md`). Cache is typically under `~/.cache/huggingface/hub`.

---

## 7. Warnings about installation and wait time

- **Long first run:** The first tool call (or first run of `preload_models.py`) can take **several minutes** (e.g. 3–5+ minutes) while the Kani model, NeMo codec, and WavLM are loaded and possibly downloaded. This is expected.
- **Network:** If you use `MCP_KANI_TTS_OFFLINE=1`, ensure all required models are already in the Hugging Face cache; otherwise the server will fail when it needs to download.
- **Disk:** Models and codec use several GB. Ensure enough free disk space (e.g. 10+ GB for cache).
- **Jan timeout:** Many MCP clients default to 30–60 s. The first `text_to_speech` call often exceeds that. You **must** increase the **tool/MCP timeout in Jan** (see below).

---

## 8. Wait time in Jan AI GUI — recommended 180 seconds

The server does not enforce a timeout; the **client** (Jan) does. If Jan’s timeout is too low, it will report failure or "Transport closed" even though the server is still loading or synthesizing.

- **Recommended:** Set the MCP/tool timeout in Jan to **180 seconds (3 minutes)**. This is a good balance: long enough for a first call after models are cached, and avoids excessively long waits if something is stuck.
- **Cold start:** If models are not yet cached, the first call can exceed 180 s. In that case either:
  - Pre-download models with `python scripts/preload_models.py`, or  
  - Set the timeout to **300 seconds (5 minutes)** for the first use, then reduce to 180 s if you prefer.

Where to change it depends on the Jan version: look for **Settings → MCP** (or similar) and a field such as **Tool timeout**, **Request timeout**, or **MCP timeout**, and set it to **180** (or 300 for cold start).

---

## Summary

| Topic | Summary |
|-------|--------|
| **Tech stack** | Python 3.10+, MCP (FastMCP), stdio; Kani 370M + NeMo NanoCodec; PyTorch, Transformers, NeMo. |
| **Use** | Install → configure `settings.json` → add MCP server in Jan (command, args, env) → enable server → use chats that call `text_to_speech`. |
| **settings.json** | device, model, idle_timeout_minutes, check_vram, min_vram_mb, min_ram_mb, language, speaker, output_format, log_verbosity, debug_log_path, output_dir, play_audio. |
| **Jan JSON** | command = venv Python path; args = `["-m", "local_tts_mcp.server"]`; env = config path, optional debug log, optional `MCP_KANI_TTS_OFFLINE=1`; type = `"stdio"`. |
| **Attention** | Subprocess, no port; first call slow; set timeout ≥ 180 s; use debug log under Jan; ensure enough memory; optional pre-download. |
| **Installation** | Run `installation.sh`/`installation.bat` or `pip install -e .` in venv; optionally run `scripts/preload_models.py`. |
| **Wait time** | **Recommended: 180 seconds** in Jan’s MCP Server > Tool call timeout; use 300 s for cold start if models are not pre-downloaded. |
