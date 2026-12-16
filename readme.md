# Whisper API Proxy

This project provides an (OpenAI-compatible) proxy API for audio transcriptions. Clients can use the great local [Whisper WebUI](https://github.com/jhj0517/Whisper-WebUI) service of @jhj0517, the built-in Cohere Transcribe 2 engine, optional legacy local engines, or the OpenAI Whisper API.

## Features

*   **Audio Transcription:** Transcribes audio files using a local Whisper WebUI, one of the local fallback engines, or the OpenAI API.
*   **Local Service Check:** Periodically checks the availability of the local Whisper WebUI service.
*   **Cohere Transcribe 2 (default):** Cohere's 14-language model via [CrispASR](https://github.com/CrispStrobe/CrispASR), Nano Q4_K (~284 MB) with 10 ms word timestamps. Runs on CPU, optional GPU.
*   **Optional legacy engines:** Parakeet and Whistle remain available as opt-in fallbacks, but are disabled by default and no longer required.
*   **Fully configurable fallback order:** `fallback_order` can mix the Whisper WebUI, local engines and any number of OpenAI-compatible endpoints (LAN/GPU or paid cloud).
*   **Paid vs local endpoints:** endpoints with `kind: "paid"` require a client's `allow_openai: True`; `kind: "local"` (LAN/self-hosted) is always allowed and counted as local usage.
*   **Fallback chain:** order is fully configurable (WebUI, external GPU, local engines, paid APIs).
*   **API Key Authentication:** Authenticates clients using API keys.
*   **Usage Logging:** Logs API usage by client, tracking local usage (WebUI, local engines, LAN endpoints) and paid usage separately.
*   **Client-specific paid fallback control:** Allows disabling paid/OpenAI-compatible endpoints for individual clients; local-network endpoints are unaffected.
*   **Usage Endpoint:** Provides a `/usage` endpoint to query daily API usage for each client.
*   **Audio Recording:** Saves audio recordings to the `recordings` directory (if enabled in the client configuration).
*   **Opus Conversion:** Converts audio files to Opus format for storage.
*   **Zero-config Docker start:** If no `config.py` exists, a default one is created automatically on first start.
*   **Model warmup at startup:** Enabled local engines that are listed in `fallback_order` load their weights before the API accepts requests — no delay on the first transcription.
*   **Ready for Home Assistant:** Works as a local STT backend via the OpenAI-compatible API, e.g. with [ha-openai-whisper-stt-api](https://github.com/fabio-garavini/ha-openai-whisper-stt-api).
*   **ei23 DIY Smart Home:** A ready-to-use compose template is included in [`examples/diy-smart-home/`](examples/diy-smart-home/whisper-proxy.yml).

## Fallback Order and External Endpoints

The fallback order is fully configurable. `fallback_order` can contain any mix
of these entries:

- `webui` — the Whisper WebUI
- `cohere2` — the default local Cohere Transcribe 2 engine
- `parakeet`, `whistle` — optional legacy local engines
- `openai` — the legacy OpenAI-compatible endpoint (`openai_api_url` / `openai_api_key`)
- `openai:<name>` — a named endpoint from `openai_fallbacks`

Example: Whisper WebUI on the office PC → Cohere 2 GPU on the office PC over
the LAN → local Cohere 2 Nano:

```python
fallback_order = ["webui", "openai:cohere2_gpu", "cohere2"]

openai_fallbacks = {
    "cohere2_gpu": {
        "url": "http://10.1.1.2:5442/v1/audio/transcriptions",
        "api_key": "<key>",
        "model": "cohere2",
        "kind": "local",    # LAN/self-hosted
    },
}
```

`kind` controls whether an endpoint is paid:

- `"paid"` (default) — only used when the client has `allow_openai: True`;
  counted as `openai` in the usage statistics.
- `"local"` — self-hosted/LAN endpoint; allowed regardless of `allow_openai` and
  counted as `local`.

A single external endpoint can also use the legacy slot:

```python
fallback_order = ["webui", "openai", "cohere2"]
openai_kind = "local"
openai_api_url = "http://10.1.1.2:5442/v1/audio/transcriptions"
openai_api_key = "<key>"
```

Rules:

- If `fallback_order` contains no `openai`/`openai:<name>` entry, the legacy
  OpenAI endpoint is appended at the end only when `allow_openai` is `True`
  (this preserves the old behavior).
- If `webui` is missing from `fallback_order`, it is still tried first for
  backward compatibility, unless `whisper_webui_enabled = False`. List `webui`
  explicitly to put it at a different position.
- Local engines also need `<name>_enabled = True`. Remote endpoints need no
  enable flag, only their entry in the order.
- Only local models are warmed at startup; remote endpoints are contacted on
  demand.

### Local Model Configuration

**Cohere Transcribe 2 Nano is the default local engine.** Parakeet and Whistle
are optional legacy fallbacks and disabled by default.

```python
whisper_webui_enabled = True

fallback_order = ["webui", "cohere2"]

cohere2_enabled = True
cohere2_model = "nano"          # "nano" (0.45B) or "2b"
cohere2_quant = "q4_k"          # default: ~284 MB, fast on CPU
cohere2_language = None         # None = auto-detect, or e.g. "de"
cohere2_threads = 4
cohere2_device = "cpu"          # cpu/cuda/vulkan/hip (GPU wheel required)

# Optional legacy engines (disabled by default):
parakeet_enabled = False
parakeet_model = "nemo-parakeet-tdt-0.6b-v3"
parakeet_quantization = "int8"

whistle_enabled = False
whistle_language = None   # None = auto-detect, otherwise e.g. "de"

# Interval (seconds) at which the WebUI and monitored endpoints are checked
local_check_interval = 30

# Short connect timeout so an offline LAN PC is skipped quickly
remote_connect_timeout = 2
remote_read_timeout = 300

# Load the local model weights during startup instead of on the first request
warmup_on_startup = True
```

Installing the local engines:

```bash
pip install crispasr                     # Cohere 2 (default; model downloaded on first use)

# Optional legacy fallbacks:
pip install onnx-asr onnxruntime         # Parakeet (~640 MB int8)
pip install "cactus-needle[mic]"         # Whistle (~17 MB)
```

Cohere 2 is enabled by default; Parakeet and Whistle are optional and disabled.
If a package is missing or an engine is disabled, it is skipped. The status is
available at `GET /v1/local_service_status` (`cohere2`, `whistle`, `parakeet`;
remote endpoints are not listed there).

### Cohere Transcribe 2

Cohere Transcribe 2 is the default local engine. Parakeet and Whistle are
optional legacy fallbacks. Cohere runs through CrispASR (C++/ggml) with Python
bindings and needs no PyTorch. The default is **Nano Q4_K** (~284 MB), which is
fast on CPU and still very accurate. Other options:

| Model | Quant | Size | Notes |
|---|---|---|---|
| `nano` | `q4_k` | 284 MB | **default**, fastest on CPU |
| `nano` | `q8_0` | 504 MB | reference-ish quality, slower |
| `nano` | `f16` | 919 MB | full precision |
| `2b` | `q8_0` | 2.3 GB | larger model, best quality |

The GGUF is downloaded from HuggingFace on first use and cached in
`~/.cache/huggingface` (the `hf_cache` volume in Docker). Set
`cohere2_model_path = "/path/to/model.gguf"` to use an existing file or run
fully offline.

- **Languages:** 14, or automatic detection. Auto-detection is reliable from
  ~4 s of audio; for short voice commands set `cohere2_language = "de"` (or
  your language) explicitly.
- **Timestamps:** word timestamps at 10 ms, used for `srt_format=true` /
  `response_format=srt`.
- **GPU:** CPU is the default. For CUDA/Vulkan/HIP install the matching
  CrispASR wheel and set `cohere2_device`; the proxy retries on CPU if the GPU
  session cannot be opened.
- **Long audio:** CrispASR chunks audio > 35 s internally and keeps word times
  continuous.
- **Log noise:** CrispASR prints a one-time `repack:` block while loading the
  quantized model; this is normal and not an error.

### SRT / timestamps

All engines return timestamps (Cohere 2 word times at 10 ms, Parakeet token
times, Whistle word times). Set `srt_format=true` in the request to get SRT —
the same response format as the Whisper WebUI path:

```srt
1
00:00:00,640 --> 00:00:04,000
1234 F.23.de23.de

2
00:00:11,040 --> 00:00:12,720
It doesn't really matter what I say here
```

Grouping: line breaks at `.`/`!`/`?`, after 42 characters or 3 s
(`srt_utils.words_to_srt(words, max_chars=…, max_secs=…)`).

### Where are the model weights stored?

| Engine | Path | Size |
|---|---|---|
| Cohere 2 (CrispASR) | `~/.cache/huggingface/hub/models--cstr--cohere-transcribe-2.0-nano-GGUF/` | 284 MB (q4_k) / 504 MB (q8_0) |
| Parakeet (onnx-asr, optional legacy) | `~/.cache/huggingface/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/` | ~640 MB (int8) |
| Whistle (cactus-needle, optional legacy) | `~/.cache/cactus-needle/whistle/2.0.0/whistle.cact` | 16.9 MB |

On first use, Cohere 2 is downloaded from the HuggingFace Hub
(`cstr/cohere-transcribe-2.0-nano-GGUF`) and Whistle from
(`Cactus-Compute/whistle`); Whistle is additionally copied into the
cactus-needle cache.

Override:
- Cohere 2: `cohere2_model_path=/path/to/model.gguf`, or `HF_HOME` / `HF_HUB_CACHE`
- Parakeet: `HF_HOME` or `HF_HUB_CACHE`
- Whistle: `NEEDLE_WHISTLE_WEIGHTS=/path/to/whistle.cact`

**Docker:** all caches live inside the container and are lost on a rebuild —
mount `~/.cache/huggingface` and `~/.cache/cactus-needle` as volumes (or set
`HF_HOME` to a volume).

Check:

```bash
du -sh ~/.cache/huggingface/hub/models--cstr--cohere-transcribe-2.0-nano-GGUF \
      ~/.cache/huggingface/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx \
      ~/.cache/cactus-needle/whistle/2.0.0/whistle.cact
huggingface-cli scan-cache | head
```

### Failover timings

- **WebUI / remote endpoints unreachable:** a background thread checks them
  every `local_check_interval` seconds (default 30 s). Endpoints that do not
  respond are marked unavailable and skipped; the next request goes straight to
  the following entry/local model.
- **Local OpenAI-compatible endpoints (`kind: "local"`)** are checked by default
  with a GET on `scheme://host:port/health`. Any HTTP response counts as
  reachable; connection errors/timeouts count as unavailable. Override with
  `health_url`, or disable the check with `health_check: false`.
- **Paid endpoints (`kind: "paid"`)** are not polled by default; they still use
  the short connect timeout.
- **First request during an outage:** before the next poll marks an endpoint
  offline, the attempt is bounded by `remote_connect_timeout` (default 2 s), not
  by the long read timeout. Once the health check has seen the outage, requests
  skip the endpoint immediately.
- **WebUI comes back / remote endpoint recovers:** within
  `local_check_interval` (+ the short health timeout), so ~30–35 s by default.
- **Logs:** availability changes are printed, and a successful fallback logs
  the engine name (e.g. `openai:cohere2_gpu` or `cohere2`).

Whistle, Parakeet and Cohere 2 usage is counted as `local` in the usage
statistics.

## Docker

The service can run in a container — including ffmpeg and the local engines
(Cohere 2, plus the optional Parakeet/Whistle fallbacks). A `config.py` does
**not** need to be prepared: if it is missing, the container creates a default
configuration from [`config.example.py`](config.example.py) on first start.

```bash
docker compose up -d --build
docker compose logs -f
```

On first start `./config/config.py` is created. Adjust the API keys and clients
there, then restart:

```bash
sudo nano config/config.py
docker compose restart whisper-proxy
```

The container runs as root, so `./config/` (including the generated file) is
owned by root. Edit it with `sudo` or set `user:` in the compose file first.

> **Note:** The default configuration contains demo clients and placeholder
> keys. Make sure to change them before running the service on a LAN or with a
> published port.

### Configuration: where does config.py come from?

The container looks in this order:

| # | Path | Purpose |
|---|---|---|
| 1 | `$CONFIG_PATH` (image default: `/app/config/config.py`) | Directory mount, created on demand |
| 2 | `/app/config.py` | Classic single-file mount |
| 3 | `/app/data/config.py` | Last fallback (not persistent) |

If no file is found, the entrypoint copies `config.example.py` to the first
writable target and starts anyway. A missing `config.py` is no longer a startup
error.

**Important for your own compose files:** A mount like

```yaml
- ./config.py:/app/config.py:ro
```

only works if `./config.py` **already exists** on the host. If the file is
missing, Docker creates a *directory* with that name; the container cannot write
to it and the app cannot import it. That is why the bundled compose file mounts
a directory instead:

```yaml
volumes:
  - ./config:/app/config
environment:
  CONFIG_PATH: /app/config/config.py
```

`docker compose up -d` then creates `./config/config.py` automatically. If you
already have the file as `./config.py`, simply move it to `./config/config.py`
(or keep mounting it read-only as a single file, see the comment in the compose
file). If an empty `./config.py` directory is left over from an earlier failed
attempt (for ei23: `volumes/whisper-proxy/config.py`), delete it first.

### Startup and model warmup

Enabled local engines that are listed in `fallback_order` load their weights
during startup, before the API accepts requests. The first transcription
therefore does not have to wait for a model download or session setup. Engines
that are enabled but not in `fallback_order` are not loaded.

- **First start:** downloads the Cohere 2 Q4_K weights (~284 MB) and can take a
  few minutes. The optional legacy engines add ~640 MB (Parakeet) and 16.9 MB
  (Whistle) if you enable them. Watch the progress with
  `docker compose logs -f`.
- **Later starts:** load from the cache volumes (`hf_cache`, `cactus_cache`) and
  are much faster.
- **Failures do not abort startup:** if an engine cannot be loaded, the proxy
  logs the error and keeps running with the remaining engines (and OpenAI if
  allowed for the client).
- **Disable blocking warmup** with `warmup_on_startup = False` in `config.py` if
  you prefer a fast container start and lazy loading.
- **Initial remote check:** local OpenAI-compatible endpoints are checked once
  during startup (bounded by `remote_connect_timeout`), so the first requests
  already skip an offline office PC.

The healthcheck in `docker-compose.yml` uses `start_period: 900s`, so the first
start is not marked unhealthy while the weights are loading.

To pre-download the weights without starting the service (for example before
switching over), run the warmup in a one-off container:

```bash
docker compose run --rm whisper-proxy python warmup_models.py
```

This fills the same cache volumes that the service uses.

### What is stored where

| Host | Container | Content |
|---|---|---|
| `./config/` | `/app/config` | `config.py` (created on first start) |
| `./recordings/` | `/app/recordings` | Recordings (Opus) + `.txt` — visible directly in the project folder |
| `./client_logs/` | `/app/client_logs` | Usage statistics per client |
| Volume `proxy_logs` | `/app/logs` | `error.log` |
| Volume `hf_cache` | `/root/.cache/huggingface` | Cohere 2 (~284 MB; Parakeet ~640 MB if enabled) |
| Volume `cactus_cache` | `/root/.cache/cactus-needle` | Whistle (optional legacy, 16.9 MB) |

The two cache volumes survive `docker compose build` and `up --build`, so the
models are downloaded only once. If you prefer the weights as regular folders,
replace the last two entries in the compose file with the commented-out bind
mounts (`./models/hf`, `./models/cactus`).

Inspect/clean up volumes:

```bash
docker volume ls | grep -E "hf_cache|cactus_cache|proxy_logs"
docker compose exec whisper-proxy du -sh /root/.cache/*
docker compose down -v          # warning: also deletes the model caches
```

### Pulling the image from GHCR

The repo contains `.github/workflows/docker.yml`: on every push to `master`
(and for tags `v*`) the image is built and pushed to
`ghcr.io/ei23fxg/whisperapiproxy`. Tags are `master`, `latest`, `sha-<short>`
and, for Git tags, `1.2.3` and `1.2`. Pushes that only change documentation,
`examples/` or `.github/` do not trigger a new image build.

### Image retention

Only the **four newest** container versions are kept. Older versions are
deleted automatically after each successful build by a cleanup job in
`docker.yml`, and a weekly workflow (`.github/workflows/cleanup.yml`) removes
any leftover versions. The `latest` and `master` tags move to the newest
version automatically.

If the cleanup fails with `403`/permission errors, grant the repository
Admin access to the package under GitHub → **Packages** →
`whisperapiproxy` → *Package settings* → *Manage Actions Access*, or add a
repository secret `PACKAGE_TOKEN` (PAT with `delete:packages` and
`read:packages`). Without that secret the action uses `GITHUB_TOKEN` with
`packages: write`.

After the first run: GitHub → **Packages** → `whisperapiproxy` → *Package
settings*. By default the package is **private** — either make it public there
or log in on the server with a token.

On the server (once, PAT with `read:packages`):

```bash
echo "$CR_PAT" | docker login ghcr.io -u ei23fxg --password-stdin
```

Then create a `.env` next to the compose file:

```dotenv
PROXY_IMAGE=ghcr.io/ei23fxg/whisperapiproxy:latest
```

and start:

```bash
docker compose pull
docker compose up -d
```

Updates later: `docker compose pull && docker compose up -d`.
Without `.env`, `docker compose up -d --build` keeps building locally.

The model caches live in the named volumes and survive an image update — only
the image is downloaded again.

### Operations

```bash
docker compose ps                    # status incl. healthcheck
docker compose restart whisper-proxy
docker compose build --pull && docker compose up -d   # update
docker compose down                  # stop (data is kept)
```

- Healthcheck: `GET /health` (no API key) — for Docker only, returns `{"status":"ok"}`. The first start can take several minutes while the model weights load (`start_period: 900s`).
- A single worker is hard-coded on purpose: models and state live in the process.
- Port `5431` is published on all interfaces; restrict it with a firewall if
  needed.
- The container runs as root; `./config`, `./recordings` and `./client_logs`
  are then owned by root. For a different user you would set `user:` in the
  compose file and prepare the folders accordingly.
- GPU: The image uses ONNX Runtime on the CPU. For CUDA you would install
  `onnxruntime-gpu`, enable the NVIDIA container toolkit and add
  `deploy.resources.reservations.devices` to the compose file — the CPU variant
  is sufficient for dictation.

### ei23 DIY Smart Home

The proxy fits directly into the [ei23 DIY Smart Home](https://github.com/ei23com/diy-smart-home)
and can run there as its own service. The template lives in the repo at
[`examples/diy-smart-home/whisper-proxy.yml`](examples/diy-smart-home/whisper-proxy.yml).

Add it under `services:` in `~/ei23-docker/docker-compose.yml` (the template is
already indented correctly):

```yaml
  whisper-proxy:
    image: ghcr.io/ei23fxg/whisperapiproxy
    container_name: whisper-api-proxy
    restart: unless-stopped
    ports:
      - "5431:5431"
    environment:
      NEEDLE_TELEMETRY: "0"
      TZ: Europe/Berlin
      # Directory mount: the container creates config.py itself on first
      # start.
      CONFIG_PATH: /app/config/config.py
    volumes:
      - ./volumes/whisper-proxy/config:/app/config
      - ./volumes/whisper-proxy/recordings:/app/recordings
      - ./volumes/whisper-proxy/client_logs:/app/client_logs
      - ./volumes/whisper-proxy/proxy_logs:/app/logs
      - ./volumes/whisper-proxy/models/hf:/root/.cache/huggingface
      - ./volumes/whisper-proxy/models/cactus:/root/.cache/cactus-needle
```

Then start it in `~/ei23-docker`:

```bash
ei23 dc          # or: docker compose up -d
docker logs -f whisper-api-proxy
```

On first start the container creates
`./volumes/whisper-proxy/config/config.py` itself. Adjust keys and clients and
restart the container:

```bash
sudo nano ~/ei23-docker/volumes/whisper-proxy/config/config.py
docker restart whisper-api-proxy
```

- The paths are relative to `~/ei23-docker`; `volumes/whisper-proxy/` grows by
  the model weights (~284 MB for Cohere 2 Q4_K; up to ~940 MB if the optional
  Parakeet/Whistle engines are enabled) on first use. The enabled engines load
  their weights during startup, so the first start takes longer; later starts
  read them from the volumes.
- Port `5431` is published so Home Assistant and other LAN clients can connect.
- The GHCR package is private by default. If the pull fails, see
  [Pulling the image from GHCR](#pulling-the-image-from-ghcr) (`docker login ghcr.io`).
- Updates: `docker compose pull whisper-proxy && docker compose up -d` (in
  `~/ei23-docker`, or `ei23 du`). The model caches stay in the bind mounts.

### Using it as a Whisper server in Home Assistant

The proxy speaks the OpenAI API (`/v1/audio/transcriptions`) and can therefore
be used as a speech-to-text engine in Home Assistant. Audio is processed by the
configured Whisper WebUI, LAN endpoints or local engines; paid endpoints are
only used when `allow_openai` is enabled for the client. The recommended
integration is
[ha-openai-whisper-stt-api](https://github.com/fabio-garavini/ha-openai-whisper-stt-api)
("OpenAI Whisper Cloud", even though the server runs locally).

1. Install the integration via HACS (custom repository
   `https://github.com/fabio-garavini/ha-openai-whisper-stt-api`, category
   *Integration*) or copy it manually to `custom_components/`.
2. Restart Home Assistant.
3. **Settings → Devices & Services → Add Integration →
   "OpenAI Whisper Cloud"**.
4. Choose **Custom** as the provider and enter:

   | Field | Value |
   |---|---|
   | URL | `http://<server-ip>:5431` |
   | API key | a key from `api_clients` in `config.py` |
   | Model | `whisper-1` (forwarded to OpenAI-compatible endpoints; local engines ignore it) |

   The URL without a path is correct: the integration appends
   `/v1/audio/transcriptions` automatically. A `/v1/models` endpoint is not
   required.
5. **Settings → Voice assistants → Pipeline → Speech-to-text** and select the
   new engine there.

Test without Home Assistant:

```bash
curl -s http://192.168.1.10:5431/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-..." \
  -F file=@test.wav \
  -F model=whisper-1
```

Notes:

- **Local vs paid:** `allow_openai: False` blocks paid endpoints only. LAN
  endpoints with `kind: "local"` are still used. To keep audio entirely on the
  proxy machine, remove external `openai:*` entries from `fallback_order`.
- **Streaming upload:** The integration uploads audio while it is still being
  recorded. The proxy handles this normally; if you run into problems, disable
  the option in the integration settings.
- **Not evaluated:** The proxy currently knows `file`, `model`, `srt_format` and
  `response_format` (`json`/`srt`/`text`). `prompt`, `temperature` and `language`
  are ignored. The language is controlled via `whisper_predict_config` (Whisper
  WebUI), `whistle_language` (Whistle) or `cohere2_language`; Parakeet detects
  it itself.
- **Healthcheck:** `curl http://<server-ip>:5431/health` returns
  `{"status":"ok"}` without an API key.
- **Empty/too-short uploads:** clips shorter than `min_audio_duration` (default
  0.2 s) and empty uploads are answered with HTTP 200 and `{"text": ""}` (and
  logged). Unreadable audio still returns 400. Set
  `empty_audio_returns_empty_text = False` to get a 400 for empty/too-short
  clips instead.

## Configuration

The project is configured using the `config.py` file. This file contains settings for:

*   `whisper_webui_host`: The host address of the local [Whisper WebUI](https://github.com/jhj0517/Whisper-WebUI) service.
*   `whisper_webui_enabled`: Set to `False` to skip the WebUI slot entirely.
*   `local_check_interval`: Seconds between availability checks for the WebUI and monitored local OpenAI-compatible endpoints (default `30`).
*   `remote_connect_timeout` / `remote_read_timeout`: Connect/read timeouts in seconds for WebUI and OpenAI-compatible endpoints (default `2` / `300`).
*   `openai_api_key`: The API key for the legacy OpenAI-compatible endpoint (`openai`).
*   `openai_api_url`: The URL of the legacy OpenAI-compatible endpoint.
*   `openai_model`: Optional model override for the legacy `openai` slot; empty uses the request model.
*   `openai_kind`: `"paid"` (default) or `"local"` for the legacy `openai` endpoint.
*   `openai_fallbacks`: Named OpenAI-compatible endpoints (`url`, `api_key`, optional `model`, `kind`, `health_url`, `health_check`), referenced as `openai:<name>` in `fallback_order`.
*   `api_clients`: A dictionary of API clients, with each client identified by a unique ID and configured with an API key, a flag to enable/disable saving recordings and `allow_openai` (paid endpoints only; LAN endpoints with `kind: "local"` are unaffected).
*   `warmup_on_startup`: Load the weights of enabled local engines that are in `fallback_order` during startup instead of on the first request (default `True`).
*   `fallback_order`: Ordered fallback chain with `webui`, local engines (`cohere2`, `parakeet`, `whistle`) and `openai`/`openai:<name>` entries. Default is `["webui", "cohere2"]`.
*   `cohere2_*`: Enable and configure Cohere Transcribe 2 (`model`, `quant`, `language`, `threads`, `device`, `model_path`); see the section above.
*   `parakeet_enabled` / `whistle_enabled`: Optional legacy engines, disabled by default.
*   `min_audio_duration`: Uploads shorter than this many seconds are treated as empty and are not sent to an engine (default `0.2`; `0` disables the check).
*   `empty_audio_returns_empty_text`: Answer empty/too-short uploads with HTTP 200 and `{"text": ""}` (default `True`). Set to `False` to return HTTP 400 instead. Unreadable audio always returns 400.

In Docker, no manual setup is needed: if the file is missing, it is created from
`config.example.py` on first start. Its location is `$CONFIG_PATH` (default
`/app/config/config.py`, mounted from `./config/` in the bundled compose file).
A legacy single-file mount at `/app/config.py` is still detected. Outside Docker
the loader looks for `config.py` next to the source files (or in `data/`).

## API Endpoint

`http://yourserver.local:5431/v1/audio/transcriptions`

*   **Method:** POST
*   **Headers:**
    *   `Authorization`: Bearer <API_KEY>
*   **Body:**
    *   `file`: The audio file to transcribe (as a file upload).

## Usage

1.  Create a `config.py` file with the appropriate settings, see `config.example.py` (Docker creates it automatically on first start)
2.  Start the FastAPI application: `uvicorn whisper_api_proxy:app --host 0.0.0.0 --port 5431` (`.venv/bin/uvicorn` with venv)
3.  Send a POST request to the `http://yourserver.local:5431/v1/audio/transcriptions` endpoint with the audio file and API key (same as OpenAI Whisper API)

## Dependencies

*   FastAPI
*   gradio_client
*   pydub
*   python-multipart
*   requests
*   Uvicorn
*   numpy / huggingface_hub (model downloads)
*   CrispASR (Cohere Transcribe 2)


Install dependencies using:

```bash
python3 -m venv .venv; source .venv/bin/activate # optional venv
pip install -r requirements.txt
```

## Prerequisites

FFmpeg (with libopus) must be installed on the server.
