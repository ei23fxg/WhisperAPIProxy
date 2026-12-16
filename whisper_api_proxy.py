from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File, Form
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydub import AudioSegment
from config_loader import config
import os
import subprocess
import tempfile
import requests
import threading
import time
import httpx
from urllib.parse import urlsplit
from gradio_client import Client, handle_file
from typing import Optional
import cohere_transcriber
import parakeet_transcriber
import whistle_transcriber

ERROR_LOG_FILE = "error.log"


def log_error(client_id: str, error_message: str):
    """Logs an error message with timestamp and client ID to the error log file."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    error_message = error_message.replace("\n", " ")
    log_entry = f"[{timestamp}] - Client: {client_id} - Error: {error_message}\n"
    try:
        with open(ERROR_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(log_entry)
    except Exception as e:
        print(f"Failed to write to error log: {e}")


app = FastAPI()


@app.get("/health")
async def health():
    """Unauthenticated liveness probe (Docker healthcheck)."""
    return JSONResponse(content={"status": "ok"})


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Global variable for the status of the local service
local_service_available = False

# Erreichbarkeit der OpenAI-kompatiblen Endpunkte, die per Healthcheck
# überwacht werden (Label -> bool). Wird vom Hintergrund-Thread aktualisiert.
remote_service_available: dict[str, bool] = {}
remote_health_enabled: set[str] = set()

# Wie oft der Hintergrund-Thread die Whisper-WebUI prüft (Sekunden).
# Damit ist auch die Umschaltzeit nach einem Ausfall begrenzt.
LOCAL_CHECK_INTERVAL = int(getattr(config, "local_check_interval", 30))


def _remote_connect_timeout() -> float:
    try:
        return max(0.5, float(getattr(config, "remote_connect_timeout", 2) or 2))
    except (TypeError, ValueError):
        return 2.0


# Function to periodically check the local service
def check_local_service():
    global local_service_available
    while True:
        try:
            response = requests.get(
                config.whisper_webui_host,
                timeout=(_remote_connect_timeout(), 5),
            )
            available = response.status_code == 200
        except requests.RequestException:
            available = False
        if available != local_service_available:
            print(
                f"Whisper-WebUI: {'erreichbar' if available else 'nicht erreichbar'}",
                flush=True,
            )
        local_service_available = available
        time.sleep(LOCAL_CHECK_INTERVAL)


# Start the background thread for checking (unless the WebUI slot is disabled)
if getattr(config, "whisper_webui_enabled", True):
    threading.Thread(target=check_local_service, daemon=True).start()


@app.on_event("startup")
def warmup_local_engines():
    """Lokale Modellgewichte beim Start laden — blockierend, nicht beim ersten Diktat.

    Dadurch ist die API erst erreichbar, wenn die Modelle im Speicher liegen.
    Der erste Start dauert entsprechend länger (Download der Gewichte).
    """
    if not getattr(config, "warmup_on_startup", True):
        print("Modell-Warmup beim Start deaktiviert (warmup_on_startup = False)", flush=True)
        return

    # Nur Engines laden, die laut fallback_order überhaupt vorgesehen sind.
    # Ein <name>_enabled = True allein reicht nicht, sonst würden alte Configs
    # weiterhin Parakeet/Whistle herunterladen, obwohl sie nicht genutzt werden.
    order = getattr(config, "fallback_order", ["cohere2"]) or ["cohere2"]
    if isinstance(order, str):
        order = [order]

    if "cohere2" in order and getattr(config, "cohere2_enabled", False):
        if cohere_transcriber.available():
            print("Cohere2: lade Modellgewichte …", flush=True)
            if cohere_transcriber.warmup():
                print("Cohere2: bereit", flush=True)
            else:
                print("Cohere2: Laden fehlgeschlagen", flush=True)
        else:
            print("Cohere2: übersprungen (nicht installiert)", flush=True)

    if "whistle" in order and getattr(config, "whistle_enabled", False):
        if whistle_transcriber.available():
            print("Whistle: lade Modellgewichte …", flush=True)
            if whistle_transcriber.warmup():
                print("Whistle: bereit", flush=True)
            else:
                print("Whistle: Laden fehlgeschlagen", flush=True)
        else:
            print("Whistle: übersprungen (nicht installiert)", flush=True)

    if "parakeet" in order and getattr(config, "parakeet_enabled", False):
        if parakeet_transcriber.available():
            print("Parakeet: lade Modellgewichte …", flush=True)
            if parakeet_transcriber.warmup(
                getattr(config, "parakeet_model", parakeet_transcriber.DEFAULT_MODEL),
                getattr(config, "parakeet_quantization", parakeet_transcriber.DEFAULT_QUANT),
            ):
                print("Parakeet: bereit", flush=True)
            else:
                print("Parakeet: Laden fehlgeschlagen", flush=True)
        else:
            print("Parakeet: übersprungen (nicht installiert)", flush=True)


# Function for transcription with the local service
def get_transcript(audiofile, srt_format: bool):
    try:
        # Kurzer Verbindungs-Timeout: Ist der Büro-PC aus, soll der Aufruf
        # schnell scheitern und nicht die Transkription blockieren.
        client = Client(
            config.whisper_webui_host,
            httpx_kwargs={
                "timeout": httpx.Timeout(
                    connect=_remote_connect_timeout(),
                    read=float(getattr(config, "remote_read_timeout", 300) or 300),
                    write=30.0,
                    pool=5.0,
                )
            },
        )
        # Make a copy to avoid modifying the global config dict directly
        predict_config = config.whisper_predict_config.copy()
        predict_config["files"] = [handle_file(audiofile)]
        if srt_format:
            predict_config["file_format"] = "SRT"
        else:
            predict_config["file_format"] = "txt"
        result = client.predict(**predict_config)
        transcript_content = result[0]
        if len(transcript_content.split("\n")) > 5:
            transcript_content = "\n".join(transcript_content.split("\n")[5:])
        transcript_content = transcript_content.replace("\r\n", "\n").replace("\r", "\n").strip()
        if srt_format:
            return transcript_content
        return transcript_content.replace("\n", " ")
    except Exception as e:
        print(f"Error with local service: {e}")
        return None


# Function for transcription with an OpenAI-compatible endpoint
def transcribe_with_openai(audio_file, model: str, client_id: str, srt_format: bool = False,
                           url: str | None = None, api_key: str | None = None,
                           label: str = "OpenAI"):
    url = url or config.openai_api_url
    key = config.openai_api_key if api_key is None else api_key
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    data = {"model": model}
    if srt_format:
        data["response_format"] = "srt"

    try:
        with open(audio_file, "rb") as audio_fp:
            files = {"file": (os.path.basename(audio_file), audio_fp, "application/octet-stream")}
            response = requests.post(
                url,
                headers=headers,
                files=files,
                data=data,
                timeout=(
                    _remote_connect_timeout(),
                    float(getattr(config, "remote_read_timeout", 300) or 300),
                ),
            )
        if response.status_code == 200:
            if srt_format:
                return response.text.strip()
            return response.json().get("text", "No transcription received.")
        else:
            print(f"{label} API Error: {response.status_code}, {response.text}")
            log_error(client_id, f"{label} API Error: {response.status_code}, {response.text}")
            return None
    except requests.RequestException as e:
        log_error(client_id, f"Error with {label}: {e}")
        print(f"Error with {label}: {e}")
        return None


def _run_local_engine(name: str, audio_file, srt: bool):
    """Eine lokale Engine ausführen (Text oder SRT); None, wenn sie nicht kann."""
    if name == "cohere2":
        lang = getattr(config, "cohere2_language", None)
        if srt:
            return cohere_transcriber.transcribe_srt(audio_file, language=lang)
        return cohere_transcriber.transcribe(audio_file, language=lang)

    if name == "parakeet":
        model = getattr(config, "parakeet_model", parakeet_transcriber.DEFAULT_MODEL)
        quant = getattr(config, "parakeet_quantization", parakeet_transcriber.DEFAULT_QUANT)
        if srt:
            return parakeet_transcriber.transcribe_srt(audio_file, model, quant)
        return parakeet_transcriber.transcribe(audio_file, model, quant)

    if name == "whistle":
        lang = getattr(config, "whistle_language", None)
        if srt:
            return whistle_transcriber.transcribe_srt(audio_file, language=lang)
        return whistle_transcriber.transcribe(audio_file, language=lang)

    return None


LOCAL_ENGINES = {
    "cohere2": cohere_transcriber,
    "parakeet": parakeet_transcriber,
    "whistle": whistle_transcriber,
}

_WEBUI_ALIASES = {"webui", "whisper_webui", "whisper-webui"}
_LOCAL_KINDS = {"local", "lan", "selfhosted", "self-hosted", "private", "network", "free"}
_PAID_KINDS = {"paid", "openai", "cloud", "online", "cost"}


def _normalize_order_entry(entry) -> str:
    name = str(entry).strip()
    low = name.lower()
    if low in _WEBUI_ALIASES:
        return "webui"
    if low == "openai":
        return "openai"
    if low.startswith("openai:"):
        return f"openai:{name.split(':', 1)[1].strip()}"
    return low


def _fallback_order(allow_openai: bool) -> list[str]:
    """Effektive Reihenfolge inkl. Alt-Kompatibilität.

    - `webui` kann frei in `fallback_order` stehen. Fehlt es, wird es wie
      bisher zuerst probiert (sofern nicht `whisper_webui_enabled = False`).
    - Enthält die Liste keinen `openai`-Eintrag, wird der Legacy-Endpunkt nur
      bei `allow_openai = True` wie bisher ans Ende gehängt.
    - Explizite `openai`/`openai:<name>`-Einträge unterdrücken diesen
      automatischen Zusatz; die Reihenfolge ist dann vollständig explizit.
    """
    raw = getattr(config, "fallback_order", ["webui", "cohere2"])
    if raw is None:
        raw = ["webui", "cohere2"]
    if isinstance(raw, str):
        raw = [raw]

    webui_enabled = bool(getattr(config, "whisper_webui_enabled", True))
    order: list[str] = []
    for entry in raw:
        name = _normalize_order_entry(entry)
        if name == "webui" and not webui_enabled:
            continue
        if name not in order:
            order.append(name)

    # Alte Configs kennen kein "webui" in fallback_order und verließen sich
    # darauf, dass die WebUI immer zuerst kommt.
    if webui_enabled and "webui" not in order:
        order.insert(0, "webui")

    has_openai_entry = any(
        name == "openai" or name.startswith("openai:") for name in order
    )
    if allow_openai and not has_openai_entry:
        order.append("openai")
    return order


def _resolve_openai_endpoint(name: str):
    """Liefert (url, api_key, model_override, paid, label) oder None."""
    if name == "openai":
        url = str(getattr(config, "openai_api_url", "") or "").strip()
        api_key = str(getattr(config, "openai_api_key", "") or "")
        model_override = str(getattr(config, "openai_model", "") or "").strip() or None
        kind = str(getattr(config, "openai_kind", "paid") or "paid").strip().lower()
        label = "openai"
    else:
        endpoint_name = name.split(":", 1)[1]
        endpoints = getattr(config, "openai_fallbacks", {}) or {}
        endpoint = endpoints.get(endpoint_name) if isinstance(endpoints, dict) else None
        if not isinstance(endpoint, dict):
            log_error("CONFIG", f"Unbekannter OpenAI-Fallback: {endpoint_name}")
            return None
        url = str(endpoint.get("url", "") or "").strip()
        api_key = str(endpoint.get("api_key", "") or "")
        model_override = str(endpoint.get("model", "") or "").strip() or None
        kind = str(endpoint.get("kind", "paid") or "paid").strip().lower()
        label = f"openai:{endpoint_name}"

    if not url:
        log_error("CONFIG", f"OpenAI-Fallback {label} hat keine url")
        return None

    paid = kind not in _LOCAL_KINDS
    if paid and kind not in _PAID_KINDS:
        log_error(
            "CONFIG",
            f"Unbekannter kind {kind!r} für {label}; behandle als 'paid'",
        )
    return url, api_key, model_override, paid, label


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _default_health_url(url: str) -> str:
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return url
    return f"{parts.scheme}://{parts.netloc}/health"


def _remote_health_targets():
    """Yield (label, health_url) für Endpunkte, die überwacht werden sollen.

    kind="local" wird standardmäßig per GET auf /health geprüft (jede
    HTTP-Antwort zählt als erreichbar). kind="paid" ist standardmäßig nicht
    im Healthcheck; beides lässt sich per health_check/health_url steuern.
    """
    endpoints = getattr(config, "openai_fallbacks", {}) or {}
    if isinstance(endpoints, dict):
        for name, endpoint in endpoints.items():
            if not isinstance(endpoint, dict):
                continue
            url = str(endpoint.get("url", "") or "").strip()
            if not url:
                continue
            kind = str(endpoint.get("kind", "paid") or "paid").strip().lower()
            use_health = kind in _LOCAL_KINDS
            health_flag = endpoint.get("health_check")
            if health_flag is not None:
                use_health = _as_bool(health_flag)
            explicit = str(endpoint.get("health_url", "") or "").strip()
            if explicit and health_flag is None:
                use_health = True
            if use_health:
                yield f"openai:{name}", explicit or _default_health_url(url)

    legacy_url = str(getattr(config, "openai_api_url", "") or "").strip()
    if legacy_url:
        kind = str(getattr(config, "openai_kind", "paid") or "paid").strip().lower()
        use_health = kind in _LOCAL_KINDS
        health_flag = getattr(config, "openai_health_check", None)
        if health_flag is not None:
            use_health = _as_bool(health_flag)
        explicit = str(getattr(config, "openai_health_url", "") or "").strip()
        if explicit and health_flag is None:
            use_health = True
        if use_health:
            yield "openai", explicit or _default_health_url(legacy_url)


def _check_remote_services_once():
    for label, health_url in _remote_health_targets():
        previous = remote_service_available.get(label)
        try:
            response = requests.get(
                health_url,
                timeout=(_remote_connect_timeout(), 3),
                stream=True,
            )
            response.close()
            available = True
        except requests.RequestException:
            available = False
        remote_health_enabled.add(label)
        remote_service_available[label] = available
        if available != previous:
            print(
                f"{label}: {'erreichbar' if available else 'nicht erreichbar'}",
                flush=True,
            )


def check_remote_services():
    while True:
        try:
            _check_remote_services_once()
        except Exception as exc:  # noqa: BLE001 - Thread darf nicht sterben
            print(f"Remote-Healthcheck fehlgeschlagen: {exc}", flush=True)
        time.sleep(LOCAL_CHECK_INTERVAL)


@app.on_event("startup")
def start_remote_health_checks():
    """Erreichbarkeit der OpenAI-kompatiblen Endpunkte vor dem Serving prüfen."""
    try:
        _check_remote_services_once()
    except Exception as exc:  # noqa: BLE001 - Startup darf daran nicht scheitern
        print(f"Initialer Remote-Healthcheck fehlgeschlagen: {exc}", flush=True)
    threading.Thread(target=check_remote_services, daemon=True).start()


def transcribe_with_fallback_chain(audio_file, client_id: str, srt: bool = False,
                                   allow_openai: bool = False, model: str = "whisper-1"):
    """Konfigurierte Fallback-Kette; gibt (text, usage_type) zurück.

    `usage_type` ist "local" (WebUI, lokale Engines, kind="local"-Endpunkte)
    oder "openai" (kind="paid"-Endpunkte) — passend für die Usage-Statistik.
    """
    global local_service_available
    order = _fallback_order(allow_openai)

    for name in order:
        if name == "webui":
            if not local_service_available:
                continue
            text = get_transcript(audio_file, srt)
            if text is None:
                local_service_available = False
            if text:
                print(f"webui-Fallback für Client {client_id}", flush=True)
                return text, "local"
            continue

        if name == "openai" or name.startswith("openai:"):
            endpoint = _resolve_openai_endpoint(name)
            if endpoint is None:
                continue
            url, api_key, endpoint_model, paid, label = endpoint
            if paid and not allow_openai:
                continue
            if label in remote_health_enabled and remote_service_available.get(label) is False:
                continue
            text = transcribe_with_openai(
                audio_file,
                endpoint_model or model,
                client_id,
                srt,
                url=url,
                api_key=api_key,
                label=label,
            )
            if text:
                if label in remote_health_enabled:
                    remote_service_available[label] = True
                print(f"{label}-Fallback für Client {client_id}", flush=True)
                return text, ("openai" if paid else "local")
            if label in remote_health_enabled:
                remote_service_available[label] = False
            log_error(client_id, f"Fallback {label} fehlgeschlagen")
            continue

        module = LOCAL_ENGINES.get(name)
        if module is None:
            log_error(client_id, f"Unbekannte Fallback-Engine: {name}")
            continue
        if not getattr(config, f"{name}_enabled", True):
            continue
        if not module.available():
            continue

        text = _run_local_engine(name, audio_file, srt)
        if text:
            print(f"{name}-Fallback für Client {client_id}")
            return text, "local"
        log_error(client_id, f"{name}-Fallback fehlgeschlagen: {module.load_error() or 'kein Text'}")

    return None, None


def transcribe_with_local_fallback(audio_file, client_id: str, srt: bool = False,
                                   allow_openai: bool = False, model: str = "whisper-1"):
    """Kompatibilitäts-Wrapper: liefert nur den Text der Fallback-Kette."""
    text, _ = transcribe_with_fallback_chain(
        audio_file, client_id, srt, allow_openai=allow_openai, model=model
    )
    return text


def save_transcript(save_recordings: bool, filename: str, transcription: str, srt: bool = False):
    """Transkript neben der Aufnahme ablegen (wenn für den Client aktiviert)."""
    if save_recordings:
        ext = "srt" if srt else "txt"
        path = os.path.join("recordings", f"{filename}.{ext}")
        with open(path, "w", encoding="utf-8") as text_file:
            text_file.write(transcription)


def get_audio_duration(file_path):
    audio = AudioSegment.from_file(file_path)
    duration_in_seconds = len(audio) / 1000.0
    return duration_in_seconds


# Security scheme
bearer_scheme = HTTPBearer()


async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)):
    api_key = credentials.credentials
    for c_id, client_config in config.api_clients.items():
        if client_config.get("api_key") == api_key:
            save_recordings = client_config.get("save_recordings", False)
            allow_openai = client_config.get("allow_openai", False)
            daily_quota = client_config.get("daily_quota")  # None means unlimited
            return c_id, save_recordings, allow_openai, daily_quota
    log_error("UNKNOWN_CLIENT", f"Invalid API Key attempt: {api_key[:10]}...")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API Key",
    )


# API endpoint for audio transcriptions
@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    srt_format: bool = Form(False),
    response_format: Optional[str] = Form(None),
    model: str = Form("whisper-1"),
    client_data: tuple = Depends(verify_api_key),
):
    client_id, save_recordings, allow_openai, daily_quota = client_data

    # Check audio file
    if not file:
        log_error(client_id, "No file provided")
        raise HTTPException(status_code=400, detail="No file provided")
    if file.filename == "":
        log_error(client_id, "No selected file")
        raise HTTPException(status_code=400, detail="No selected file")

    fmt = (response_format or "").strip().lower()
    use_srt = srt_format or fmt == "srt"

    def _build_response(content: str):
        # OpenAI-Standard: response_format=srt / text liefert Plain-Text statt JSON
        if fmt in ("srt", "text"):
            return PlainTextResponse(content=content, media_type="text/plain; charset=utf-8")
        return JSONResponse({"text": content})

    # Eindeutige temporäre Datei pro Request (verhindert Race Conditions bei parallelen Jobs)
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(dir=SCRIPT_DIR, prefix="api_tmp_", suffix=suffix, delete=False) as tmp_file:
        temp_audio_path = tmp_file.name
        tmp_file.write(await file.read())

    try:
        recordings_dir = "recordings"
        if not os.path.exists(recordings_dir):
            os.makedirs(recordings_dir)

        timestamp = time.strftime("%Y-%m-%d_%H%M%S")
        filename = f"{client_id}_{timestamp}"

        empty_returns_text = bool(getattr(config, "empty_audio_returns_empty_text", True))

        if os.path.getsize(temp_audio_path) == 0:
            log_error(client_id, "Empty audio upload")
            if empty_returns_text:
                return _build_response("")
            raise HTTPException(status_code=400, detail="Empty audio upload")

        min_duration = float(getattr(config, "min_audio_duration", 0.2) or 0)
        try:
            audio_duration = get_audio_duration(temp_audio_path)
        except Exception as exc:  # noqa: BLE001 - kaputte/fehlende Audioformate
            log_error(client_id, f"Unreadable audio file: {exc}")
            raise HTTPException(status_code=400, detail="Unreadable audio file")

        if audio_duration < min_duration:
            log_error(
                client_id,
                f"Audio too short: {audio_duration:.2f}s (minimum {min_duration:.2f}s)",
            )
            if empty_returns_text:
                return _build_response("")
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Audio is empty or too short "
                    f"({audio_duration:.2f}s, minimum {min_duration:.2f}s)"
                ),
            )

        # Convert the audio file to Opus format (if enabled)
        if save_recordings:
            opus_file_path = os.path.join(recordings_dir, f"{filename}.opus")
            subprocess.run(
                ["ffmpeg", "-y", "-i", temp_audio_path, "-c:a", "libopus", "-b:a", "20k", "-ac", "1", opus_file_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        # Check daily quota (None means unlimited, 0 means no quota)
        if daily_quota is not None and daily_quota == 0:
            if save_recordings:
                return JSONResponse({"text": f"{filename}.opus"})
            return JSONResponse({"text": f"{filename}.txt"})

        # Konfigurierte Kette: WebUI, lokale Engines, OpenAI-kompatible
        # Endpunkte (auch extern im LAN) in der Reihenfolge aus fallback_order.
        transcription, usage_type = transcribe_with_fallback_chain(
            temp_audio_path,
            client_id,
            use_srt,
            allow_openai=allow_openai,
            model=model,
        )
        if transcription:
            log_usage(client_id, audio_duration, usage_type)
            save_transcript(save_recordings, filename, transcription, use_srt)
            return _build_response(transcription)

        if allow_openai:
            log_error(client_id, "Transcription failed after all fallback engines.")
            raise HTTPException(status_code=500, detail="Transcription failed")

        log_error(client_id, "OpenAI API usage is forbidden for this client after all fallback engines.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="OpenAI API usage is forbidden for this client",
        )
    finally:
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)


# Function to log API usage
def log_usage(client_id, duration, api_type):
    log_dir = "client_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_file_path = os.path.join(log_dir, f"{client_id}.log")
    today = time.strftime("%Y-%m-%d")

    if not os.path.exists(log_file_path):
        with open(log_file_path, "w") as log_file:
            log_file.write("Datum;LocalAPI;OpenAI\n")

    local_api_usage = 0
    openai_api_usage = 0
    existing_data = False

    try:
        with open(log_file_path, "r") as log_file:
            lines = log_file.readlines()
            if len(lines) > 1:
                last_line = lines[-1].strip().split(";")
                if last_line[0] == today:
                    local_api_usage = int(last_line[1])
                    openai_api_usage = int(last_line[2])
                    existing_data = True
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"Error reading the log file {log_file_path}: {e}")
        log_error(client_id, f"Error reading client log file {log_file_path}: {e}")

    if api_type == "local":
        local_api_usage += int(duration)
    else:
        openai_api_usage += int(duration)

    with open(log_file_path, "a" if not existing_data else "w") as log_file:
        if not existing_data:
            log_file.write(f"{today};{local_api_usage};{openai_api_usage}\n")
        else:
            lines.pop()
            log_file.seek(0)
            log_file.truncate(0)
            log_file.writelines(lines)
            log_file.write(f"{today};{local_api_usage};{openai_api_usage}\n")


@app.get("/v1/local_service_status")
async def get_local_service_status(client_data: tuple = Depends(verify_api_key)):
    """Checks and returns the availability status of the local transcription service."""
    engines = {
        "cohere2": cohere_transcriber.available(),
        "whistle": whistle_transcriber.available(),
        "parakeet": parakeet_transcriber.available(),
    }
    if local_service_available:
        return JSONResponse(content={"status": "available", "message": "Local transcription service is available.", **engines})
    return JSONResponse(content={"status": "unavailable", "message": "Local transcription service is currently unavailable.", **engines})


@app.get("/usage")
async def get_usage_data():
    """Returns the API usage data for all clients for the current day."""
    today = time.strftime("%Y-%m-%d")
    usage_data = {}
    log_dir = "client_logs"

    if not os.path.exists(log_dir):
        return JSONResponse(content={"message": "No usage data available"}, status_code=404)

    for filename in os.listdir(log_dir):
        if filename.endswith(".log"):
            client_id = filename[:-4]
            log_file_path = os.path.join(log_dir, filename)

            try:
                with open(log_file_path, "r") as log_file:
                    lines = log_file.readlines()
                    if len(lines) > 1:
                        last_line = lines[-1].strip().split(";")
                        if last_line[0] == today:
                            local_api_usage = int(last_line[1])
                            openai_api_usage = int(last_line[2])
                            usage_data[client_id] = {
                                "local_api_usage": local_api_usage,
                                "openai_api_usage": openai_api_usage,
                            }
            except Exception as e:
                print(f"Error reading log file {filename}: {e}")
                log_error(client_id if "client_id" in locals() else "SYSTEM", f"Error reading usage log file {filename}: {e}")

    if not usage_data:
        return JSONResponse(content={"message": "No usage data for today"}, status_code=404)

    return JSONResponse(content=usage_data)