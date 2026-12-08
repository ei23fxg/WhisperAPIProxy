"""Lokaler Fallback: Cohere Transcribe 2 (Nano/2B) über CrispASR.

CrispASR ist eine C++/ggml-Runtime mit Python-Bindings; die GGUF-Gewichte
liegen auf HuggingFace (`cstr/cohere-transcribe-2.0-*-GGUF`) und werden beim
ersten Laden in den HF-Cache gelegt (im Docker-Image das Volume `hf_cache`).

    pip install crispasr

Unterstützt 14 Sprachen, Wort-Zeitstempel (10 ms) und lange Audios (> 35 s
werden intern gechunked). CPU-Wheel ist Standard; GPU benötigt ein
CUDA/Vulkan/HIP-Wheel von CrispASR und `cohere2_device`.
"""

from __future__ import annotations

import os
import threading

import audio_utils
import srt_utils
from config_loader import config

_lock = threading.Lock()          # Transkription (Session ist nicht threadsicher)
_load_lock = threading.Lock()     # Session/Modell laden
_session = None
_model_path_resolved: str | None = None
_load_error: str | None = None
_import_checked = False
_import_ok = False

DEFAULT_MODEL = "nano"
DEFAULT_QUANT = "q4_k"
DEFAULT_THREADS = 4

# Modellname -> (HuggingFace-Repo, Dateiname mit {quant})
MODEL_REPOS = {
    "nano": (
        "cstr/cohere-transcribe-2.0-nano-GGUF",
        "cohere-transcribe-2-nano-{quant}.gguf",
    ),
    "2b": (
        "cstr/cohere-transcribe-2.0-GGUF",
        "cohere-transcribe-2-{quant}.gguf",
    ),
}
QUANTS = ("f16", "q8_0", "q6_k", "q5_k", "q5_0", "q4_k")


def available() -> bool:
    """Ist `crispasr` inklusive cohere_v2-Backend installiert? (ohne Modell)"""
    global _import_checked, _import_ok
    if not _import_checked:
        _import_checked = True
        try:
            import crispasr
            backends = crispasr.Session.available_backends()
            if "cohere_v2" not in backends:
                raise RuntimeError("cohere_v2-Backend fehlt in libcrispasr")
            _import_ok = True
        except Exception as exc:  # ImportError oder inkompatibles Wheel
            _import_ok = False
            print(
                f"Cohere2 nicht verfügbar ({exc}). Install: pip install crispasr",
                flush=True,
            )
    return _import_ok


def load_error() -> str | None:
    return _load_error


def _option(name: str, default):
    return getattr(config, name, default)


def resolve_model_path() -> str:
    """Pfad zum GGUF: `cohere2_model_path` oder Download aus dem HF-Cache."""
    global _model_path_resolved
    if _model_path_resolved and os.path.isfile(_model_path_resolved):
        return _model_path_resolved

    explicit = str(_option("cohere2_model_path", "") or "").strip()
    if explicit:
        path = os.path.abspath(os.path.expanduser(explicit))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"cohere2_model_path not found: {path}")
        _model_path_resolved = path
        return path

    model_raw = str(_option("cohere2_model", DEFAULT_MODEL) or DEFAULT_MODEL).strip()
    if model_raw.lower().endswith(".gguf"):
        path = os.path.abspath(os.path.expanduser(model_raw))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"cohere2_model not found: {path}")
        _model_path_resolved = path
        return path

    model = model_raw.lower()
    if model not in MODEL_REPOS:
        raise ValueError(
            f"Unknown cohere2_model {model!r}; use 'nano', '2b' or a .gguf path"
        )

    quant = str(_option("cohere2_quant", DEFAULT_QUANT) or DEFAULT_QUANT).strip().lower()
    if quant not in QUANTS:
        raise ValueError(f"Unknown cohere2_quant {quant!r}; use one of {', '.join(QUANTS)}")

    repo_id, pattern = MODEL_REPOS[model]
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo_id, filename=pattern.format(quant=quant))
    _model_path_resolved = path
    return path


def _open_session(path: str):
    import crispasr

    threads = int(_option("cohere2_threads", DEFAULT_THREADS) or DEFAULT_THREADS)
    threads = max(1, threads)
    device = str(_option("cohere2_device", "cpu") or "cpu").strip().lower()
    use_gpu = device not in ("", "cpu", "none", "off", "false", "0")

    if use_gpu and device not in ("gpu", "auto"):
        try:
            crispasr.set_gpu_backend(device)
        except Exception as exc:  # noqa: BLE001 - CPU-Fallback unten
            print(f"Cohere2: GPU-Backend {device!r} nicht verfügbar ({exc})", flush=True)

    try:
        return crispasr.Session(
            path,
            backend="cohere_v2",
            n_threads=threads,
            use_gpu=use_gpu,
        )
    except Exception as exc:  # noqa: BLE001 - GPU-Wheel fehlt/kein Gerät
        if not use_gpu:
            raise
        print(f"Cohere2: GPU-Start fehlgeschlagen ({exc}), nutze CPU", flush=True)
        return crispasr.Session(
            path,
            backend="cohere_v2",
            n_threads=threads,
            use_gpu=False,
        )


def _get_session():
    global _session, _load_error
    if _session is not None:
        return _session
    with _load_lock:
        if _session is None:
            try:
                _session = _open_session(resolve_model_path())
                _load_error = None
            except Exception as exc:  # noqa: BLE001 - Proxy darf daran nicht sterben
                _load_error = str(exc)
                raise
    return _session


def warmup() -> bool:
    """GGUF herunterladen/laden, damit das erste Diktat nicht wartet."""
    if not available():
        return False
    try:
        _get_session()
        return True
    except Exception as exc:  # noqa: BLE001 - Proxy darf daran nicht sterben
        print(f"Cohere2-Warmup fehlgeschlagen: {exc}", flush=True)
        return False


def _decode_audio(path: str):
    """Audio als 16-kHz-Mono-Float32 laden; ffmpeg nur als Fallback."""
    import crispasr

    try:
        return crispasr.load_audio(path)
    except Exception:
        wav = audio_utils.to_wav16k(path)
        try:
            return crispasr.load_audio(wav)
        finally:
            try:
                os.unlink(wav)
            except OSError:
                pass


def _transcribe_segments(path: str, language: str | None):
    """Gemeinsamer Pfad für Text und SRT; gibt CrispASR-Segmente zurück."""
    global _load_error

    if not available():
        return None

    try:
        session = _get_session()
    except Exception as exc:  # noqa: BLE001 - Fallback soll weiterlaufen
        _load_error = str(exc)
        print(f"Cohere2 konnte nicht geladen werden: {exc}", flush=True)
        return None

    lang = language if language is not None else _option("cohere2_language", None)
    lang = str(lang).strip() if lang else None

    try:
        audio = _decode_audio(path)
        with _lock:  # CrispASR-Session nicht parallel füttern
            segments = session.transcribe(
                audio.samples,
                sample_rate=audio.sample_rate,
                language=lang,
            )
        _load_error = None
        return segments
    except Exception as exc:  # noqa: BLE001
        _load_error = str(exc)
        print(f"Cohere2-Transkription fehlgeschlagen: {exc}", flush=True)
        return None


def _join_text(segments) -> str | None:
    text = " ".join(
        " ".join((seg.text or "").split())
        for seg in segments
        if (seg.text or "").strip()
    ).strip()
    return text or None


def transcribe(path: str, language: str | None = None) -> str | None:
    """Transkribiert `path`; gibt None zurück, wenn Cohere2 nicht kann."""
    segments = _transcribe_segments(path, language)
    if not segments:
        return None
    return _join_text(segments)


def transcribe_srt(path: str, language: str | None = None) -> str | None:
    """Wie transcribe(), aber als SRT mit den 10-ms-Wortzeitstempeln."""
    segments = _transcribe_segments(path, language)
    if not segments:
        return None

    words: list[dict] = []
    for seg in segments:
        seg_words = []
        for word in seg.words or []:
            if word.start is None or word.end is None:
                continue
            text = (word.text or "").strip()
            if text:
                seg_words.append(
                    {"word": text, "start": float(word.start), "end": float(word.end)}
                )
        if seg_words:
            words.extend(seg_words)
        elif (seg.text or "").strip():
            words.append(
                {
                    "word": " ".join(seg.text.split()),
                    "start": float(seg.start),
                    "end": float(seg.end),
                }
            )

    if words:
        return srt_utils.words_to_srt(words)

    blocks = []
    for i, seg in enumerate(segments, 1):
        text = " ".join((seg.text or "").split())
        if not text:
            continue
        blocks.append(
            f"{i}\n"
            f"{srt_utils.fmt_timestamp(seg.start)} --> {srt_utils.fmt_timestamp(seg.end)}\n"
            f"{text}\n"
        )
    return "\n".join(blocks) or None
