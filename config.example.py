# Vorlage für config.py.
#
# Fehlt beim Containerstart eine config.py, kopiert docker-entrypoint.sh diese
# Datei automatisch nach $CONFIG_PATH (Default: /app/config/config.py). Danach
# die Keys/Clients anpassen und den Container neu starten
# (docker compose restart whisper-proxy).

whisper_webui_host = "http://localhost:7860/"
# WebUI-Slot aktiv? False = WebUI komplett überspringen.
whisper_webui_enabled = True

# --- Fallback-Reihenfolge ----------------------------------------------
# Beliebige Reihenfolge. Einträge:
#   "webui"             Whisper-WebUI
#   "cohere2"           lokale Cohere-Engine
#   "parakeet"/"whistle" optionale/legacy lokale Engines
#   "openai"            Legacy-Endpunkt (openai_api_url / openai_api_key)
#   "openai:<name>"     Endpunkt aus openai_fallbacks
# Fehlt "webui", wird es wie bisher zuerst probiert (whisper_webui_enabled).
# Beispiel: WebUI -> GPU im LAN -> lokales Nano:
#   fallback_order = ["webui", "openai:cohere2_gpu", "cohere2"]
fallback_order = ["webui", "cohere2"]

# Cohere Transcribe 2 (Nano 0,45B / 2B) über CrispASR/GGML:
# 14 Sprachen, 10-ms-Wortzeitstempel, CPU oder GPU. Default ist Nano Q4_K
# (~284 MB), das auf CPU schnell und trotzdem sehr genau ist.
# Das GGUF wird beim ersten Start aus dem HuggingFace-Hub geladen.
#   pip install crispasr
cohere2_enabled = True
cohere2_model = "nano"          # "nano" oder "2b"
cohere2_quant = "q4_k"          # f16, q8_0, q6_k, q5_k, q5_0, q4_k
cohere2_language = None         # None = automatisch; für kurze Clips z.B. "de"
cohere2_threads = 4             # 4-8; mehr bringt auf x86 kaum etwas
cohere2_device = "cpu"          # cpu/cuda/vulkan/hip (GPU-Wheel nötig)
cohere2_model_path = ""         # optional: vorhandene .gguf statt Download

# --- Optionale/legacy Engines (standardmäßig aus) ----------------------
# Nur nötig, wenn du zusätzlich zu Cohere 2 weitere Fallbacks willst.
# Zum Aktivieren auf True setzen und in fallback_order aufnehmen.
parakeet_enabled = False
parakeet_model = "nemo-parakeet-tdt-0.6b-v3"
parakeet_quantization = "int8"

whistle_enabled = False
whistle_language = None   # None = Spracherkennung automatisch, sonst z.B. "de"

# Wie oft (Sekunden) die Whisper-WebUI und die überwachten OpenAI-kompatiblen
# Endpunkte im Hintergrund geprüft werden. Bestimmt, wie lange die Rückkehr
# bzw. das Erkennen eines Ausfalls dauert.
local_check_interval = 30

# Lokale Modellgewichte beim Containerstart laden (blockierend), nicht erst
# beim ersten Diktat. False = sofort starten und erst bei Bedarf laden.
warmup_on_startup = True

# Uploads unter dieser Dauer (Sekunden) gelten als leer und werden nicht an
# die Engines gegeben. 0.2 s filtert leere/Test-Aufnahmen; 0 = aus.
min_audio_duration = 0.2

# Leere/zu kurze Aufnahmen mit {"text": ""} beantworten (True, wie "nichts
# erkannt") statt mit HTTP 400 (False).
empty_audio_returns_empty_text = True

# Timeouts (Sekunden) für OpenAI-kompatible Endpunkte. Der kurze Connect-
# Timeout sorgt dafür, dass ein ausgeschalteter LAN-Rechner schnell
# übersprungen wird, statt die Transkription zu blockieren.
remote_connect_timeout = 2
remote_read_timeout = 300

# Legacy-OpenAI-Slot ("openai" in fallback_order)
# kind "paid"  = nur wenn der Client allow_openai = True hat
# kind "local" = LAN/self-hosted, immer erlaubt, zählt in der Statistik als local
openai_api_key = "sk-proj-XXXXXXXXXXXXXXXXXXx"  # Place your API KEY here
openai_api_url = "https://api.openai.com/v1/audio/transcriptions"
openai_kind = "paid"
openai_model = ""   # leer = model aus dem Request
# optional für den Legacy-Slot: eigener Healthcheck (Default: nur bei kind=local)
# openai_health_url = "http://host:port/health"
# openai_health_check = True

# Weitere OpenAI-kompatible Endpunkte. In fallback_order als
# "openai:<name>" referenzieren. kind "local" (LAN/self-hosted) ist auch mit
# allow_openai = False erlaubt; "paid" nur mit allow_openai = True.
openai_fallbacks = {
    # "cohere2_gpu": {
    #     "url": "http://10.1.1.2:5442/v1/audio/transcriptions",
    #     "api_key": "DEIN-KEY",
    #     "model": "cohere2",
    #     "kind": "local",
    #     # Default-Healthcheck für kind=local: scheme://host:port/health.
    #     # Jede HTTP-Antwort gilt als erreichbar, Verbindungsfehler nicht.
    #     # "health_url": "http://10.1.1.2:5442/health",
    #     # "health_check": True,   # false = nicht pollen
    # },
}

# API Clients - you can disable
# allow_openai erlaubt "paid"/OpenAI-Endpunkte; kind="local"-Endpunkte sind
# davon unabhängig erlaubt.
api_clients = {
    "felix_test": {"api_key": "sk-1234felix", "save_recordings": True, "allow_openai": True},
    "alice456": {"api_key": "sk-client-alice456", "save_recordings": True, "allow_openai": False},
    "charlie789": {"api_key": "sk-client-charlie789", "save_recordings": False, "allow_openai": True},
}

# Whisper predict configuration - you may need to change something for yourself here
whisper_predict_config = {
    "files": "[handle_file(audiofile)]",
    "input_folder_path": "",
    "include_subdirectory": False,
    "save_same_dir": True,
    "file_format": "txt",
    "add_timestamp": False,
    "progress": "large-v3-turbo",
    "param_7": "Automatic Detection",
    "param_8": False,
    "param_9": 5,
    "param_10": -1,
    "param_11": 0.6,
    "param_12": "float16",
    "param_13": 5,
    "param_14": 1,
    "param_15": True,
    "param_16": 0.5,
    "param_17": "",
    "param_18": 0,
    "param_19": 2.4,
    "param_20": 1,
    "param_21": 1,
    "param_22": 0,
    "param_23": "",
    "param_24": True,
    "param_25": "[-1]",
    "param_26": 1,
    "param_27": False,
    "param_28": '“¿([{-"',
    "param_29": '.。,，!！?？:：”)]}、',
    "param_30": 0,
    "param_31": 30,
    "param_32": 0,
    "param_33": "",
    "param_34": 0,
    "param_35": 1,
    "param_36": 24,
    "param_37": True,
    "param_38": True,
    "param_39": 0.5,
    "param_40": 250,
    "param_41": 9999,
    "param_42": 1000,
    "param_43": 2000,
    "param_44": False,
    "param_45": "cuda",
    "param_46": "",
    "param_47": True,
    "param_48": False,
    "param_49": "UVR-MDX-NET-Inst_HQ_4",
    "param_50": "cuda",
    "param_51": 256,
    "param_52": False,
    "param_53": True,
    "api_name": "/transcribe_file"
}
