"""Application configuration - load/save JSON."""
import json
import os
from pathlib import Path
from typing import Any

CONFIG_PATH = Path.home() / ".video_translator" / "config.json"

DEFAULTS = {
    "openai_api_key": "",
    "gemini_api_key": "",
    "whisper_model": "base",
    "translation_engine": "google",
    "tts_engine": "edge-tts",
    "edge_tts_voice": "vi-VN-HoaiMyNeural",
    "target_language": "vi",
    "target_language_name": "Tiếng Việt",
    "output_dir": str(Path.home() / "Videos"),
    "subtitle_font": "Arial",
    "subtitle_size": 24,
    "subtitle_color": "#FFFFFF",
    "subtitle_outline_color": "#000000",
    "subtitle_position": "bottom",
    "tts_threads": 4,
    "keep_background_music": True,
    "voice_separation_model": "htdemucs",
    "omnivoice_ref_audio": "",
    "omnivoice_ref_text": "",
    "theme": "dark",
    "recent_projects": [],
}


def load_config() -> dict:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Merge with defaults for any missing keys
            return {**DEFAULTS, **data}
        except Exception:
            pass
    return dict(DEFAULTS)


def save_config(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def get(key: str, default: Any = None) -> Any:
    cfg = load_config()
    return cfg.get(key, default)


def set_value(key: str, value: Any) -> None:
    cfg = load_config()
    cfg[key] = value
    save_config(cfg)


# Language map for UI
LANGUAGES = {
    "Tiếng Việt": "vi",
    "English": "en",
    "中文 (简体)": "zh-CN",
    "中文 (繁體)": "zh-TW",
    "日本語": "ja",
    "한국어": "ko",
    "Français": "fr",
    "Deutsch": "de",
    "Español": "es",
    "Português": "pt",
    "Русский": "ru",
    "العربية": "ar",
    "हिन्दी": "hi",
    "Italiano": "it",
    "Nederlands": "nl",
    "Polski": "pl",
    "Türkçe": "tr",
    "ภาษาไทย": "th",
    "Bahasa Indonesia": "id",
}

# Edge TTS voices per language (top picks)
EDGE_TTS_VOICES = {
    "vi": ["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"],
    "en": ["en-US-JennyNeural", "en-US-GuyNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural"],
    "zh-CN": ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural", "zh-CN-XiaohanNeural"],
    "zh-TW": ["zh-TW-HsiaoChenNeural", "zh-TW-YunJheNeural"],
    "ja": ["ja-JP-NanamiNeural", "ja-JP-KeitaNeural"],
    "ko": ["ko-KR-SunHiNeural", "ko-KR-InJoonNeural"],
    "fr": ["fr-FR-DeniseNeural", "fr-FR-HenriNeural"],
    "de": ["de-DE-KatjaNeural", "de-DE-ConradNeural"],
    "es": ["es-ES-ElviraNeural", "es-MX-DaliaNeural"],
    "pt": ["pt-BR-FranciscaNeural", "pt-PT-RaquelNeural"],
    "ru": ["ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"],
    "ar": ["ar-SA-ZariyahNeural", "ar-EG-SalmaNeural"],
    "hi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
    "it": ["it-IT-ElsaNeural", "it-IT-DiegoNeural"],
    "nl": ["nl-NL-ColetteNeural", "nl-NL-MaartenNeural"],
    "pl": ["pl-PL-ZofiaNeural", "pl-PL-MarekNeural"],
    "tr": ["tr-TR-EmelNeural", "tr-TR-AhmetNeural"],
    "th": ["th-TH-PremwadeeNeural", "th-TH-NiwatNeural"],
    "id": ["id-ID-GadisNeural", "id-ID-ArdiNeural"],
}

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]