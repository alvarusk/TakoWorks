from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from . import paths

_REL_KEYS = {"ffmpeg_dir", "yomitoku_dir"}
DEFAULT_ROMANIZATION_PROVIDER = "gpt"

def _to_portable_path(p: str) -> str:
    if not p:
        return ""
    root = paths.app_root().resolve()
    pp = Path(p).resolve()
    try:
        rel = pp.relative_to(root)   # si está dentro de app_root
        return str(rel)
    except Exception:
        return str(pp)               # si está fuera, se queda absoluto

def _from_portable_path(p: str) -> str:
    if not p:
        return ""
    pp = Path(p)
    if pp.is_absolute():
        return str(pp)
    return str((paths.app_root() / pp).resolve())

DEFAULT_CONFIG: Dict[str, Any] = {
    "ffmpeg_dir": "",      # si lo embebes: bin/ffmpeg
    "yomitoku_dir": "",    # si lo embebes: bin/yomitoku
    "api_keys": {
        "openai": "",
        "anthropic": "",
        "gemini": "",
        "deepseek": "",
        "deepl": "",
    },

    "stylizer_options": {
        "clean_carteles": False,
        "clean_comments": False,
        "add_styles": True,
        "transform_styles": True,
        "clean_text": False,
    },

    "supabase": {
        "url": "",
        "service_key": "",
        "anon_key": "",
    },

    "updates": {
        "pending_version": "",
        "installed_run_id": 0,
    },

    # Costes por 1K tokens (USD) para cada motor
    "cost_per_1k": {
        "gpt": {"input": 0.002, "output": 0.01},
        "claude": {"input": 0.004, "output": 0.02},
        "context_note": {"input": 0.00075, "output": 0.00375},
        "gemini": {"input": 0.0015, "output": 0.0075},
        "deepseek": {"input": 0.00014, "output": 0.00028},
    },

    "last": {
        "ass_in": "",
        "video_in": "",
        "word_in": "",
        "pdf_in": "",
        "translator_ass": "",
        "translator_glossary": "",
        "translator_instructions_md": "",
        "transcriber_instructions_md": "",
        "transcriber_romanization_provider": DEFAULT_ROMANIZATION_PROVIDER,
        "translator_source_lang": "EN",
        "translator_final_pass": False,
        "transcriber_final_pass": False,
        "transcriber_spanish_line_breaks": True,
        "transcriber_review": False,
        "transcriber_review_passes": "1",
        "transcriber_review_models": ["gpt"],
        "transcriber_reference_pdf": "",
        "transcriber_verify_pdf": False,
        "transcriber_asr_engine": "purfview",
        "transcriber_purfview_exe": "",
        "out_dir": "",
        "splitter_pos": 0,
        "series": "",
    },
    "series_history": [],
}


def _portable_config_path() -> Path:
    # config.json junto al exe (portable) o junto al repo (dev)
    return paths.app_root() / "config.json"


def _user_config_path() -> Path:
    # fallback por si no se puede escribir en app_root (instalado típico)
    appdata = os.environ.get("APPDATA")
    if appdata:
        base = Path(appdata) / "TakoWorks"
    else:
        base = Path.home() / ".config" / "TakoWorks"
    paths.ensure_dir(base)
    return base / "config.json"


def _user_local_config_path() -> Path:
    # Fichero opcional para secretos (no versionado): %APPDATA%/TakoWorks/config.local.json
    return _user_config_path().with_name("config.local.json")


def config_path() -> Path:
    p = _portable_config_path()
    try:
        # probamos escritura
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            return p
        # intentamos crear vacío
        p.write_text("", encoding="utf-8")
        p.unlink(missing_ok=True)
        return p
    except Exception:
        return _user_config_path()


def load_config() -> Dict[str, Any]:
    p = config_path()
    if not p.exists():
        return json.loads(json.dumps(DEFAULT_CONFIG))

    def _load_optional(path: Path) -> Dict[str, Any]:
        try:
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    data = _load_optional(p)
    local_data = _load_optional(_user_local_config_path())

    # merge suave
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    # Deep copies: the sub-merges below must not mutate local_data through shared dicts
    cfg.update({k: json.loads(json.dumps(v)) for k, v in data.items() if k in cfg})
    cfg.update({k: json.loads(json.dumps(v)) for k, v in local_data.items() if k in cfg})

    # sub-merge
    if isinstance(data.get("stylizer_options"), dict):
        cfg["stylizer_options"].update(data["stylizer_options"])
    if isinstance(local_data.get("stylizer_options"), dict):
        cfg["stylizer_options"].update(local_data["stylizer_options"])
    if isinstance(data.get("last"), dict):
        cfg["last"].update(data["last"])
    if isinstance(local_data.get("last"), dict):
        cfg["last"].update(local_data["last"])
    if isinstance(data.get("cost_per_1k"), dict):
        for k, v in data["cost_per_1k"].items():
            if isinstance(v, dict):
                cfg["cost_per_1k"][k] = {
                    "input": v.get("input", cfg["cost_per_1k"].get(k, {}).get("input", 0.0)),
                    "output": v.get("output", cfg["cost_per_1k"].get(k, {}).get("output", 0.0)),
                }
    if isinstance(local_data.get("cost_per_1k"), dict):
        for k, v in local_data["cost_per_1k"].items():
            if isinstance(v, dict):
                cfg["cost_per_1k"][k] = {
                    "input": v.get("input", cfg["cost_per_1k"].get(k, {}).get("input", 0.0)),
                    "output": v.get("output", cfg["cost_per_1k"].get(k, {}).get("output", 0.0)),
                }
    if isinstance(data.get("api_keys"), dict):
        cfg["api_keys"].update(data["api_keys"])
    if isinstance(local_data.get("api_keys"), dict):
        cfg["api_keys"].update(local_data["api_keys"])
    if isinstance(data.get("supabase"), dict):
        cfg["supabase"].update(data["supabase"])
    if isinstance(local_data.get("supabase"), dict):
        cfg["supabase"].update(local_data["supabase"])

    series_history = cfg.get("series_history", [])
    if isinstance(series_history, list):
        cleaned_history = []
        seen = set()
        for item in series_history:
            text = str(item).strip()
            if text and text not in seen:
                cleaned_history.append(text)
                seen.add(text)
        cfg["series_history"] = cleaned_history
    else:
        cfg["series_history"] = []

    for k in _REL_KEYS:
        cfg[k] = _from_portable_path(cfg.get(k, ""))

    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)

    # Copia (profunda) para no tocar cfg en memoria
    portable = json.loads(json.dumps(cfg))

    # Guardar estas claves como rutas relativas si están dentro de app_root()
    for k in _REL_KEYS:
        portable[k] = _to_portable_path(str(portable.get(k, "") or ""))

    # La clave de DeepL vive solo en config.local.json
    api_keys = portable.get("api_keys")
    if isinstance(api_keys, dict):
        api_keys.pop("deepl", None)

    p.write_text(json.dumps(portable, ensure_ascii=False, indent=2), encoding="utf-8")


def save_local_config(partial: Dict[str, Any]) -> None:
    p = _user_local_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)

    current: Dict[str, Any] = {}
    try:
        if p.exists():
            current = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(current, dict):
                current = {}
    except Exception:
        current = {}

    merged = json.loads(json.dumps(current))
    for key, value in partial.items():
        if key not in merged or not isinstance(value, dict) or not isinstance(merged.get(key), dict):
            merged[key] = value
            continue
        merged[key].update(value)

    # Nunca dejamos la clave de DeepL en el config portable.
    api_keys = merged.get("api_keys")
    if isinstance(api_keys, dict):
        deepl = str(api_keys.get("deepl", "") or "").strip()
        if not deepl:
            api_keys.pop("deepl", None)

    p.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
