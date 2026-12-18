import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from takoworks import config


def test_local_api_keys_survive_empty_portable_keys(tmp_path, monkeypatch):
    portable, local = tmp_path / "config.json", tmp_path / "config.local.json"
    portable.write_text(json.dumps({"api_keys": {"openai": "", "anthropic": ""}}), encoding="utf-8")
    local.write_text(json.dumps({"api_keys": {"openai": "o", "anthropic": "a"}}), encoding="utf-8")
    monkeypatch.setattr(config, "config_path", lambda: portable)
    monkeypatch.setattr(config, "_user_local_config_path", lambda: local)

    keys = config.load_config()["api_keys"]

    assert (keys["openai"], keys["anthropic"]) == ("o", "a")
