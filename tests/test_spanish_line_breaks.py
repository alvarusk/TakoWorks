import json
import subprocess
import sys
from pathlib import Path

import pysubs2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from takoworks.modules.transcriber import core
from takoworks.shared.line_breaks import SpanishLineBreaks, load_spanish_line_breaks


LONG = "Tengo que decirte algo importante, pero prefiero esperar hasta que lleguemos a casa."
SEGMENTED = r"Tengo que decirte algo importante,\Npero prefiero esperar hasta que lleguemos a casa."


def test_keeps_natural_cut_even_above_40_cpl():
    rules = SpanishLineBreaks()
    assert rules.segment(LONG) == SEGMENTED
    assert len(SEGMENTED.split(r"\N")[1]) > 40
    assert rules.segment(SEGMENTED) == SEGMENTED


@pytest.mark.parametrize("text", [
    r"{\i1}—Hola.{\i0}\N—¿Qué tal?",
    r"{\p1}m 0 0 l 20 20",
    r"{\pos(10,20)}Signo\N{\pos(10,40)}Otro signo",
    r"   Hola.  ",
])
def test_retains_intentional_formatting(text):
    assert SpanishLineBreaks().segment(text) == text


def test_loads_spanish_phrase_and_autobreak_preferences(tmp_path):
    (tmp_path / "Settings.json").write_text(json.dumps({
        "General": {"SubtitleLineMaximumLength": 20},
        "Tools": {"AutoBreakCommaBreakEarly": False, "AutoBreakUsePixelWidth": True,
                  "AutoBreakPreferBottomHeavy": True, "AutoBreakPreferBottomPercent": 5},
    }), encoding="utf-8")
    dictionaries = tmp_path / "Dictionaries"
    dictionaries.mkdir()
    (dictionaries / "es_NoBreakAfterList.xml").write_text(
        "<NoBreakAfterList><Item>Buenos días</Item><Item>Cnel.</Item></NoBreakAfterList>",
        encoding="utf-8",
    )
    rules = load_spanish_line_breaks(tmp_path)
    assert rules.single_line_chars == 20
    assert rules.pixel_balance and rules.bottom_bias == 0.05
    assert not rules.comma_break
    assert {"buenos días", "cnel."} <= rules.no_break_after
    output = rules.segment("Quería decir buenos días a todas las personas presentes.")
    assert not output.split(r"\N")[0].endswith("buenos días")


def test_all_model_exports_reflow_without_changing_provider_text(tmp_path, monkeypatch):
    subs = pysubs2.SSAFile()
    subs.append(pysubs2.SSAEvent(start=1100, end=3500, text="台詞"))
    subs.append(pysubs2.SSAEvent(start=3500, end=5300, text="原文"))
    models = {"gpt": "openai", "claude": "claude", "gemini": "gemini", "deepseek": "deepseek"}

    def translate(*args, **kwargs):
        return [r"{\i1}" + LONG + r"{\i0}", "原文"], core.ApiUsage("test", "test"), None

    for engine in models.values():
        monkeypatch.setattr(core, f"translate_with_{engine}", translate)
    translations, _, _ = core.process_all_models_with_subs(
        subs, "ja", "Show", "None", "episode", set(models), str(tmp_path), subtitle_edit_dir=str(tmp_path),
    )
    for model in models:
        assert translations[model][0] == r"{\i1}" + LONG + r"{\i0}"
        exported = pysubs2.load(tmp_path / f"episode_{model}.ass", encoding="utf-8-sig")
        assert exported[0].text == r"{\i1}" + SEGMENTED + r"{\i0}"
        assert exported[0].start == 1100 and exported[0].end == 3500
        assert exported[1].text == "原文"


def test_script_reflows_existing_ass_into_a_new_file(tmp_path):
    ass = tmp_path / "episode_gpt.ass"
    original = pysubs2.SSAFile()
    original.append(pysubs2.SSAEvent(start=1100, end=3500, name="Actor", text=LONG))
    original.append(pysubs2.SSAEvent(type="Comment", text=LONG))
    original.save(ass)
    original_bytes = ass.read_bytes()
    subprocess.run([sys.executable, str(ROOT / "segment_ass.py"), str(ass),
                    "--subtitle-edit-dir", str(tmp_path)], check=True)
    assert ass.read_bytes() == original_bytes
    output = pysubs2.load(tmp_path / "episode_gpt_segmented.ass", encoding="utf-8-sig")
    assert output[0].text == SEGMENTED
    assert (output[0].start, output[0].end, output[0].name) == (1100, 3500, "Actor")
    assert output[1].is_comment and output[1].text == LONG
