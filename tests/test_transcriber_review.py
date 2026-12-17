import json
import sys
from pathlib import Path
from types import SimpleNamespace

import fitz
import pysubs2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from takoworks.modules.transcriber import core, review
from takoworks.modules.transcriber import insert_punctuation
from takoworks.shared.subtitle_text import normalize_subtitle_text


def _episode(tmp_path):
    source = tmp_path / "episode_final.ass"
    subs = pysubs2.SSAFile()
    subs.append(pysubs2.SSAEvent(start=1000, end=3500, name="Actor", text=r"{\i1}Él dijo eso.{\i0}"))
    subs.append(pysubs2.SSAEvent(start=3500, end=5000, text=""))
    subs.append(pysubs2.SSAEvent(start=5000, end=6000, text=""))
    subs.append(pysubs2.SSAEvent(type="Comment", text="Keep this"))
    subs.save(source)
    pdf_path = tmp_path / "episode.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), "彼女が言った。", fontname="japan")
        page.insert_text((50, 75), "ありがとう！", fontname="japan")
        pdf.save(pdf_path)
    return source, pdf_path


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"{\i1}... T-tú eres...{\i0}\N— …¡Ven!", r"{\i1}Tú eres...{\i0}\N— ¡Ven!"),
        ("¿¡Qué?! ¡¿Quién!? ¡Increíble!", "¿Qué? ¿Quién? ¡Increíble!"),
        ("Pe-pe-pero el X-Men ya llegó.", "Pero el X-Men ya llegó."),
        ("……あの……！　そう……", "あの……！　そう……"),
    ],
)
def test_subtitle_punctuation_and_stutters(source, expected):
    assert normalize_subtitle_text(source) == expected


def test_japanese_restoration_keeps_exclamations_and_nonleading_ellipses(monkeypatch):
    source = "……あの……！　そう……"
    monkeypatch.setattr(insert_punctuation, "process_long_text", lambda _: "あの。そう。")
    assert core.refine_japanese_punctuation_free([source]) == ["あの……！　そう……"]
    assert core.clean_repetitions("あの……！......") == "あの……！......"


def test_review_existing_final_runs_each_selected_model_and_reports_last_pass(tmp_path, monkeypatch, capsys):
    source, pdf = _episode(tmp_path)
    original = source.read_bytes()
    calls = []

    def request(core, client, engine, usage, system, prompt):
        assert "彼女が言った。" == review._compact(prompt.split("[Page 1]\n")[1].splitlines()[0])
        rows = json.loads(prompt[prompt.index('\n\n{"subtitles"') + 2:])["subtitles"]
        calls.append((engine, rows[0]["current"]))
        usage.prompt_tokens += 100
        usage.completion_tokens += 50
        usage.cost_usd += 0.1
        text = r"{\i1}Ella dijo eso.{\i0}" if len(calls) < 4 else r"{\i1}Ella lo dijo.{\i0}"
        return json.dumps({"subtitles": [
            {"id": 1, "text": text, "japanese": "彼女が言った。",
             "severity": "severe", "explanation": "Corrected the speaker."},
            {"id": 2, "text": "¡Gracias!", "japanese": "ありがとう！",
             "severity": "severe", "explanation": "Restored missing dialogue."},
            {"id": 3, "text": "Speculation", "japanese": "", "severity": "minor", "explanation": ""},
        ]}, ensure_ascii=False)

    monkeypatch.setattr(review, "_client", lambda _, engine: (SimpleNamespace(), engine))
    monkeypatch.setattr(review, "_request", request)
    monkeypatch.setattr(core, "persist_costs_to_supabase", lambda *args: None)
    monkeypatch.setattr(core, "process_all_models_with_subs", lambda *a, **k: pytest.fail("Ran translation again"))
    core.main([str(source), "--review", "2", "--review-pdf", str(pdf), "--review-models", "gpt,claude"])
    assert [engine for engine, _ in calls] == ["gpt", "claude", "gpt", "claude"]
    assert "Ella dijo eso." in calls[-1][1]
    assert source.read_bytes() == original
    first = pysubs2.load(tmp_path / "episode_final_1.ass")
    final = pysubs2.load(tmp_path / "episode_final_2.ass")
    assert first[0].text == r"{\i1}Ella dijo eso.{\i0}"
    assert final[0].text == r"{\i1}Ella lo dijo.{\i0}"
    assert (final[0].start, final[0].end, final[0].name) == (1000, 3500, "Actor")
    assert final[1].text == "¡Gracias!"
    assert final[2].text == ""
    assert final[3].is_comment
    report = (tmp_path / "episode_final_review.html").read_text(encoding="utf-8")
    assert "<del>" in report and "<ins>" in report
    assert "episode_final_2.ass" in report and "No matching Japanese line" in report
    assert "Add translation" in report and "data-line='2'" in report
    assert "Review total: tokens=600 cost_usd=$0.4000" in capsys.readouterr().out


def test_review_rejects_japanese_text_not_in_pdf():
    batch = [{"id": 1, "current": "Hola", "required_tags": []}]
    response = json.dumps({"subtitles": [
        {"id": 1, "text": "Chao", "japanese": "さようなら", "severity": "medium", "explanation": "Changed."}
    ]})
    with pytest.raises(ValueError, match="quote the PDF verbatim"):
        review._parse_block(response, batch, "こんにちは")
    assert review._parse_block(response, batch, "こんにちは", allow_unmatched=True)[0]["japanese"] == ""


def test_summary_has_editor_for_empty_model_translation(tmp_path):
    source, _ = _episode(tmp_path)
    subs = pysubs2.load(source)
    output = tmp_path / "summary.html"
    core.generate_html(subs, {"gpt": ["Test", "", ""]}, str(output), editable_files={"gpt": str(source)})
    markup = output.read_text(encoding="utf-8")
    assert "Add translation" in markup and "data-file='0' data-line='1'" in markup
    assert "Download edited GPT-6.2 Sol ASS" in markup
