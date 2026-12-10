import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from takoworks.modules.typesetter import core


def test_process_timed_sign_and_reuse_results(monkeypatch, tmp_path):
    source = tmp_path / "input.ass"
    original = (
        "[Script Info]\r\nPlayResX: 100\r\nPlayResY: 50\r\n"
        "[Events]\r\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Cart_A,Other,0,0,0,,{\\pos(1,2)\\i1}sign\r\n"
        "Dialogue: 0,0:00:00.00,0:00:02.00,Default,Speaker,0,0,0,,Dialogue, untouched\r\n"
        "Comment: 0,0:00:01.00,0:00:02.00,Default,CARTEL,0,0,0,,Note\r\n"
    )
    source.write_bytes(original.encode())
    video = tmp_path / "sample.mp4"
    video.touch()
    captures = []
    requests = []

    def capture(_, midpoint, destination, ffmpeg):
        captures.append(midpoint)
        frame = np.full((100, 200, 3), (170, 90, 40), dtype=np.uint8)
        cv2.rectangle(frame, (60, 45), (140, 70), (25, 16, 20), -1)
        cv2.rectangle(frame, (66, 50), (133, 65), (80, 245, 250), -1)
        _, png = cv2.imencode(".png", frame)
        destination.write_bytes(png.tobytes())

    def request(_, screenshot, language, original, tasks, hint, glossary):
        requests.append((tasks, screenshot.name))
        assert screenshot.exists()
        return json.dumps({"status": "ok", "original": "出口", "translation": "Salida",
                           "box": [280, 430, 720, 720], "watermarks": [], "note": ""}), [100, 50]

    monkeypatch.setattr(core, "capture_frame", capture)
    monkeypatch.setattr(core, "_request", request)
    rows, _ = core.run_typesetter(source, video, "Japanese", {"Screenshots"}, client=object())
    assert captures == [1500] and requests == []
    assert Path(rows[0]["screenshot"]).is_file()
    rows, destination = core.run_typesetter(source, None, "Japanese",
                                            set(core.STEPS) - {"Screenshots"}, client=object())
    assert captures == [1500] and len(requests) == 1
    assert rows[0]["fill"] == [250, 245, 80] and rows[0]["outline"] == [20, 16, 25]
    output = destination.read_bytes().decode()
    assert destination.parent == source.parent
    assert Path(rows[0]["screenshot"]).parent.parent == source.parent
    assert r"{\i1}{\an2\pos(50,18)\1c&H50F5FA&\3c&H191014&}Salida" in output
    assert original.splitlines()[-2:] == output.splitlines()[-2:]
    assert source.read_bytes().decode() == original
    report = json.loads((source.parent / "input_typesetter" / "review.json").read_text())
    assert report["input_tokens"] == 100

    _, destination = core.run_typesetter(source, None, "Japanese", {"Position"}, gap=10)
    adjusted = destination.read_bytes().decode()
    assert r"\pos(50,16)" in adjusted and "Salida" in adjusted
    assert len(requests) == 1

    core.save_review_region(rows[0], [280, 430, 720, 720])
    core.run_typesetter(source, None, "Japanese", {"Original text"}, client=object())
    assert len(requests) == 2 and requests[-1][0] == {"Original text"}
    assert "_line" in requests[-1][1]


def test_color_sampling_masks_watermarks_even_inside_the_sign_box():
    frame = np.full((100, 200, 3), (170, 90, 40), dtype=np.uint8)
    cv2.rectangle(frame, (50, 45), (107, 70), (25, 16, 20), -1)
    cv2.rectangle(frame, (55, 50), (103, 65), (80, 245, 250), -1)
    cv2.rectangle(frame, (117, 41), (175, 75), (20, 20, 240), -1)
    fill, outline = core.sign_colors(frame, (45, 37, 178, 78), [(117, 41, 176, 76)])
    assert fill == [250, 245, 80]
    assert outline == [20, 16, 25]


def test_reading_does_not_accept_a_localization_credit(tmp_path):
    screenshot = tmp_path / "frame.png"
    row = {"issues": []}
    previous = {}

    def request(*_):
        return {"status": "ok", "original": "CR Localization", "translation": "Localización de CR",
                "box": [280, 430, 720, 720], "watermarks": [], "note": ""}

    core._process_sign(row, previous, screenshot, "", "Japanese",
                       {"Original text", "Translation"}, {}, 8, request, "")
    assert not row["original"] and not row["translation"]
    assert not previous
    assert any("watermark" in issue for issue in row["issues"])
