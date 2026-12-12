import json
import sys
from pathlib import Path
from types import SimpleNamespace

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

    def request(_, screenshot, language, original, tasks, hint, glossary, **kwargs):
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
    assert r"{\i1}{\an2\pos(50,18)\1c&H50F5FA&\3c&H191014&}出口\NSalida" in output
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


def test_shared_timestamps_use_one_frame_and_match_each_insert(monkeypatch, tmp_path):
    source = tmp_path / "input.ass"
    source.write_text(
        "[Script Info]\nPlayResX: 200\nPlayResY: 100\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "".join(f"Dialogue: 0,0:00:01.00,0:00:02.00,Cart_A,CARTEL,0,0,0,,Hint {i}\n"
                  for i in range(5)),
        encoding="utf-8",
    )
    video = tmp_path / "video.mkv"
    video.touch()
    captures = []
    requests = []
    colors = []
    originals = ["入口", "出口", "東京", "京都", "大阪"]
    translations = ["Entrada", "Salida", "Tokio", "Kioto", "Osaka"]

    def capture(_, midpoint, destination, ffmpeg):
        captures.append(midpoint)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        destination.write_bytes(cv2.imencode(".png", frame)[1].tobytes())

    def request(**kwargs):
        content = kwargs["input"][0]["content"]
        assert [item["type"] for item in content] == ["input_text", "input_image"]
        assert kwargs["text"]["format"]["name"] == "typesetter_signs"
        group = json.loads(content[0]["text"])["signs"]
        requests.append(group)
        assert [item["ass_hint"] for item in group] == [f"Hint {i}" for i in range(5)]
        if len(requests) == 1:
            assert all(set(item["tasks"]) == {"Original text", "Translation", "Locate", "Watermarks"}
                       for item in group)
        else:
            assert [item["tasks"] for item in group] == [[], [], ["Original text", "Translation"], [], []]
            assert group[2]["manual_box"] and group[2]["box"] == [450, 450, 550, 650]
        results = [
            {"line": item["line"], "status": "ok", "original": originals[i],
             "translation": translations[i], "box": [200 * i + 50, 400, 200 * i + 150, 600],
             "watermarks": [], "note": ""}
            for i, item in enumerate(group)
        ]
        return SimpleNamespace(output_text=json.dumps({"signs": results[::-1]}),
                               usage=SimpleNamespace(input_tokens=100, output_tokens=50))

    def sample_colors(image, box, exclusions):
        colors.append(box)
        return [255, 255, 255], [0, 0, 0]

    monkeypatch.setattr(core, "capture_frame", capture)
    monkeypatch.setattr(core, "sign_colors", sample_colors)
    client = SimpleNamespace(responses=SimpleNamespace(create=request))
    rows, output = core.run_typesetter(source, video, "Japanese", core.STEPS, client=client)

    assert captures == [1500] and len(requests) == 1
    assert len({row["screenshot"] for row in rows}) == 1
    assert len(set(colors)) == 5
    assert [row["position"] for row in rows] == [(20 + 40 * i, 32) for i in range(5)]
    assert all(not row["issues"] for row in rows)
    assert [line.split("}")[-1] for line in output.read_text(encoding="utf-8").splitlines()[-5:]] == [
        original + r"\N" + translation for original, translation in zip(originals, translations)
    ]

    core.run_typesetter(source, video, "Japanese", core.STEPS, client=client)
    assert captures == [1500] and len(requests) == 1

    before = output.read_text(encoding="utf-8").splitlines()
    before[-1] += " (edited)"
    output.write_text("\n".join(before) + "\n", encoding="utf-8")
    core.save_review_region(rows[2], [450, 450, 550, 650])
    updated, _ = core.run_typesetter(source, video, "Japanese", core.STEPS, client=client, selection=[rows[2]])
    assert captures == [1500] and len(requests) == 2
    assert updated[2]["position"] == (100, 37)
    after = output.read_text(encoding="utf-8").splitlines()
    assert after[:-3] == before[:-3] and after[-2:] == before[-2:]


def test_discovery_creates_separate_events_and_reprocess_preserves_other_lines(monkeypatch, tmp_path):
    source = tmp_path / "input.ass"
    source.write_text(
        "[Script Info]\nPlayResX: 200\nPlayResY: 100\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Cart_A,CARTEL,0,0,0,,Hint\n"
        "Dialogue: 0,0:00:03.00,0:00:04.00,Cart_A,CARTEL,0,0,0,,Other hint\n",
        encoding="utf-8",
    )
    video = tmp_path / "video.mkv"
    video.touch()
    captures = []
    requests = []

    def capture(_, midpoint, destination, ffmpeg):
        captures.append(midpoint)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        destination.write_bytes(cv2.imencode(".png", frame)[1].tobytes())

    def result(original, translation, box):
        return {"status": "ok", "original": original, "translation": translation, "box": box,
                "watermarks": [], "note": ""}

    def request(**kwargs):
        name = kwargs["text"]["format"]["name"]
        payload = json.loads(kwargs["input"][0]["content"][0]["text"])
        requests.append((name, payload))
        if name == "typesetter_discovery" and payload["ass_hint"] == "Hint":
            data = result("入口", "Entrada", [100, 300, 300, 500])
            data["additional_signs"] = [
                result("出口", "Salida", [600, 300, 800, 500]),
                result("入口", "Duplicate", [100, 300, 300, 500]),
            ]
        elif name == "typesetter_discovery":
            data = result("北门", "Puerta norte", [100, 400, 300, 600])
            data["additional_signs"] = []
        else:
            data = result("东门", "Puerta este", [100, 400, 300, 600])
        return SimpleNamespace(output_text=json.dumps(data))

    monkeypatch.setattr(core, "capture_frame", capture)
    client = SimpleNamespace(responses=SimpleNamespace(create=request))
    steps = {"Screenshots", "Original text", "Translation", "Position"}
    rows, output = core.run_typesetter(source, video, "Chinese", steps, client=client)
    assert captures == [1500, 3500] and len(requests) == 2
    assert [core._row_id(row) for row in rows] == [(6, 0), (6, 1), (7, 0)]
    initial = output.read_text(encoding="utf-8").splitlines()
    assert [line.split("}")[-1] for line in initial[-3:]] == [
        r"入口\NEntrada", r"出口\NSalida", r"北门\NPuerta norte",
    ]
    assert [row["position"] for row in rows] == [(40, 22), (140, 22), (40, 32)]

    rows, _ = core.run_typesetter(source, video, "Chinese", steps, client=client)
    assert len(requests) == 2
    assert output.read_text(encoding="utf-8").splitlines() == initial

    initial[-3] = initial[-3].replace("Entrada", "Edited in the output")
    output.write_text("\n".join(initial) + "\n", encoding="utf-8")
    rows = core.load_review(source)
    core.save_review_region(rows[1], [650, 310, 850, 510])
    updated, _ = core.run_typesetter(source, None, "Chinese", steps, client=client, selection=[rows[1]])
    assert captures == [1500, 3500] and len(requests) == 3
    assert requests[-1][0] == "typesetter_sign"
    assert json.dumps(updated[::2]) == json.dumps(rows[::2])
    assert updated[1]["translation"] == "Puerta este"
    result_lines = output.read_text(encoding="utf-8").splitlines()
    assert result_lines[:-2] == initial[:-2] and result_lines[-1] == initial[-1]
    assert r"\pos(150,23)" in result_lines[-2] and result_lines[-2].endswith(r"东门\NPuerta este")

    updated, _ = core.run_typesetter(source, None, "Chinese", steps, client=client, selection=[updated[2]])
    assert len(requests) == 4 and updated[2]["translation"] == "Puerta este"
    assert output.read_text(encoding="utf-8").splitlines()[:-1] == result_lines[:-1]


def test_manual_retry_sends_crop_for_reading_and_full_frame_for_watermarks(tmp_path):
    screenshot = tmp_path / "frame.png"
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    screenshot.write_bytes(cv2.imencode(".png", frame)[1].tobytes())
    row = {"line": 6, "issues": []}
    previous = {"box": [500, 300, 900, 600], "manual_box": True}

    def request(crop, language, original, tasks, hint, glossary, *, watermark_frame):
        assert watermark_frame == screenshot
        assert cv2.imread(str(crop)).shape[:2] == (30, 80)
        assert tasks == {"Original text", "Translation", "Watermarks"}
        return {"status": "ok", "original": "出口", "translation": "Salida", "box": None,
                "watermarks": [], "note": ""}

    core._process_sign(row, previous, screenshot, "", "Chinese", {"Original text", "Translation", "Position"},
                       {"X": 200, "Y": 100}, 8, request, "")
    assert row["translation"] == "Salida" and row["position"] == (140, 22)


def test_atomic_write_retries_windows_access_denied(monkeypatch, tmp_path):
    destination = tmp_path / "review.json"
    destination.write_bytes(b"old")
    replace = Path.replace
    attempts = []

    def replace_with_lock(path, target):
        attempts.append(path)
        if len(attempts) == 1:
            assert destination.read_bytes() == b"old"
            error = PermissionError("locked")
            error.winerror = 5
            raise error
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", replace_with_lock)
    monkeypatch.setattr(core.time, "sleep", lambda _: None)
    core._write(destination, b"new")

    assert len(attempts) == 2
    assert destination.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [destination]
