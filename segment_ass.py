"""Reflow Spanish ASS dialogue using the local Subtitle Edit preferences."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from takoworks.modules.transferer.transferer import parse_ass
from takoworks.shared.line_breaks import load_spanish_line_breaks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ass", type=Path, nargs="+", help="Spanish ASS file(s) to segment.")
    parser.add_argument("--subtitle-edit-dir", type=Path, help="Subtitle Edit settings folder.")
    args = parser.parse_args(argv)
    rules = load_spanish_line_breaks(args.subtitle_edit_dir)
    for path in args.ass:
        if path.suffix.lower() != ".ass":
            parser.error(f"Expected an ASS file: {path}")
        lines, events = parse_ass(str(path))
        for event in events:
            if event["prefix"] != "Dialogue" or event["text_idx"] != len(event["parts"]) - 1:
                continue
            text = event["parts"][event["text_idx"]]
            segmented = rules.segment(text)
            if segmented != text:
                line_index = event["line_index"]
                end = len(lines[line_index]) - len(event["line_ending"])
                lines[line_index] = lines[line_index][:end - len(text)] + segmented + event["line_ending"]
        output = path.with_name(path.stem + "_segmented.ass")
        try:
            with output.open("x", encoding="utf-8-sig") as handle:
                handle.writelines(lines)
        except FileExistsError:
            parser.error(f"Output already exists: {output}")
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
