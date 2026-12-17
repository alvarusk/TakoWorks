"""Local Spanish line breaking for ASS translation exports."""

import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from .subtitle_text import ASS_BREAK, DRAWING, ELLIPSIS


_TAG = re.compile(r"\{[^}]*\}")
_SPACE_OR_TAG = re.compile(r"\{[^}]*\}|[ \t]+")
_SPEAKER = re.compile(r"^(?:[-–—]\s*|[A-ZÁÉÍÓÚÑ][\w .'-]{0,24}:\s+)")
_NO_BREAK = frozenset(
    "a al ante bajo con contra de del desde durante e el en entre era es esta este ha han "
    "hasta la las le les lo los me mi mis muy ni no nos o os para por que se según si sin "
    "sobre su sus te tu tus u un una unas unos y ya sr. sra. srta. dr. dra.".split()
)


@dataclass(frozen=True)
class SpanishLineBreaks:
    single_line_chars: int = 40
    no_break_after: frozenset[str] = _NO_BREAK
    sentence_break: bool = True
    comma_break: bool = True
    dash_break: bool = True
    pixel_balance: bool = False
    bottom_bias: float = 0.05

    @cached_property
    def _measure(self):
        if self.pixel_balance:
            import fitz

            return fitz.Font("helv").text_length
        return len

    def segment(self, text: str) -> str:
        if DRAWING.search(text):
            return text
        # The ASS splitter keeps any literal \N inside braces intact.
        parts = ASS_BREAK.split(text)
        lines = []
        current = ""
        for i, part in enumerate(parts):
            if i % 2 and not part.startswith("{"):
                lines.append(current)
                current = ""
            else:
                current += part
        lines.append(current)
        visible = [_visible(line) for line in lines]
        if len(lines) > 1 and (any(not line for line in visible) or
                               any(_SPEAKER.match(line) for line in visible[1:]) or
                               any(re.search(r"\\(?:an|pos\(|move\()", line) for line in lines[1:])):
            return text

        joined = text if len(lines) == 1 else " ".join(line.strip(" \t") for line in lines)
        if len(_visible(joined)) <= self.single_line_chars:
            return joined

        candidates = []
        for match in _SPACE_OR_TAG.finditer(joined):
            if match[0].startswith("{"):
                continue
            left = _visible(joined[:match.start()])
            right = _visible(joined[match.end():])
            if not left.strip() or not right.strip() or not _can_break(left, right, self.no_break_after):
                continue
            before, after = self._measure(left), self._measure(right)
            total = before + after
            balance = abs(before / total - (1 - self.bottom_bias) / 2)
            ending = left.rstrip('»”"\')]}')
            bonus = 0.0
            if self.dash_break and _SPEAKER.match(right):
                bonus = 0.20
            elif self.sentence_break and ending.endswith((".", "!", "?", "…", "‥", "⋯", ";", ":")):
                bonus = 0.15
            elif self.comma_break and ending.endswith(","):
                bonus = 0.09
            candidates.append((min(before, after) / total < 0.22, balance - bonus, match.start(), match.end()))

        if not candidates:
            return text
        _, _, start, end = min(candidates)
        return joined[:start].rstrip(" \t") + r"\N" + joined[end:].lstrip(" \t")


def _visible(text):
    return _TAG.sub("", text).replace(r"\h", "\u00a0").strip(" \t")


def _can_break(left, right, blocked):
    if right.startswith((",", ".", ";", ":", "!", "?", "»", ")", "]", "\u00a0")) or ELLIPSIS.match(right):
        return False
    if left.endswith(("¿", "¡", "«", "“", "(", "[", "-", "–", "—", "\u00a0")):
        return False
    last_words = left.casefold().split()
    word = last_words[-1].lstrip('¿¡«“"\'([')
    if word in blocked or word.rstrip(",.;:!?") in blocked:
        return False
    # XML entries can also be phrases.
    suffix = " " + " ".join(last_words)
    if any(suffix.endswith(" " + phrase) for phrase in blocked if " " in phrase):
        return False
    return not (left[-1].isdigit() and re.match(r"(?:\d|[%€$]|(?:kg|g|m|cm|km|l|ml|h|min|s)\b)", right, re.I))


def load_spanish_line_breaks(directory=None, *, log=print):
    """Read Subtitle Edit 5 JSON, Subtitle Edit 4 XML and the Spanish word list."""
    appdata = os.getenv("APPDATA")
    if directory is None and not appdata:
        return SpanishLineBreaks()
    folder = Path(directory) if directory is not None else Path(appdata) / "Subtitle Edit"
    if not folder.is_dir():
        if directory is not None:
            raise ValueError(f"Subtitle Edit folder does not exist: {folder}")
        return SpanishLineBreaks()

    general, tools = {}, {}
    settings_json = folder / "Settings.json"
    settings_xml = folder / "Settings.xml"
    try:
        if settings_json.is_file():
            settings = json.loads(settings_json.read_text(encoding="utf-8-sig"))
            general, tools = settings.get("General", {}), settings.get("Tools", {})
        elif settings_xml.is_file():
            settings = ET.parse(settings_xml)
            general = {item.tag: item.text for item in settings.findall("General/*")}
            tools = {item.tag: item.text for item in settings.findall("Tools/*")}
        threshold = max(1, int(general.get("SubtitleLineMaximumLength", 40)))
        bottom_percent = max(0, min(25, int(tools.get("AutoBreakPreferBottomPercent", 5))))
    except (OSError, ValueError, TypeError, AttributeError, ET.ParseError) as exc:
        log(f"[Line breaks] Could not read Subtitle Edit settings: {exc}")
        tools, threshold, bottom_percent = {}, 40, 5

    def enabled(key, default=True):
        return str(tools.get(key, default)).lower() == "true"

    blocked = _NO_BREAK
    dictionary = folder / "Dictionaries" / "es_NoBreakAfterList.xml"
    if enabled("UseNoLineBreakAfter") and dictionary.is_file():
        try:
            entries = {" ".join(item.text.casefold().split()) for item in ET.parse(dictionary).findall("Item") if item.text}
            blocked = blocked.union(entries - {""})
            log(f"[Line breaks] Loaded Spanish rules from {dictionary}.")
        except (OSError, ET.ParseError) as exc:
            log(f"[Line breaks] Could not read the Spanish word list: {exc}")
    return SpanishLineBreaks(
        single_line_chars=threshold,
        no_break_after=blocked,
        sentence_break=enabled("AutoBreakLineEndingEarly"),
        comma_break=enabled("AutoBreakCommaBreakEarly"),
        dash_break=enabled("AutoBreakDashEarly"),
        pixel_balance=enabled("AutoBreakUsePixelWidth", False),
        bottom_bias=bottom_percent / 100 if enabled("AutoBreakPreferBottomHeavy") else 0,
    )
