import re
import unicodedata


SPANISH_SUBTITLE_RULES = (
    "Usa ¿ en lugar de ¡¿ o ¿¡, y ? en lugar de ?! o !?. "
    "Conserva las exclamaciones y los puntos suspensivos dentro o al final de la línea. "
    "Elimina los puntos suspensivos al comienzo de cada línea y escribe sin tartamudeos "
    "(por ejemplo, «T-tú eres...» se escribe «Tú eres...»)."
)

ASS_BREAK = re.compile(r"(\\[Nn]|\r\n|\r|\n|\{[^}]*\})")
ELLIPSIS = re.compile(r"(?:[.．]{3,}|[…‥⋯]+)")
QUESTION_MARKS = re.compile(r"[¡¿]+|[!?]+")
STUTTER = re.compile(r"(?<![\w-])(?P<repeat>(?:[^\W\d_]{1,3}[-‐]){1,})"
                     r"(?P<word>[^\W\d_]+)(?![\w-])")
DRAWING = re.compile(r"\{[^}]*\\p[1-9]\d*\b")


def _remove_stutter(match):
    repeated = re.split("[-‐]", match["repeat"])[:-1]
    word = match["word"]

    def unaccent(text):
        return "".join(ch for ch in unicodedata.normalize("NFD", text.casefold())
                       if not unicodedata.combining(ch))

    prefix = unaccent(repeated[0])
    if not unaccent(word).startswith(prefix) or any(unaccent(part) != prefix for part in repeated):
        return match[0]
    return word[0].upper() + word[1:] if repeated[0][0].isupper() else word


def normalize_subtitle_text(text, *, spanish=True):
    """Apply dialogue rules while retaining ASS overrides, comments and line breaks."""
    if DRAWING.search(text):
        return text
    parts = ASS_BREAK.split(text)
    at_start = True
    for i, part in enumerate(parts):
        if i % 2:
            if not part.startswith("{"):
                at_start = True
            continue
        if at_start:
            prefix = re.match(r"[\s\-–—«“\"「『¿¡]*", part)
            end = prefix.end()
            rest = re.sub(rf"^(?:{ELLIPSIS.pattern}[ \t]*)+", "", part[end:])
            part = part[:end] + rest
            at_start = not rest
        if spanish:
            part = QUESTION_MARKS.sub(
                lambda m: "¿" if set(m[0]) == {"¿", "¡"} else
                "?" if set(m[0]) == {"?", "!"} else m[0],
                part,
            )
            part = STUTTER.sub(_remove_stutter, part)
        parts[i] = part
    return "".join(parts)
