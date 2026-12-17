"""Offline editing and ASS export for the generated subtitle HTML."""

import html
import json
import re
from pathlib import Path

from ..transferer.transferer import parse_ass


EDITOR_HEAD = """<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Segoe UI,Arial,sans-serif}
table{width:100%;border-collapse:collapse;table-layout:fixed}
th,td{border:1px solid #ccc;padding:6px;vertical-align:top;overflow-wrap:anywhere}
button,summary{min-height:44px;cursor:pointer}
summary{line-height:44px}
textarea{box-sizing:border-box;width:100%;min-height:5em;font:16px/1.4 sans-serif}
@media(max-width:700px){
  table,tbody,tr,td{display:block;width:auto}
  thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  tr{margin:0 0 1em;border:1px solid #bbb}
  td{border:0;border-bottom:1px solid #ddd}
  td::before{content:attr(data-label);display:block;font-weight:bold}
}
</style>"""


def edit_control(file_index, line_index, text, *, label):
    value = html.escape(re.sub(r"\\[Nn]", "\n", text))
    return (f"<details><summary>{label}</summary><textarea rows='3' "
            f"aria-label='Translation for subtitle {line_index + 1}' "
            f"data-file='{file_index}' data-line='{line_index}'>\n{value}</textarea></details>")


def ass_export(path):
    lines, events = parse_ass(str(path))
    dialogue = []
    for event in events:
        if event["prefix"] != "Dialogue" or event["text_idx"] is None:
            continue
        prefix = f"{event['leading']}{event['prefix']}: " + ",".join(event["parts"][:event["text_idx"]]) + ","
        dialogue.append([event["line_index"], prefix, event["line_ending"]])
    return {"name": Path(path).stem + "_edited.ass", "lines": lines, "dialogue": dialogue}


def editor_script(exports):
    data = json.dumps(exports, ensure_ascii=True).replace("<", r"\u003c")
    return "<script type='application/json' id='ass-export'>" + data + r"""</script>
<script>
const exports = JSON.parse(document.getElementById("ass-export").textContent);
document.querySelectorAll("button[data-download]").forEach(button => {
  button.addEventListener("click", () => {
    const key = button.dataset.download;
    const ass = exports[key];
    const lines = ass.lines.slice();
    document.querySelectorAll('textarea[data-file="' + key + '"]').forEach(field => {
      if (field.value === field.defaultValue) return;
      const [index, prefix, ending] = ass.dialogue[Number(field.dataset.line)];
      const text = field.value.replace(/\r\n?|\n/g, "\\N");
      lines[index] = prefix + text + ending;
    });
    const url = URL.createObjectURL(new Blob(["\uFEFF", ...lines], {type: "text/plain;charset=utf-8"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = ass.name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  });
});
</script>"""
