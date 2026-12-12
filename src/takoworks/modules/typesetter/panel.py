from __future__ import annotations

import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ...config import save_config
from ...shared.series_instructions import read_series_instructions
from .core import LANGUAGES, STEPS, load_review, run_typesetter, save_review_region


class TypesetterPanel(ttk.Frame):
    def __init__(self, parent, runner, cfg, launch_opts=None):
        super().__init__(parent, padding=12)
        self.runner, self.cfg = runner, cfg
        last = cfg.get("last", {})
        self.ass = tk.StringVar(value=(launch_opts or {}).get("ass") or last.get("typesetter_ass", ""))
        self.video = tk.StringVar(value=last.get("typesetter_video", ""))
        self.glossary = tk.StringVar(value=last.get("typesetter_glossary", ""))
        self.language = tk.StringVar(value=last.get("typesetter_language", "Japanese"))
        self.gap = tk.StringVar(value=str(last.get("typesetter_gap", 8)))
        self.steps = {step: tk.BooleanVar(value=True) for step in STEPS}
        self.rows = []
        self.columnconfigure(1, weight=1)
        self.rowconfigure(6, weight=1)
        self._file_row(0, "ASS file", self.ass, [("ASS subtitles", "*.ass")])
        self._file_row(1, "Video", self.video, [("Video files", "*.mkv *.mp4 *.avi *.mov *.webm")])
        self._file_row(2, "Terminology (optional)", self.glossary, [("Markdown", "*.md")])
        ttk.Label(self, text="Output is saved next to the source ASS.").grid(
            row=3, column=1, sticky="w", padx=6, pady=2,
        )

        options = ttk.Frame(self)
        options.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 2))
        ttk.Label(options, text="Language").pack(side="left")
        ttk.Combobox(options, values=tuple(LANGUAGES), textvariable=self.language,
                     state="readonly", width=11).pack(side="left", padx=(5, 16))
        ttk.Label(options, text="Vertical gap (video pixels)").pack(side="left")
        ttk.Spinbox(options, textvariable=self.gap, from_=0, to=1000, width=5).pack(side="left", padx=5)

        controls = ttk.Frame(self)
        controls.grid(row=5, column=0, columnspan=3, sticky="ew", pady=6)
        for step, variable in self.steps.items():
            ttk.Checkbutton(controls, text=step, variable=variable).pack(side="left", padx=(0, 8))
        self.cancel_button = ttk.Button(controls, text="Cancel", command=runner.cancel, state="disabled")
        self.cancel_button.pack(side="right")
        self.run_button = ttk.Button(controls, text="Run", command=self._run)
        self.run_button.pack(side="right", padx=5)

        results = ttk.Frame(self)
        results.grid(row=6, column=0, columnspan=3, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=1)
        columns = ("Line", "Midpoint (s)", "Original", "Translation", "Color / position", "Status")
        self.table = ttk.Treeview(results, columns=columns, show="headings", selectmode="extended", height=7)
        for column, width in zip(columns, (48, 85, 145, 180, 145, 178)):
            self.table.heading(column, text=column)
            self.table.column(column, width=width, stretch=column not in columns[:2])
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(results, command=self.table.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.bind("<Double-1>", self._preview)
        self.table.bind("<<TreeviewSelect>>", self._update_selection)
        actions = ttk.Frame(self)
        actions.grid(row=7, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.load_button = ttk.Button(actions, text="Load review", command=self._load_review)
        self.load_button.pack(side="left")
        ttk.Button(actions, text="Preview selected screenshot", command=self._preview).pack(side="left", padx=6)
        self.reprocess_button = ttk.Button(actions, text="Reprocess selected", command=self._reprocess,
                                           state="disabled")
        self.reprocess_button.pack(side="left", padx=6)

    def _file_row(self, row, label, variable, filetypes):
        def browse():
            path = filedialog.askopenfilename(parent=self, filetypes=filetypes + [("All files", "*.*")])
            if path:
                variable.set(path)

        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(self, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=6)
        ttk.Button(self, text="Browse…", command=browse).grid(row=row, column=2)

    def _update_selection(self, _event=None):
        state = "normal" if self.table.selection() and not self.runner.is_busy() else "disabled"
        self.reprocess_button.configure(state=state)

    def _reprocess(self):
        selection = [self.rows[int(index)] for index in self.table.selection()]
        if selection:
            self._run(selection=selection)

    def _load_review(self):
        if self.runner.is_busy():
            return
        try:
            rows = load_review(self.ass.get().strip())
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Typesetter", str(exc), parent=self)
            return
        self._show_rows(rows)
        self._update_selection()

    def _run(self, *, selection=None):
        if self.runner.is_busy():
            messagebox.showwarning("Typesetter", "A task is already running.", parent=self)
            return
        ass, video, glossary = (item.get().strip() for item in (self.ass, self.video, self.glossary))
        language = self.language.get()
        steps = {step for step, selected in self.steps.items() if selected.get()}
        try:
            gap = int(self.gap.get())
            if not Path(ass).is_file() or Path(ass).suffix.lower() != ".ass":
                raise ValueError("Select an existing ASS file.")
            if not steps or gap < 0:
                raise ValueError("Select at least one step and enter a non-negative gap.")
            if "Screenshots" in steps and (selection is None or video) and not Path(video).is_file():
                raise ValueError("Select a video to extract screenshots.")
        except ValueError as exc:
            messagebox.showerror("Typesetter", str(exc), parent=self)
            return
        self.cfg.setdefault("last", {}).update(typesetter_ass=ass, typesetter_video=video,
                                               typesetter_glossary=glossary,
                                               typesetter_language=language, typesetter_gap=gap)
        save_config(self.cfg)
        name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        ffmpeg_dir = self.cfg.get("ffmpeg_dir")
        ffmpeg = str(Path(ffmpeg_dir) / name) if ffmpeg_dir else "ffmpeg"
        result = []

        def job(cancel_event, log):
            rows, destination = run_typesetter(
                ass, video, language, steps, glossary=read_series_instructions(glossary),
                gap=gap, ffmpeg=ffmpeg, cancel_event=cancel_event, log=log, selection=selection,
            )
            result.append(rows)
            if destination:
                log(f"[Typesetter] Output ASS: {destination}")

        def done(ok, error):
            self.run_button.configure(state="normal")
            self.load_button.configure(state="normal")
            self.cancel_button.configure(state="disabled")
            if ok and result:
                self._show_rows(result[0])
            self._update_selection()

        self.run_button.configure(state="disabled")
        self.load_button.configure(state="disabled")
        self.reprocess_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.runner.start("Typesetter", job, on_done=done)

    def _show_rows(self, rows):
        selected = {(self.rows[int(index)]["line"], self.rows[int(index)].get("insert", 0))
                    for index in self.table.selection()}
        self.rows = rows
        self.table.delete(*self.table.get_children())
        for index, row in enumerate(rows):
            midpoint = row.get("midpoint_ms")
            colors = ["#" + "".join(f"{channel:02X}" for channel in row[key])
                      for key in ("fill", "outline") if row.get(key)]
            if row.get("position"):
                colors.append(str(tuple(row["position"])))
            line = f"{row['line']}.{row['insert'] + 1}" if row.get("insert") else row["line"]
            self.table.insert("", "end", iid=str(index), values=(
                line, f"{midpoint / 1000:.3f}" if midpoint is not None else "",
                row.get("original") or "", row.get("translation") or "",
                " ".join(colors), " / ".join(row["issues"]) or "OK",
            ))
            if (row["line"], row.get("insert", 0)) in selected:
                self.table.selection_add(str(index))

    def _preview(self, event=None):
        from PIL import Image, ImageTk

        item = self.table.identify_row(event.y) if event else self.table.focus()
        if not item or (event is None and item not in self.table.selection()):
            item = next(iter(self.table.selection()), "") if event is None else ""
        if not item:
            return
        row = self.rows[int(item)]
        screenshot = row.get("screenshot")
        if not screenshot:
            return
        try:
            with Image.open(screenshot) as source:
                image = source.convert("RGB")
        except OSError as exc:
            messagebox.showerror("Typesetter", str(exc), parent=self)
            return
        width, height = image.size
        image.thumbnail((960, 540))
        preview = tk.Toplevel(self)
        preview.title(f"Typesetter — ASS line {row['line']}")
        picture = ImageTk.PhotoImage(image, master=preview)
        canvas = tk.Canvas(preview, width=image.width, height=image.height, highlightthickness=0)
        canvas.create_image(0, 0, image=picture, anchor="nw")
        canvas.image = picture
        canvas.pack()
        rectangle = canvas.create_rectangle(0, 0, 0, 0, outline="#ffcc33", width=2)
        if row.get("manual_region"):
            canvas.coords(rectangle, *(round(value * scale / 1000) for value, scale in
                                       zip(row["manual_region"], (image.width, image.height) * 2)))
        elif row.get("box"):
            canvas.coords(rectangle, *(round(value * scale) for value, scale in
                                       zip(row["box"], (image.width / width, image.height / height) * 2)))
        start = None

        def begin(event):
            nonlocal start
            start = (event.x, event.y)
            canvas.coords(rectangle, *start, *start)

        def resize(event):
            if start is not None:
                canvas.coords(rectangle, *start, event.x, event.y)

        def save(reprocess=False):
            if self.runner.is_busy():
                messagebox.showwarning("Typesetter", "Wait for the running task to finish.", parent=preview)
                return
            x1, y1, x2, y2 = canvas.coords(rectangle)
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 - x1 < 4 or y2 - y1 < 4:
                messagebox.showwarning("Typesetter", "Drag a rectangle around the sign first.", parent=preview)
                return
            region = [max(0, min(1000, round(value / scale * 1000)))
                      for value, scale in zip((x1, y1, x2, y2), (image.width, image.height) * 2)]
            try:
                save_review_region(row, region)
            except (OSError, ValueError, KeyError) as exc:
                messagebox.showerror("Typesetter", str(exc), parent=preview)
                return
            row["manual_region"] = region
            preview.destroy()
            if reprocess:
                self._run(selection=[row])
            else:
                messagebox.showinfo("Typesetter", "Region saved. Use Reprocess selected to apply it.", parent=self)

        if row.get("cache_key"):
            canvas.bind("<Button-1>", begin)
            canvas.bind("<B1-Motion>", resize)
            canvas.bind("<ButtonRelease-1>", resize)
            actions = ttk.Frame(preview)
            actions.pack(pady=5)
            ttk.Button(actions, text="Save sign region", command=save).pack(side="left", padx=4)
            ttk.Button(actions, text="Save and reprocess sign", command=lambda: save(True)).pack(side="left", padx=4)
        details = "\n".join(filter(None, (row.get("original"), row.get("translation"), *row["issues"])))
        ttk.Label(preview, text=details, wraplength=900, padding=8).pack()
