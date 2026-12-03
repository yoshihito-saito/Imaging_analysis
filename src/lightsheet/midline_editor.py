"""Mark the two ends of a midline on one or more coronal specimen sections."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np

from .midline import midline_record, midline_x, save_midline, validate_midline


class MidlineEditor:
    def __init__(self, viewer, parent, after, initial=None, on_fit=None):
        self.view = viewer
        self.after = after
        self.on_fit = on_fit
        self.active = False
        self.lines = []
        self.pending = None
        self.frame = ttk.Frame(parent, padding=(8, 3))
        self.note = tk.StringVar(value="Click two midline points at different depths in XZ.")
        ttk.Label(self.frame, textvariable=self.note).pack(side="top", anchor="w")
        ttk.Label(self.frame, text="Marked Y (mm)").pack(side="left")
        self.sections = ttk.Combobox(self.frame, state="readonly", width=9)
        self.sections.pack(side="left", padx=3)
        self.sections.bind("<<ComboboxSelected>>", self.jump)
        for text, action in [("Remove section", self.remove), ("Load…", self.load),
                             ("Save as…", self.save), ("Done", self.toggle)]:
            ttk.Button(self.frame, text=text, command=action).pack(side="left", padx=2)
        if on_fit:
            ttk.Button(self.frame, text="Save and fit right side…",
                       command=lambda: self.save(start_fit=True)).pack(side="left", padx=6)
        if initial is not None:
            self.set_record(initial)

    def set_record(self, record):
        self.lines = validate_midline(record, self.view.volume).tolist()
        self.pending = None
        self.refresh_list()

    def refresh_list(self):
        self.sections.configure(values=[f"{row[0]:.4f}" for row in self.lines])
        self.sections.set("")

    def current_y(self):
        view = self.view
        return (view.bounds[1, 0] + (view.xyz[1] + .5) * view.pitches[0][1]) / 1000

    def on_section(self, y):
        return abs(y-self.current_y()) <= self.view.pitches[0][1] / 2000 + 1e-8

    def toggle(self):
        self.active = not self.active
        self.pending = None
        if self.active:
            self.frame.pack(after=self.after, fill="x")
            self.view.orientation.set("XZ")
            self.view._show_orientation()
        else:
            self.frame.pack_forget()
            self.view._render()

    def click(self, x, z):
        y = self.current_y()
        if self.pending is None or not self.on_section(self.pending[0]):
            self.pending = (y, x, z)
            self.note.set("Click a second midline point at a different depth.")
        elif abs(z-self.pending[2]) < self.view.pitches[0][2]/1000:
            self.note.set("Place the second point at least one native voxel above or below the first.")
        else:
            _, x1, z1 = self.pending
            self.lines = sorted([r for r in self.lines if not self.on_section(r[0])] + [[y, x1, z1, x, z]])
            self.pending = None
            self.refresh_list()
            self.note.set("Right of the pink line is included. Move the slice slider to mark another section.")
        self.view._render()

    def draw(self, line, mark):
        if self.active and self.lines:
            z = self.view.bounds[2] / 1000
            line.set_data(1000 * midline_x(self.lines, self.current_y(), z), 1000*z)
        else:
            line.set_data([], [])
        if self.pending and self.on_section(self.pending[0]):
            mark.set_data([1000*self.pending[1]], [1000*self.pending[2]])
        else:
            mark.set_data([], [])

    def jump(self, event=None):
        i = self.sections.current()
        if i >= 0:
            view = self.view
            index = (self.lines[i][0]*1000-view.bounds[1, 0]) / view.pitches[0][1]
            view.xyz[1] = np.clip(int(np.floor(index)), 0, view.native_size[1]-1)
            self.pending = None
            view._render()

    def remove(self):
        self.lines = [r for r in self.lines if not self.on_section(r[0])]
        self.pending = None
        self.refresh_list()
        self.view._render()

    def load(self):
        path = filedialog.askopenfilename(parent=self.frame, filetypes=[("Specimen midline", "*.json")])
        if path:
            try:
                self.set_record(json.loads(Path(path).read_text(encoding="utf-8-sig")))
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                self.note.set(str(exc))
                return
            self.note.set(f"Loaded {len(self.lines)} marked sections.")
            self.view._render()

    def save(self, start_fit=False):
        if self.pending is not None or not self.lines:
            self.note.set("Complete the two-point line before saving.")
            return
        path = filedialog.asksaveasfilename(parent=self.frame, defaultextension=".json",
                                            initialfile=self.view.volume.path.stem+"-midline.json",
                                            filetypes=[("Specimen midline", "*.json")])
        if path:
            try:
                save_midline(path, midline_record(self.view.volume, self.lines), self.view.volume)
            except (OSError, ValueError) as exc:
                self.note.set(str(exc))
                return
            self.note.set(f"Saved {len(self.lines)} sections to {Path(path).name}.")
            if start_fit:
                self.on_fit(Path(path))
