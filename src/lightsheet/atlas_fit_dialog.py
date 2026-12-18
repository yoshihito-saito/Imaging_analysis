"""Start a specimen-specific Waxholm registration from the slice viewer."""

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .atlas_overlay import AtlasOverlay
from .viewer_theme import dark_window


PROJECT = Path(__file__).resolve().parents[2]
WHS_FILES = ("WHS_SD_rat_T2star_v1.01.nii.gz", "WHS_SD_rat_atlas_v4.nii.gz", "WHS_SD_rat_atlas_v4.label")


class AtlasFitControl:
    def __init__(self, view, parent):
        self.view = view
        self.dialog = None
        self.process = None
        self.right_settings = None
        self.button = ttk.Button(parent, text="Fit atlas…", command=self.open)
        self.button.pack(side="left", padx=5)
        if not view.volume.calibrated:
            self.button.state(["disabled"])
        self.export_button = ttk.Button(view.atlas_tools, text="Export 50 µm…", command=self.export_montage)
        self.update_export()

    def update_export(self):
        if self.view.atlas is not None and self.view.atlas.is_waxholm_rpi and len(self.view.channels) == 2:
            self.export_button.pack(side="left", padx=3)
        else:
            self.export_button.pack_forget()

    def export_montage(self):
        view = self.view
        view._stop_playback()
        manifest = view.atlas.manifest
        parent = filedialog.askdirectory(parent=self.button.winfo_toplevel(), initialdir=manifest.parent,
                                         title="Choose a folder for coronal and sagittal montages")
        if not parent:
            return
        stage = view.stage.get()
        if stage == "Off":
            stage = "bspline" if "bspline" in view.atlas.labels else "affine"
        output = Path(parent) / f"coronal-50um-{stage}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        log = output.with_suffix(".log")
        python = PROJECT / "outputs/registration-env/Scripts/python.exe"
        command = [str(python if python.is_file() else sys.executable), str(PROJECT / "scripts/export_lightsheet_montage.py"),
                   str(manifest), str(output), "--ims", str(view.volume.path.absolute()), "--stage", stage]
        try:
            with log.open("x", encoding="utf-8") as stream:
                job = subprocess.Popen(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            messagebox.showerror("Coronal montage", str(error), parent=self.button.winfo_toplevel())
            return
        self.export_button.configure(text="Exporting…", state="disabled")

        def complete():
            status = job.poll()
            if status is None:
                self.export_button.after(800, complete)
                return
            self.export_button.configure(text="Export 50 µm…", state="normal")
            if status:
                messagebox.showerror("Coronal montage", f"Export failed. See {log}", parent=self.button.winfo_toplevel())
            else:
                messagebox.showinfo("Section montages", f"Coronal and sagittal montages saved in:\n{output}",
                                    parent=self.button.winfo_toplevel())
        self.export_button.after(800, complete)

    def open(self):
        self.view._stop_playback()
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.lift()
            return
        view = self.view
        win = self.dialog = tk.Toplevel(self.button)
        win.title("Fit atlas · Waxholm Space")
        win.transient(self.button.winfo_toplevel())
        dark_window(win)
        body = ttk.Frame(win, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text=view.volume.path.name).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))

        def choice(row, label, values, index):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
            box = ttk.Combobox(body, values=values, state="readonly", width=32)
            box.current(index)
            box.grid(row=row, column=1, columnspan=2, sticky="ew")
            return box

        channel = next((c for c in view.channels if "640 nm" in view.channel_names[c]), view.channel)
        self.channel = choice(1, "Anatomical channel", list(view.channel_names.values()), view.channels.index(channel))
        self.domain = choice(2, "Fit region", ("Whole volume", "Screen right · manual midline"), 0)
        self.levels = sorted(view.pitches)
        best = min(self.levels, key=lambda n: np.max(np.abs(np.log(view.pitches[n] / 32))))
        grids = [f"Level {n} · " + " × ".join(f"{p:.3g}" for p in view.pitches[n]) + " µm" for n in self.levels]
        self.level = choice(3, "Registration grid", grids, self.levels.index(best))
        self.anterior = choice(4, "Olfactory bulbs at", ("Lower specimen Y", "Higher specimen Y"),
                               int(bool(view.atlas and view.atlas.anterior_at_high_y)))

        def directory(row, label, default):
            var = tk.StringVar(win, value=str(default))
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(body, textvariable=var, width=50).grid(row=row, column=1, sticky="ew")
            def browse():
                path = filedialog.askdirectory(parent=win, title=label)
                if path:
                    var.set(path)
            ttk.Button(body, text="Browse…", command=browse).grid(row=row, column=2, padx=(4, 0))
            return var

        self.atlas_dir = directory(5, "Waxholm v4 folder", PROJECT / "outputs/atlases/WHS-native-v4")
        self.results_dir = directory(6, "Results folder", PROJECT / "outputs" / view.volume.path.stem / "atlas_fit")
        self.action = ttk.Button(body, text="Start fit", command=self._accept)
        self.action.grid(row=7, column=2, sticky="e", pady=(10, 0))
        self.domain.bind("<<ComboboxSelected>>", lambda _: self.action.configure(
            text="Mark midline…" if self.domain.current() == 1 else "Start fit"))

    def _accept(self):
        view = self.view
        atlas = Path(self.atlas_dir.get()).expanduser().resolve()
        results = Path(self.results_dir.get()).expanduser().resolve()
        channel = view.channels[self.channel.current()]
        level = self.levels[self.level.current()]
        right = self.domain.current() == 1
        anterior_high = self.anterior.current() == 1
        elastix = PROJECT / "outputs/elastix-5.3.1/elastix.exe"
        required = [*(atlas / name for name in WHS_FILES), elastix, elastix.with_name("transformix.exe")]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            messagebox.showerror("Fit atlas", "Missing registration files:\n" + "\n".join(missing), parent=self.dialog)
            return
        self.dialog.destroy()
        self.dialog = None
        settings = (atlas, results, channel, level, elastix, anterior_high)
        if view.midline.active:
            view.midline.toggle()
        self.right_settings = settings if right else None
        if right:
            view.layout.set(view.channel_names[channel])
            view.midline.toggle()
        else:
            self._start(settings)

    def start_right(self, midline):
        if self.right_settings is not None:
            self.view.midline.toggle()
            self._start(self.right_settings, midline)

    def _start(self, settings, midline=None):
        if self.process is not None:
            return
        atlas, results, channel, level, elastix, anterior_high = settings
        tag = "screen-right" if midline else "whole"
        output = results / f"WHS-v4-{tag}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        self.log = output.with_suffix(".log")
        self.manifest = output / "registration.json"
        python = PROJECT / "outputs/registration-env/Scripts/python.exe"
        command = [str(python if python.is_file() else sys.executable),
                   str(PROJECT / "scripts/register_lightsheet.py"), str(self.view.volume.path.absolute()),
                   str(output), "--waxholm", str(atlas), "--elastix", str(elastix),
                   "--channel", str(channel), "--level", str(level)]
        if anterior_high:
            command.append("--anterior-at-high-y")
        if midline:
            command.extend(["--screen-right", str(midline)])
        try:
            results.mkdir(parents=True, exist_ok=True)
            with self.log.open("x", encoding="utf-8") as stream:
                self.process = subprocess.Popen(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            messagebox.showerror("Fit atlas", str(error), parent=self.button.winfo_toplevel())
            return
        self.button.configure(text="Fitting atlas…", state="disabled")
        self.button.after(500, self._check)

    def _check(self):
        code = self.process.poll()
        if code is None:
            self.button.after(500, self._check)
            return
        self.process = None
        self.button.configure(text="Fit atlas…", state="normal")
        try:
            if code:
                raise ValueError(f"Registration exited with code {code}.")
            atlas = AtlasOverlay(self.manifest, self.view.volume)
            self.view.show_fitted_atlas(atlas)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror("Fit atlas", f"{error}\n\nLog: {self.log}", parent=self.button.winfo_toplevel())
