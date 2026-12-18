"""Interactive 3D tab for the LifeCanvas viewer."""

import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from .volume_display import camera_axes, render_volume


class VolumePanel:
    def __init__(self, parent, preview, *, threshold="0"):
        self.preview = preview
        self.window = parent
        self.source = None
        self.texture = None
        self.job = None
        self.drag = None
        self.fast = False
        self.yaw, self.elevation, self.zoom = -25, -30, 1.25
        bar = ttk.Frame(self.window, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Drag to rotate   ·   Wheel to zoom").pack(side="left")
        ttk.Button(bar, text="Reset view", command=self.reset).pack(side="right")
        self.info = tk.StringVar(self.window)
        ttk.Label(self.window, textvariable=self.info, padding=(6, 2)).pack(anchor="w")
        self.canvas = tk.Canvas(self.window, width=600, height=480, background="black",
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._rotate)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Configure>", lambda event: self.request())
        controls = ttk.Frame(self.window, padding=6)
        controls.pack(fill="x")
        self.low, self.high = tk.StringVar(parent), tk.StringVar(parent)
        self.threshold = tk.StringVar(parent, value=threshold)
        self.applied_threshold = threshold
        for name, var in (("3D threshold", self.threshold), ("Black", self.low), ("White", self.high)):
            ttk.Label(controls, text=name).pack(side="left")
            entry = ttk.Entry(controls, textvariable=var, width=7)
            entry.pack(side="left", padx=3)
            entry.bind("<Return>", self._apply_range)
        ttk.Button(controls, text="Apply", command=self._apply_range, width=6).pack(side="left")
        ttk.Button(controls, text="Auto", command=self._auto_range, width=6).pack(side="left", padx=5)
        ttk.Label(controls, text="Opacity").pack(side="left")
        self.opacity = tk.DoubleVar(self.window, value=12)
        self.opacity_scale = ttk.Scale(controls, from_=2, to=40, variable=self.opacity,
                                      command=lambda value: self.request(fast=True))
        self.opacity_scale.pack(side="left", fill="x", expand=True, padx=6)
        self.opacity_scale.bind("<ButtonRelease-1>", lambda event: self.request())

    def set_channel(self, channel, label, radius):
        if self.source == (channel, radius):
            self.request()
            return
        self.info.set("Loading volume preview…")
        self.window.update_idletasks()
        self.label = label
        self.channel_number = list(self.preview.volume.labels).index(channel) + 1
        try:
            self.texture = self.preview.texture(channel, radius, threshold=self.applied_threshold,
                                                channel_number=self.channel_number)
        except (OSError, ValueError) as exc:
            self.source = None
            self.texture = None
            self.canvas.delete("all")
            self.info.set(str(exc))
            return
        self.source = channel, radius
        self._show_range()

    def _show_range(self):
        self.threshold.set(self.applied_threshold)
        self.low.set(f"{self.preview.texture_limits[0]:g}")
        self.high.set(f"{self.preview.texture_limits[1]:g}")
        _, radius = self.source
        pitch = self.preview.extent_zyx[::-1] / self.texture.shape[::-1]
        units = "µm" if self.preview.volume.calibrated else "native voxels"
        spacing = " × ".join(f"{p:.3g}" for p in pitch)
        correction = "Raw" if radius is None else f"Rolling ball {radius:g} {units}"
        cutoff = self.preview.texture_cutoff
        threshold_info = "Threshold off" if cutoff == 0 else f"Threshold ≥ {cutoff:.4g}"
        if self.applied_threshold == "auto":
            threshold_info += " (95th percentile)"
        self.info.set(f"{self.label}   ·   Level {self.preview.level}   ·   {spacing} {units}   ·   {correction}   ·   {threshold_info}")
        self.request()

    def _apply_range(self, event=None):
        if self.source is None:
            return
        try:
            limits = float(self.low.get()), float(self.high.get())
        except ValueError:
            self.info.set("Enter finite black and white levels with black below white.")
            return
        threshold = self.threshold.get().strip().lower()
        try:
            self.texture = self.preview.texture(*self.source, limits=limits, threshold=threshold)
        except ValueError as exc:
            self.info.set(str(exc))
            return
        self.applied_threshold = threshold
        self._show_range()

    def _auto_range(self):
        if self.source is not None:
            self.texture = self.preview.texture(*self.source, threshold=self.applied_threshold,
                                                channel_number=self.channel_number)
            self._show_range()

    def _press(self, event):
        self.drag = event.x, event.y

    def _rotate(self, event):
        if self.drag is None:
            return
        x, y = self.drag
        self.yaw = (self.yaw + 0.5 * (event.x - x)) % 360
        self.elevation = np.clip(self.elevation + 0.5 * (event.y - y), -90, 90)
        self.drag = event.x, event.y
        self.request(fast=True)

    def _release(self, event):
        self.drag = None
        self.request()

    def _wheel(self, event):
        self.zoom = np.clip(self.zoom * 1.2 ** np.sign(event.delta), 0.4, 8)
        self.request()

    def reset(self):
        self.yaw, self.elevation, self.zoom = -25, -30, 1.25
        self.request()

    def request(self, fast=False):
        self.fast = fast
        if self.texture is not None and self.job is None:
            self.job = self.window.after(15, self._draw)

    def _draw(self):
        self.job = None
        if self.texture is None:
            return
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        ratio = min(1, (144 if self.fast else 360) / max(w, h))
        shape = max(1, round(h * ratio)), max(1, round(w * ratio))
        pixels = render_volume(self.texture, self.preview.extent_zyx, self.yaw, self.elevation,
                               self.zoom, self.opacity.get(), shape, self.fast)
        frame = Image.fromarray(pixels).resize((w, h), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(frame, master=self.window)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        right, down, _ = camera_axes(self.yaw, self.elevation)
        for i, color in enumerate(("#f88987", "#83d893", "#80b8ff")):
            x, y = 42 + 27 * right[i], h - 42 + 27 * down[i]
            self.canvas.create_line(42, h - 42, x, y, fill=color, arrow="last")
            self.canvas.create_text(x + 5, y - 5, text="XYZ"[i], fill=color)
