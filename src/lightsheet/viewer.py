"""Inspect a stitched LifeCanvas IMS volume at one shared XYZ position."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from .ims import ImsVolume
from .midline_editor import MidlineEditor
from .volume_display import VolumeDisplay


# Horizontal, vertical and slice-normal axes in XYZ order.
PLANES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}


class VolumeViewer:
    def __init__(self, root: tk.Tk, volume: ImsVolume, *, adaptive=True, filtered_3d=False, atlas=None,
                 midline=None, on_fit=None):
        self.volume = volume
        self.atlas = atlas
        self.preview = VolumeDisplay(volume)
        self.volume_panel = None
        self.background_radius = None
        self.initial_threshold = "auto" if filtered_3d else "0"
        self._rendered_radius = None
        self.adaptive = adaptive
        self.native_size = np.asarray(volume.native_xyz)
        self.xyz = self.native_size // 2
        self.bounds = volume.bounds if volume.calibrated else np.column_stack(
            (np.full(3, -0.5), self.native_size - 0.5))
        extent = self.bounds[:, 1] - self.bounds[:, 0]
        self.pitches = {n: extent / size for n, size in volume.level_sizes.items()}
        self.scale = None  # Physical units per canvas pixel. None fits each complete plane.
        self.at_actual_size = False
        self.level = volume.level
        self.channels = list(volume.labels)
        self.windows = {}
        self.channel = self.channels[0]
        self._resize_job = None
        mode = "Adaptive zoom" if adaptive else f"Fixed level {volume.level}"
        side = f" | {atlas.domain['side']} hemisphere" if atlas and atlas.domain else ""
        if atlas and atlas.reference:
            side += " | " + atlas.reference
        root.title(f"{volume.path.stem} | LifeCanvas slices and 3D | {mode}{side}")
        controls = ttk.Frame(root, padding=(8, 4))
        controls.pack(fill="x")
        ttk.Label(controls, text="Channel").pack(side="left")
        self.selector = ttk.Combobox(controls, values=list(volume.labels.values()), state="readonly",
                                     width=max(map(len, volume.labels.values())) + 1)
        self.selector.current(0)
        if atlas is not None:
            self.channel = atlas.channel
            self.selector.current(self.channels.index(self.channel))
        self.selector.pack(side="left", padx=4)
        self.selector.bind("<<ComboboxSelected>>", self._select)

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True)
        self.slices = ttk.Frame(self.tabs)
        self.three_d = ttk.Frame(self.tabs)
        self.tabs.add(self.slices, text="Slices")
        self.tabs.add(self.three_d, text="3D volume")
        display = ttk.Frame(self.slices, padding=(8, 2))
        display.pack(fill="x")
        ttk.Label(display, text="Orientation").pack(side="left")
        self.orientation = ttk.Combobox(display, values=(*PLANES, "All three"), state="readonly", width=9)
        self.orientation.set("XZ")
        self.orientation.pack(side="left", padx=(4, 12))
        self.orientation.bind("<<ComboboxSelected>>", self._show_orientation)
        if atlas is not None:
            ttk.Label(display, text="Atlas").pack(side="left")
            self.stage = ttk.Combobox(display, values=("Off", *atlas.labels), state="readonly", width=8)
            self.stage.set("affine")
            self.stage.pack(side="left", padx=4)
            self.stage.bind("<<ComboboxSelected>>", lambda event: self._render())
        for label, action in (("Fit", self._fit), ("−", lambda: self._zoom(0.5)),
                              ("+", lambda: self._zoom(2)), ("1:1", self._actual_pixels)):
            ttk.Button(display, text=label, command=action, width=4).pack(side="left", padx=1)
        self.low, self.high = tk.StringVar(root), tk.StringVar(root)
        for label, variable in (("Black", self.low), ("White", self.high)):
            ttk.Label(display, text=label).pack(side="left", padx=(8, 1))
            entry = ttk.Entry(display, textvariable=variable, width=7)
            entry.pack(side="left", padx=2)
            entry.bind("<Return>", self._apply_contrast)
        ttk.Button(display, text="Apply", command=self._apply_contrast, width=6).pack(side="left")
        ttk.Button(display, text="Auto", command=self._auto_contrast, width=6).pack(side="left", padx=3)
        self.midline = None
        if volume.calibrated:
            if midline is None and atlas and atlas.domain:
                midline = atlas.domain.get("specimen_midline")
            self.midline = MidlineEditor(self, self.slices, display, midline, on_fit)
            ttk.Button(display, text="Edit midline", command=self.midline.toggle).pack(side="left", padx=4)
        self.subtract_background = tk.BooleanVar(root)
        self.radius = tk.StringVar(root, value="500" if volume.calibrated else "50")
        ttk.Checkbutton(controls, text="Rolling ball", variable=self.subtract_background,
                        command=self._change_background).pack(side="left", padx=(10, 2))
        unit = "µm" if volume.calibrated else "voxels"
        ttk.Label(controls, text=f"Radius ({unit})").pack(side="left")
        radius_entry = ttk.Entry(controls, textvariable=self.radius, width=6)
        radius_entry.pack(side="left", padx=3)
        radius_entry.bind("<Return>", self._change_background)
        self.status = tk.StringVar(root)
        ttk.Label(self.slices, textvariable=self.status, padding=(8, 2)).pack(anchor="w")
        note = "Candidate atlas boundaries; anatomical left/right unverified" if atlas else "Anatomical orientation unknown"
        ttk.Label(self.slices, text=f"Click to center   ·   Wheel: slice   ·   Ctrl+wheel: zoom   ·   {note}",
                  padding=(8, 2)).pack(anchor="w")

        footer = ttk.Frame(self.slices, padding=(8, 5))
        footer.pack(side="bottom", fill="x")
        self.slice_text = tk.StringVar(root)
        self.slice_value = tk.DoubleVar(root)
        ttk.Label(footer, textvariable=self.slice_text, width=24).pack(side="left")
        self.slider = ttk.Scale(footer, orient="horizontal", variable=self.slice_value, takefocus=True)
        self.slider.pack(side="left", fill="x", expand=True)
        for event in ("<Button-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.slider.bind(event, self._slide)
        for key, step in (("Left", -1), ("Right", 1)):
            self.slider.bind(f"<{key}>", lambda event, delta=step: self._step_slider(delta))

        width = min(11, 0.85 * root.winfo_screenwidth() / 100)
        height = min(6.3, 0.70 * root.winfo_screenheight() / 100)
        figure = Figure(figsize=(width, height), dpi=100)
        figure.subplots_adjust(left=0.085, right=0.97, bottom=0.12, top=0.93, wspace=0.45)
        self.canvas = FigureCanvasTkAgg(figure, master=self.slices)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill="both", expand=True)
        self._show_orientation()
        self.canvas.mpl_connect("button_press_event", self._navigate)
        self.canvas.mpl_connect("scroll_event", self._navigate)
        self.canvas.mpl_connect("resize_event", self._resize)
        self.tabs.bind("<<NotebookTabChanged>>", self._refresh_tab)
        if filtered_3d:
            self.background_radius = 250 if volume.calibrated else 25
            self.preview.background(self.channel, self.background_radius)
            self.radius.set(str(self.background_radius))
            self.subtract_background.set(True)
            self.tabs.select(self.three_d)

    def _show_orientation(self, event=None):
        name = self.orientation.get()
        self.planes = tuple(PLANES.values()) if name == "All three" else (PLANES[name],)
        self.slider_axis = self.planes[0][2]
        figure = self.canvas.figure
        figure.clear()
        self.axes = list(figure.subplots(1, len(self.planes), squeeze=False)[0])
        self.images = []
        self.raw_planes = []
        self.crosshairs = []
        self.scale_bars = []
        self._requests = []
        self.overlay_images = {}
        self.midline_artists = {}
        unit = "µm" if self.volume.calibrated else "native voxels"
        for ax, (h, v, _) in zip(self.axes, self.planes):
            ax.set(xlabel=f"{'XYZ'[h]} ({unit})", ylabel=f"{'XYZ'[v]} ({unit})", title="XYZ"[h] + "XYZ"[v])
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=not self.volume.calibrated))
            ax.yaxis.set_major_locator(MaxNLocator(4, integer=not self.volume.calibrated))
            if (h, v) == (0, 2) and self.midline:
                self.midline_artists[ax] = (ax.plot([], [], color="#ff65af", lw=1.4, zorder=4)[0],
                                            ax.plot([], [], "o", color="#ff65af", zorder=5)[0])
            self.crosshairs.append((ax.axvline(color="#00cbd4", lw=0.7, alpha=0.8),
                                    ax.axhline(color="#00cbd4", lw=0.7, alpha=0.8)))
        if self.at_actual_size:
            self._actual_pixels()
        else:
            self._render()

    def _viewport(self, ax, h, v):
        bounds = self.bounds[[h, v]]
        box = ax.get_position(original=True).transformed(ax.figure.transFigure)
        pixels = np.maximum([box.width, box.height], 1)
        extent = bounds[:, 1] - bounds[:, 0]
        fit_scale = max(extent / pixels)
        if self.scale is None:
            return bounds, fit_scale
        span = pixels * self.scale
        center = bounds[:, 0] + (self.xyz[[h, v]] + 0.5) * self.pitches[0][[h, v]]
        start = np.where(span < extent,
                         np.clip(center - span / 2, bounds[:, 0], bounds[:, 1] - span),
                         bounds[:, 0] + (extent - span) / 2)
        return np.column_stack((start, start + span)), fit_scale

    def _display_level(self):
        if not self.adaptive:
            return self.volume.level
        if self.at_actual_size:
            return 0
        # Compare whole sample counts so rounding an odd pyramid dimension down
        # by half a voxel does not force a finer level at an exact 2× transition.
        extent = self.bounds[:, 1] - self.bounds[:, 0]
        required = np.ones(3, dtype=int)
        for h, v, _ in self.planes:
            axes = [h, v]
            # Fit uses half the native samples on each in-plane axis.
            pixels = self.native_size[axes] // 2
            if self.scale is not None:
                pixels = np.maximum(pixels, np.floor(extent[axes] / self.scale).astype(int))
            required[axes] = np.maximum(required[axes], pixels)
        # Use one level for linked panes so their crosshair values agree.
        return max((n for n, size in self.volume.level_sizes.items() if np.all(size >= required)), default=0)

    def _render(self):
        if self._resize_job is not None:
            self.widget.after_cancel(self._resize_job)
            self._resize_job = None
        views = [self._viewport(ax, h, v) for ax, (h, v, _) in zip(self.axes, self.planes)]
        level = self._display_level()
        pitch = self.pitches[level]
        size = self.volume.level_sizes[level]
        centers = self.bounds[:, 0] + (self.xyz + 0.5) * self.pitches[0]
        local = np.clip(np.floor((centers - self.bounds[:, 0]) / pitch).astype(int), 0, size - 1)
        frames = []
        requests = []
        for i, ((bounds, _), (h, v, n)) in enumerate(zip(views, self.planes)):
            # Round outwards to whole stored voxels, then clip away IMS block padding.
            edges = (bounds - self.bounds[[h, v], :1]) / pitch[[h, v], None]
            left, top = np.clip(np.floor(edges[:, 0]).astype(int), 0, size[[h, v]] - 1)
            right, bottom = np.clip(np.ceil(edges[:, 1]).astype(int), [left + 1, top + 1], size[[h, v]])
            key = (self.channel, level, n, local[n], left, right, top, bottom)
            data = None
            if i >= len(self._requests) or self._requests[i] != key:
                data = self.volume.plane(self.channel, n, local[n], level=level,
                                         region=(slice(top, bottom), slice(left, right)), cache_neighbors=True)
            elif self._rendered_radius != self.background_radius:
                data = self.raw_planes[i]
            image_extent = (self.bounds[h, 0] + left * pitch[h], self.bounds[h, 0] + right * pitch[h],
                            self.bounds[v, 0] + bottom * pitch[v], self.bounds[v, 0] + top * pitch[v])
            frames.append((data, image_extent, local[v] - top, local[h] - left))
            requests.append(key)

        for bar in self.scale_bars:
            bar.remove()
        self.scale_bars.clear()
        for i, (ax, (bounds, _), (data, extent, _, _)) in enumerate(zip(self.axes, views, frames)):
            if data is not None:
                if i >= len(self.raw_planes):
                    self.raw_planes.append(data)
                else:
                    self.raw_planes[i] = data
                if self.background_radius is not None:
                    n = self.planes[i][2]
                    left, _, top, _ = requests[i][-4:]
                    data = self.preview.correct_plane(data, self.channel, self.background_radius,
                                                      size, n, local[n], top, left)
            if i >= len(self.images):
                self.images.append(ax.imshow(data, cmap="gray", origin="upper", extent=extent,
                                             aspect="equal", interpolation="nearest"))
            elif data is not None:
                self.images[i].set_data(data)
                self.images[i].set_extent(extent)
            if self.atlas is not None:
                self._draw_overlay(i, ax)
            if ax in self.midline_artists:
                self.midline.draw(*self.midline_artists[ax])
            ax.set_xlim(*bounds[0])
            ax.set_ylim(*bounds[1, ::-1])
            h, v, _ = self.planes[i]
            vertical, horizontal = self.crosshairs[i]
            vertical.set_xdata([centers[h]] * 2)
            horizontal.set_ydata([centers[v]] * 2)
            if self.volume.calibrated:
                target = (bounds[0, 1] - bounds[0, 0]) / 4
                base = 10 ** math.floor(math.log10(target))
                length = max(n * base for n in (1, 2, 5) if n * base <= target)
                bar = AnchoredSizeBar(ax.transData, length, f"{length:g} µm", "lower right",
                                      color="white", frameon=True, size_vertical=0)
                bar.patch.set(facecolor="black", alpha=0.65)
                ax.add_artist(bar)
                self.scale_bars.append(bar)
        self._requests = requests
        self._rendered_radius = self.background_radius
        self.level = level
        row, col = frames[0][2:]
        value = self.raw_planes[0][row, col]
        xyz = ", ".join(str(n) for n in self.xyz)
        physical = ", ".join(f"{n:,.0f}" for n in centers)
        position = f" ({physical} µm)" if self.volume.calibrated else ""
        spacing = " × ".join(f"{n:.3g}" for n in pitch)
        calibration = f"{spacing} µm" if self.volume.calibrated else "spacing unknown"
        mode = "native" if level == 0 else "overview"
        self.position_text = f"Native XYZ ({xyz}){position}   ·   Level {level} ({mode}), {calibration}   ·   raw intensity {value}"
        if self.atlas is not None and self.stage.get() != "Off":
            self.position_text += "   ·   " + self.atlas.describe(self.stage.get(), self.atlas.position(self.xyz))
        if self.background_radius is not None:
            self.position_text += f"   ·   corrected {self.images[0].get_array()[row, col]:.1f}"
        self._sync_slider()
        if self._window_key in self.windows:
            self._set_contrast(*self.windows[self._window_key])
        else:
            self._auto_contrast()

    def _draw_overlay(self, i, ax):
        stage = self.stage.get()
        h, v, normal = self.planes[i]
        saved = self.overlay_images.get(i)
        if stage == "Off":
            if saved is not None:
                saved[1].set_visible(False)
            return
        index = self.atlas.position(self.xyz)[normal]
        key = (stage, index)
        if saved is None or saved[0] != key:
            data = self.atlas.edges(stage, normal, index)
            if saved is None:
                artist = ax.imshow(data, origin="upper", interpolation="nearest",
                                   extent=(*self.bounds[h], *self.bounds[v, ::-1]), zorder=1)
            else:
                artist = saved[1]
                artist.set_data(data)
            self.overlay_images[i] = (key, artist)
        self.overlay_images[i][1].set_visible(True)

    def _resize(self, event):
        if self._resize_job is not None:
            self.widget.after_cancel(self._resize_job)
        self._resize_job = self.widget.after(120, self._render)

    def _fit(self):
        self.at_actual_size = False
        self.scale = None
        self._render()

    def _actual_pixels(self):
        self.at_actual_size = True
        h, v, _ = self.planes[0]
        pitch = self.pitches[0 if self.adaptive else self.volume.level]
        self.scale = min(pitch[h], pitch[v])
        self._render()

    def _zoom(self, factor, pane=0):
        self.at_actual_size = False
        h, v, _ = self.planes[pane]
        _, fit = self._viewport(self.axes[pane], h, v)
        scale = (self.scale or fit) / factor
        self.scale = None if factor < 1 and scale >= fit else max(scale, min(self.pitches[0][[h, v]]) / 16)
        self._render()

    def _navigate(self, event):
        if event.inaxes not in self.axes:
            return
        pane = self.axes.index(event.inaxes)
        h, v, n = self.planes[pane]
        self.slider_axis = n
        native_pitch = self.pitches[0]
        if event.name == "scroll_event":
            if event.key in ("control", "ctrl") or {"control", "ctrl"}.intersection(getattr(event, "modifiers", ())):
                self._zoom(2 if event.step > 0 else 0.5, pane)
                return
            # Move by one displayed slice while keeping the crosshair in native coordinates.
            ratio = native_pitch[n] / self.pitches[self.level][n]
            current = math.floor((self.xyz[n] + 0.5) * ratio)
            target = int(np.clip(current + np.sign(event.step), 0, self.volume.level_sizes[self.level][n] - 1))
            if target == current:
                return
            self.xyz[n] = min(math.floor((target + 0.5) / ratio), self.native_size[n] - 1)
        elif event.button == 1:
            if self.midline and self.midline.active and (h, v) == (0, 2):
                if (self.bounds[h, 0] <= event.xdata <= self.bounds[h, 1] and
                        self.bounds[v, 0] <= event.ydata <= self.bounds[v, 1]):
                    self.midline.click(event.xdata / 1000, event.ydata / 1000)
                return
            for axis, value in ((h, event.xdata), (v, event.ydata)):
                index = math.floor((value - self.bounds[axis, 0]) / native_pitch[axis])
                self.xyz[axis] = np.clip(index, 0, self.native_size[axis] - 1)
        else:
            return
        self._render()

    def _select(self, event):
        self.channel = self.channels[self.selector.current()]
        self._refresh_tab()

    def _sync_slider(self):
        n = self.slider_axis
        self.slider.configure(to=int(self.native_size[n] - 1))
        self.slice_value.set(int(self.xyz[n]))
        self._slider_label(int(self.xyz[n]))

    def _slider_label(self, index):
        n = self.slider_axis
        self.slice_text.set(f"{'XYZ'[n]} slice   {index} / {self.native_size[n] - 1}")

    def _slide(self, event):
        index = round(self.slider.get(event.x, event.y))
        self.slice_value.set(index)
        self._slider_label(index)
        if event.type == tk.EventType.ButtonRelease:
            self.xyz[self.slider_axis] = index
            self._render()
        else:
            self.slider.focus_set()
        return "break"

    def _step_slider(self, step):
        n = self.slider_axis
        self.xyz[n] = np.clip(self.xyz[n] + step, 0, self.native_size[n] - 1)
        self._render()
        return "break"

    @property
    def _window_key(self):
        return self.channel, self.background_radius

    def _change_background(self, event=None):
        try:
            radius = float(self.radius.get()) if self.subtract_background.get() else None
            if radius is not None:
                self.preview.background(self.channel, radius)
        except (OSError, ValueError) as exc:
            self.subtract_background.set(self.background_radius is not None)
            self.status.set(str(exc))
            if self.volume_panel is not None and self.tabs.select() == str(self.three_d):
                self.volume_panel.info.set(str(exc))
            return
        self.background_radius = radius
        self._refresh_tab()

    def _refresh_tab(self, event=None):
        if self.tabs.select() == str(self.three_d):
            if self.volume_panel is None:
                from .volume_view import VolumePanel
                self.volume_panel = VolumePanel(self.three_d, self.preview, threshold=self.initial_threshold)
            self.volume_panel.set_channel(self.channel, self.volume.labels[self.channel], self.background_radius)
        else:
            self._render()

    def _set_contrast(self, low, high):
        self.status.set(self.position_text)
        self.windows[self._window_key] = low, high
        self.low.set(f"{low:g}")
        self.high.set(f"{high:g}")
        for image in self.images:
            image.set_clim(low, high)
        self.canvas.draw_idle()

    def _auto_contrast(self):
        # Sample the displayed planes only. Limit the percentile calculation at native resolution.
        samples = [np.asarray(image.get_array())[::4, ::4].ravel() for image in self.images]
        low, high = np.percentile(np.concatenate(samples), [1, 99.5])
        self._set_contrast(low, max(high, low + 1))

    def _apply_contrast(self, event=None):
        try:
            low, high = float(self.low.get()), float(self.high.get())
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError
        except ValueError:
            self.status.set("Enter finite black and white levels with black below white.")
            return
        self._set_contrast(low, high)
