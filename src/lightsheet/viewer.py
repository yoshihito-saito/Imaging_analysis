"""Inspect a stitched LifeCanvas IMS volume at one shared XYZ position."""

from __future__ import annotations

import math
import re
import time
import tkinter as tk
from tkinter import colorchooser, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from .atlas_fit_dialog import AtlasFitControl
from .channel_display import auto_window, channel_rgb
from .ims import ImsVolume
from .midline_editor import MidlineEditor
from .playback_display import PlaybackPane
from .slice_cache import open_fit_cache
from .slice_loader import RecentPlanes, SliceLoader, read_planes
from .volume_display import VolumeDisplay
from .viewer_theme import BACKGROUND, apply_theme, dark_axes


# Horizontal, vertical and slice-normal axes in XYZ order.
PLANES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
NAVIGATION_BYTES = 64 * 1024**2  # Use a background reader for larger images.


class VolumeViewer:
    def __init__(self, root: tk.Tk, volume: ImsVolume, *, adaptive=True, filtered_3d=False, atlas=None,
                 midline=None, on_fit=None, channel_view="Single"):
        apply_theme(root)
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
        self.camera = np.full(3, np.nan)  # Optional physical center independent of the crosshair.
        self.crop = self.before_crop = self.drag = self.drag_box = None
        self.click_xyz = None
        self.at_actual_size = False
        self.level = volume.level
        self.channels = list(volume.labels)
        self.channel_names = {}
        for number, (c, label) in enumerate(volume.labels.items(), 1):
            excitation = re.search(r"\bEx_(\d+)_", label)
            self.channel_names[c] = f"Ch{number} · {excitation[1]} nm" if excitation else f"Ch{number}"
        palette = ("#00ff00", "#ff00ff", "#00bfff", "#ffbf00")
        self.colors = {c: palette[i % len(palette)] for i, c in enumerate(self.channels)}
        self.channel_previews = {}
        self.colormaps = {}
        self.windows = {}
        self.position_text = ""
        self.fit_cache = open_fit_cache(volume)
        small_levels = (volume.level_within(c, NAVIGATION_BYTES) for c in self.channels)
        fast_navigation = self.fit_cache is not None or any(n not in (0, 1) for n in small_levels)
        self.channel = self.channels[0]
        self._resize_job = None
        mode = "Adaptive zoom" if adaptive else f"Fixed level {volume.level}"
        if fast_navigation:
            mode += " | Local slice cache" if self.fit_cache else " | Full-quality slices"
        side = f" | {atlas.domain['side']} hemisphere" if atlas and atlas.domain else ""
        if atlas and atlas.reference:
            side += " | " + atlas.reference
        root.title(f"{volume.path.stem} | LifeCanvas | {mode}{side}")
        controls = ttk.Frame(root, padding=(8, 4))
        controls.pack(fill="x")
        ttk.Label(controls, text="Contrast / 3D channel").pack(side="left")
        self.selector = ttk.Combobox(controls, values=list(self.channel_names.values()), state="readonly", width=17)
        self.selector.current(0)
        if atlas is not None:
            self.channel = atlas.channel
            self.selector.current(self.channels.index(self.channel))
        self.channel_previews[self.channel] = self.preview
        self.selector.pack(side="left", padx=4)
        self.selector.bind("<<ComboboxSelected>>", self._select)

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True)
        self.slices = ttk.Frame(self.tabs)
        self.three_d = ttk.Frame(self.tabs)
        self.tabs.add(self.slices, text="Slices")
        self.tabs.add(self.three_d, text="3D volume")
        compare = ttk.Frame(self.slices, padding=(8, 2))
        compare.pack(fill="x")
        choices = list(self.channel_names.values())
        if len(self.channels) > 1:
            choices.extend(("Merge", "Side by side"))
        self.layout = ttk.Combobox(compare, values=choices, state="readonly", width=17)
        self.layout.set(channel_view if channel_view in choices else self.channel_names[self.channel])
        ttk.Label(compare, text="Slice").pack(side="left")
        self.layout.pack(side="left", padx=4)
        self.layout.bind("<<ComboboxSelected>>", self._show_orientation)
        self.color_buttons = {}
        if len(self.channels) > 1:
            ttk.Label(compare, text="Display colors").pack(side="left", padx=(10, 4))
            for c in self.channels:
                button = tk.Button(compare, text=self.channel_names[c], command=lambda ch=c: self._pick_color(ch),
                                   padx=6, pady=0)
                button.pack(side="left", padx=2)
                self.color_buttons[c] = button
                self._swatch(c)
        self.show_crosshair = tk.BooleanVar(root, value=True)
        self.crosshair_control = ttk.Checkbutton(compare, text="Crosshair", variable=self.show_crosshair,
                                                  command=self._toggle_crosshair)
        self.crosshair_control.pack(side="left", padx=8)
        display = ttk.Frame(self.slices, padding=(8, 2))
        display.pack(fill="x")
        ttk.Label(display, text="Orientation").pack(side="left")
        self.orientation = ttk.Combobox(display, values=(*PLANES, "All three"), state="readonly", width=9)
        self.orientation.set("XZ")
        self.orientation.pack(side="left", padx=(4, 12))
        self.orientation.bind("<<ComboboxSelected>>", self._show_orientation)
        self.atlas_tools = ttk.Frame(compare)
        ttk.Label(self.atlas_tools, text="Overlay").pack(side="left")
        self.stage = ttk.Combobox(self.atlas_tools, state="readonly", width=8)
        self.stage.pack(side="left", padx=4)
        self.stage.bind("<<ComboboxSelected>>", lambda event: self._render())
        if atlas is not None:
            self.stage.configure(values=("Off", *atlas.labels))
            self.stage.set("affine")
            self.atlas_tools.pack(side="left")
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
        self.fit_control = AtlasFitControl(self, compare) if on_fit is None else None
        if volume.calibrated:
            if midline is None and atlas and atlas.domain:
                midline = atlas.domain.get("specimen_midline")
            self.midline = MidlineEditor(self, self.slices, display, midline,
                                         on_fit if on_fit is not None else self.fit_control.start_right)
            if on_fit is not None:
                ttk.Button(compare, text="Fit atlas…", command=self.midline.toggle).pack(side="left", padx=4)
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
        self.help_text = tk.StringVar(root)
        self._update_help()
        ttk.Label(self.slices, textvariable=self.help_text, padding=(8, 2)).pack(anchor="w")

        footer = ttk.Frame(self.slices, padding=(8, 5))
        footer.pack(side="bottom", fill="x")
        self.slice_text = tk.StringVar(root)
        self.slice_value = tk.DoubleVar(root)
        ttk.Label(footer, textvariable=self.slice_text, width=24).pack(side="left")
        self.slider = ttk.Scale(footer, orient="horizontal", variable=self.slice_value, takefocus=True)
        self.slider.pack(side="left", fill="x", expand=True)
        self.play_direction = 0
        self.play_job = self.play_due = None
        self.play_panes = None
        self.play_buttons = {}
        for direction, symbol in ((-1, "◀"), (0, "■"), (1, "▶")):
            button = ttk.Button(footer, text=symbol, width=3, command=lambda d=direction: self._play(d))
            button.pack(side="left", padx=1)
            self.play_buttons[direction] = button
        self.fps = ttk.Combobox(footer, state="readonly", values=(10, 30, 60), width=3)
        self.fps.set("30")
        self.fps.pack(side="left", padx=(5, 2))
        ttk.Label(footer, text="FPS").pack(side="left")
        ttk.Label(footer, text="Step").pack(side="left", padx=(8, 2))
        self.play_stride = ttk.Combobox(footer, state="readonly", values=(1, 2, 4), width=2)
        self.play_stride.set("2")
        self.play_stride.pack(side="left")
        self.fps.bind("<<ComboboxSelected>>", lambda _: self._play(self.play_direction))
        for event in ("<Button-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.slider.bind(event, self._slide)
        for key, step in (("Left", -1), ("Right", 1)):
            self.slider.bind(f"<{key}>", lambda event, delta=step: self._step_slider(delta))

        width = min(11, 0.85 * root.winfo_screenwidth() / 100)
        height = min(6.3, 0.70 * root.winfo_screenheight() / 100)
        figure = Figure(figsize=(width, height), dpi=100, facecolor=BACKGROUND)
        figure.subplots_adjust(left=0.085, right=0.97, bottom=0.12, top=0.93, wspace=0.45)
        self.canvas = FigureCanvasTkAgg(figure, master=self.slices)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(background=BACKGROUND, highlightthickness=0)
        self.widget.pack(fill="both", expand=True)
        self.loader = None
        self.recent = RecentPlanes() if fast_navigation else None
        if fast_navigation:
            self.loader = SliceLoader(self.widget, volume.path, self.fit_cache, self._read_ready, self._read_error)
        self._show_orientation()
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("scroll_event", self._navigate)
        self.canvas.mpl_connect("draw_event", self._frame_drawn)
        self.widget.bind("<Destroy>", lambda _: self._stop_playback(restore=False), add="+")
        self.canvas.mpl_connect("resize_event", self._resize)
        self.tabs.bind("<<NotebookTabChanged>>", self._refresh_tab)
        if filtered_3d:
            self.background_radius = 250 if volume.calibrated else 25
            self.preview.background(self.channel, self.background_radius)
            self.radius.set(str(self.background_radius))
            self.subtract_background.set(True)
            self.tabs.select(self.three_d)

    def _swatch(self, channel):
        color = self.colors[channel]
        r, g, b = bytes.fromhex(color[1:])
        ink = "black" if .299*r + .587*g + .114*b > 120 else "white"
        self.color_buttons[channel].configure(bg=color, fg=ink, activebackground=color, activeforeground=ink)

    def _pick_color(self, channel):
        self._stop_playback()
        _, color = colorchooser.askcolor(self.colors[channel], parent=self.slices, title=self.channel_names[channel])
        if color:
            self.colors[channel] = color
            self._swatch(channel)
            self._render()

    def _update_help(self):
        note = "Anatomical orientation unknown"
        if self.atlas is not None:
            note = f"{self.atlas.reference or 'Atlas'} · candidate boundaries · anatomical left/right unverified"
        self.help_text.set(f"Click to center   ·   Drag: crop   ·   Double-click: restore   ·   Wheel: slice   ·   Ctrl+wheel: zoom   ·   {note}")

    def show_fitted_atlas(self, atlas):
        self.atlas = atlas
        if self.fit_control:
            self.fit_control.update_export()
        self.stage.configure(values=("Off", *atlas.labels))
        self.stage.set("bspline" if "bspline" in atlas.labels else "affine")
        self.atlas_tools.pack(side="left")
        self._update_help()
        self._show_orientation()

    def _toggle_crosshair(self):
        self._stop_playback()
        for pair in self.crosshairs:
            for line in pair:
                line.set_visible(self.show_crosshair.get())
        self.canvas.draw_idle()

    def _channels_for_pane(self, pane):
        if self.layout.get() == "Merge":
            return self.channels
        if self.layout.get() == "Side by side":
            return (self.channels[pane % len(self.channels)],)
        return (self.channel,)

    def _show_orientation(self, event=None):
        self._stop_playback()
        self._clear_drag()
        if self.layout.get() in self.channel_names.values():
            index = self.layout.current()
            self.selector.current(index)
            self._active_channel(self.channels[index])
        name = self.orientation.get()
        self.planes = tuple(PLANES.values()) if name == "All three" else (PLANES[name],)
        rows, cols = 1, len(self.planes)
        if self.layout.get() == "Side by side":
            rows, cols = len(self.planes), len(self.channels)
            self.planes = tuple(p for p in self.planes for _ in self.channels)
        self.slider_axis = self.planes[0][2]
        figure = self.canvas.figure
        figure.clear()
        self.axes = list(figure.subplots(rows, cols, squeeze=False).flat)
        self.images = []
        self.raw_planes = []
        self._detail = {}
        self._shown = {}
        self._paint_keys = {}
        self.crosshairs = []
        self.scale_bars = []
        self._requests = []
        self.overlay_images = {}
        self.midline_artists = {}
        unit = "µm" if self.volume.calibrated else "native voxels"
        for i, (ax, (h, v, _)) in enumerate(zip(self.axes, self.planes)):
            title = "XYZ"[h] + "XYZ"[v]
            if self.layout.get() == "Side by side":
                title += " · " + self.channel_names[self._channels_for_pane(i)[0]]
            ax.set(xlabel=f"{'XYZ'[h]} ({unit})", ylabel=f"{'XYZ'[v]} ({unit})", title=title)
            dark_axes(ax)
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=not self.volume.calibrated))
            ax.yaxis.set_major_locator(MaxNLocator(4, integer=not self.volume.calibrated))
            if (h, v) == (0, 2) and self.midline:
                self.midline_artists[ax] = (ax.plot([], [], color="#ff65af", lw=1.4, zorder=4)[0],
                                            ax.plot([], [], "o", color="#ff65af", zorder=5)[0])
            visible = self.show_crosshair.get()
            self.crosshairs.append((ax.axvline(color="#00cbd4", lw=0.7, alpha=0.8, visible=visible),
                                    ax.axhline(color="#00cbd4", lw=0.7, alpha=0.8, visible=visible)))
        if self.at_actual_size:
            self._actual_pixels()
        else:
            self._render()

    def _viewport(self, ax, h, v):
        bounds = (self.bounds if self.crop is None else self.crop)[[h, v]]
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
        camera = self.camera[[h, v]]
        start = np.where(np.isfinite(camera), camera - span / 2, start)
        if self.crop is not None:
            span = np.minimum(span, extent)
            start = np.clip(start, bounds[:, 0], bounds[:, 1] - span)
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
        for ax, (h, v, _) in zip(self.axes, self.planes):
            axes = [h, v]
            pixels = self.native_size[axes] // 2
            scale = self.scale
            if self.crop is not None and scale is None:
                _, scale = self._viewport(ax, h, v)
            if scale is not None:
                pixels = np.maximum(pixels, np.floor(extent[axes] / scale).astype(int))
            required[axes] = np.maximum(required[axes], pixels)
        # Use one level for linked panes so their crosshair values agree.
        return max((n for n, size in self.volume.level_sizes.items() if np.all(size >= required)), default=0)

    def _render(self):
        self.play_panes = None
        if self._resize_job is not None:
            self.widget.after_cancel(self._resize_job)
            self._resize_job = None
        shared = {}
        for ax, (h, v, _) in zip(self.axes, self.planes):
            if (h, v) not in shared:
                shared[h, v] = self._viewport(ax, h, v)
        views = [shared[h, v] for h, v, _ in self.planes]
        level = self._display_level()
        keys = self._slice_keys(views, level)
        needed = tuple(dict.fromkeys((c, *k[1:]) for i, k in enumerate(keys) for c in self._channels_for_pane(i)))
        if self.recent:
            for key in needed:
                if key not in self._detail:
                    saved = self.recent.get(key)
                    if saved is not None:
                        self._detail[key] = saved
        missing = tuple(k for k in needed if k not in self._detail)
        if missing:
            # The default XZ cache slice is local and needs only a thin block strip.
            local_xz = self.fit_cache and self.fit_cache.level == level and all(p == PLANES["XZ"] for p in self.planes)
            if self.loader and not local_xz:
                self._sync_slider()
                same_channel = self._requests and self._requests[0][0] == keys[0][0]
                if not same_channel:
                    for ax in self.axes:
                        ax.set_visible(False)
                    self.canvas.draw_idle()
                target = ", ".join(map(str, self.xyz))
                shown = f"   ·   Showing: {self.position_text}" if same_channel else ""
                self.status.set(f"Loading {self.layout.get()} XYZ ({target}) at level {level}…{shown}")
                self.loader.request(missing)
                return
            new = read_planes(self.volume, missing, self.fit_cache)
            self._detail.update(new)
            if self.recent:
                self.recent.remember(new)
        if self.loader:
            self.loader.request(None)
        self._detail = {k: self._detail[k] for k in needed}
        self._paint(views, level, keys, self._detail)

    def _read_ready(self, result):
        self.recent.remember(result)
        self._detail.update(result)
        self._render()

    def _read_error(self, error):
        self._stop_playback()
        self.status.set(error)

    def _slice_keys(self, views, level):
        pitch = self.pitches[level]
        size = self.volume.level_sizes[level]
        centers = self.bounds[:, 0] + (self.xyz + 0.5) * self.pitches[0]
        local = np.clip(np.floor((centers - self.bounds[:, 0]) / pitch).astype(int), 0, size - 1)
        requests = []
        for i, ((bounds, _), (h, v, n)) in enumerate(zip(views, self.planes)):
            # Round outwards to whole stored voxels, then clip away IMS block padding.
            edges = (bounds - self.bounds[[h, v], :1]) / pitch[[h, v], None]
            left, top = np.clip(np.floor(edges[:, 0]).astype(int), 0, size[[h, v]] - 1)
            right, bottom = np.clip(np.ceil(edges[:, 1]).astype(int), [left + 1, top + 1], size[[h, v]])
            requests.append((self._channels_for_pane(i)[0], level, n, local[n], left, right, top, bottom))
        return tuple(requests)

    def _paint(self, views, level, requests, frames):
        pitch = self.pitches[level]
        size = self.volume.level_sizes[level]
        centers = self.bounds[:, 0] + (self.xyz + 0.5) * self.pitches[0]
        local = np.clip(np.floor((centers - self.bounds[:, 0]) / pitch).astype(int), 0, size - 1)
        radius = self.background_radius
        previous = self._shown if self._rendered_radius == radius else {}
        self._shown = {}
        for key, raw in frames.items():
            channel, _, normal, index, left, _, top, _ = key
            if key in previous:
                self._shown[key] = previous[key]
            elif radius is None:
                self._shown[key] = raw
            else:
                self._shown[key] = self._preview_for(channel).correct_plane(
                    raw, channel, radius, size, normal, index, top, left)
        for c in {k[0] for k in frames}:
            if (c, radius) not in self.windows:
                planes = [p for k, p in self._shown.items() if k[0] == c]
                self.windows[c, radius] = auto_window(planes, self.channels.index(c) + 1)
        for bar in self.scale_bars:
            bar.remove()
        self.scale_bars.clear()
        for i, (ax, (bounds, _), key) in enumerate(zip(self.axes, views, requests)):
            ax.set_visible(True)
            h, v, n = self.planes[i]
            _, _, _, _, left, right, top, bottom = key
            extent = (self.bounds[h, 0] + left * pitch[h], self.bounds[h, 0] + right * pitch[h],
                      self.bounds[v, 0] + bottom * pitch[v], self.bounds[v, 0] + top * pitch[v])
            channels = self._channels_for_pane(i)
            mode = self.layout.get()
            style = tuple((c, self.colors[c], self.windows[c, radius]) for c in channels)
            signature = (key, radius, mode, style)
            if self._paint_keys.get(i) != signature:
                cmap = "gray"
                if mode == "Merge":
                    data = channel_rgb([(self._shown[(c, *key[1:])], limits, color) for c, color, limits in style])
                else:
                    data = self._shown[key]
                    if mode == "Side by side":
                        color = self.colors[key[0]]
                        if color not in self.colormaps:
                            self.colormaps[color] = LinearSegmentedColormap.from_list(color, ["black", color])
                        cmap = self.colormaps[color]
                if i >= len(self.images):
                    self.images.append(ax.imshow(data, cmap=cmap, origin="upper", extent=extent, aspect="equal",
                                                 interpolation="nearest", interpolation_stage="data"))
                else:
                    self.images[i].set_data(data)
                    self.images[i].set_extent(extent)
                    if mode != "Merge":
                        self.images[i].set_cmap(cmap)
                if mode != "Merge":
                    self.images[i].set_clim(*self.windows[key[0], radius])
                self._paint_keys[i] = signature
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
        self.raw_planes = [frames[k] for k in requests]
        self._rendered_radius = self.background_radius
        self.level = level
        h, v, _ = self.planes[0]
        row, col = local[v] - requests[0][6], local[h] - requests[0][4]
        xyz = ", ".join(str(n) for n in self.xyz)
        physical = ", ".join(f"{n:,.0f}" for n in centers)
        position = f" ({physical} µm)" if self.volume.calibrated else ""
        spacing = " × ".join(f"{n:.3g}" for n in pitch)
        calibration = f"{spacing} µm" if self.volume.calibrated else "spacing unknown"
        mode = "native" if level == 0 else "overview"
        self.position_text = f"Native XYZ ({xyz}){position}   ·   Level {level} ({mode}), {calibration}"
        height, width = self.raw_planes[0].shape
        if 0 <= row < height and 0 <= col < width:
            active = self.channels if self.layout.get() in ("Merge", "Side by side") else [self.channel]
            for c in active:
                key = (c, *requests[0][1:])
                prefix = self.channel_names[c] + " " if len(active) > 1 else ""
                self.position_text += f"   ·   {prefix}raw intensity {frames[key][row, col]}"
                if radius is not None:
                    self.position_text += f" (corrected {self._shown[key][row, col]:.1f})"
        else:
            self.position_text += "   ·   Crosshair outside view"
        if self.atlas is not None and self.stage.get() != "Off":
            self.position_text += "   ·   " + self.atlas.describe(self.stage.get(), self.atlas.position(self.xyz))
        self._sync_slider()
        self.status.set(self.position_text)
        low, high = self.windows[self._window_key]
        self.low.set(f"{low:g}")
        self.high.set(f"{high:g}")
        self.canvas.draw_idle()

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
        self._stop_playback()
        self.crop = self.before_crop = None
        self.at_actual_size = False
        self.camera[:] = np.nan
        self.scale = None
        self._render()

    def _actual_pixels(self):
        self._stop_playback()
        self.at_actual_size = True
        h, v, _ = self.planes[0]
        pitch = self.pitches[0 if self.adaptive else self.volume.level]
        self.scale = min(pitch[h], pitch[v])
        self._render()

    def _zoom(self, factor, pane=0, pointer=None):
        self._stop_playback()
        self.at_actual_size = False
        h, v, _ = self.planes[pane]
        ax = self.axes[pane]
        bounds, fit = self._viewport(ax, h, v)
        old_scale = self.scale or fit
        scale = max(old_scale / factor, min(self.pitches[0][[h, v]]) / 16)
        if pointer is not None:
            # Use the requested geometry even if the previous wheel event is
            # still loading. Matplotlib screen Y increases upward; image Y is down.
            box = ax.get_position(original=True).transformed(ax.figure.transFigure)
            offset = np.array([pointer[0] - (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2 - pointer[1]])
            scale = min(fit, scale)
            self.camera[[h, v]] = bounds.mean(axis=1) + offset * (old_scale - scale)
            self.scale = scale
        elif factor < 1 and scale >= fit:
            self.scale = None
            self.camera[:] = np.nan
        else:
            self.scale = scale
        self._render()

    def _clear_drag(self):
        if self.drag_box is not None:
            self.widget.delete(self.drag_box)
        self.drag = self.drag_box = None

    def _press(self, event):
        if event.button != 1 or event.inaxes not in self.axes:
            return
        self._stop_playback()
        self._clear_drag()
        if self.midline and self.midline.active:
            self._navigate(event)
        elif event.dblclick:
            if self.click_xyz is not None:
                self.xyz[:] = self.click_xyz
                self.click_xyz = None
            if self.before_crop is None:
                self._fit()
            else:
                self.scale, self.camera, self.at_actual_size = self.before_crop
                self.crop = self.before_crop = None
                self._render()
        else:
            self.click_xyz = None
            self.drag = event

    def _move(self, event):
        if self.drag is None:
            return
        start = self.drag
        if self.drag_box is None and max(abs(start.x - event.x), abs(start.y - event.y)) < 4:
            return
        box = start.inaxes.bbox
        x, y = np.clip((event.x, event.y), box.min, box.max)
        height = self.canvas.figure.bbox.height
        coords = (start.x, height - start.y, x, height - y)
        if self.drag_box is None:
            self.drag_box = self.widget.create_rectangle(*coords, outline="#ffcb60", width=2)
        else:
            self.widget.coords(self.drag_box, *coords)

    def _release(self, event):
        if self.drag is None or event.button != 1:
            return
        start = self.drag
        self._clear_drag()
        delta = np.abs([event.x - start.x, event.y - start.y])
        if max(delta) < 4:
            self.click_xyz = self.xyz.copy()
            self._navigate(start)
            return
        if min(delta) < 4:
            return
        ax = start.inaxes
        h, v, n = self.planes[self.axes.index(ax)]
        end = ((event.xdata, event.ydata) if event.inaxes is ax else
               ax.transData.inverted().transform((event.x, event.y)))
        region = np.sort([[start.xdata, end[0]], [start.ydata, end[1]]], axis=1)
        limits = self.bounds.copy() if self.crop is None else self.crop.copy()
        visible = np.sort([ax.get_xlim(), ax.get_ylim()], axis=1)
        region[:, 0] = np.maximum.reduce((region[:, 0], visible[:, 0], limits[[h, v], 0]))
        region[:, 1] = np.minimum.reduce((region[:, 1], visible[:, 1], limits[[h, v], 1]))
        if np.any(region[:, 1] <= region[:, 0]):
            return
        if self.before_crop is None:
            self.before_crop = (self.scale, self.camera.copy(), self.at_actual_size)
        limits[[h, v]] = region
        self.crop, self.scale, self.at_actual_size = limits, None, False
        self.slider_axis = n
        self.camera[:] = np.nan
        self._render()

    def _advance_slice(self, direction, stride=1):
        n = self.slider_axis
        level = self._display_level()
        ratio = self.pitches[0][n] / self.pitches[level][n]
        current = math.floor((self.xyz[n] + 0.5) * ratio)
        target = int(np.clip(current + direction * stride, 0, self.volume.level_sizes[level][n] - 1))
        if target == current:
            return False
        self.xyz[n] = min(math.floor((target + 0.5) / ratio), self.native_size[n] - 1)
        if self.play_direction and self._cached_playback(n, target):
            self._frame_drawn(None)
        else:
            self._render()
        return True

    def _cached_playback(self, normal, index):
        if (self.fit_cache is None or self.level != self.fit_cache.level or
                self.background_radius is not None or (self.atlas and self.stage.get() != "Off") or
                (self.midline and self.midline.active) or any(p[2] != normal for p in self.planes)):
            return False
        if self.play_panes is None:
            panes = []
            size = self.volume.level_sizes[self.level]
            for ax, (h, v, _) in zip(self.axes, self.planes):
                extent = (*self.bounds[h], *self.bounds[v, ::-1])
                pane = PlaybackPane(ax, extent, (size[v], size[h]), self.canvas)
                if not pane.inside or not ax.get_visible():
                    return False
                panes.append(pane)
            self.play_panes = panes
        mode = self.layout.get()
        for i, (ax, pane) in enumerate(zip(self.axes, self.play_panes)):
            layers = []
            for c in self._channels_for_pane(i):
                pixels = self.fit_cache.sample(c, normal, index, pane.rows, pane.cols)
                color = self.colors[c] if mode in ("Merge", "Side by side") else "#ffffff"
                layers.append((pixels, self.windows[c, None], color))
            bar = self.scale_bars[i] if self.scale_bars else None
            pane.paint(ax, self.canvas, layers, self.crosshairs[i], bar)
        self._sync_slider()
        self.status.set(f"Playback · {mode} · Level {self.level} · {'XYZ'[normal]} slice {self.xyz[normal]}")
        return True

    def _stop_playback(self, *, restore=True):
        if self.play_job is not None:
            self.widget.after_cancel(self.play_job)
        if self.play_direction and self.play_buttons[self.play_direction].winfo_exists():
            self.play_buttons[self.play_direction].state(["!pressed"])
        self.play_direction = 0
        self.play_job = self.play_due = None
        if self.play_panes is not None:
            self.play_panes = None
            if restore:
                self._render()

    def _play(self, direction):
        self._stop_playback()
        if direction:
            self.play_direction = direction
            self.play_buttons[direction].state(["pressed"])
            self.play_job = self.widget.after(1, self._play_step)

    def _play_step(self):
        self.play_job = None
        self.play_due = time.monotonic() + 1 / int(self.fps.get())
        if self.loader and self.loader.pending is not None:
            return  # The completed read and canvas draw will schedule the next frame.
        if not self._advance_slice(self.play_direction, int(self.play_stride.get())):
            self._stop_playback()

    def _frame_drawn(self, event):
        if self.play_due is not None and not (self.loader and self.loader.pending is not None):
            delay = max(1, round(1000 * (self.play_due - time.monotonic())))
            self.play_due = None
            self.play_job = self.widget.after(delay, self._play_step)

    def _navigate(self, event):
        if event.inaxes not in self.axes:
            return
        pane = self.axes.index(event.inaxes)
        h, v, n = self.planes[pane]
        self.slider_axis = n
        self._stop_playback()
        native_pitch = self.pitches[0]
        if event.name == "scroll_event":
            ctrl = {"control", "ctrl"}.intersection(getattr(event, "modifiers", ()))
            if event.key in ("control", "ctrl") or ctrl or getattr(getattr(event, "guiEvent", None), "state", 0) & 4:
                self._zoom(2 if event.step > 0 else 0.5, pane, (event.x, event.y))
                return
            # Move by one displayed slice while keeping the crosshair in native coordinates.
            self._advance_slice(int(np.sign(event.step)))
            return
        elif event.button == 1:
            if self.loader and self.loader.pending is not None:
                return  # The visible image still belongs to the previous location.
            if self.midline and self.midline.active and (h, v) == (0, 2):
                if (self.bounds[h, 0] <= event.xdata <= self.bounds[h, 1] and
                        self.bounds[v, 0] <= event.ydata <= self.bounds[v, 1]):
                    self.midline.click(event.xdata / 1000, event.ydata / 1000)
                return
            for axis, value in ((h, event.xdata), (v, event.ydata)):
                index = math.floor((value - self.bounds[axis, 0]) / native_pitch[axis])
                self.xyz[axis] = np.clip(index, 0, self.native_size[axis] - 1)
                self.camera[axis] = np.nan
        else:
            return
        self._render()

    def _select(self, event):
        self._stop_playback()
        self._active_channel(self.channels[self.selector.current()])
        if self.layout.get() not in ("Merge", "Side by side"):
            self.layout.set(self.channel_names[self.channel])
        self._refresh_tab()

    def _active_channel(self, channel):
        self.channel = channel
        self.preview = self._preview_for(self.channel)
        if self.volume_panel is not None:
            self.volume_panel.preview = self.preview

    def _preview_for(self, channel):
        if channel not in self.channel_previews:
            self.channel_previews[channel] = VolumeDisplay(self.volume)
        return self.channel_previews[channel]

    def _sync_slider(self):
        n = self.slider_axis
        self.slider.configure(to=int(self.native_size[n] - 1))
        self.slice_value.set(int(self.xyz[n]))
        self._slider_label(int(self.xyz[n]))

    def _slider_label(self, index):
        n = self.slider_axis
        self.slice_text.set(f"{'XYZ'[n]} slice   {index} / {self.native_size[n] - 1}")

    def _slide(self, event):
        self._stop_playback()
        index = round(self.slider.get(event.x, event.y))
        self.slice_value.set(index)
        self._slider_label(index)
        if self.loader or event.type == tk.EventType.ButtonRelease:
            self.xyz[self.slider_axis] = index
            self._render()
        if event.type != tk.EventType.ButtonRelease:
            self.slider.focus_set()
        return "break"

    def _step_slider(self, step):
        self._stop_playback()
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
            self._stop_playback()
            if self.loader:
                self.loader.request(None)
            if self.volume_panel is None:
                from .volume_view import VolumePanel
                self.volume_panel = VolumePanel(self.three_d, self.preview, threshold=self.initial_threshold)
            self.volume_panel.set_channel(self.channel, self.channel_names[self.channel], self.background_radius)
        else:
            self._render()

    def _set_contrast(self, low, high):
        self.windows[self._window_key] = low, high
        self._render()

    def _auto_contrast(self):
        self._stop_playback()
        # Sample the displayed planes only. Limit the percentile calculation at native resolution.
        if not self.images or not self.axes[0].get_visible():
            return
        planes = [value for key, value in self._shown.items() if key[0] == self.channel]
        if planes:
            self._set_contrast(*auto_window(planes, self.channels.index(self.channel) + 1))

    def _apply_contrast(self, event=None):
        try:
            low, high = float(self.low.get()), float(self.high.get())
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError
        except ValueError:
            self.status.set("Enter finite black and white levels with black below white.")
            return
        self._set_contrast(low, high)
