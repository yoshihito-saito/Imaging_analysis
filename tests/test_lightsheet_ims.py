import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from lightsheet import ims


def _write_level(file, level, shape):
    z, y, x = np.indices(shape)
    for channel in (0, 2):
        group = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}")
        for axis, length in zip("ZYX", shape):
            group.attrs["ImageSize" + axis] = np.bytes_(str(length))
        data = group.create_dataset("Data", shape=(np.array(shape) + 2), chunks=(2, 3, 4),
                                    dtype="u2", fillvalue=65535)
        data[:shape[0], :shape[1], :shape[2]] = 10000 * channel + 100 * z + 10 * y + x


@pytest.fixture
def acquisition(tmp_path):
    path = tmp_path / "sample.ims"
    (tmp_path / "IMS_Notes.txt").write_text(
        "The folder Ex_640_Em_640F_Standard_stitched is represented as Ch2 with a Hex color value of #9D00FF\n"
    )
    with h5py.File(path, "w") as file:
        image = file.create_group("DataSetInfo/Image")
        image.attrs["Unit"] = np.array([b"u", b"m"])
        for i, (axis, n, lower, upper) in enumerate(zip("XYZ", (9, 7, 5), (0, -14, 50), (9, 0, 100))):
            image.attrs[axis] = np.bytes_(str(n))
            image.attrs[f"ExtMin{i}"] = np.bytes_(str(lower))
            image.attrs[f"ExtMax{i}"] = np.bytes_(str(upper))
        _write_level(file, 0, (5, 7, 9))
        _write_level(file, 1, (2, 3, 4))
    return path


@pytest.mark.parametrize("budget", [1, 1024])
def test_source_planes_and_channel_switch(acquisition, monkeypatch, budget):
    monkeypatch.setattr(ims, "OVERVIEW_BYTES", budget)
    with h5py.File(ims.ims_path(acquisition.parent), "r") as file:
        volume = ims.ImsVolume(file, level=0)
        assert volume.labels == {0: "Ch0 (wavelength unknown)", 2: "Ch2  Ex_640_Em_640F_Standard_stitched"}
        assert volume.native_xyz == (9, 7, 5)
        np.testing.assert_equal(volume.pitch, [1, 2, 10])
        for ch in (0, 2, 0):
            # Off-centre voxel (x=8, y=3, z=1) and independently generated planes.
            xy = volume.plane(ch, 2, 1)
            xz = volume.plane(ch, 1, 3)
            yz = volume.plane(ch, 0, 8)
            offset = 10000 * ch
            np.testing.assert_equal(xy, offset + 100 + 10 * np.arange(7)[:, None] + np.arange(9))
            np.testing.assert_equal(xz, offset + 30 + 100 * np.arange(5)[:, None] + np.arange(9))
            np.testing.assert_equal(yz, offset + 8 + 100 * np.arange(5)[:, None] + 10 * np.arange(7))
            assert xy[3, 8] == xz[1, 8] == yz[1, 3] == offset + 138
        with pytest.raises(IndexError):
            volume.plane(2, 0, 9)


def test_overview_calibration_and_unknown_units(acquisition, monkeypatch):
    monkeypatch.setattr(ims, "OVERVIEW_BYTES", 64)
    with h5py.File(acquisition, "r+") as file:
        overview = ims.ImsVolume(file)
        assert overview.level == 1
        np.testing.assert_equal(overview.size_xyz, [4, 3, 2])
        np.testing.assert_allclose(overview.pitch, [9 / 4, 14 / 3, 25])
        np.testing.assert_equal(overview.bounds[:, 0], [0, -14, 50])
        del file["DataSetInfo/Image"].attrs["Unit"]
        uncalibrated = ims.ImsVolume(file)
        assert not uncalibrated.calibrated
        np.testing.assert_equal(uncalibrated.pitch, [1, 1, 1])
        np.testing.assert_equal(uncalibrated.bounds[:, 0], [-0.5] * 3)


def test_region_axes_and_padding_at_another_level(acquisition):
    with h5py.File(acquisition, "r") as file:
        volume = ims.ImsVolume(file, level=0)
        # Level 1 XYZ is 4 × 3 × 2. Slice endpoints intentionally cross stored padding.
        region = (slice(1, 20), slice(1, 30))
        for normal, index, expected in (
            (2, 1, [[111, 112, 113], [121, 122, 123]]),
            (1, 2, [[121, 122, 123]]),
            (0, 3, [[113, 123]]),
        ):
            plane = volume.plane(2, normal, index, level=1, region=region)
            np.testing.assert_equal(plane, 20000 + np.array(expected))


def test_neighbor_cache_reuse_and_boundaries(acquisition):
    with h5py.File(acquisition, "r") as file:
        volume = ims.ImsVolume(file, level=0)
        region = (slice(1, 4), slice(0, 4))
        for n in (0, 1, 2):
            for index in (0, 1, volume.size_xyz[n] - 1):
                source = volume.plane(0, n, index, region=region)
                cached = volume.plane(0, n, index, region=region, cache_neighbors=True)
                np.testing.assert_equal(cached, source)
                if index == 0:
                    first = volume._slabs[n][1]
                if index == 1:
                    assert np.shares_memory(cached, first)
            for ch, level, crop in ((2, 0, region), (2, 0, (slice(0, 2), slice(2, 4))), (0, 1, region)):
                np.testing.assert_equal(volume.plane(ch, n, 1, level=level, region=crop, cache_neighbors=True),
                                        volume.plane(ch, n, 1, level=level, region=crop))


@pytest.fixture(scope="module")
def tk_display():
    import tkinter as tk

    try:
        display = tk.Tk()
    except tk.TclError as error:
        if "display" in str(error).lower():
            pytest.skip(f"Tk display unavailable: {error}")
        raise
    display.withdraw()
    yield display
    display.destroy()


def test_orientation_dropdown_reads_visible_native_slices(acquisition, monkeypatch, tk_display):
    import tkinter as tk

    from lightsheet.viewer import VolumeViewer

    root = tk.Toplevel(tk_display)
    root.withdraw()
    try:
        with h5py.File(acquisition, "r") as file:
            volume = ims.ImsVolume(file, level=0)
            reads = []
            read_plane = volume.plane

            def record_read(channel, normal, index, **selection):
                reads.append((channel, normal, index))
                return read_plane(channel, normal, index, **selection)

            monkeypatch.setattr(volume, "plane", record_read)
            viewer = VolumeViewer(root, volume)
            assert viewer.orientation.get() == "XZ"
            assert viewer.level == 1
            assert reads == [(0, 1, 1)]
            np.testing.assert_equal(viewer.axes[0].get_xlim(), volume.bounds[0])
            np.testing.assert_equal(viewer.axes[0].get_ylim(), volume.bounds[2, ::-1])
            viewer._actual_pixels()
            viewer.xyz[:] = [8, 3, 1]
            viewer._set_contrast(10, 250)
            for name, normal, h, v in (("XZ", 1, 0, 2), ("YZ", 0, 1, 2), ("XY", 2, 0, 1)):
                reads.clear()
                viewer.orientation.set(name)
                viewer.orientation.event_generate("<<ComboboxSelected>>")
                root.update()
                assert reads == [(0, normal, viewer.xyz[normal])]
                assert len(viewer.axes) == len(viewer.images) == 1
                np.testing.assert_equal(viewer.xyz, [8, 3, 1])
                image = viewer.images[0]
                assert image.get_array()[viewer.xyz[v], viewer.xyz[h]] == 138
                assert "intensity 138" in viewer.status.get()
                assert image.get_clim() == (10, 250)
                # One pixel per smallest in-plane voxel pitch; physical aspect is preserved.
                viewer.canvas.draw()
                origin, step = viewer.axes[0].transData.transform([(0, 0), (volume.pitch[h], volume.pitch[v])])
                np.testing.assert_allclose(abs(step - origin), volume.pitch[[h, v]] / min(volume.pitch[h], volume.pitch[v]))
            viewer.orientation.set("All three")
            viewer.orientation.event_generate("<<ComboboxSelected>>")
            root.update()
            assert len(viewer.images) == 3
            for image, (h, v, _) in zip(viewer.images, viewer.planes):
                assert image.get_array()[viewer.xyz[v], viewer.xyz[h]] == 138
    finally:
        root.destroy()


def test_adaptive_zoom_preserves_location_and_reads_visible_rectangle(tmp_path, tk_display):
    import tkinter as tk

    from lightsheet.viewer import VolumeViewer

    root = tk.Toplevel(tk_display)
    root.withdraw()
    sizes = np.array([(1541, 2401, 31), (770, 1200, 15), (385, 600, 7), (192, 300, 3)])
    xyz = np.array([1201, 1501, 18])
    try:
        with h5py.File(tmp_path / "zoom.ims", "w") as file:
            image = file.create_group("DataSetInfo/Image")
            image.attrs["Unit"] = np.bytes_("um")
            for axis, letter in enumerate("XYZ"):
                image.attrs[letter] = np.bytes_(str(sizes[0, axis]))
                image.attrs[f"ExtMin{axis}"] = np.bytes_("0")
                image.attrs[f"ExtMax{axis}"] = np.bytes_(str(sizes[0, axis] * 8))
            for level, size in enumerate(sizes):
                group = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel 0")
                for letter, n in zip("XYZ", size):
                    group.attrs["ImageSize" + letter] = np.bytes_(str(n))
                data = group.create_dataset("Data", shape=tuple(size[::-1] + 1), dtype="u2", chunks=True)
                location = np.floor((xyz + 0.5) * size / sizes[0]).astype(int)
                data[tuple(location[::-1])] = 100 + level
            volume = ims.ImsVolume(file, level=0)
            viewer = VolumeViewer(root, volume)
            viewer.canvas.figure.set_size_inches(11, 6)
            viewer.xyz = xyz.copy()
            viewer._fit()
            assert viewer.orientation.get() == "XZ"
            assert viewer.level == 1
            np.testing.assert_equal(viewer.images[0].get_array().shape, sizes[1][[2, 0]])
            viewer.orientation.set("XY")
            viewer.orientation.event_generate("<<ComboboxSelected>>")
            root.update()
            assert viewer.orientation.get() == "XY"
            assert viewer.level == 1
            np.testing.assert_equal(viewer.images[0].get_array().shape, sizes[1][[1, 0]])
            np.testing.assert_equal(viewer.axes[0].get_xlim(), volume.bounds[0])
            np.testing.assert_equal(viewer.axes[0].get_ylim(), volume.bounds[1, ::-1])
            for factor, expected in [(2, 1), (2, 0), (2, 0), (0.5, 0), (0.5, 1), (0.5, 1)]:
                viewer._zoom(factor)
                assert viewer.level == expected
                np.testing.assert_equal(viewer.xyz, xyz)
                assert f"intensity {100 + expected}" in viewer.status.get()
                if expected == 0:
                    assert viewer.images[0].get_array().shape[0] < sizes[0, 1]
            viewer._fit()
            viewer.canvas.figure.set_size_inches(11, 9)
            viewer._render()
            assert viewer.level == 1
            np.testing.assert_equal(viewer.images[0].get_array().shape, sizes[0][[1, 0]] // 2)
            np.testing.assert_equal(viewer.axes[0].get_ylim(), volume.bounds[1, ::-1])
            viewer._actual_pixels()
            assert viewer.level == 0
            assert "intensity 100" in viewer.status.get()
            viewer._zoom(0.5)
            assert viewer.level == 1  # Odd native sizes round down in the stored 2× level.
            fixed = VolumeViewer(root, ims.ImsVolume(file, level=2), adaptive=False)
            fixed.xyz = xyz.copy()
            fixed._zoom(8)
            assert fixed.level == 2
            assert "intensity 102" in fixed.status.get()
    finally:
        root.destroy()


def test_slice_slider_commits_one_native_destination(acquisition, monkeypatch, tk_display):
    import tkinter as tk
    from lightsheet.viewer import VolumeViewer

    root = tk.Toplevel(tk_display)
    try:
        with h5py.File(acquisition, "r") as file:
            vol = ims.ImsVolume(file, level=0)
            view = VolumeViewer(root, vol)
            root.update()
            view._actual_pixels()
            root.update()
            original = vol.plane
            indices = []

            def record(channel, axis, index, **kwargs):
                indices.append((axis, index))
                return original(channel, axis, index, **kwargs)

            monkeypatch.setattr(vol, "plane", record)
            bar = view.slider
            w, y = bar.winfo_width(), bar.winfo_height() // 2
            xyz = view.xyz.copy()
            for event, x in (("<Button-1>", w // 3), ("<B1-Motion>", w // 2), ("<B1-Motion>", w-1)):
                bar.event_generate(event, x=x, y=y)
                root.update()
            assert not indices
            np.testing.assert_equal(view.xyz, xyz)
            bar.event_generate("<ButtonRelease-1>", x=w-1, y=y)
            root.update()
            assert indices == [(1, 6)]
            np.testing.assert_equal(view.xyz, [4, 6, 2])
            for name, axis in (("XY", 2), ("YZ", 0)):
                view.orientation.set(name)
                view.orientation.event_generate("<<ComboboxSelected>>")
                root.update()
                assert view.slider_axis == axis
                assert bar.cget("to") == vol.native_xyz[axis] - 1
                assert view.slice_value.get() == view.xyz[axis]
    finally:
        root.destroy()


def test_lossless_fit_cache_geometry_and_identity(tmp_path):
    import os
    from lightsheet.slice_cache import open_fit_cache, prepare_fit_cache

    path = tmp_path / "blocks.ims"
    shape = np.array([39, 43, 131])
    with h5py.File(path, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for axis, n in zip("XYZ", shape[::-1]):
            info.attrs[axis] = np.bytes_(str(n))
        _write_level(file, 0, shape)
        _write_level(file, 1, shape // 2)
    with h5py.File(path, "r") as file:
        volume = ims.ImsVolume(file, 0)
        assert open_fit_cache(volume, tmp_path) is None
        directory = prepare_fit_cache(volume, tmp_path)
        cache = open_fit_cache(volume, tmp_path)
        assert cache.level == 1 and prepare_fit_cache(volume, tmp_path) == directory
        for channel in (0, 2):
            for normal in (0, 1, 2):
                size = volume.level_sizes[1]
                for index in (0, size[normal]//2, size[normal]-1):
                    expected = volume.plane(channel, normal, index, level=1)
                    h, w = expected.shape
                    rows, cols = np.array([0, h//3, h-1]), np.array([1, w//2, w-1])
                    np.testing.assert_array_equal(cache.sample(channel, normal, index, rows, cols),
                                                  expected[rows[:, None], cols])
                    for l, r, t, b in ((0, w, 0, h), (3, w-1, 2, h-2), (w-1, w, h-1, h)):
                        key = (channel, 1, normal, index, l, r, t, b)
                        np.testing.assert_array_equal(cache.plane(key), expected[t:b, l:r])
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    with h5py.File(path, "r") as file:
        assert open_fit_cache(ims.ImsVolume(file, 0), tmp_path) is None


def test_native_tiles_and_contained_zoom(acquisition):
    from lightsheet.native_tiles import NativeTiles
    from lightsheet.slice_loader import RecentPlanes

    with h5py.File(acquisition, "r") as file:
        volume = ims.ImsVolume(file, 0)
        tiles = NativeTiles(volume, budget=200)
        recent = RecentPlanes(budget=4096)
        for ch in volume.labels:
            for normal in (0, 1, 2):
                index = volume.native_xyz[normal] - 1
                source = volume.plane(ch, normal, index)
                h, w = source.shape
                key = (ch, 0, normal, index, 0, w, 0, h)
                frame = tiles.plane(key)
                np.testing.assert_array_equal(frame, source)
                assert tiles.bytes <= tiles.budget
                recent.remember({key: frame})
                crop = (*key[:4], 1, w-1, 1, h-1)
                np.testing.assert_array_equal(recent.get(crop), source[1:-1, 1:-1])
                assert recent.get((ch, 1, *crop[2:])) is None


def test_color_views_and_pointer_zoom(acquisition, tk_display, monkeypatch):
    import tkinter as tk
    from types import SimpleNamespace
    from lightsheet.channel_display import channel_rgb
    from lightsheet.viewer import VolumeViewer

    root = tk.Toplevel(tk_display)
    try:
        with h5py.File(acquisition, "r") as file:
            vol = ims.ImsVolume(file, 0)
            view = VolumeViewer(root, vol)
            root.update()
            view._set_contrast(0, 200)
            view.selector.current(1)
            view._select(None)
            view._set_contrast(20000, 20200)
            colors = iter(("#ff0000", "#00ff00"))
            monkeypatch.setattr("tkinter.colorchooser.askcolor", lambda *args, **kw: (None, next(colors)))
            view.color_buttons[0].invoke()
            view.color_buttons[2].invoke()
            view.layout.set("Merge")
            view._show_orientation()
            merged = np.asarray(view.images[0].get_array())
            for rgb, c in enumerate((0, 2)):
                source = vol.plane(c, 1, view._requests[0][3], level=1)
                expected = np.rint((source.astype(float) - c*10000) / 200 * 255).astype("u1")
                np.testing.assert_array_equal(merged[..., rgb], expected)
            assert not np.any(merged[..., 2])
            view._set_contrast(20000, 20400)
            adjusted = np.asarray(view.images[0].get_array())
            np.testing.assert_equal(adjusted[..., 0], merged[..., 0])
            assert np.max(adjusted[..., 1]) < np.max(merged[..., 1])
            view._set_contrast(20000, 20200)
            raw = np.full((1, 1), 10, dtype=np.uint16)
            np.testing.assert_equal(channel_rgb([(raw, (0, 10), "#ff0080")] * 2), [[[255, 0, 255]]])
            view.layout.set("Side by side")
            view._show_orientation()
            root.update()
            for number, (ax, image, c) in enumerate(zip(view.axes, view.images, (0, 2)), 1):
                assert f"Ch{number}" in ax.get_title()
                np.testing.assert_array_equal(image.get_array(), vol.plane(c, 1, view._requests[0][3], level=1))
            original = view.xyz.copy()
            right = view.axes[1]
            target = np.array([3.2, 85.0])
            screen = right.transData.transform(target)
            for step in (1, 1, -1, -1):
                event = SimpleNamespace(name="scroll_event", inaxes=right, x=screen[0], y=screen[1],
                                        key=None, modifiers={"ctrl"}, step=step)
                view._navigate(event)
                root.update()
                np.testing.assert_allclose(right.transData.transform(target), screen, atol=1e-6)
                np.testing.assert_allclose(view.axes[0].get_xlim(), right.get_xlim())
                np.testing.assert_allclose(view.axes[0].get_ylim(), right.get_ylim())
                np.testing.assert_array_equal(view.xyz, original)
            view._fit()
            view.layout.set(view.channel_names[2])
            view._show_orientation()
            assert view.images[0].get_cmap().name == "gray"
            assert view.images[0].get_clim() == (20000, 20200)
    finally:
        root.destroy()


def test_slice_controls_crop_and_playback(acquisition, tk_display):
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.colors import to_hex
    from lightsheet.viewer import VolumeViewer
    from lightsheet.viewer_theme import BACKGROUND

    root = tk.Toplevel(tk_display)
    try:
        with h5py.File(acquisition, "r") as file:
            vol = ims.ImsVolume(file, 0)
            view = VolumeViewer(root, vol)
            root.update()
            assert tuple(view.layout["values"]) == ("Ch1", "Ch2 · 640 nm", "Merge", "Side by side")
            assert ttk.Style(root).lookup("TLabel", "background") == BACKGROUND
            assert to_hex(view.canvas.figure.get_facecolor()) == BACKGROUND
            view.crosshair_control.invoke()
            for name, channel in (("Ch2 · 640 nm", 2), ("Ch1", 0), ("Side by side", 0)):
                view.layout.set(name)
                view.layout.event_generate("<<ComboboxSelected>>")
                root.update()
                assert view.channel == channel
                assert not any(line.get_visible() for pair in view.crosshairs for line in pair)
                np.testing.assert_array_equal(view.raw_planes[0], vol.plane(channel, 1, view._requests[0][3], level=1))
            view.crosshair_control.invoke()
            assert all(line.get_visible() for pair in view.crosshairs for line in pair)

            def mouse(name, xy, double=False):
                point = view.axes[-1].transData.transform(xy)
                event = MouseEvent(name, view.canvas, *point, button=1, dblclick=double)
                view.canvas.callbacks.process(name, event)

            original = view.xyz.copy()
            mouse("button_press_event", (1, 60))
            mouse("motion_notify_event", (6, 80))
            assert view.drag_box is not None
            mouse("button_release_event", (6, 80))
            root.update()
            assert view.drag_box is None and view.level == 0
            for ax in view.axes:
                np.testing.assert_allclose(ax.get_xlim(), (1, 6))
                np.testing.assert_allclose(ax.get_ylim(), (80, 60), atol=.15)
            np.testing.assert_array_equal(view.xyz, original)
            mouse("button_press_event", (3, 70))
            mouse("button_release_event", (3, 70))
            mouse("button_press_event", (3, 70), double=True)
            root.update()
            np.testing.assert_array_equal(view.xyz, original)
            np.testing.assert_allclose(view.axes[-1].get_xlim(), vol.bounds[0])
            np.testing.assert_allclose(view.axes[-1].get_ylim(), vol.bounds[2, ::-1])
            assert view.level == 1

            view._actual_pixels()
            root.update()
            assert tuple(view.fps["values"]) == ("10", "30", "60")
            assert view.fps.get() == "30"
            frames = []
            view.canvas.mpl_connect("draw_event", lambda _: frames.append(view._requests[0][3]))
            assert view.play_stride.get() == "2"
            for direction, stride, expected in ((1, 2, [5, 6]), (-1, 1, [5, 4, 3, 2, 1, 0]), (1, 4, [4, 6])):
                frames.clear()
                view.play_stride.set(str(stride))
                view.fps.set("60" if direction == 1 else "10")
                view.play_buttons[direction].invoke()
                finished = tk.BooleanVar(root)
                def check():
                    if view.play_direction:
                        root.after(10, check)
                    else:
                        finished.set(True)
                root.after(10, check)
                timeout = root.after(4500, lambda: finished.set(True))
                root.wait_variable(finished)
                root.after_cancel(timeout)
                assert view.play_direction == 0 and frames == expected
            view.play_buttons[1].invoke()
            view.play_buttons[0].invoke()
            assert view.play_job is None and view.play_direction == 0
    finally:
        root.destroy()


def test_cached_playback_raster_and_pause(acquisition, tk_display, tmp_path, monkeypatch):
    import tkinter as tk
    from lightsheet import viewer
    from lightsheet.slice_cache import open_fit_cache, prepare_fit_cache

    root = tk.Toplevel(tk_display)
    try:
        with h5py.File(acquisition, "r") as file:
            vol = ims.ImsVolume(file, 0)
            prepare_fit_cache(vol, tmp_path)
            monkeypatch.setattr(viewer, "open_fit_cache", lambda v: open_fit_cache(v, tmp_path))
            view = viewer.VolumeViewer(root, vol, channel_view="Merge")
            view.windows.update({(0, None): (0, 150), (2, None): (19900, 20200)})
            view.crosshair_control.invoke()
            view._render()
            root.update()
            view.play_direction = 1
            assert view._advance_slice(1, 2)
            assert view.play_panes is not None
            pane = view.play_panes[0]
            pixel = np.asarray(view.canvas.get_renderer().buffer_rgba())
            y, x = len(pane.rows)//3, len(pane.cols)//4
            point = (pane.rowslice.start+y, pane.colslice.start+x)
            # Derive the source voxel independently from the rendered pixel center.
            sx, sz = view.axes[0].transData.inverted().transform(
                (point[1]+.5, pixel.shape[0]-point[0]-.5))
            col, row = np.floor(([sx, sz] - vol.bounds[[0, 2], 0]) / view.pitches[1][[0, 2]]).astype(int)
            index = vol.level_sizes[1][1] - 1
            value = 100*row + 10*index + col
            green = round(np.clip(value/150, 0, 1)*255)
            magenta = round(np.clip((value+100)/300, 0, 1)*255)
            np.testing.assert_array_equal(pixel[point][:3], [magenta, green, magenta])
            view.play_buttons[0].invoke()
            root.update()
            assert "raw intensity" in view.status.get()
            np.testing.assert_array_equal(view.raw_planes[0], vol.plane(0, 1, index, level=1))
    finally:
        root.destroy()


@pytest.mark.parametrize("right", [False, True])
def test_fit_atlas_from_open_specimen(acquisition, monkeypatch, tk_display, tmp_path, right):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import tkinter as tk
    from lightsheet import atlas_fit_dialog
    from lightsheet.viewer import VolumeViewer

    monkeypatch.setattr(atlas_fit_dialog, "PROJECT", tmp_path)
    reference = tmp_path / "outputs/atlases/WHS-native-v4"
    reference.mkdir(parents=True)
    for name in atlas_fit_dialog.WHS_FILES:
        (reference / name).touch()
    binaries = tmp_path / "outputs/elastix-5.3.1"
    binaries.mkdir()
    for exe in ("elastix.exe", "transformix.exe"):
        (binaries / exe).touch()
    commands = []
    def launch(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(atlas_fit_dialog.subprocess, "Popen", launch)
    marks = tmp_path / "marks.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **_: str(marks))
    root = tk.Toplevel(tk_display)
    try:
        with h5py.File(acquisition, "r") as file:
            vol = ims.ImsVolume(file, 0)
            view = VolumeViewer(root, vol)
            control = view.fit_control
            control.button.invoke()
            root.update()
            assert control.channel.get() == "Ch2 · 640 nm" and control.levels[control.level.current()] == 1
            assert not view.midline.active and not commands
            control.domain.current(int(right))
            control.anterior.current(int(right))
            control.action.invoke()
            if right:
                assert not commands and view.midline.active and view.channel == 2
                view.midline.click(.004, .06)
                view.midline.click(.004, .08)
                view.midline.save(start_fit=True)
                assert json.loads(marks.read_text()) and not view.midline.active
            command, = commands
            assert command[2] == str(acquisition) and command[command.index("--channel")+1] == "2"
            assert command[command.index("--level")+1] == "1"
            assert ("--screen-right" in command) == right
            assert ("--anterior-at-high-y" in command) == right
            if right:
                assert command[-1] == str(marks)
            output = Path(command[3])
            output.mkdir()
            size = vol.level_sizes[1]
            sample = dict(name=acquisition.name, bytes=acquisition.stat().st_size, native_xyz=vol.native_xyz,
                          channel=2, bounds_um=vol.bounds.tolist(), level=1, grid_xyz=list(map(int, size)))
            (output / "registration.json").write_text(json.dumps(dict(specimen=sample, names={},
                labels={"affine": "affine.npy", "bspline": "bspline.npy"},
                atlas={"reference": "Test WHS", "orientation": "RPI"})))
            for stage in ("affine", "bspline"):
                np.save(output / (stage + ".npy"), np.zeros(tuple(size[::-1]), dtype="u2"))
            np.save(output / "observed.npy", np.ones(tuple(size[::-1]), dtype=bool))
            control._check()
            assert view.atlas.reference == "Test WHS" and view.stage.get() == "bspline"
            assert view.overlay_images[0][1].get_visible()
            assert control.export_button.winfo_manager() == "pack"
            monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda **_: str(tmp_path))
            control.export_button.invoke()
            export = commands[-1]
            assert Path(export[1]).name == "export_lightsheet_montage.py"
            assert export[2] == str(output / "registration.json") and export[-2:] == ["--stage", "bspline"]
    finally:
        root.destroy()


def test_large_volume_navigation_and_stale_read(acquisition, monkeypatch, tk_display, tmp_path):
    import threading
    import time
    import tkinter as tk
    from lightsheet import viewer
    from lightsheet.slice_loader import SliceLoader
    from lightsheet.slice_cache import open_fit_cache, prepare_fit_cache

    with h5py.File(acquisition, "r+") as file:
        _write_level(file, 2, (1, 2, 2))
    monkeypatch.setattr(viewer, "NAVIGATION_BYTES", 8)
    monkeypatch.setattr(viewer, "open_fit_cache", lambda volume: open_fit_cache(volume, tmp_path))
    read_started, release = threading.Event(), threading.Event()
    read = SliceLoader._read

    def slow_read(loader, request, stopped):
        if request[0][:2] == (0, 0):
            read_started.set()
            assert release.wait(5)
        return read(loader, request, stopped)

    monkeypatch.setattr(SliceLoader, "_read", slow_read)
    root = tk.Toplevel(tk_display)

    def until(condition):
        deadline = time.monotonic() + 5
        while not condition():
            root.update()
            assert time.monotonic() < deadline
            time.sleep(.002)

    try:
        with h5py.File(acquisition, "r") as file:
            vol = ims.ImsVolume(file, 0)
            prepare_fit_cache(vol, tmp_path)
            view = viewer.VolumeViewer(root, vol)
            root.update()
            assert view.level == 1
            bar = view.slider
            for name in ("<Button-1>", "<B1-Motion>", "<ButtonRelease-1>"):
                bar.event_generate(name, x=bar.winfo_width()-1, y=bar.winfo_height()//2)
                root.update()
                assert view.xyz[1] == 6
                assert view.level == 1
                np.testing.assert_equal(view.raw_planes[0], vol.plane(0, 1, 2, level=1))
            view._actual_pixels()
            until(read_started.is_set)
            assert view.level == 1 and "Showing:" in view.status.get()
            view.selector.current(1)
            view._select(None)
            view.orientation.set("YZ")
            view._show_orientation()
            view._actual_pixels()
            assert "Ch2" in view.status.get() and not view.axes[0].get_visible()
            release.set()
            until(lambda: view.loader.pending is None and view.level == 0)
            assert view.channel == 2 and view.orientation.get() == "YZ"
            np.testing.assert_equal(view.raw_planes[0], vol.plane(2, 0, view.xyz[0]))
            assert "intensity 20264" in view.status.get()
            assert "Loading" not in view.status.get()
    finally:
        release.set()
        root.destroy()
