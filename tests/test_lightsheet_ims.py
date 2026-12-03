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
