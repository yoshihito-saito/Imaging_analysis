import numpy as np
import pytest
from scipy import ndimage

from lightsheet.volume_display import VolumeDisplay, render_volume


class TestVolumeSource:
    __test__ = False
    calibrated = True
    bounds = np.array([[0, 23], [4, 42], [0, 33]])

    def __init__(self):
        self.data = np.full((11, 19, 23), 100, dtype=np.uint16)
        self.data[5, 9, 11] = 2100

    def overview(self, channel):
        return 0, self.data


def test_background_preserves_peak_and_matches_volume_in_every_plane():
    source = TestVolumeSource()
    display = VolumeDisplay(source)
    original = source.data.copy()
    radius = 12
    field = display.background(0, radius)
    corrected = display.correct_plane(original[5], 0, radius, original.shape[::-1], 2, 5, 0, 0)
    assert corrected[9, 11] > 1990 and corrected[0, 0] == 0
    assert display.background(0, radius) is field
    # An asymmetric, non-constant field checks the trilinear mapping for cropped XZ/YZ too.
    z, y, x = np.indices(field.shape, dtype=np.float32)
    display.field = 3 * z + 2 * y + x
    full_field = ndimage.zoom(display.field, np.array(original.shape) / field.shape, order=1,
                              grid_mode=True, mode="nearest", prefilter=False)
    for normal in (0, 1, 2):
        index = 4
        raw = original.take(index, axis=2-normal)[2:7, 3:9]
        actual = display.correct_plane(raw, 0, radius, original.shape[::-1], normal, index, 2, 3)
        expected = (original - full_field).take(index, axis=2-normal)[2:7, 3:9]
        np.testing.assert_allclose(actual, expected, atol=1e-5)
    assert display.texture(0, radius).dtype == np.uint8
    np.testing.assert_equal(source.data, original)


def test_small_radius_matches_rolling_ball_on_resolved_preview(monkeypatch):
    from skimage.restoration import rolling_ball

    monkeypatch.setattr("lightsheet.volume_display.BACKGROUND_GRID_TARGET", 64)
    source = TestVolumeSource()
    z, y, x = np.indices(source.data.shape)
    source.data[:] += (4 * x + 3 * y + z).astype(np.uint16)
    original = source.data.copy()
    radius = 4
    pitch = np.array([3, 2, 1])
    # Independent physical kernel on this anisotropic ZYX grid.
    dz, dy, dx = np.ogrid[-1:2, -2:3, -4:5]
    r2 = ((3 * dz)**2 + (2 * dy)**2 + dx**2) / radius**2
    height = (radius / pitch).mean() * np.ptp(np.percentile(original, [1, 99])) / 255
    kernel = np.where(r2 <= 1, height * np.sqrt(np.maximum(1 - r2, 0)), np.inf)
    expected = rolling_ball(original.astype(np.float32), kernel=kernel)
    display = VolumeDisplay(source)
    np.testing.assert_array_equal(display.background(0, radius), expected)
    actual = display.texture(0, radius, (0, 255), threshold=2)
    corrected = np.maximum(original - expected, 0)
    np.testing.assert_array_equal(actual, np.where(corrected < 2, 0, corrected).clip(0, 255).astype(np.uint8))
    np.testing.assert_array_equal(source.data, original)
    with pytest.raises(ValueError, match="preview resolution"):
        display.background(0, 2)


def test_volumetric_depth_order_rotation_and_zoom():
    tex = np.zeros((41, 45, 49), dtype=np.uint8)
    extent = np.array(tex.shape) * [1.5, 1, 1]
    tex[12:20, 4:15, 30:40] = 255
    tex[12:20, 28:39, 30:40] = 110

    def render(yaw=0, zoom=1):
        return render_volume(tex, extent, yaw, 0, zoom, 18, (96, 96))

    image = render()
    row, col = np.argwhere(image > 10).mean(axis=0)
    assert row < 48 and col > 48
    enlarged = np.argwhere(render(zoom=1.6) > 10).mean(axis=0)
    assert enlarged[0] < row and enlarged[1] > col
    reverse = render(yaw=180)
    assert np.argwhere(reverse > 10).mean(axis=0)[1] < 48
    assert reverse.max() < image.max()  # Dim tissue in front attenuates the bright slab.
    assert not render_volume(np.zeros_like(tex), extent, 15, 25, 1, 10, (33, 45)).any()


def test_threshold_uses_corrected_counts_before_display_mapping():
    source = TestVolumeSource()
    source.data[4, 5, 2:5] = [109, 110, 111]
    original = source.data.copy()
    display = VolumeDisplay(source)
    display.background(0, 12).fill(100)
    baseline = display.texture(0, 12, (-10, 40))
    filtered = display.texture(0, 12, (-10, 40), threshold=10)
    np.testing.assert_array_equal(filtered[4, 5, 2:5], [0, baseline[4, 5, 3], baseline[4, 5, 4]])
    assert 0 < filtered[4, 5, 3] < filtered[4, 5, 4]
    assert not display.texture(0, 12, (-10, 40), threshold=3000).any()
    np.testing.assert_array_equal(display.texture(0, 12, (-10, 40), threshold=0), baseline)
    np.testing.assert_array_equal(source.data, original)
    source.data[:] = np.arange(source.data.size, dtype=np.uint16).reshape(source.data.shape)
    cutoff = np.percentile(source.data[::3, ::3, ::3], 95)
    automatic = display.texture(0, None, threshold="auto")
    assert display.texture_cutoff == cutoff
    np.testing.assert_array_equal(automatic, display.texture(0, None, threshold=cutoff))
    for invalid in ("nan", -1, "oops"):
        with pytest.raises(ValueError, match="threshold"):
            display.texture(0, None, threshold=invalid)
