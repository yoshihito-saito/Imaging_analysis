import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.channel_display import auto_window
from lightsheet.coronal_montage import (
    _draw_sheet, _focus, _midline_at_site, make_montage, sagittal_positions, section_extent, section_rgb, specimen_samples,
)


@pytest.mark.parametrize("flip", [False, True])
def test_frontal_onset_keeps_mixed_bulb_sections(flip):
    labels = np.zeros((6, 16, 7), dtype="u2")
    labels[:, :7, 3] = 66
    labels[2, 4:6, 2] = 401
    labels[3, 5:9, 4] = 77
    labels[2, 9:14, 3] = 442
    labels[4, 12:, 3] = 5  # Cerebellum can coexist with posterior cortex.
    labels[3, 14:, 3] = 47  # Hindbrain-only tail.
    if flip:
        labels = labels[:, ::-1, :]
    start, stop = section_extent(labels, flip)
    assert (start, stop) == ((11, 2) if flip else (4, 13))
    assert {66, 401} <= set(np.unique(labels[:, start, :]))
    assert {442, 5} <= set(np.unique(labels[:, stop, :]))
    assert 442 not in labels[:, stop+(-1 if flip else 1), :]
    with pytest.raises(ValueError, match="Missing"):
        section_extent(np.zeros_like(labels), flip)


def test_isolated_atlas_labels_do_not_extend_either_endpoint():
    labels = np.zeros((3, 20, 4), dtype="u2")
    labels[:, 3:10, :2] = 401
    labels[:, 9:15, 2:] = 442
    labels[1, 0, 2] = 401
    labels[0, 18, 1] = 442
    assert section_extent(labels, False) == (3, 14)
    assert section_extent(labels[:, ::-1, :], True) == (16, 5)


@pytest.mark.parametrize("sagittal", [False, True])
def test_specimen_sampling_preserves_source_geometry(sagittal):
    z, y, x = np.mgrid[:9, :13, :15]
    raw = (1000*z+20*y+x).astype("f4")
    ids = (x+100*y+2000*z).astype("u2")
    source_origin, pitch = np.array([.2, .3, .4]), np.array([.032, .033, .034])
    out_origin = source_origin + [3*pitch[0], 10*pitch[1], 0]
    spacing = np.array([.05, .032, .032] if sagittal else [.032, .05, .032])
    signs = np.array([1, -1, 1])
    grid = (out_origin, spacing, [6, 6, 6], signs)
    signal = specimen_samples(raw, source_origin, pitch, grid)
    regions = specimen_samples(ids, source_origin, pitch, grid, nearest=True)
    for xyz in ([0, 0, 0], [4, 2, 1], [3, 5, 4]):
        local = (out_origin + signs*spacing*xyz - source_origin)/pitch
        px, py, pz = local
        np.testing.assert_allclose(signal[tuple(xyz[::-1])], px+20*py+1000*pz, atol=.001)
        assert regions[tuple(xyz[::-1])] == ids[tuple(np.floor(local+.5).astype(int)[::-1])]


@pytest.mark.parametrize("increasing", [False, True])
def test_native_midline_at_focus_and_both_play_orders(tmp_path, monkeypatch, increasing):
    xs = .1+np.arange(40)*.032
    site = [.61, 1.5, .32]
    def transform(args, log):
        points = np.loadtxt(tmp_path/"points.txt", skiprows=2)
        np.testing.assert_allclose(points[:, 1:], np.broadcast_to(site[1:], (len(xs), 2)))
        q = (points[:, 0]-.7) * (1 if increasing else -1) + .1*points[:, 1] + 2
        (tmp_path/"outputpoints.txt").write_text("\n".join(f"OutputPoint = [ {v:.8f} 0 0 ]" for v in q))
    monkeypatch.setattr("lightsheet.coronal_montage._run", transform)
    mid, inc = _midline_at_site(tmp_path, "bspline", 2.15, site, xs, None, tmp_path)
    assert inc == increasing and mid == pytest.approx(.7)
    for outer in (.19, 1.28):
        series = sagittal_positions(mid, outer, .05)
        assert series[-1] == mid
        np.testing.assert_allclose(np.diff(abs(series-mid)), -.05)


def test_injection_focus_excludes_bulb_and_missing_tissue():
    data = np.zeros((10, 20, 20), dtype="u2")
    ids = np.zeros_like(data)
    observed = np.ones_like(data, dtype=bool)
    data[2:7, 5:12, 3:8] = 4000
    data[:, :, :2] = 65000
    ids[:, :, :2] = 65
    data[:, :, 16:] = 65535
    observed[:, :, 16:] = False
    focus, mass, threshold = _focus(data, observed, ids, [64,65,66], slice(3, 19), np.zeros(3), np.ones(3))
    assert threshold == 4000 and 3 <= focus[0] < 8 and 5 <= focus[1] < 12 and 2 <= focus[2] < 7
    assert mass[5:].sum() == 0


def test_sheet_preserves_fluorescence_in_bulb_and_cerebellum_and_draws_thin_borders(tmp_path):
    raw = np.full((20, 40), 100, dtype="u2")
    ids = np.full(raw.shape, 77, dtype="u2")
    ids[:, 10:20] = 33
    for i, region in enumerate([64, 65, 66, 4, 5]):
        ids[2:5, 1+6*i:4+6*i] = region
    observed = np.ones(raw.shape, dtype=bool)
    observed[14:, :] = False
    windows = [dict(limits=(0, 255), color="#00ff00"), dict(limits=(0, 255), color="#0000ff")]
    rgb = section_rgb([raw, raw//2], ids, observed, (), windows)
    for i in range(5):
        np.testing.assert_equal(rgb[3, 2+6*i], [0,100,50])  # Retained region interior.
        np.testing.assert_equal(rgb[3, 1+6*i], [153,152,52])  # Label boundary.
    np.testing.assert_equal(rgb[6, 9:12], [[0,100,50],[153,152,52],[0,100,50]])
    np.testing.assert_equal(rgb[16, 10], [0,100,50])  # Original fluorescence outside the fit mask.
    p = tmp_path/"sheet.png"
    signals = [np.stack([values]*3, axis=1) for values in (raw, raw//2)]
    stats = _draw_sheet(p, signals, np.stack([ids]*3, axis=1), np.stack([observed]*3, axis=1),
                        [64,65,66], windows, np.array([.10, .05, 0]), .1, "Y")
    assert stats["sections"] == 3 and stats["bulb_pixels"] == [27]*3
    assert stats["cerebellum_pixels"] == [18]*3
    assert stats["hidden_bulb_pixels"] == stats["hidden_cerebellum_pixels"] == [0]*3
    with Image.open(p) as sheet:
        for i in range(3):
            x0 = i%stats["columns"]*44
            z0 = i//stats["columns"]*42
            np.testing.assert_array_equal(np.asarray(sheet)[z0:z0+20, x0:x0+40], rgb)
    lo, hi = auto_window([raw], 1)
    np.testing.assert_allclose(auto_window([raw], 2), [lo, lo+1.5*(hi-lo)])


def test_review_for_different_fit_rejected_before_reading_ims(tmp_path):
    manifest = tmp_path/"registration.json"
    manifest.write_text(json.dumps({"atlas": {"orientation": "RPI"}, "labels": {"bspline": "ids.npy"}}))
    review = tmp_path/"review.json"
    review.write_text(json.dumps({"fit": str(tmp_path/"different.json"), "stage": "bspline",
                                  "space": "specimen physical mm"}))
    with pytest.raises(ValueError, match="same specimen fit"):
        make_montage(manifest, tmp_path/"montage", tmp_path/"transformix", outline_review=review)
