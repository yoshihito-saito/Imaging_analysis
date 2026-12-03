import json
from types import SimpleNamespace

import numpy as np
import pytest

from lightsheet.atlas_overlay import AtlasOverlay


def test_overlay_plane_order_mask_and_native_centers(tmp_path):
    source = tmp_path / "specimen.ims"
    source.write_bytes(b"sample")
    bounds = [[100, 460], [-50, 230], [400, 500]]
    volume = SimpleNamespace(path=source, native_xyz=(9, 7, 5), level_sizes={2: [4, 3, 2]},
                             calibrated=True, bounds=bounds)
    labels = np.zeros((2, 3, 4), dtype=np.uint16)
    labels[1, 1, 3] = 77
    mask = np.ones_like(labels, dtype=bool)
    mask[:, 2] = False
    labels[:, 2] = 99
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "observed.npy", mask)
    record = dict(specimen=dict(name=source.name, bytes=6, channel=1, native_xyz=[9, 7, 5],
                                level=2, grid_xyz=[4, 3, 2], bounds_um=bounds),
                  labels=dict(affine="labels.npy"), names={"77": "marker"})
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(record))
    overlay = AtlasOverlay(path, volume)
    xyz = overlay.position((8, 3, 4))
    np.testing.assert_array_equal(xyz, [3, 1, 1])
    assert overlay.describe("affine", xyz) == "marker (ID 77)"
    assert overlay.describe("affine", (3, 2, 1)) == "Outside estimated tissue"
    assert overlay.describe("affine", (0, 0, 0)) == "No atlas label"
    for normal, idx, rc in [(2, 1, (1, 3)), (1, 1, (1, 3)), (0, 3, (1, 1))]:
        edges = overlay.edges("affine", normal, idx)
        assert edges[rc][3] > 0
    assert not np.any(overlay.edges("affine", 2, 1)[2])
    volume.bounds = np.array(bounds) + 1
    with pytest.raises(ValueError, match="geometry"):
        AtlasOverlay(path, volume)


def test_atlas_orientation_and_physical_origin():
    pytest.importorskip("SimpleITK")
    from lightsheet.atlas_registration import orient_atlas, _image, _moments

    src = np.zeros((5, 7, 3), dtype=np.uint16)
    src[4, 1, 0] = 77
    ordered = orient_atlas(src, (-3, 2, 1))
    assert ordered.shape == (3, 7, 5) and ordered[2, 1, 4] == 77
    with pytest.raises(ValueError, match="signed permutation"):
        orient_atlas(src, (1, 1, 3))
    pitch = np.array([.1, .2, .3])
    origin = np.array([1., -2., 3.])
    img = _image(ordered, pitch, origin)
    assert img.GetPixel(4, 1, 2) == 77
    np.testing.assert_allclose(img.TransformIndexToPhysicalPoint((4, 1, 2)), [1.4, -1.8, 3.6])
    mask = np.zeros((9, 9, 13), bool)
    mask[4, 8, 8:13] = True
    center, spread = _moments(mask, pitch, origin)
    np.testing.assert_allclose(center, [2., -.4, 4.2])
    np.testing.assert_allclose(spread, [.2, 0, 0])


def test_foreground_with_a_clipped_face_and_distant_speck():
    pytest.importorskip("SimpleITK")
    from lightsheet.atlas_registration import _foreground, _prepare_image

    z, y, x = np.indices((49, 53, 57))
    tissue = ((z - 24) / 17)**2 + ((y - 30) / 19)**2 + (x / 26)**2 < 1
    img = np.where(tissue, 40 + y + x, 0).astype(np.uint16)
    img[3:6, 2:5, 50:53] = 200
    mask = _foreground(img)
    assert mask.shape == img.shape
    assert mask[24, 30, 0] and mask[24, 30, 14]
    assert not mask[4, 4, 52] and not mask[24, 30, 55]
    prepared = _prepare_image(img, mask)
    assert prepared.dtype == np.uint8
    assert prepared[24, 30, 14] > prepared[24, 30, 0] > 0
    assert not np.any(prepared[~mask])


def test_hemisphere_follows_physical_midline_in_both_grids():
    pytest.importorskip("SimpleITK")
    from lightsheet.atlas_registration import hemisphere_xy

    shape = (3, 5, 7)
    # X centers are 1, 1.5, ..., 4 mm. Y centers are 0, 2, ..., 8 mm.
    args = (shape, [.5, 2, 1], [1, 0, 3], [[2, 2], [6, 3]])
    high = hemisphere_xy(*args, "high-x")
    np.testing.assert_array_equal(high.argmax(axis=1), [2, 2, 3, 4, 4])
    np.testing.assert_array_equal(~high, hemisphere_xy(*args, "low-x"))
    other = hemisphere_xy(shape, [.25, 1, 1], [1.5, 2, 0], [[2, 2], [6, 2.5]], "high-x")
    np.testing.assert_array_equal(other.argmax(axis=1), [2, 3, 3, 4, 4])
    with pytest.raises(ValueError, match="ordered"):
        hemisphere_xy(shape, [1]*3, [0]*3, [[2, 2], [2, 3]], "high-x")


def test_native_whs_reorientation_and_world_mapping(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    from lightsheet.atlas_registration import read_waxholm
    raw = np.zeros((3, 5, 7), dtype=np.uint16)
    raw[2, 1, 4] = 91
    img = sitk.GetImageFromArray(raw)
    img.SetSpacing((.25, .5, 1.0))
    img.SetOrigin((3., 5., -2.))
    img.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
    a, b = tmp_path / "mri.nii.gz", tmp_path / "regions.nii.gz"
    sitk.WriteImage(img, str(a))
    sitk.WriteImage(img, str(b))
    mri, labels, pitch, meta = read_waxholm(a, b)
    assert mri[0, 3, 4] == labels[0, 3, 4] == 91
    xyz = np.array([4, 3, 0])*pitch
    ras = np.asarray(meta["oriented_mm_to_native_ras_mm"]) @ [*xyz, 1]
    np.testing.assert_allclose(ras[:3], [-2., -4.5, 0.])
    assert meta["midsagittal_x_mm"] == 3.
    img.SetOrigin((3.1, 5., -2.))
    sitk.WriteImage(img, str(b))
    with pytest.raises(ValueError, match="physical grid"):
        read_waxholm(a, b)


def test_tilted_manual_midline_roundtrip_and_mask(tmp_path):
    from lightsheet.midline import midline_record, right_domain, save_midline, validate_midline
    vol = SimpleNamespace(path=tmp_path / "a.ims", native_xyz=(15, 9, 7), calibrated=True,
                          bounds=np.array([[0, 15000], [0, 9000], [0, 7000]]))
    lines = [[1., 2., 1., 4., 3.], [3., 4., 1., 4., 3.]]
    record = midline_record(vol, lines)
    path = tmp_path / "midline.json"
    save_midline(path, record, vol)
    saved = validate_midline(json.loads(path.read_text()), vol)
    mask = right_domain((3, 3, 8), np.ones(3), np.ones(3), saved)
    # At Z=1, thresholds at Y=1,2,3 are X=2,3,4. At Z=3 all are X=4.
    np.testing.assert_array_equal(mask[0].argmax(axis=1), [1, 2, 3])
    np.testing.assert_array_equal(mask[2].argmax(axis=1), [3, 3, 3])
    with pytest.raises(ValueError, match="distinct depths"):
        save_midline(path, midline_record(vol, [[1, 2, 3, 6, 3]]), vol)
    assert json.loads(path.read_text()) == record
    with pytest.raises(ValueError, match="acquisition"):
        validate_midline(dict(record, specimen="other.ims"), vol)
