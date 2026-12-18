import json
import os

import numpy as np
import pytest
import tifffile

h5py = pytest.importorskip("h5py")
nib = pytest.importorskip("nibabel")
from lightsheet import lightsheet_reg as reg


def make_atlas(folder, shape):
    folder.mkdir()
    x, y, z = np.indices(shape)
    radius = ((x-0.47*shape[0])/(0.40*shape[0]))**2
    radius += ((y-0.52*shape[1])/(0.39*shape[1]))**2 + ((z-0.48*shape[2])/(0.36*shape[2]))**2
    ids = np.where(radius < 1, 4, 0).astype("u2")
    ids[(radius < 0.48) & (z < shape[2]*0.45)] = 9
    ids[(radius < 1) & (x < shape[0]*0.23)] = 76
    signal = np.where(ids, 1000 + 1800*np.maximum(0, 1-radius) + 100*np.cos(x/3)
                      + 75*np.cos(y/5) + 60*np.cos(z/4) + 800*(ids == 9), 10).astype("u2")
    affine = np.diag([reg.PITCH_UM/1000]*3 + [1])
    affine[:3, 3] = -affine[0, 0] * (np.array(shape)//2)
    for filename, data in ((reg.MRI, signal), (reg.ANNOTATION, ids)):
        img = nib.Nifti1Image(data, affine)
        img.header.set_xyzt_units("mm")
        nib.save(img, folder / filename)
    (folder / reg.TABLE).write_text('0 0 0 0 0 0 0 "background"\n4 0 5 1 1 1 0 "test A"\n'
            '9 1 0 5 1 1 0 "test B"\n76 4 3 2 1 1 0 "spinal trigeminal tract"\n')
    return ids, signal


def make_ims(path, signal_zyx, pitch_xyz):
    shape = signal_zyx.shape
    with h5py.File(path, "w") as f:
        image = f.create_group("DataSetInfo/Image")
        image.attrs["Unit"] = np.bytes_("um")
        for i, (axis, n) in enumerate(zip("XYZ", shape[::-1])):
            image.attrs[axis] = np.bytes_(str(n))
            image.attrs[f"ExtMin{i}"] = np.bytes_(str(i*100))
            image.attrs[f"ExtMax{i}"] = np.bytes_(str(i*100 + n*pitch_xyz[i]))
        for channel in (0, 1):
            g = f.create_group(f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {channel}")
            for axis, n in zip("ZYX", shape):
                g.attrs["ImageSize"+axis] = np.bytes_(str(n))
            ds = g.create_dataset("Data", shape=np.array(shape)+1, dtype="u2", fillvalue=65535)
            ds[:shape[0], :shape[1], :shape[2]] = signal_zyx if channel == 1 else 0


def test_atlas_exclusion_and_native_sides(tmp_path):
    src = tmp_path / "native"
    ids, signal = make_atlas(src, (24, 27, 20))
    dest = reg.prepare_atlas(src, tmp_path / "cache")
    out = lambda name: tifffile.imread(dest / (name+".tiff")).transpose(2, 0, 1)[::-1, ::-1, ::-1]
    keep = (ids > 0) & (ids != 76)
    np.testing.assert_array_equal(out("annotation"), np.where(keep, ids, 0))
    np.testing.assert_array_equal(out("reference"), np.where(keep, signal, 0))
    sides = np.where(np.arange(24)[:, None, None] > 12, 2, 1)
    np.testing.assert_array_equal(out("hemispheres"), np.where(keep, sides, 0))
    assert json.loads((dest / "source.json").read_text())["excluded_voxels"] == np.sum(ids == 76)
    np.testing.assert_equal(np.asanyarray(nib.load(src/reg.ANNOTATION).dataobj), ids)
    with pytest.raises(FileExistsError):
        reg.prepare_atlas(src, dest.parent)
    table = src / reg.TABLE
    table.write_text(table.read_text().replace("spinal trigeminal tract", "other region"))
    with pytest.raises(ValueError, match="ID 76"):
        reg.prepare_atlas(src, tmp_path / "other")


def test_ims_physical_resampling_and_label_lookup(tmp_path):
    p = reg.PITCH_UM
    ims, out = tmp_path / "test.ims", tmp_path / "structural.tiff"
    z, y, x = np.indices((6, 5, 8))
    make_ims(ims, (100*z + 10*y + 2*x).astype("u2"), [p/2, p, 2*p])
    geo = reg.export_structural(ims, out)
    data = tifffile.imread(out)
    assert data.shape == (12, 5, 4)
    assert data[3, 2, 1] == 150  # native centre indices (2.5, 2, 1.25)
    points = np.array([[0, 0, 0], [7, 4, 5], [3, 2, 1]])
    labels = np.arange(data.size).reshape(data.shape)
    np.testing.assert_equal(reg.native_label_ids(labels, geo, points),
                            [labels[1, 0, 0], labels[11, 4, 3], labels[3, 2, 1]])
    with pytest.raises(ValueError, match="in-bounds"):
        reg.native_label_ids(labels, geo, [-1, 0, 0])
    with pytest.raises(ValueError, match="Channel 7"):
        reg.export_structural(ims, tmp_path / "other.tif", channel=7)
    with pytest.raises(ValueError, match="origin"):
        reg._orientation("lap")


def test_stock_brainreg_on_asymmetric_specimen(tmp_path):
    pytest.importorskip("brainreg")
    ids, signal = make_atlas(tmp_path / "native", (70, 80, 64))
    cache = tmp_path / "cache"
    reg.prepare_atlas(tmp_path / "native", cache)
    ims = tmp_path / "phantom.ims"
    make_ims(ims, np.where(ids == 76, 0, signal).T, [reg.PITCH_UM]*3)
    run = tmp_path / "fit"
    result = reg.fit(ims, run, cache, "ipl", n_free_cpus=max(1, (os.cpu_count() or 2)-2))
    fitted = tifffile.imread(result)
    # Known interior points on opposite sides of the internal boundary.
    assert fitted[24, 42, 32] == 9
    assert fitted[37, 42, 32] == 4
    assert set(np.unique(fitted)) == {0, 4, 9}
    assert json.loads((run/"registration.json").read_text())["status"] == "complete"
    assert (run/"brainreg/niftyreg/control_point_file.nii").is_file()
