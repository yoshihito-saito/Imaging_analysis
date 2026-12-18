import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.ventricular_interface import dark_edge, detect, lateral_field


def test_edges_measure_polarity_and_decline_competing_walls():
    pitch = .04
    x = pitch*np.arange(-22, 23)
    falling = 8+74*expit((.22-x)/.025)
    assert abs(dark_edge(falling, pitch)-.22) < pitch
    assert dark_edge(falling[::-1], pitch) is None
    double = 82-72*(expit((x+.32)/.018)-expit((x+.05)/.018)+expit((x-.24)/.018))
    assert dark_edge(double, pitch) is None


def test_pull_uses_observed_wall_side_and_recovers_known_lateral_offset():
    pitch = .04
    shape = (32, 34, 137)
    x = np.arange(shape[2])
    caudate = (x <= 40) | (x >= 97)
    labels = np.broadcast_to(np.where(caudate,197,33), shape)
    # Both optical walls lie three voxels rightward of their atlas counterpart.
    profile = 8+74*(expit((43.5-x)/.5)+expit((x-99.5)/.5))
    raw = np.broadcast_to(profile, shape)
    points, shifts, report = detect(raw, labels, pitch)
    assert report["corroborated"] >= 8
    for side in (points[:,2] < 60, points[:,2] > 80):
        assert side.any()
        np.testing.assert_allclose(shifts[side], -.12, atol=.025)
    # Embed the thin measurement slab in tissue deeper than the 1.2 mm
    # external taper. Measurements right at an exposed face must stay fixed.
    support = np.ones((shape[0]+64, *shape[1:]), dtype=bool)
    support[[0,-1]] = False
    embedded_points = (points + [32,0,0])*pitch
    field, info = lateral_field(support.shape, pitch, support, support, embedded_points, shifts)
    assert info["bound"] < 1
    assert field[48,17,43] < -.07
    assert field[0,17,43] == 0
    assert np.all(1+np.diff(field, axis=2)/pitch > 0)
