"""Manual specimen midlines in calibrated acquisition coordinates, in mm."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def midline_record(volume, lines):
    return dict(specimen=volume.path.name, native_xyz=list(volume.native_xyz),
                bounds_um=volume.bounds.tolist(), lines_y_xz_xz_mm=lines)


def validate_midline(record, volume):
    if (not volume.calibrated or record.get("specimen") != volume.path.name or
            not np.array_equal(record.get("native_xyz"), volume.native_xyz) or
            not np.array_equal(record.get("bounds_um"), volume.bounds)):
        raise ValueError("The midline must belong to this calibrated acquisition.")
    lines = np.asarray(record.get("lines_y_xz_xz_mm"), dtype=float)
    if (lines.ndim != 2 or lines.shape[1] != 5 or not len(lines) or
            not np.isfinite(lines).all() or np.any(np.diff(lines[:, 0]) <= 0) or
            np.any(np.isclose(lines[:, 2], lines[:, 4]))):
        raise ValueError("Mark two points at distinct depths on at least one section.")
    bounds = volume.bounds[[1, 0, 2, 0, 2]] / 1000
    if np.any(lines < bounds[:, 0]) or np.any(lines > bounds[:, 1]):
        raise ValueError("Midline coordinates lie outside the specimen.")
    return lines


def midline_x(lines, y, z):
    """Interpolate X along depth and then between marked Y sections."""
    y0, x1, z1, x2, z2 = np.asarray(lines, dtype=float).T
    slope = (x2 - x1) / (z2 - z1)
    return np.interp(y, y0, x1 - slope * z1) + z * np.interp(y, y0, slope)


def right_domain(shape, pitch, origin, lines):
    z, y, x = [o + np.arange(n) * step for n, step, o in zip(shape, pitch[::-1], origin[::-1])]
    boundary = midline_x(lines, y[None, :], z[:, None])
    return x >= boundary[..., None]


def save_midline(path, record, volume):
    validate_midline(record, volume)
    path = Path(path)
    with NamedTemporaryFile("w", suffix=".tmp", dir=path.parent, encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
        json.dump(record, f, indent=2)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
