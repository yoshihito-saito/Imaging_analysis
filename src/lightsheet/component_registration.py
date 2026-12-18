"""Measure connected tissue pieces in Ch2 for the damage review."""
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu


def pieces(mask, pitch, min_area=.25):
    groups, n = ndimage.label(mask)
    sizes = np.bincount(groups.ravel(), minlength=n+1)
    keep = np.flatnonzero(sizes[1:]*pitch**2 >= min_area)+1
    lut = np.zeros(len(sizes), dtype=np.uint16)
    lut[keep] = np.arange(1, len(keep)+1)
    return lut[groups]


def optical_pieces(plane, pitch):
    """Three estimates of Ch2 tissue in log intensity without using atlas labels."""
    log_image = ndimage.gaussian_filter(np.log1p(np.maximum(plane, 0).astype("f4")), .052/pitch)
    if np.ptp(log_image) < 1.e-5:
        raise ValueError("Empty or constant optical plane.")
    cutoff = threshold_otsu(log_image)
    out = []
    for level in (cutoff-.22, cutoff, cutoff+.22):
        mask = ndimage.binary_opening(log_image > level, iterations=max(1, round(.045/pitch)))
        out.append(pieces(ndimage.binary_fill_holes(mask), pitch))
    return out, [float(np.expm1(level)) for level in (cutoff-.22, cutoff, cutoff+.22)]
