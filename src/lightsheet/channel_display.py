"""Display-only channel windows and additive false color."""

import numpy as np


def display_limits(low, high, channel_number):
    """Give the second display channel a gentler default gain."""
    span = max(float(high - low), 1)
    return float(low), float(low + span * (1.5 if channel_number == 2 else 1))


def auto_window(planes, channel_number=1):
    samples = np.concatenate([plane[::4, ::4].ravel() for plane in planes])
    low, high = np.percentile(samples, [1, 99.5])
    return display_limits(low, high, channel_number)


def channel_rgb(layers):
    """Sum independently windowed signals in RGB, clipping only the display."""
    output = np.zeros((*layers[0][0].shape, 3), dtype=np.uint8)
    occupied = set()
    for plane, (low, high), color in layers:
        integer_lut = plane.dtype.kind == "u" and plane.dtype.itemsize <= 2
        values = (np.arange(np.iinfo(plane.dtype).max + 1, dtype=np.float64) if integer_lut
                  else plane.astype(np.float64, copy=False))
        intensity = np.rint(np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        if integer_lut:
            intensity = intensity[plane]
        for component, weight in enumerate(bytes.fromhex(color[1:])):
            if weight == 0:
                continue
            tinted = intensity
            if weight != 255:
                ramp = np.rint(np.arange(256) * (weight / 255)).astype(np.uint8)
                tinted = ramp[intensity]
            if component in occupied:
                output[..., component] = np.minimum(output[..., component].astype(np.uint16) + tinted, 255)
            else:
                output[..., component] = tinted
                occupied.add(component)
    return output
