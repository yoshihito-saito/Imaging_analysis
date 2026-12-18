"""Bounded IMS previews, display background estimation and volume ray casting."""

import math

import numpy as np
from scipy import ndimage

from .channel_display import display_limits


BACKGROUND_GRID_TARGET = 2_000_000


class VolumeDisplay:
    """Share the current channel's logical preview and background across 2D and 3D."""

    def __init__(self, volume):
        self.volume = volume
        extent = volume.bounds[:, 1] - volume.bounds[:, 0] if volume.calibrated else volume.native_xyz
        self.extent_zyx = np.asarray(extent, dtype=float)[::-1]
        self.channel = None
        self.radius = None
        self.field = None

    def load(self, channel):
        if self.channel != channel:
            self.level, self.data = self.volume.overview(channel)
            self.channel = channel
            self.field = self.radius = None
        return self.data

    def background(self, channel, radius):
        """Estimate one physically scaled 3D rolling-ball field on a coarse grid."""
        from skimage.restoration import rolling_ball

        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Enter a positive, finite rolling-ball radius.")
        raw = self.load(channel)
        if self.radius == radius:
            return self.field
        shape = np.array(raw.shape)
        preview_pitch = self.extent_zyx / shape
        if radius < max(preview_pitch):
            raise ValueError(f"Radius must be at least {math.ceil(max(preview_pitch))} at the preview resolution.")
        # Target about three coarse samples per radius; bound the working field.
        grid = np.minimum(shape, np.maximum(4, np.ceil(3 * self.extent_zyx / radius))).astype(int)
        reduction = min(1.0, (BACKGROUND_GRID_TARGET / math.prod(grid)) ** (1 / 3))
        grid = np.maximum(1, np.floor(grid * reduction).astype(int))
        pitch = self.extent_zyx / grid
        if radius < max(pitch):
            # The bounded IMS preview still resolves this radius.
            grid, pitch = shape, preview_pitch
        if np.array_equal(grid, shape):
            coarse = raw.astype(np.float32, copy=False)
        else:
            coarse = ndimage.zoom(raw, grid / shape, output=np.float32, order=1,
                                  grid_mode=True, mode="nearest", prefilter=False)
        radii = np.minimum(np.floor(radius / pitch), grid - 1).astype(int)
        offsets = np.ogrid[tuple(slice(-r, r + 1) for r in radii)]
        distance2 = sum((offset * step / radius) ** 2 for offset, step in zip(offsets, pitch))
        # Define the ball height in an 8-bit-equivalent intensity range, without clipping the input.
        low, high = np.percentile(coarse, [1, 99])
        height = np.mean(radius / pitch) * max(high - low, 1.0) / 255
        kernel = np.where(distance2 <= 1, height * np.sqrt(np.maximum(0, 1 - distance2)), np.inf)
        self.field = rolling_ball(coarse, kernel=kernel)
        self.radius = radius
        return self.field

    def correct_plane(self, data, channel, radius, size_xyz, normal, index, row, column):
        field = self.background(channel, radius)
        axis = 2 - normal
        ratio = np.array(field.shape) / np.asarray(size_xyz)[::-1]
        depth = np.clip((index + 0.5) * ratio[axis] - 0.5, 0, field.shape[axis] - 1)
        first = int(depth)
        weight = depth - first
        plane = (1 - weight) * field.take(first, axis=axis)
        if weight:
            plane += weight * field.take(first + 1, axis=axis)
        steps = np.delete(ratio, axis)
        estimate = ndimage.affine_transform(plane, np.diag(steps),
                                            offset=(np.array([row, column]) + 0.5) * steps - 0.5,
                                            output_shape=data.shape, order=1, mode="nearest", prefilter=False)
        return np.maximum(data - estimate, 0)

    def texture(self, channel, radius, limits=None, *, threshold=0, channel_number=1):
        """8-bit display transfer for 3D rendering. Source arrays remain untouched."""
        raw = self.load(channel)
        field = self.background(channel, radius) if radius is not None else None
        if field is None:
            values = raw.astype(np.float32)
        elif field.shape == raw.shape:
            values = np.subtract(raw, field, dtype=np.float32)
            np.maximum(values, 0, out=values)
        else:
            values = ndimage.zoom(field, np.array(raw.shape) / field.shape, order=1,
                                  grid_mode=True, mode="nearest", prefilter=False)
            np.subtract(raw, values, out=values)
            np.maximum(values, 0, out=values)
        sample = values[::3, ::3, ::3]
        if threshold == "auto":
            cutoff = float(np.percentile(sample.astype(np.float64), 95))
        else:
            try:
                cutoff = float(threshold)
            except (ValueError, TypeError):
                raise ValueError("Enter a nonnegative 3D threshold or auto.") from None
            if not np.isfinite(cutoff) or cutoff < 0:
                raise ValueError("Enter a nonnegative, finite 3D threshold or auto.")
        if limits is None:
            low, high = np.percentile(sample, [5, 99])
            low, high = display_limits(low, high, channel_number)
        else:
            low, high = limits
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError("Enter finite black and white levels with black below white.")
        rejected = values < cutoff if cutoff > 0 else None
        values -= low
        values *= 255 / (high - low)
        np.clip(values, 0, 255, out=values)
        if rejected is not None:
            values[rejected] = 0
        self.texture_limits = low, high
        self.texture_cutoff = cutoff
        return values.astype(np.uint8)


def camera_axes(yaw, elevation):
    """Camera right, down and ray directions expressed in physical XYZ."""
    a, b = np.deg2rad([yaw, elevation])
    right = np.array([np.cos(a), np.sin(a), 0])
    ray = np.array([-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])
    return right, np.cross(right, ray), ray


def render_volume(texture, extent_zyx, yaw, elevation, zoom, opacity, shape, fast=False):
    """Orthographic, front-to-back emission/absorption rendering on calibrated rays."""
    right, down, ray = camera_axes(yaw, elevation)
    extent_zyx = np.asarray(extent_zyx)
    diagonal = np.linalg.norm(extent_zyx)
    ray_length = abs(ray) @ extent_zyx[::-1]
    pitch = extent_zyx / texture.shape
    steps = max(2, min(96 if fast else 256, math.ceil(ray_length / min(pitch))))
    dz = ray_length / steps
    pixel = diagonal / (min(shape) * zoom)
    matrix = np.column_stack((ray[::-1] * dz, down[::-1] * pixel, right[::-1] * pixel)) / pitch[:, None]
    out_shape = (steps, *shape)
    offset = (np.array(texture.shape) - 1) / 2 - matrix @ ((np.array(out_shape) - 1) / 2)
    rays = ndimage.affine_transform(texture, matrix, offset=offset, output_shape=out_shape,
                                    order=1, mode="constant", cval=0, prefilter=False)
    gray = np.arange(256, dtype=np.float32) / 255
    transmission = np.exp(-opacity * gray ** 1.5 * dz / diagonal)
    emission = gray * (1 - transmission)
    remaining = np.ones(shape, dtype=np.float32)
    image = np.zeros(shape, dtype=np.float32)
    for layer in rays:
        image += remaining * emission[layer]
        remaining *= transmission[layer]
    # Encode linear emitted light for display on an sRGB screen.
    linear = np.clip(image, 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.rint(srgb * 255).astype(np.uint8)
