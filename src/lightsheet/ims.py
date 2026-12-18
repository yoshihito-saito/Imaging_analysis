"""Read the stitched, single-time-point Imaris export produced by LifeCanvas."""

from __future__ import annotations

import math
import re
from pathlib import Path

import h5py
import numpy as np


# Finest stored level that fits one decoded channel in this much RAM.
OVERVIEW_BYTES = 48 * 1024**2
# At most one neighborhood per plane orientation, in session memory only.
SLAB_BYTES = 16 * 1024**2


def ims_path(path: Path) -> Path:
    if path.is_dir():
        files = sorted(path.glob("*.ims"))
        if len(files) != 1:
            raise ValueError(f"Expected one .ims in {path}, found {len(files)}. Select one acquisition folder or .ims file.")
        return files[0]
    return path


def _attr(group, name):
    value = group.attrs[name]
    return np.asarray(value).tobytes().rstrip(b"\0").decode("utf-8")


def _shape(group):
    return tuple(int(_attr(group, "ImageSize" + axis)) for axis in "ZYX")


def _calibration(image):
    """Return XYZ outer bounds in micrometres, or None for unknown calibration."""
    try:
        unit = _attr(image, "Unit").strip().lower()
        factor = {"um": 1, "µm": 1, "μm": 1, "mm": 1000, "nm": 0.001, "m": 1e6}[unit]
        bounds = np.array([[float(_attr(image, f"Ext{end}{i}")) for end in ("Min", "Max")]
                           for i in range(3)]) * factor
    except (KeyError, ValueError):
        return None
    if np.all(np.isfinite(bounds)) and np.all(bounds[:, 1] > bounds[:, 0]):
        return bounds
    return None


def _channel_labels(folder, channels):
    labels = {c: f"Ch{c} (wavelength unknown)" for c in channels}
    notes = folder / "IMS_Notes.txt"
    if notes.is_file():
        for line in notes.read_text(encoding="utf-8-sig").splitlines():
            match = re.search(r"The folder (\S+) is represented as Ch(\d+)\b", line)
            if match and int(match[2]) in labels:
                labels[int(match[2])] = f"Ch{match[2]}  {match[1]}"
    return labels


class ImsVolume:
    """Metadata and read-only orthogonal sections of one selected pyramid level.

    The caller owns the open HDF5 file. Public positions are XYZ indices.
    """

    def __init__(self, file: h5py.File, level: int | None = None, *, slab_bytes=SLAB_BYTES):
        self.slab_bytes = slab_bytes
        self.path = Path(file.filename)
        pyramid = file["DataSet"]
        levels = sorted(int(key.removeprefix("ResolutionLevel ")) for key in pyramid)
        if level is not None and level not in levels:
            raise ValueError(f"Resolution level {level} is unavailable. Choose from {levels}.")
        if level is None:
            for level in levels:
                first = next(iter(pyramid[f"ResolutionLevel {level}/TimePoint 0"].values()))
                if math.prod(_shape(first)) * first["Data"].dtype.itemsize <= OVERVIEW_BYTES:
                    break
        self.level = level
        group = pyramid[f"ResolutionLevel {level}"]
        if set(group) != {"TimePoint 0"}:
            raise ValueError("Select a single-time-point LifeCanvas export.")
        timepoint = group["TimePoint 0"]
        channels = sorted(int(key.removeprefix("Channel ")) for key in timepoint)
        self.labels = _channel_labels(self.path.parent, channels)
        self.level_sizes = {}
        self._datasets = {}
        for number in levels:
            point = pyramid[f"ResolutionLevel {number}/TimePoint 0"]
            if set(point) != set(timepoint):
                raise ValueError(f"Mismatched channels in IMS level {number}.")
            datasets = {c: point[f"Channel {c}/Data"] for c in channels}
            shape = _shape(datasets[channels[0]].parent)
            for c, dataset in datasets.items():
                if (_shape(dataset.parent) != shape or dataset.ndim != 3
                        or any(n < 1 or n > d for n, d in zip(shape, dataset.shape))):
                    raise ValueError(f"Invalid logical image size in level {number}, Channel {c}.")
            self.level_sizes[number] = np.array(shape[::-1])
            self._datasets[number] = datasets
        self.datasets = self._datasets[level]
        self.size_xyz = self.level_sizes[level]
        self.shape_zyx = tuple(self.size_xyz[::-1])
        image = file["DataSetInfo/Image"]
        self.native_xyz = tuple(int(_attr(image, axis)) for axis in "XYZ")
        native_group = pyramid[f"ResolutionLevel 0/TimePoint 0/Channel {channels[0]}"]
        if _shape(native_group)[::-1] != self.native_xyz:
            raise ValueError("IMS level 0 dimensions disagree with DataSetInfo/Image.")
        bounds = _calibration(image)
        self.calibrated = bounds is not None
        if bounds is None:
            bounds = np.column_stack((-0.5 * np.ones(3), self.size_xyz - 0.5))
        self.bounds = bounds
        self.pitch = (bounds[:, 1] - bounds[:, 0]) / self.size_xyz
        self._channel = None
        self._data = None
        self._slabs = {}

    def level_within(self, channel, byte_limit):
        for level, size in self.level_sizes.items():
            dataset = self._datasets[level][channel]
            if math.prod(size) * dataset.dtype.itemsize <= byte_limit:
                return level
        return None

    def read_level(self, channel, level):
        size = self.level_sizes[level]
        return self._datasets[level][channel][tuple(slice(0, n) for n in size[::-1])]

    def overview(self, channel):
        """Read one complete logical channel at the finest level within the preview budget."""
        level = self.level_within(channel, OVERVIEW_BYTES)
        if level is not None:
            return level, self.read_level(channel, level)
        raise ValueError("This IMS has no stored level small enough for the 48 MiB volume preview.")

    def plane(self, channel: int, normal: int, index: int, *, level=None, region=None,
              cache_neighbors=False) -> np.ndarray:
        """Read a plane or a (row slice, column slice) region at the requested IMS level."""
        number = self.level if level is None else level
        size = self.level_sizes[number]
        if not 0 <= normal <= 2 or not 0 <= index < size[normal]:
            raise IndexError("Plane outside logical image bounds")
        crop = [slice(0, n) for n in size[::-1]]
        dataset = self._datasets[number][channel]
        if region is not None:
            axes = [i for i in range(3) if i != 2 - normal]
            rows, columns = region
            for axis, part in zip(axes, (rows, columns)):
                crop[axis] = slice(*part.indices(size[2 - axis]))
            if cache_neighbors and dataset.chunks and all(crop[a].step == 1 for a in axes):
                axis = 2 - normal
                plane_bytes = math.prod(crop[a].stop - crop[a].start for a in axes) * dataset.dtype.itemsize
                if 0 < plane_bytes <= self.slab_bytes // 2:
                    chunk = dataset.chunks[axis]
                    count = min(chunk, self.slab_bytes // plane_bytes)
                    chunk_start = index // chunk * chunk
                    first = chunk_start + (index - chunk_start) // count * count
                    crop[axis] = slice(first, min(first + count, chunk_start + chunk, size[normal]))
                    key = (channel, number, tuple((s.start, s.stop) for s in crop))
                    previous = self._slabs.get(normal)
                    if previous is None or previous[0] != key:
                        previous = key, dataset[tuple(crop)]
                        self._slabs[normal] = previous
                    section = [slice(None)] * 3
                    section[axis] = index - first
                    return previous[1][tuple(section)]
        elif number == self.level:
            if channel != self._channel:
                if math.prod(self.shape_zyx) * dataset.dtype.itemsize <= OVERVIEW_BYTES:
                    dataset = dataset[tuple(crop)]
                self._data = dataset
                self._channel = channel
            dataset = self._data
        crop[2 - normal] = index
        return dataset[tuple(crop)]
