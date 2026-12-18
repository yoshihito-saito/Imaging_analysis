"""Optional local, lossless copies of one stored IMS level for fast plane reads."""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


# Small 3D blocks keep a plane from touching a full volume in any orientation.
BLOCK_ZYX = (8, 8, 32)
CACHE_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "lightsheet-cache"


def fit_level(volume):
    required = np.maximum(1, np.asarray(volume.native_xyz) // 2)
    return max(n for n, size in volume.level_sizes.items() if np.all(size >= required))


def _identity(volume):
    stat = volume.path.stat()
    return dict(path=os.path.normcase(str(volume.path.absolute())), bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns, layout=1)


def _directory(root, identity):
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return Path(root) / digest


def _block_shape(size):
    return tuple(math.ceil(n / b) for n, b in zip(size, BLOCK_ZYX)) + BLOCK_ZYX


class FitCache:
    def __init__(self, directory, record):
        self.level = record["level"]
        self.size = tuple(record["shape_zyx"])
        shape = _block_shape(self.size)
        self.channels = {}
        for number, dtype in record["channels"].items():
            path = directory / f"channel-{number}.bin"
            if path.stat().st_size != math.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError(f"Incomplete slice cache: {path}")
            self.channels[int(number)] = np.memmap(path, dtype=dtype, mode="r", shape=shape)

    def plane(self, key):
        channel, level, normal, index, left, right, top, bottom = key
        if level != self.level:
            raise ValueError("Slice request differs from cached IMS level")
        axis = 2 - normal
        rows, cols = (i for i in range(3) if i != axis)
        bh, bw = BLOCK_ZYX[rows], BLOCK_ZYX[cols]
        blocks = [slice(top // bh, (bottom - 1) // bh + 1), slice(left // bw, (right - 1) // bw + 1)]
        blocks.insert(axis, index // BLOCK_ZYX[axis])
        inside = [slice(None)] * 3
        inside[axis] = index % BLOCK_ZYX[axis]
        tiles = self.channels[channel][(*blocks, *inside)]
        pixels = tiles.transpose(0, 2, 1, 3).reshape(tiles.shape[0]*bh, tiles.shape[1]*bw)
        y, x = top % bh, left % bw
        return pixels[y:y+bottom-top, x:x+right-left]

    def sample(self, channel, normal, index, rows, cols):
        """Read exact stored pixels at a rectangular set of screen sample positions."""
        coords = [rows[:, None], cols]
        coords.insert(2 - normal, index)
        blocks = tuple(values // width for values, width in zip(coords, BLOCK_ZYX))
        inside = tuple(values % width for values, width in zip(coords, BLOCK_ZYX))
        return self.channels[channel][(*blocks, *inside)]


def open_fit_cache(volume, root=CACHE_ROOT):
    identity = _identity(volume)
    directory = _directory(root, identity)
    manifest = directory / "cache.json"
    if not manifest.is_file():
        return None
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record["source"] != identity:
        raise ValueError(f"Source mismatch in {manifest}")
    return FitCache(directory, record)


def prepare_fit_cache(volume, root=CACHE_ROOT):
    """Copy exact stored values in physical read order; publish only a complete cache."""
    identity = _identity(volume)
    directory = _directory(root, identity)
    if open_fit_cache(volume, root) is not None:
        return directory
    level = fit_level(volume)
    z, y, x = map(int, volume.level_sizes[level][::-1])
    nz, ny, nx, bz, by, bx = _block_shape((z, y, x))
    datasets = volume._datasets[level]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    size = nz*ny*nx*bz*by*bx * sum(d.dtype.itemsize for d in datasets.values())
    if shutil.disk_usage(root).free < size:
        raise OSError(f"Slice cache needs {size:,} free bytes in {root}")
    record = dict(source=identity, level=level, shape_zyx=[z, y, x],
                  channels={str(c): d.dtype.str for c, d in datasets.items()})
    with tempfile.TemporaryDirectory(dir=root) as work:
        partial = Path(work) / "payload"
        partial.mkdir()
        for channel, data in datasets.items():
            # Read whole source Z-chunks once, write local blocks sequentially.
            step = math.lcm(bz, data.chunks[0]) if data.chunks else bz
            with (partial / f"channel-{channel}.bin").open("wb") as output:
                for start in range(0, z, step):
                    stop = min(z, start + step)
                    depth = math.ceil((stop-start)/bz)
                    slab = np.zeros((depth*bz, ny*by, nx*bx), dtype=data.dtype)
                    data.read_direct(slab, np.s_[start:stop, :y, :x], np.s_[:stop-start, :y, :x])
                    tiles = slab.reshape(depth, bz, ny, by, nx, bx).transpose(0, 2, 4, 1, 3, 5)
                    np.ascontiguousarray(tiles).tofile(output)
        if _identity(volume) != identity:
            raise OSError("IMS changed while preparing the slice cache")
        (partial / "cache.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            partial.rename(directory)
        except OSError:
            if open_fit_cache(volume, root) is None:
                raise
    return directory
