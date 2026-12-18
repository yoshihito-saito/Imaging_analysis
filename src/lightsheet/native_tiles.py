"""Reuse native IMS chunks across overlapping slice viewports."""

from collections import OrderedDict
from concurrent.futures import CancelledError
from itertools import product
import math
import numpy as np


class NativeTiles:
    """Bound the decoded chunk cache. HDF5 handles filters, padding and fill values."""

    def __init__(self, volume, budget=256 * 1024**2):
        self.budget = budget
        self.tiles = OrderedDict()
        self.bytes = 0
        self.datasets = {}
        for channel, data in volume._datasets[0].items():
            if data.chunks and math.prod(data.chunks) * data.dtype.itemsize <= budget:
                self.datasets[channel] = data

    def plane(self, key, stopped=None):
        channel, _, normal, index, left, right, top, bottom = key
        data = self.datasets[channel]
        chunks = data.chunks
        axis = 2 - normal
        rows, cols = (i for i in range(3) if i != axis)
        bounds = [(top, bottom), (left, right)]
        bounds.insert(axis, (index, index + 1))
        starts = [range(a // step * step, b, step) for (a, b), step in zip(bounds, chunks)]
        result = np.empty((bottom - top, right - left), dtype=data.dtype)

        def copy_tile(origin, tile):
            y, x = origin[rows], origin[cols]
            y0, y1 = max(top, y), min(bottom, y + chunks[rows])
            x0, x1 = max(left, x), min(right, x + chunks[cols])
            inside = [slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)]
            inside.insert(axis, index - origin[axis])
            result[y0-top:y1-top, x0-left:x1-left] = tile[tuple(inside)]

        # Consume hits before inserting new chunks so an overlapping viewport
        # does not evict its own hits as we walk across it.
        missing = []
        for origin in product(*starts):
            tile_key = channel, origin
            if tile_key in self.tiles:
                self.tiles.move_to_end(tile_key)
                copy_tile(origin, self.tiles[tile_key])
                continue
            missing.append(origin)
        for origin in missing:
            if stopped is not None and stopped.is_set():
                raise CancelledError()
            tile = data[tuple(slice(start, start + step) for start, step in zip(origin, chunks))]
            copy_tile(origin, tile)
            self.tiles[channel, origin] = tile
            self.bytes += tile.nbytes
            while self.bytes > self.budget:
                self.bytes -= self.tiles.popitem(last=False)[1].nbytes
        return result
