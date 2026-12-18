"""Read the latest requested IMS viewport without blocking the Tk event loop."""

from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event

import h5py
import numpy as np

from .ims import ImsVolume
from .native_tiles import NativeTiles


class RecentPlanes:
    """Reuse exact planes and contained rectangles of the same channel, slice and level."""

    def __init__(self, budget=96 * 1024**2):
        self.planes = OrderedDict()
        self.bytes = 0
        self.budget = budget

    def get(self, key):
        left, right, top, bottom = key[4:]
        for saved in reversed(self.planes):
            x, end_x, y, end_y = saved[4:]
            if saved[:4] == key[:4] and x <= left and right <= end_x and y <= top and bottom <= end_y:
                plane = self.planes[saved]
                self.planes.move_to_end(saved)
                return plane[top-y:bottom-y, left-x:right-x]
        return None

    def remember(self, frames):
        for key, plane in frames.items():
            if plane.nbytes > self.budget or key in self.planes:
                continue
            # A network slice can be a view of a much larger adjacent-slice slab.
            owned = np.array(plane, copy=True, order="C")
            self.planes[key] = owned
            self.bytes += owned.nbytes
            while self.bytes > self.budget:
                self.bytes -= self.planes.popitem(last=False)[1].nbytes


def read_planes(volume, keys, cache=None, native=None, stopped=None):
    frames = {}
    for key in keys:
        if stopped is not None and stopped.is_set():
            raise CancelledError()
        channel, level, normal, index, left, right, top, bottom = key
        if cache is not None and level == cache.level:
            frames[key] = cache.plane(key)
        elif level == 0 and native is not None and channel in native.datasets:
            frames[key] = native.plane(key, stopped)
        else:
            frames[key] = volume.plane(channel, normal, index, level=level,
                                       region=(slice(top, bottom), slice(left, right)),
                                       cache_neighbors=True)
    return frames


class SliceLoader:
    def __init__(self, widget, path, cache, on_ready, on_error):
        self.widget = widget
        self.path = path
        self.cache = cache
        self.on_ready = on_ready
        self.on_error = on_error
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="IMS-slices")
        self.file = None
        self.volume = None
        self.native = None
        self.pending = self.timer = self.future = None
        self.stopped = None
        widget.bind("<Destroy>", self.close, add="+")

    def _read(self, keys, stopped):
        # Only this worker accesses its HDF5 handle and neighborhood cache.
        if self.file is None and (self.cache is None or any(k[1] != self.cache.level for k in keys)):
            self.file = h5py.File(self.path, "r")
            try:
                self.volume = ImsVolume(self.file, 0, slab_bytes=128 * 1024**2)
                self.native = NativeTiles(self.volume)
            except Exception:
                self.file.close()
                self.file = None
                raise
        return read_planes(self.volume, keys, self.cache, self.native, stopped)

    def request(self, request):
        if self.pending == request:
            return
        if self.timer is not None:
            self.widget.after_cancel(self.timer)
            self.timer = None
        if self.future is not None:
            self.stopped.set()
            self.future.cancel()
            self.future = None
        self.pending = request
        if request is not None:
            self.timer = self.widget.after(0, self._start)

    def _start(self):
        self.stopped = Event()
        self.future = self.worker.submit(self._read, self.pending, self.stopped)
        self._poll()

    def _poll(self):
        if not self.future.done():
            self.timer = self.widget.after(12, self._poll)
            return
        future = self.future
        self.pending = self.future = self.timer = None
        try:
            result = future.result()
        except Exception as error:
            self.on_error(str(error))
        else:
            self.on_ready(result)

    def _close_file(self):
        if self.file is not None:
            self.file.close()

    def close(self, event):
        if event.widget == self.widget:
            self.request(None)
            self.worker.submit(self._close_file)
            self.worker.shutdown(wait=False)
