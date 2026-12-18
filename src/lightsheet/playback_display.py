"""Paint one slice into the existing TkAgg raster at the displayed pixel centers."""

import numpy as np
from matplotlib.transforms import Bbox

from .channel_display import channel_rgb


class PlaybackPane:
    def __init__(self, ax, extent, shape, canvas):
        # Pixel centers in Agg use a lower-left origin. The image buffer is top-down.
        left, bottom = np.ceil(ax.bbox.min).astype(int)
        right, top = np.floor(ax.bbox.max).astype(int)
        self.bbox = Bbox.from_extents(left, bottom, right, top)
        x = np.arange(left, right) + .5
        y = np.arange(top - 1, bottom - 1, -1) + .5
        self.rowslice = slice(int(canvas.figure.bbox.height) - top, int(canvas.figure.bbox.height) - bottom)
        self.colslice = slice(left, right)
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        x = xlim[0] + (x - ax.bbox.x0) * (xlim[1] - xlim[0]) / ax.bbox.width
        y = ylim[0] + (y - ax.bbox.y0) * (ylim[1] - ylim[0]) / ax.bbox.height
        self.cols = np.floor((x - extent[0]) * shape[1] / (extent[1] - extent[0])).astype(int)
        self.rows = np.floor((y - extent[3]) * shape[0] / (extent[2] - extent[3])).astype(int)
        self.inside = (len(x) > 0 and len(y) > 0 and self.cols.min() >= 0 and self.cols.max() < shape[1]
                       and self.rows.min() >= 0 and self.rows.max() < shape[0])

    def paint(self, ax, canvas, layers, crosshairs, bar):
        pixels = np.asarray(canvas.get_renderer().buffer_rgba())[self.rowslice, self.colslice]
        pixels[:, :, :3] = channel_rgb(layers)
        for artist in (*crosshairs, bar):
            if artist is not None and artist.get_visible():
                ax.draw_artist(artist)
        canvas.blit(self.bbox)
