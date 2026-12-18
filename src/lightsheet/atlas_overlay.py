"""Read specimen-grid atlas labels without loading a complete label volume into RAM."""

import json
from pathlib import Path

import numpy as np


def boundary_pixels(labels, valid):
    """One-pixel transitions between IDs on the observed part of a 2D plane."""
    edge = np.zeros(labels.shape, dtype=bool)
    edge[1:] |= (labels[1:] != labels[:-1]) & valid[1:] & valid[:-1]
    edge[:, 1:] |= (labels[:, 1:] != labels[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    return edge


class AtlasOverlay:
    def __init__(self, manifest, volume):
        path = Path(manifest)
        self.manifest = path.resolve()
        record = json.loads(path.read_text(encoding="utf-8"))
        self.is_waxholm_rpi = record.get("atlas", {}).get("orientation") == "RPI"
        self.anterior_at_high_y = record.get("initial_specimen_to_atlas_axis_signs_xyz", [1, 1, 1])[1] < 0
        sample = record["specimen"]
        self.channel = sample["channel"]
        self.domain = record.get("hemisphere_domain")
        self.reference = record.get("atlas", {}).get("reference")
        self.native = np.asarray(volume.native_xyz)
        self.size = np.asarray(sample["grid_xyz"])
        if (not volume.calibrated or volume.path.name != sample["name"] or
                volume.path.stat().st_size != sample["bytes"] or
                not np.array_equal(self.native, sample["native_xyz"]) or
                not np.array_equal(self.size, volume.level_sizes.get(sample["level"])) or
                not np.allclose(volume.bounds, sample["bounds_um"], atol=1e-6, rtol=0)):
            raise ValueError("Atlas fit and opened acquisition have different identity or geometry.")
        self.names = record["names"]
        self.labels = {k: np.load(path.parent / v, mmap_mode="r") for k, v in record["labels"].items()}
        self.observed = np.load(path.parent / "observed.npy", mmap_mode="r")
        shape = tuple(self.size[::-1])
        if (self.observed.shape != shape or self.observed.dtype != np.bool_ or
                any(v.shape != shape or v.dtype != np.uint16 for v in self.labels.values())):
            raise ValueError("Atlas labels and observed mask must match the specimen registration grid.")

    def position(self, native_xyz):
        return np.floor((np.asarray(native_xyz) + 0.5) * self.size / self.native).astype(int)

    def describe(self, stage, xyz):
        point = tuple(xyz[::-1])
        if not self.observed[point]:
            return "Outside fitted hemisphere or tissue" if self.domain else "Outside estimated tissue"
        label = int(self.labels[stage][point])
        if label == 0:
            return "No atlas label"
        return f"{self.names[str(label)]} (ID {label})"

    def edges(self, stage, normal, index):
        plane = [slice(None)] * 3
        plane[2 - normal] = index
        labels = self.labels[stage][tuple(plane)]
        valid = self.observed[tuple(plane)]
        # Never draw a region boundary between observed and unobserved pixels.
        edge = boundary_pixels(labels, valid)
        rgba = np.zeros((*edge.shape, 4), dtype=np.uint8)
        rgba[edge] = (255, 187, 53, 225)
        return rgba
