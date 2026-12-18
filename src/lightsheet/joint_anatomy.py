"""Store supported ventricular surface observations in canonical ZYX coordinates."""
import numpy as np


class Contacts:
    """Optical positions in working ZYX voxels and signed optical-to-atlas normal offsets in mm."""

    def __init__(self, pitch, usable):
        self.pitch = pitch
        self.usable = usable
        self.parts = []

    def add(self, name, target, normal, offset, confidence):
        target = np.asarray(target,dtype=float).reshape(-1,3)
        normal = np.broadcast_to(normal,target.shape)
        offset = np.broadcast_to(offset,(len(target),))
        weight = np.broadcast_to(confidence,(len(target),))
        good = np.isfinite(target).all(axis=1) & np.isfinite(offset) & (weight>0)
        good &= np.isclose(np.linalg.norm(normal,axis=1),1.,atol=1.e-4)
        for points in (target,target+normal*offset[:,None]/self.pitch):
            index = np.rint(points).astype(int)
            good &= np.all((index>=0)&(index<self.usable.shape),axis=1)
            good &= self.usable[tuple(np.clip(index,0,np.array(self.usable.shape)-1).T)]
        if good.any():
            self.parts.append((np.full(good.sum(),name),target[good],normal[good],offset[good],weight[good]))

    def arrays(self):
        if not self.parts:
            raise ValueError("No supported anatomical observations.")
        return tuple(np.concatenate(a) for a in zip(*self.parts))


def spread(points, step):
    if not len(points):
        return points
    _,index = np.unique(np.floor(points/step).astype(int),axis=0,return_index=True)
    return points[np.sort(index)]
