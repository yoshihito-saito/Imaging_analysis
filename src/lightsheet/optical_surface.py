"""Check whether adjacent surface measurements agree on an optical offset."""
import numpy as np
from scipy.spatial import cKDTree


def supported_pulls(rows):
    """Accept nearby measurements on the same surface; keep real offsets along the normal only."""
    accepted = []
    for section in rows:
        locations = [r for r in section["locations"]
                     if r["source"] == "atlas" and r["status"] == "measured" and r.get("tissue_step")]
        if not locations:
            continue
        zx = np.array([r["zx_mm"] for r in locations])
        normals = np.array([r["normal_zx"] for r in locations])
        offsets = np.array([r["optical_offset_mm"] for r in locations])
        if not np.isfinite(zx).all() or not np.allclose(np.linalg.norm(normals,axis=1),1):
            raise ValueError("Expected physical locations and outward unit normals.")
        neighbours = cKDTree(zx).query_ball_point(zx,.41)
        for i,idx in enumerate(neighbours):
            matches = [j for j in idx if normals[i]@normals[j]>=.65 and abs(offsets[i]-offsets[j])<=.15]
            if len(matches)<3:
                continue
            delta = offsets[i]*normals[i]
            target = zx[i]+delta
            accepted.append(dict(plane_y_mm=section["source_plane_y_mm"],
                target_xyz_mm=[float(target[1]),section["source_plane_y_mm"],float(target[0])],
                pull_xyz_mm=[float(-delta[1]),0.,float(-delta[0])],neighbours=len(matches)))
    return accepted
