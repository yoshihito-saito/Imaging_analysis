"""Detect midline WHS landmarks in Ch2 and construct compact landmark displacements."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize
import SimpleITK as sitk
import tifffile

from .surface_registration import _support_image, affine_from_specimen, canonical_image, save_json


SITES = {"commissure": (36, 37), "splenium": (67,)}


def atlas_template(labels, site, pitch):
    """Extract the centre or caudal tip and true boundary from a native DV by AP plane."""
    groups, n = ndimage.label(np.isin(labels, SITES[site]))
    if not n:
        raise ValueError(f"No {site} on the native atlas midline")
    region = groups == (1 + np.argmax(np.bincount(groups.ravel())[1:]))
    ij = np.argwhere(region)
    centre = ij.mean(axis=0)
    boundary = np.argwhere(region & ~ndimage.binary_erosion(region))
    if site == "splenium":
        end = ij[:, 1].max()
        centre = np.array([np.median(ij[ij[:, 1] == end, 0]), end])
        boundary = boundary[(end - boundary[:, 1])*pitch <= 1.10]
    grad = np.stack(np.gradient(-ndimage.gaussian_filter(region.astype(float), 1.25)), axis=-1)
    normals = grad[tuple(boundary.T)]
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-6
    return centre, (boundary[good] - centre)*pitch, normals[good]/norms[good, None]


def inverse_pose(pull, affine, atlas_xyz, pitch):
    """Numerically invert the saved nonlinear map at an atlas target and obtain its local frame."""
    start = affine.GetInverse().TransformPoint(atlas_xyz)
    def error(p):
        return np.array(pull.TransformPoint(p)) - atlas_xyz
    root = optimize.root(error, start)
    if not root.success or np.linalg.norm(error(root.x)) > .01*pitch:
        raise ValueError("The surface transform could not be inverted locally.")
    jac = np.column_stack([(error(root.x+d) - error(root.x-d))/(2*pitch) for d in np.eye(3)*pitch])
    return root.x, np.linalg.inv(jac)


def _symmetry_x(raw, guide, pitch):
    """Find local bilateral symmetry on Ch2 within 0.5 mm of the coarse midline."""
    x, y, z = np.rint(guide).astype(int)
    half = max(4, round(.85/pitch))
    margin = max(2, round(.5/pitch))
    offsets = np.unique(np.maximum(1,np.rint(np.array([.12,.24,.36])/pitch).astype(int)))
    if (x-margin-offsets.max()<0 or x+margin+offsets.max()>=raw.shape[2]
            or z-half<0 or y-half<0 or z+half>=raw.shape[0] or y+half>=raw.shape[1]):
        return None, {"reason": "search slab intersects the acquisition edge"}
    slab = np.log1p(raw[z-half:z+half+1,y-half:y+half+1,x-margin-offsets.max():x+margin+offsets.max()+1].astype(float))
    slab -= ndimage.gaussian_filter(slab,(3,3,0))
    candidates = np.arange(-margin,margin+1)
    scores = []
    for shift in candidates:
        k = margin+offsets.max()+shift
        a,b = slab[:,:,k-offsets],slab[:,:,k+offsets]
        norm = np.linalg.norm(a)*np.linalg.norm(b)
        scores.append(float(np.sum(a*b)/norm) if norm else 0.)
    i = int(np.argmax(scores))
    info = dict(best_x=int(x+candidates[i]), best_score=float(scores[i]),
                search_x=[int(x-margin),int(x+margin)])
    if scores[i]<.25 or i in (0,len(candidates)-1):
        info["reason"] = "weak symmetry" if scores[i]<.25 else "symmetry peak at search limit"
        return None, info
    return int(x+candidates[i]), info


def match_sagittal(plane, guide_zy, offsets, normals, pitch):
    """Match signed wall contrast over a bounded translation/scale search, with a rival-peak check."""
    radius = max(2,round(1.25/pitch))
    extent = int(np.ceil(np.max(np.abs(offsets))*1.2/pitch + radius + .20/pitch+3))
    centre = np.rint(guide_zy).astype(int)
    start,end = np.maximum(centre-extent,0),np.minimum(centre+extent+1,plane.shape)
    crop = np.log1p(plane[tuple(slice(a,b) for a,b in zip(start,end))].astype(float))
    if not crop.size or min(crop.shape)<4:
        return None
    crop = ndimage.gaussian_filter(crop,.85)
    # A small bright bundle may occupy <10% of a largely uniform window.
    # Preserve its dynamic range instead of clipping its entire peak flat.
    q005,q10,q90,q995 = np.percentile(crop,[.5,10,90,99.5])
    contrast = max(q90-q10,.5*(q995-q005))
    if contrast<1e-5:
        return None
    q = np.arange(-radius,radius+1)
    dy,dx = np.meshgrid(q,q,indexing="ij")
    centres = np.stack((dy,dx),axis=-1) + guide_zy-start
    admissible = np.hypot(dy,dx)<=radius
    # Border orientations must contribute on more than one side; a single
    # long high-contrast edge is an ambiguous substitute for a named structure.
    directions = np.floor((np.arctan2(normals[:,0],normals[:,1])+np.pi+.25*np.pi)/(.5*np.pi)).astype(int)%4
    peaks = np.full(dy.shape,-np.inf)
    scales = np.zeros(dy.shape)
    for scale in (.80,1.,1.20):
        pts = centres[:,:,None,:] + offsets[None,None,:,:]*scale/pitch
        delta = normals*(.10/pitch)
        inner = ndimage.map_coordinates(crop,np.moveaxis(pts-delta,-1,0),order=1,mode="constant",cval=np.nan)
        outer = ndimage.map_coordinates(crop,np.moveaxis(pts+delta,-1,0),order=1,mode="constant",cval=np.nan)
        diff = inner-outer
        response = diff/np.hypot(diff,.45*contrast)
        by_side = [response[:,:,directions==k].mean(axis=2) for k in range(4) if (directions==k).sum()>=3]
        if len(by_side)<3:
            continue
        by_side=np.stack(by_side)
        score = .5*(np.median(by_side,axis=0)+np.mean(by_side,axis=0))
        best = admissible & np.isfinite(score) & (score>peaks)
        peaks[best],scales[best] = score[best],scale
    if not np.isfinite(peaks).any():
        return None
    iz,iy = np.unravel_index(peaks.argmax(),peaks.shape)
    rival = (np.hypot(dy-dy[iz,iy],dx-dx[iz,iy])*pitch >= .30) & np.isfinite(peaks)
    if not rival.any():
        return None
    value = float(peaks[iz,iy])
    margin = float(value-peaks[rival].max())
    position = centres[iz,iy]+start
    within = np.linalg.norm(position-guide_zy) < radius-1
    return dict(zy=position.tolist(),scale=float(scales[iz,iy]),score=value,margin=margin,
                confident=bool(within and value>=.18 and margin>=.035))


def detect(surface, output):
    surface,output = Path(surface).resolve(),Path(output).resolve()
    m=json.loads((surface/"registration.json").read_text(encoding="utf-8"))
    if (m["status"]!="complete" or m.get("validation_status")=="excluded" or m["orientation_zyx"]!="spl"
            or m["method"]!="affine plus intensity/surface 3D B-spline"
            or m.get("surface_distance_weight",6)<=0 or m["atlas_source"]["excluded_id"]!=76):
        raise ValueError("Expected a complete SPL native-WHS surface fit with ID 76 excluded.")
    g=m["geometry"]
    pitch=g["fitted_pitch_um"]/1000
    first=np.array(g["fitted_first_center_um_xyz"])/1000
    base=Path(m["parent"])
    raw=tifffile.memmap(base/"structural.tiff",mode="r")
    if list(raw.shape)!=g["fitted_shape_zyx"]:
        raise ValueError("Specimen geometry differs from structural TIFF.")
    native=base/"brainreg/niftyreg"
    atlas=canonical_image(native/"annotations.nii",pitch)
    lab=sitk.GetArrayViewFromImage(atlas)
    ras=np.array(m["atlas_source"]["native_ras_affine_mm"])
    if not np.allclose(ras[:3,:3],np.eye(3)*pitch):
        raise ValueError("Expected native axis-aligned isotropic rat atlas.")
    mid=lab.shape[0]-1-round(-ras[0,3]/pitch)
    if not 0<=mid<lab.shape[0]:
        raise ValueError("Native RAS midline is outside the atlas.")
    affine=affine_from_specimen(g,"spl",np.loadtxt(native/"affine_matrix.txt"))
    parent=sitk.ReadTransform(str(surface/"specimen_to_atlas.h5"))
    valid=None
    if m["valid"]:
        grid=sitk.Image(list(raw.shape[::-1]),sitk.sitkUInt8)
        grid.SetOrigin(first)
        grid.SetSpacing([pitch]*3)
        valid=_support_image(m["valid"],grid,g)
    output.mkdir(parents=True,exist_ok=False)
    sites={}
    for name in SITES:
        centre, contour, normals=atlas_template(lab[mid],name,pitch)
        target=np.array([centre[1],centre[0],mid])*pitch
        guide,frame=inverse_pose(parent,affine,target,pitch)
        pixel=(guide-first)/pitch
        # Convert offsets and covector normals from atlas DV,AP to specimen Z,Y.
        basis=frame[np.ix_([2,1],[1,0])]
        rel=contour@basis.T
        norm=normals@np.linalg.inv(basis)
        norm/=np.linalg.norm(norm,axis=1,keepdims=True)
        row=dict(atlas_xyz_mm=target.tolist(),guide_xyz_mm=guide.tolist(),atlas_mid_index=mid,
                 atlas_contour_dv_ap=(centre+contour/pitch).tolist(),template_zy_mm=rel.tolist(),
                 accepted=False,planes=[])
        sites[name]=row
        if valid is not None:
            # Do not derive either symmetry or an outline score from a
            # known missing field. Check the full area used by both searches.
            zy_radius=max(.85,1.25+1.2*np.max(np.abs(rel))+.20)+4*pitch
            margins=np.ceil(np.array([.90,zy_radius,zy_radius])/pitch).astype(int)
            lo=np.maximum(np.floor(pixel).astype(int)-margins,0)
            hi=np.minimum(np.ceil(pixel).astype(int)+margins+1,raw.shape[::-1])
            if np.any(lo>=hi) or not valid[tuple(slice(a,b) for a,b in zip(lo[::-1],hi[::-1]))].all():
                row["reason"]="search overlaps the supplied invalid-data mask"
                continue
        mid_x,symmetry=_symmetry_x(raw,pixel,pitch)
        row["midline_symmetry"]=symmetry
        supported_midline=mid_x is not None
        if mid_x is None:
            row["reason"]=symmetry["reason"]
            # Keep diagnostic proposals when the search slab exists. They
            # cannot constrain registration without a supported Ch2 midline.
            if "best_x" not in symmetry:
                continue
            mid_x=symmetry["best_x"]
        side=max(1,round(.08/pitch))
        row["mid_x"]=mid_x
        for x in (mid_x-side,mid_x,mid_x+side):
            hit=match_sagittal(raw[:,:,x],pixel[[2,1]],rel,norm,pitch)
            if hit is not None:
                row["planes"].append(dict(x=x,**hit))
        hits=row["planes"]
        if not hits:
            row["reason"]="no supported sagittal template match"
            continue
        # Use all three planes for the reported candidate, and all three
        # confidence decisions for acceptance. Never replace a weak vote.
        zy=np.median([h["zy"] for h in hits],axis=0)
        spread=float(np.max(np.linalg.norm(np.array([h["zy"] for h in hits])-zy,axis=1))*pitch)
        row["specimen_xyz_mm"]=(first+np.array([mid_x,zy[1],zy[0]])*pitch).tolist()
        row["spread_mm"]=spread
        row["accepted"]=supported_midline and len(hits)==3 and all(h["confident"] for h in hits) and spread<=.16
        if supported_midline:
            row["reason"]="supported on all three planes" if row["accepted"] else "weak, competing or inconsistent sagittal matches"
    report=dict(surface=str(surface),geometry=g,sites=sites,atlas_source=m["atlas_source"],
                detection="Native atlas label geometry; surface-guided Ch2 search within 1.25 mm; three sagittal slices.")
    save_json(output/"detections.json",report)
    return report


def landmark_field(shape, pitch, domain, points, moves, radius=3., *, lateral=False):
    """Compact AP/DV (optionally XYZ) pull, tapered to zero at the exterior."""
    if domain.shape!=tuple(shape) or not np.isfinite(points).all() or not np.isfinite(moves).all():
        raise ValueError("Invalid landmark lattice or anchors.")
    domain=domain.copy()
    for axis in range(3):
        np.swapaxes(domain,0,axis)[[0,-1]]=False
    depth=ndimage.distance_transform_edt(domain,sampling=pitch)
    t=np.clip((depth-.25)/.75,0,1)
    taper=t*t*(3-2*t)
    field=np.zeros((*shape,3),dtype=float)
    for point,move in zip(points,moves):
        c=np.asarray(point)[::-1]/pitch
        lo=np.maximum(np.floor(c-radius/pitch).astype(int),0)
        hi=np.minimum(np.ceil(c+radius/pitch).astype(int)+1,shape)
        if np.any(lo>=hi):
            raise ValueError("Landmark outside the residual grid.")
        region=tuple(slice(a,b) for a,b in zip(lo,hi))
        dist=np.linalg.norm(np.moveaxis(np.indices(tuple(hi-lo)),0,-1)+lo-c,axis=-1)*pitch/radius
        weight=np.maximum(1-dist,0)**4*(1+4*dist)
        first_axis=0 if lateral else 1
        field[region+(slice(first_axis,3),)] += (weight*taper[region])[...,None]*np.asarray(move)[first_axis:]
    # Since X is unchanged, only the Y,Z block of the residual derivative
    # enters the determinant. Each trilinear partial is a convex combination
    # of parallel edge slopes; their global maxima bound the Frobenius norm.
    bound=float(np.linalg.norm([np.max(np.abs(np.diff(field[...,c],axis=a)))/pitch
                                for c in (range(3) if lateral else (1,2))
                                for a in (range(3) if lateral else (0,1))]))
    scale=min(1.,.80/max(1e-12,bound))
    return field*scale,bound*scale,scale


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["detect"])
    parser.add_argument("surface", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = detect(args.surface, args.output)
    print({site: row["reason"] for site, row in result["sites"].items()})
