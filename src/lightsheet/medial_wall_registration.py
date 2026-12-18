"""Landmark-guided horizontal refinement of medial ventricular walls on a completed WHS fit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import SimpleITK as sitk
import tifffile

from .joint_registration import canonical_frame, grid
from .surface_registration import _support_image, canonical_image, sample, save_json
from .ventricular_cavity import optical_cavity


def medial_landmarks(labels, guide, optical, log_image, valid, train_ap, pitch, diameter):
    """On lateral-to-medial rays, match a single lateral cavity to a supported optical exit."""
    entry = np.isin(labels[:,:,:-1],[197,67]) & guide[:,:,1:] & ~guide[:,:,:-1]
    eligible = entry.sum(axis=2)==1
    shape = labels.shape[:2]
    walls = np.full((*shape,3),np.nan)  # fixed lateral, atlas medial, optical medial (voxels)
    confidence = np.zeros(shape)
    flank = max(2,round(.006*diameter/pitch))
    for z,y in zip(*np.nonzero(eligible)):
        a = int(entry[z,y].argmax())+1
        ends = np.flatnonzero(~guide[z,y,a:])
        if not len(ends):
            continue
        e = a+int(ends[0])
        if ends[0]<2 or labels[z,y,e] in (0,33,59,96) or not valid[z,y,a:e+1].all():
            continue
        walls[z,y,:2] = (a-.5,e-.5)
        if not train_ap[y]:
            continue
        crossings = np.flatnonzero(np.diff(np.r_[False,optical[z,y],False].astype(int))).reshape(-1,2)
        # The already registered lateral wall identifies the correct fluid pocket.
        candidates = [(i,j) for i,j in crossings if j-i>=3 and abs(i-a)*pitch<.03*diameter
                      and abs(j-e)*pitch<.085*diameter and j+2*flank<optical.shape[2]
                      and valid[z,y,min(e,j)-1:max(e,j)+2].all()]
        if len(candidates)!=1:
            continue
        start,edge = candidates[0]
        line = log_image[z,y]
        tissue = line[edge:edge+2*flank]
        fluid = line[max(start,edge-2*flank):edge]
        contrast = np.median(tissue)-np.median(fluid)
        noise = np.median(abs(tissue-np.median(tissue)))
        if contrast<=max(.035,2*noise):
            continue
        walls[z,y,2] = edge-.5
        confidence[z,y] = min(1.,contrast/.30)
    # Require two other actual AP observations from the same contiguous strip.
    # Near the end of a strip these can both be on its acquired side.
    step = max(1,round(.004*diameter/pitch))
    wall = walls[:,:,2]
    votes = np.zeros(shape,int)
    strips = ndimage.label(train_ap)[0]
    for gap in range(1,min(shape[1],max(2,step)+1)):
        adjacent = (strips[:-gap]==strips[gap:]) & (strips[gap:]!=0)
        agree = (abs(wall[:,gap:]-wall[:,:-gap])*pitch<.018*diameter) & adjacent
        votes[:,gap:] += agree
        votes[:,:-gap] += agree
    walls[:,:,2] = np.where(votes>=2,wall,np.nan)
    return walls,confidence


def build_side_pull(walls, confidence, free, pitch, diameter):
    """Interpolate the optical face in AP/DV; solve a monotone LR pull on each eligible ray."""
    field = np.zeros(free.shape,"f4")
    shape = walls.shape[:2]
    anchors = np.zeros(shape,bool)
    used = np.zeros(shape,bool)
    bounds = np.full((*shape,2),-1,int)
    for z,y in np.argwhere(np.isfinite(walls[:,:,1])):
        lateral,atlas,optical = walls[z,y]
        k = int(np.ceil(atlas))
        line = free[z,y]
        if not line[k] or not line[k-1]:
            continue
        # Include a flat, identity collar at the outside face and beyond the
        # midline. The free interval must never include a protected component.
        lower = np.flatnonzero(~line[:k])
        upper = np.flatnonzero(~line[k:])
        lo = max(int(np.ceil(lateral))+1,int(lower[-1])+1 if len(lower) else 1)
        hi = min(len(line)-2,k+int(upper[0])-1 if len(upper) else len(line)-2)
        if lo+.5>=atlas or atlas>=hi-.5:
            continue
        bounds[z,y] = (lo,hi)
        anchors[z,y] = bool(lo+.5<optical<hi-.5)
    measured = np.argwhere(anchors)
    if not len(measured):
        return field,anchors,used
    tree = cKDTree(measured*pitch)
    radius = .038*diameter
    sigma = max(2*pitch,.012*diameter)
    query = np.argwhere(bounds[:,:,0]>=0)
    neighbours = tree.query_ball_point(query*pitch,radius)
    for (z,y),indices in zip(query,neighbours):
        if not indices:
            continue
        ij = measured[indices]
        delta = (ij-[z,y])*pitch
        if not anchors[z,y] and (np.any(delta.min(axis=0)>0) or np.any(delta.max(axis=0)<0)):
            continue
        d2 = np.sum(delta**2,axis=1)
        nearest = np.sqrt(d2.min())
        if nearest>=radius:
            continue
        coord = tuple(ij.T)
        weight = confidence[coord]*np.exp(-d2/(2*sigma**2))
        # Fit the optical position itself. A missing slab cannot copy the
        # initial atlas wall's AP curvature into the optical target.
        design = np.column_stack((np.ones(len(ij)),delta/sigma))
        normal = design.T@(weight[:,None]*design)
        normal[1:,1:] += np.eye(2)*(.10*weight.sum())
        optical = np.linalg.solve(normal,design.T@(weight*walls[coord][:,2]))[0]
        atlas = walls[z,y,1]
        if anchors[z,y]:
            optical = walls[z,y,2]
        else:
            taper = np.clip((radius-nearest)/sigma,0,1)
            optical = atlas+taper*(optical-atlas)
        lo,hi = bounds[z,y]
        if not lo+.5<optical<hi-.5:
            continue
        # The observed face maps back to the initial atlas face; end knots
        # are fixed. Monotone slopes guarantee preserved order in each ray.
        x = np.arange(lo,hi+1)
        field[z,y,lo:hi+1] = np.interp(x,[lo,optical,hi],[lo,atlas,hi])-x
        used[z,y] = True
    return field,anchors,used


def fit(initial, output, *, holdout_ap=()):
    initial,output = Path(initial).resolve(),Path(output).resolve()
    rec = json.loads((initial/"registration.json").read_text(encoding="utf-8"))
    if rec["status"]!="complete" or rec["atlas_source"]["excluded_id"]!=76:
        raise ValueError("Expected a completed native WHS v4 fit excluding ID 76.")
    g = rec["geometry"]
    pitch = g["fitted_pitch_um"]/1000
    origin = np.asarray(g["fitted_first_center_um_xyz"])/1000
    native = Path(rec["parent"])
    orientation = rec["orientation_zyx"]
    def open_array(path):
        data = tifffile.memmap(path,mode="r")
        if list(data.shape)!=g["fitted_shape_zyx"]:
            raise ValueError(f"Structural/label grid does not match metadata: {path}")
        return canonical_frame(data,origin,pitch,orientation)
    raw,first,basis = open_array(native/"structural.tiff")
    labels,_,_ = open_array(initial/rec["labels_in_specimen"])
    prior = sitk.ReadTransform(str(initial/"specimen_to_atlas.h5"))
    atlas = canonical_image(native/"brainreg/niftyreg/annotations.nii",pitch)
    mid = (atlas.GetSize()[2]-1-round(-rec["atlas_source"]["native_ras_affine_mm"][0][3]/pitch))*pitch
    size = (np.array(atlas.GetSize())-1)*pitch
    ramp = sitk.GetImageFromArray(np.broadcast_to(np.array([0,size[2]],"f4")[:,None,None],(2,2,2)).copy())
    ramp.SetSpacing(size)
    stride = max(1,round(.12/pitch))
    small = labels[::stride,::stride,::stride]
    if not np.any(small==197) or not np.any(small==33):
        raise ValueError("Missing striatal or CSF guide in initial fit.")
    diameter = float((6*(small!=0).sum()/np.pi)**(1/3)*pitch*stride)
    neighbourhood = ndimage.distance_transform_edt(~np.isin(small,[40,197]))*pitch*stride<.11*diameter
    locations = np.argwhere((small==33)&neighbourhood)
    if not len(locations):
        raise ValueError("No ventricular guide near striatum/septum.")
    pad = int(np.ceil(.11*diameter/pitch))+stride
    start = np.maximum(0,locations.min(axis=0)*stride-pad)
    stop = np.minimum(raw.shape,locations.max(axis=0)*stride+pad+1)
    box = tuple(slice(a,b) for a,b in zip(start,stop))
    raw,labels = raw[box],labels[box]
    first = first+basis@(start[::-1]*pitch)
    region = grid(raw.shape,pitch,first,basis)
    lr = sitk.GetArrayFromImage(sample(ramp,region,prior))
    near = ndimage.affine_transform(neighbourhood,np.eye(3)/stride,offset=start/stride,
                                    output_shape=raw.shape,order=0,mode="nearest")
    valid = _support_image(rec["valid"],region,g) if rec.get("valid") else np.ones(raw.shape,bool)
    tissue = _support_image(rec["observed"],region,g)
    tissue = np.stack([ndimage.binary_fill_holes(t) for t in tissue.swapaxes(0,1)],axis=1)
    axis = int(np.argmax(abs(basis[:,1])))
    ap = first[axis]+basis[axis,1]*pitch*np.arange(raw.shape[1])
    train = np.ones(len(ap),bool)
    collar = max(2*pitch,.008*diameter)
    for coord in holdout_ap:
        if min(abs(ap-coord))>collar:
            raise ValueError("Held-out AP coordinate outside ventricular search volume.")
        train &= abs(ap-coord)>collar
    if not train.any():
        raise ValueError("No training planes.")
    if holdout_ap:
        proxy = ndimage.distance_transform_edt(~train,return_distances=False,return_indices=True)[0]
        raw = np.take(raw,proxy,axis=1)
    output.mkdir(parents=True,exist_ok=False)
    report = {key:rec[key] for key in ("parent","geometry","atlas_source","orientation_zyx","observed","valid","labels_in_specimen")}
    report.update(initial=str(initial),method="medial ventricular wall landmarks with fixed striatal interface",
                  status="started",holdout_ap_mm=list(holdout_ap),holdout_half_width_mm=collar,
                  detection_pitch_mm=pitch,diameter_mm=diameter)
    save_json(output/"registration.json",report)
    try:
        field = np.zeros(raw.shape,"f4")
        records = []
        report["hemispheres"] = {}
        for side,sign in (("left",1),("right",-1)):
            half = (lr-mid)*sign>0
            guide = (labels==33)&near&half
            if not guide.any():
                report["hemispheres"][side] = dict(landmarks=0,active_rays=0)
                continue
            distance = ndimage.distance_transform_edt(~guide)*pitch
            domain = (distance<.095*diameter)&half&tissue&valid
            optical,log_image = optical_cavity(raw,guide,domain,pitch,diameter)
            flip = (slice(None),slice(None),slice(None,None,sign))
            walls,confidence = medial_landmarks(labels[flip],guide[flip],optical[flip],log_image[flip],
                                               domain[flip],train,pitch,diameter)
            free = valid & half & (labels!=0) & (labels!=197) & tissue
            free = ndimage.binary_erosion(free,structure=np.ones((3,3,3),bool))
            shift,anchors,used = build_side_pull(walls,confidence,free[flip],pitch,diameter)
            field += sign*pitch*shift[flip]
            report["hemispheres"][side] = dict(landmarks=int(anchors.sum()),active_rays=int(used.sum()))
            for z,y in np.argwhere(anchors):
                lateral,atlas_x,optical_x = walls[z,y]
                xyz = np.array([[v,y,z] for v in (atlas_x,optical_x,lateral)])
                if sign<0:
                    xyz[:,0] = raw.shape[2]-1-xyz[:,0]
                world = first+xyz*pitch@basis.T
                records.append([side,*world.ravel(),confidence[z,y]])
        with (output/"medial-correspondences.csv").open("w",encoding="utf-8",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["side"]+[f"{name}_{a}_mm" for name in ("atlas_before","ch2","fixed_lateral")
                                      for a in "xyz"]+["confidence"])
            writer.writerows(records)
        if not records:
            report["status"]="no_supported_medial_wall"
            return output
        slope = 1.+np.diff(field,axis=2)/pitch
        report["min_residual_jacobian"] = float(slope.min())
        if not np.all(slope>0):
            raise ValueError("Non-monotone LR pull.")
        changed = np.nonzero(field)
        if changed[0].size:
            lo = np.maximum(0,[v.min()-2 for v in changed])
            hi = np.minimum(field.shape,[v.max()+3 for v in changed])
        else:
            lo,hi = np.zeros(3,int),np.full(3,2)
        extent = tuple(slice(a,b) for a,b in zip(lo,hi))
        vector = field[extent][...,None]*basis[:,0]
        disp = sitk.GetImageFromArray(np.ascontiguousarray(vector),isVector=True)
        disp.CopyInformation(grid(vector.shape[:3],pitch,first+basis@(lo[::-1]*pitch),basis))
        sitk.WriteImage(disp,str(output/"residual.mha"),True)
        transform = sitk.CompositeTransform([prior,sitk.DisplacementFieldTransform(disp)])
        transform.FlattenTransform()
        sitk.WriteTransform(transform,str(output/"specimen_to_atlas.h5"))
        fixed = grid(g["fitted_shape_zyx"],pitch,origin,np.eye(3))
        warped = sample(atlas,fixed,transform,categorical=True)
        result = sitk.GetArrayViewFromImage(warped)
        tifffile.imwrite(output/report["labels_in_specimen"],result,photometric="minisblack")
        report.update(status="complete",label_interpolation="nearest neighbour from native WHS annotation",
                      transform="specimen XYZ mm to native atlas ASR index-axis mm")
    except Exception as exc:
        report.update(status="failed",error=str(exc))
        raise
    finally:
        save_json(output/"registration.json",report)
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--holdout-ap",type=float,nargs="+",default=())
    print(fit(**vars(parser.parse_args())))
