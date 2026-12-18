"""Refine a specimen-to-WHS fit using 3D ventricular cavity surfaces and paired walls."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
import SimpleITK as sitk
import tifffile

from .anatomical_shape_registration import incremental_flow
from .joint_anatomy import Contacts
from .surface_registration import _support_image, canonical_image, sample, save_json
from .ventricular_cavity import cavity_contacts


def canonical_frame(raw, origin, pitch, orientation):
    """Return an SPL ZYX view, first centre and canonical-XYZ to specimen-XYZ basis."""
    code = orientation.lower()[::-1]
    if len(code)!=3 or any(sum(c in pair for c in code)!=1 for pair in ("lr","ap","si")):
        raise ValueError("Invalid anatomical origin code for specimen ZYX.")
    axes = [next(i for i,v in enumerate(code) if v in pair) for pair in ("lr","pa","si")]
    signs = [1 if code[a]==c else -1 for a,c in zip(axes,"lps")]
    basis = np.eye(3)[:,axes]*signs
    first = np.array(origin, float)
    for axis,sign in zip(axes,signs):
        if sign<0:
            first[axis] += (raw.shape[::-1][axis]-1)*pitch
    view = raw.T.transpose(axes)[tuple(slice(None,None,s) for s in signs)].T
    return view,first,basis


def grid(shape, pitch, first, basis):
    im = sitk.Image([int(i) for i in shape[::-1]],sitk.sitkUInt8)
    im.SetSpacing([float(pitch)]*3)
    im.SetOrigin(first)
    im.SetDirection(basis.ravel())
    return im


def pair_equations(names,points,normals):
    """Pair homologous intersections on each AP/DV ray using their atlas tangents."""
    pairs = []
    groups = []
    for first,second,title in (("left_lateral","left_medial","left_lumen_width"),
                               ("right_medial","right_lateral","right_lumen_width"),
                               ("left_medial","right_medial","interventricular_width")):
        # Each face detector records at most one intersection per ray per side.
        index = {}
        for k in np.flatnonzero(names=="section_"+first):
            index[tuple(np.rint(points[k,:2]).astype(int))] = k
        for j in np.flatnonzero(names=="section_"+second):
            i = index.get(tuple(np.rint(points[j,:2]).astype(int)))
            if i is not None and np.max(abs(points[i,:2]-points[j,:2]))<.51:
                pairs.append((i,j))
                groups.append(title)
    pairs = np.asarray(pairs,int).reshape(-1,2)
    if not len(pairs):
        return sparse.csr_matrix((0,len(points))),pairs,np.array([],dtype=str)
    # dx = n.u / n_x for an interface intersected at fixed AP and DV;
    # subtraction measures width and cancels a common lateral translation.
    coef = np.array([-1.,1.])/normals[pairs,2]
    coef /= np.linalg.norm(coef,axis=1,keepdims=True)
    matrix = sparse.csr_matrix((coef.ravel(),(np.repeat(np.arange(len(pairs)),2),pairs.ravel())),
                               shape=(len(pairs),len(points)))
    return matrix,pairs,np.asarray(groups)


def solve_field(contacts, clearance, diameter, *, coupled=False):
    """Fit signed normal displacements on one trilinear lattice, with a smooth zero extension."""
    names,points,normals,offsets,confidence = contacts.arrays()
    p = contacts.pitch
    h = max(3*p,.018*diameter)
    shape = np.ceil((np.array(clearance.shape)-1)*p/h).astype(int)+1
    lattice = np.indices(shape,dtype=float).reshape(3,-1).T
    distance = cKDTree(points*p).query(lattice*h)[0].reshape(shape)
    allowed = ndimage.map_coordinates(clearance,(lattice*h/p).T,order=1,mode="constant",
                                      cval=0).reshape(shape)>np.sqrt(3)*h+p
    active = allowed & (distance<=4*h)
    idx = np.full(shape,-1,int)
    idx[active] = np.arange(active.sum())
    coordinate = points*p/h
    floor = np.floor(coordinate).astype(int)
    frac = coordinate-floor
    row_chunks,col_chunks,values = [],[],[]
    for corner in itertools.product((0,1),repeat=3):
        index = np.minimum(floor+corner,shape-1)
        nodes = idx[tuple(index.T)]
        interpolation = np.prod(np.where(corner,frac,1-frac),axis=1)
        rows = np.flatnonzero((nodes>=0)&(interpolation>0))
        row_chunks.append(np.repeat(rows,3))
        col_chunks.append((nodes[rows,None]*3+np.arange(3)).ravel())
        values.append((normals[rows]*interpolation[rows,None]).ravel())
    if not active.any():
        raise ValueError("No valid control points around the observations.")
    A = sparse.csr_matrix((np.concatenate(values),(np.concatenate(row_chunks),np.concatenate(col_chunks))),
                          shape=(len(points),int(active.sum())*3))
    A.eliminate_zeros()
    # One unit of information per anatomical family per occupied control cell.
    # Oversampling a sheet cannot multiply its influence over another structure.
    _,cell_id,count = np.unique(np.column_stack((np.unique(names,return_inverse=True)[1],floor)),
                                axis=0,return_inverse=True,return_counts=True)
    weights = confidence/count[cell_id]
    pair_counts = {}
    if coupled:
        diff,pair,groups = pair_equations(names,points,normals)
        if len(pair):
            A = sparse.vstack((A,diff@A),format="csr")
            offsets = np.r_[offsets,diff@offsets]
            weights = np.r_[weights,np.min(weights[pair],axis=1)]
            names = np.r_[names,groups]
            pair_counts = {k:int(v) for k,v in zip(*np.unique(groups,return_counts=True))}
    edges = []
    for axis in range(3):
        moved = np.moveaxis(idx,axis,0)
        a,b = moved[:-1],moved[1:]
        both = (a>=0)&(b>=0)
        edges.append(np.column_stack((a[both],b[both])))
    edges = np.concatenate(edges)
    # Dirichlet conditions on inactive nodes, 6-neighbour membrane energy.
    lap = sparse.diags(np.full(active.sum(),6.05),format="csr")
    adj = sparse.csr_matrix((np.ones(len(edges)),edges.T),shape=lap.shape)
    reg = .15*sparse.kron(lap-adj-adj.T,sparse.eye(3),format="csr")
    robust = np.ones(len(offsets))
    sol = np.zeros(A.shape[1])
    for iteration in range(3):
        scaled = A.multiply((weights*robust)[:,None]).tocsr()
        system = (reg+A.T@scaled).tocsr()
        rhs = scaled.T@offsets
        sol,info = cg(system,rhs,x0=sol,M=sparse.diags(1/system.diagonal()),rtol=1.e-5,maxiter=400)
        if info:
            raise RuntimeError(f"Joint field solve did not converge ({info}).")
        residual = abs(A@sol-offsets)
        robust = np.minimum(1.,2*p/np.maximum(residual,1.e-12))
    field = np.zeros((*shape,3))
    field[active] = sol.reshape(-1,3)
    support = np.where(~allowed,3,np.where(~active,0,np.where(distance<=h*.5,2,1))).astype("u1")
    return field,h,support,dict(active_nodes=int(active.sum()),control_spacing_mm=h,pair_counts=pair_counts,
              residual_median_mm={name:float(np.median(residual[names==name])) for name in np.unique(names)})


def fit(initial, output, *, observed=None, valid=None, holdout_ap=(), ventricular_cavity,
        couple_cavity_walls=False):
    initial,output = Path(initial).resolve(),Path(output).resolve()
    record = json.loads((initial/"registration.json").read_text(encoding="utf-8"))
    if record["status"]!="complete" or record["atlas_source"]["excluded_id"]!=76:
        raise ValueError("Expected a completed WHS fit with label 76 excluded.")
    native = initial if (initial/"structural.tiff").is_file() else Path(record["parent"])
    if not ventricular_cavity:
        raise ValueError("Select --ventricular-cavity to refine an initialized fit.")
    if initial==native:
        raise ValueError("The local cavity residual requires an initialized specimen-to-atlas fit.")
    observed = observed or record.get("observed")
    if not observed:
        raise ValueError("Supply the calibrated tissue silhouette via --observed.")
    geom = record["geometry"]
    pitch = geom["fitted_pitch_um"]/1000
    origin = np.asarray(geom["fitted_first_center_um_xyz"])/1000
    orientation = record["orientation_zyx"]
    raw = tifffile.memmap(native/"structural.tiff",mode="r")
    if list(raw.shape)!=geom["fitted_shape_zyx"]:
        raise ValueError("Structural stack disagrees with the registration geometry.")
    raw,first,basis = canonical_frame(raw,origin,pitch,orientation)
    stride = max(1,round(.078125/pitch))
    p = pitch*stride
    small = raw[::stride,::stride,::stride]
    work = grid(small.shape,p,first,basis)
    tissue = _support_image(observed,work,geom)
    valid_paths = list(dict.fromkeys(str(Path(v).resolve()) for v in (record.get("valid"),valid) if v))
    reliable = np.ones(tissue.shape,bool)
    for path in valid_paths:
        reliable &= _support_image(path,work,geom)
    reliable[[0,-1]] = False
    reliable[:,[0,-1]] = False
    reliable[:,:,[0,-1]] = False
    clearance = ndimage.distance_transform_edt(reliable).astype("f4")*p
    diameter = float((6/np.pi*tissue.sum())**(1/3)*p)
    usable = clearance>max(2*p,.012*diameter)
    ap_axis = int(np.argmax(abs(basis[:,1])))
    ap = first[ap_axis]+basis[ap_axis,1]*pitch*np.arange(raw.shape[1])
    train = np.ones(len(ap),bool)
    for y in holdout_ap:
        held = abs(ap-y)<=max(p,.008*diameter)
        if not held.any():
            raise ValueError("Held-out AP coordinate outside the structural volume.")
        train &= ~held
    if not train.any():
        raise ValueError("Empty AP training range.")
    if holdout_ap:
        # Hide the acquisition slabs before any 3D smoothing or optical graph.
        proxy = ndimage.distance_transform_edt(~train,return_distances=False,return_indices=True)[0]
        raw = np.moveaxis(np.ascontiguousarray(np.moveaxis(raw,1,0)[proxy]),0,1)
        small = raw[::stride,::stride,::stride]
        usable &= train[None,::stride,None]
    native_dir = native/"brainreg/niftyreg"
    parent = sitk.ReadTransform(str(initial/"specimen_to_atlas.h5"))
    atlas = canonical_image(native_dir/"annotations.nii",pitch)
    atlas_data = sitk.GetArrayViewFromImage(atlas)
    ras = np.array(record["atlas_source"]["native_ras_affine_mm"])
    if not np.allclose(ras[:3,:3],np.eye(3)*pitch):
        raise ValueError("Expected an axis-aligned isotropic native WHS atlas.")
    mid = atlas_data.shape[0]-1-round(-ras[0,3]/pitch)
    if not 0<=mid<atlas_data.shape[0]:
        raise ValueError("Atlas midline outside the annotation.")
    labels = sitk.GetArrayFromImage(sample(atlas,work,parent,categorical=True))
    ends = (np.array(atlas.GetSize())-1)*pitch
    ramp = np.broadcast_to(np.array([0,ends[2]],dtype="f4")[:,None,None],(2,2,2)).copy()
    lr_image = sitk.GetImageFromArray(ramp)
    lr_image.SetSpacing(ends)
    lr = sitk.GetArrayFromImage(sample(lr_image,work,parent))
    output.mkdir(parents=True,exist_ok=False)
    rec = dict(status="started",parent=str(native),initial=str(initial),geometry=geom,
          atlas_source=record["atlas_source"],orientation_zyx=orientation,observed=str(Path(observed).resolve()),
          valid=valid_paths[0] if len(valid_paths)==1 else None,valid_sources=valid_paths,
          holdout_ap_mm=list(holdout_ap),holdout_half_width_mm=max(p,.008*diameter),working_pitch_mm=p,
          equivalent_tissue_diameter_mm=diameter,method="local 3D ventricular cavity surfaces",
          labels_in_specimen="registered_atlas_original_orientation.tiff",structural_input=str(native/"structural.tiff"))
    save_json(output/"registration.json",rec)
    try:
        if len(valid_paths)>1:
            combined = np.logical_and.reduce([_support_image(v,grid(geom["fitted_shape_zyx"],pitch,origin,np.eye(3)),geom)
                                              for v in valid_paths])
            valid_image = sitk.GetImageFromArray(combined.astype("u1"))
            valid_image.SetSpacing([pitch]*3)
            valid_image.SetOrigin(origin)
            rec["valid"] = str(output/"valid.mha")
            sitk.WriteImage(valid_image,rec["valid"],True)
        contacts = Contacts(p,usable)
        fine_stride = max(1,round(.0390625/pitch))
        rec.update(cavity_pitch_mm=fine_stride*pitch,
                   cavity_mask_pitch_mm=p,cavity_codes={"left":1,"right":2})
        def detail(lo,hi):
            box = tuple(slice(a*stride,b*stride,fine_stride) for a,b in zip(lo,hi))
            image = raw[box]
            local_grid = grid(image.shape,fine_stride*pitch,first+basis@(lo[::-1]*p),basis)
            fine_labels = sitk.GetArrayFromImage(sample(atlas,local_grid,parent,categorical=True))
            fine_lr = sitk.GetArrayFromImage(sample(lr_image,local_grid,parent))
            return image,fine_labels,fine_lr,fine_stride*pitch
        rec["coupled_cavity_walls"] = couple_cavity_walls
        cavity,guide = cavity_contacts(contacts,small,labels,tissue,lr,mid*pitch,diameter,
                                       detail=detail,coupled=couple_cavity_walls)
        for filename,mask in (("optical-cavities.mha",cavity),("initial-cavity-guides.mha",guide)):
            im = sitk.GetImageFromArray(mask)
            im.CopyInformation(work)
            sitk.WriteImage(im,str(output/filename),True)
        if not contacts.parts:
            rec["status"]="no_supported_cavity"
            return output
        names,pts,ns,offs,ws = contacts.arrays()
        rec["constraint_counts"] = {k:int(v) for k,v in zip(*np.unique(names,return_counts=True))}
        np.savez_compressed(output/"contacts.npz",family=names,specimen_xyz_mm=first+pts[:,::-1]*p@basis.T,
                            normal_xyz=ns[:,::-1]@basis.T,pull_offset_mm=offs,confidence=ws)
        field,h,support,rec["solve"] = solve_field(contacts,clearance,diameter,coupled=couple_cavity_walls)
        coarse = grid(support.shape,h,first,basis)
        image = sitk.GetImageFromArray(support)
        image.CopyInformation(coarse)
        sitk.WriteImage(image,str(output/"observation-support.mha"),True)
        steps,rec["flow"] = incremental_flow(field[...,::-1]@basis.T,coarse)
        transform = sitk.CompositeTransform([parent,*steps])
        transform.FlattenTransform()
        sitk.WriteTransform(transform,str(output/"specimen_to_atlas.h5"))
        fixed = grid(geom["fitted_shape_zyx"],pitch,origin,np.eye(3))
        warped = sample(atlas,fixed,transform,categorical=True)
        out = sitk.GetArrayViewFromImage(warped)
        if np.any(out==76) or not np.any(out):
            raise ValueError("Empty or unexpected label field.")
        tifffile.imwrite(output/rec["labels_in_specimen"],out,photometric="minisblack")
        rec.update(status="complete",transform="specimen XYZ mm to native WHS ASR index-axis mm",
                   label_interpolation="nearest neighbour from original native annotation")
    except Exception as exc:
        rec.update(status="failed",error=str(exc))
        raise
    finally:
        save_json(output/"registration.json",rec)
    return output


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("initial",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--observed",type=Path)
    cli.add_argument("--valid",type=Path)
    cli.add_argument("--ventricular-cavity",action="store_true",required=True,
                     help="Apply a local 3D cavity-surface refinement to an existing fit.")
    cli.add_argument("--couple-cavity-walls",action="store_true",
                     help="Also constrain each fluid width and the tissue span between medial walls.")
    cli.add_argument("--holdout-ap",type=float,nargs="+",default=(),
                     help="Withhold specimen coordinates (mm) on the acquisition's anatomical AP axis.")
    print(fit(**vars(cli.parse_args())))
