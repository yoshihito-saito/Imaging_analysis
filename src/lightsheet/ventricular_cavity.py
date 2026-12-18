"""Segment a ventricular fluid compartment and register its 3D tissue interface."""
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from .joint_anatomy import spread


def optical_cavity(raw, guide, domain, pitch, diameter):
    """Use local tissue contrast and connected dark fluid to estimate the cavity envelope.

    The atlas supplies candidate components and a search neighbourhood. No
    atlas voxel is forced to be fluid. A smooth, bright structure surrounded
    by fluid may be an intraventricular inclusion.
    """
    if raw.shape != guide.shape or domain.shape != raw.shape or raw.ndim != 3 or pitch <= 0:
        raise ValueError("Expected a common 3D isotropic cavity grid with positive spacing.")
    optical = np.zeros(raw.shape,bool)
    smoothed = ndimage.gaussian_filter(np.log1p(raw.astype("f4")),max(.6,.003*diameter/pitch))
    if not np.any(guide & domain):
        return optical,smoothed
    # Estimate local tissue brightness outside the predicted fluid. Normalized
    # convolution lets that tissue level vary along the entire AP extent.
    dist = ndimage.distance_transform_edt(~guide)*pitch
    ring = domain & (dist>.012*diameter) & (dist<.095*diameter)
    if not ring.any():
        return optical,smoothed
    low,high = np.percentile(smoothed[ring],[25,95])
    reference = ring & (smoothed>=low) & (smoothed<=high)
    sigma = max(2.,.055*diameter/pitch)
    support = ndimage.gaussian_filter(reference.astype("f4"),sigma)
    level = ndimage.gaussian_filter(np.where(reference,smoothed,0.),sigma)
    dark = np.divide(level,np.maximum(support,.001))-smoothed
    domain = domain & (support>.01)
    sample = dark[domain & (dist<.035*diameter)]
    if not sample.size or np.ptp(sample)<1.e-5:
        return optical,smoothed
    cut = float(threshold_otsu(sample))
    background = dark[reference]
    noise = float(np.median(abs(background-np.median(background))))
    cut = max(cut,2*noise,.035)
    # Connectivity and a contrast core reject dark isolated texture. The
    # surface location is determined by the lower, tissue/fluid threshold.
    fluid = domain & (dark>cut)
    ids,n = ndimage.label(fluid,structure=ndimage.generate_binary_structure(3,2))
    if not n:
        return optical,smoothed
    strong = fluid & (dark>cut+max(noise,.25*cut)) & (dist<.025*diameter)
    votes = np.bincount(ids[strong],minlength=n+1)
    keep = votes >= max(4,round((.008*diameter/pitch)**3))
    keep[0] = False
    optical = keep[ids]
    # Close small texture gaps in 3D; do not bridge unrelated external spaces.
    radius = max(1,round(.009*diameter/pitch))
    zz,yy,xx = np.ogrid[-radius:radius+1,-radius:radius+1,-radius:radius+1]
    ball = zz*zz+yy*yy+xx*xx<=radius*radius
    optical = ndimage.binary_fill_holes(ndimage.binary_closing(optical,structure=ball)) & domain
    return optical,smoothed


def surface_pairs(optical, atlas, domain, smoothed, pitch, diameter):
    """Return observed faces, atlas normals, signed pull offsets and measured confidence."""
    empty = (np.empty((0,3)),np.empty((0,3)),np.empty(0),np.empty(0))
    if not optical.any() or not atlas.any():
        return empty
    support = ndimage.binary_erosion(domain,iterations=2)
    pts = spread(np.argwhere(optical & ~ndimage.binary_erosion(optical) & support),
                 max(1.,.005*diameter/pitch))
    if not len(pts):
        return empty
    def at(image,xyz):
        return ndimage.map_coordinates(image,np.moveaxis(xyz,-1,0),order=1,mode="nearest")
    def normals(image,xyz):
        grad = np.column_stack([at(a,xyz) for a in np.gradient(image)])
        size = np.linalg.norm(grad,axis=1)
        return -grad/np.maximum(size[:,None],1.e-6),size
    soft = ndimage.gaussian_filter(optical.astype("f4"),.85)
    n,mag = normals(soft,pts)
    delta = np.clip((soft[tuple(pts.T)]-.5)/np.maximum(mag,1.e-6),-1.,1.)
    centre = pts+delta[:,None]*n
    # Require a real darker-inside/brighter-outside transition on this 3D face.
    contrast = np.minimum.reduce([at(smoothed,centre+n*d)-at(smoothed,centre-n*d)
                                  for d in (1.,max(1.5,.009*diameter/pitch))])
    # Find a fluid-to-tissue crossing along the optical normal. Sampling a
    # signed distance makes the crossing continuous between atlas voxel centres.
    signed = (ndimage.distance_transform_edt(atlas)-ndimage.distance_transform_edt(~atlas)).astype("f4")
    capture = max(3.,.075*diameter/pitch)
    t = np.arange(-np.ceil(2*capture),np.ceil(2*capture)+1)/2
    rays = centre[:,None]+n[:,None]*t[None,:,None]
    values = at(signed,rays)
    crossed = (values[:,:-1]>0)&(values[:,1:]<=0)
    fractions = np.divide(values[:,:-1],np.maximum(values[:,:-1]-values[:,1:],1.e-8))
    crossings = np.where(crossed,t[:-1]+.5*fractions,np.inf)
    which = np.argmin(abs(crossings),axis=1)
    ray = crossings[np.arange(len(pts)),which]
    ok = (crossed.sum(axis=1)==1)&(mag>.07)&(contrast>.035)&(abs(ray)<capture)
    if not ok.any():
        return empty
    centre,n,ray,contrast = centre[ok],n[ok],ray[ok],contrast[ok]
    target = centre+ray[:,None]*n
    atlas_normal,_ = normals(ndimage.gaussian_filter(signed,.8),target)
    alignment = (atlas_normal*n).sum(axis=1)
    ok = (alignment>.55)&(at(support.astype("f4"),target)>.95)
    confidence = np.clip(contrast/.30,0.,1.)*alignment.clip(0,1)
    return centre[ok],atlas_normal[ok],(ray*pitch*alignment)[ok],confidence[ok]


def section_contacts(contacts, side, sign, atlas, labels, optical, image, domain, fine, lo, diameter):
    """Measure both lateral-to-medial faces of a single homologous 3D cavity per ray."""
    ratio = fine/contacts.pitch
    atlas_lines = atlas[:,:,::sign]
    optical_lines = optical[:,:,::sign]
    tissue_lines = labels[:,:,::sign]
    ring = np.isin(tissue_lines[:,:,:-1],[197,67])
    entry = ring & ~atlas_lines[:,:,:-1] & atlas_lines[:,:,1:]
    eligible = entry.sum(axis=2)==1
    # Work-grid AP/DV positions let opposing hemispheres identify the same ray.
    iz,iy = [np.unique(np.rint(np.arange(0,n-1,1/ratio)).astype(int)) for n in atlas.shape[:2]]
    az,ay = np.nonzero(eligible[np.ix_(iz,iy)])
    points,targets = [],[]
    for z,y in zip(iz[az],iy[ay]):
        a = int(np.argmax(entry[z,y]))+1
        ends = np.flatnonzero(~atlas_lines[z,y,a:])
        if not len(ends) or ends[0]<2 or tissue_lines[z,y,a+ends[0]] in (0,59,96):
            continue
        e = a+ends[0]
        boundaries = np.flatnonzero(np.diff(np.r_[False,optical_lines[z,y],False].astype(int))).reshape(-1,2)
        gaps = np.maximum(0,np.maximum(a-boundaries[:,1],boundaries[:,0]-e))*fine
        error = np.max(abs(boundaries-[a,e]),axis=1)*fine
        keep = (gaps<.016*diameter)&(error<.075*diameter)&(np.diff(boundaries,axis=1)[:,0]>=2)
        if keep.sum()!=1:
            continue
        optical_x = boundaries[keep][0].astype(float)-.5
        atlas_x = np.array([a,e])-.5
        if sign<0:
            optical_x = optical.shape[2]-1-optical_x
            atlas_x = atlas.shape[2]-1-atlas_x
        points.append([[z,y,optical_x[0]],[z,y,optical_x[1]]])
        targets.append([[z,y,atlas_x[0]],[z,y,atlas_x[1]]])
    if not points:
        return
    pts,dst = np.array(points),np.array(targets)
    def at(arr,pos):
        return ndimage.map_coordinates(arr,np.moveaxis(pos,-1,0),order=1,mode="nearest")
    def normals(mask,pos):
        smooth = ndimage.gaussian_filter(mask.astype("f4"),1.)
        grad = np.stack([at(g,pos) for g in np.gradient(smooth)],axis=-1)
        return -grad/np.maximum(np.linalg.norm(grad,axis=-1,keepdims=True),1.e-6)
    ns = normals(atlas,dst)
    optical_n = normals(optical,pts)
    alignment = (ns*optical_n).sum(axis=-1)
    contrast = np.minimum.reduce([at(image,pts+d*optical_n)-at(image,pts-d*optical_n) for d in (1.5,3.)])
    good = (alignment>.5)&(ns[:,:,2]*np.array([-sign,sign])>.4)&(contrast>.035)
    support = ndimage.binary_erosion(domain,iterations=2).astype("f4")
    good &= (at(support,pts)>.95)&(at(support,dst)>.95)
    for j,wall in enumerate(("lateral","medial")):
        use = good[:,j]
        offset = (dst[use,j,2]-pts[use,j,2])*fine*ns[use,j,2]
        contacts.add(f"section_{side}_{wall}",pts[use,j]*ratio+lo,ns[use,j],offset,
                     np.minimum(1.,contrast[use,j]/.30)*alignment[use,j])


def cavity_contacts(contacts, raw, labels, tissue, lr, mid, diameter, detail=None, coupled=False):
    """Match hemispheric lateral fluid spaces near WHS striatum/septum on the canonical grid."""
    p = contacts.pitch
    atlas_csf = labels==33
    optical_ids = np.zeros(labels.shape,"u1")
    atlas_ids = np.zeros_like(optical_ids)
    if not atlas_csf.any():
        return optical_ids,atlas_ids
    neighbourhood = np.isin(labels,[40,197])
    if not neighbourhood.any():
        return optical_ids,atlas_ids
    near = ndimage.distance_transform_edt(~neighbourhood)*p < .11*diameter
    enclosed = np.stack([ndimage.binary_fill_holes(t) for t in tissue.swapaxes(0,1)],axis=1)
    for side,sign,code in (("left",1,1),("right",-1,2)):
        hemi = (lr-mid)*sign>0
        guide = atlas_csf & near & hemi
        locations = np.argwhere(guide)
        if not len(locations):
            continue
        pad = int(np.ceil(.105*diameter/p))+2
        lo = np.maximum(0,locations.min(axis=0)-pad)
        hi = np.minimum(raw.shape,locations.max(axis=0)+pad+1)
        crop = tuple(slice(a,b) for a,b in zip(lo,hi))
        if detail is None:
            image,csf,half,fine = raw[crop],atlas_csf[crop],hemi[crop],p
            fine_labels = labels[crop]
        else:
            image,fine_labels,fine_lr,fine = detail(lo,hi)
            csf,half = fine_labels==33,(fine_lr-mid)*sign>0
        ratio = fine/p
        def resize(mask,scale,shape):
            return ndimage.affine_transform(mask,np.eye(3)*scale,output_shape=shape,
                                            order=0,mode="nearest")
        local_guide = csf & half & resize(near[crop],ratio,image.shape)
        if not local_guide.any():
            continue
        distance = ndimage.distance_transform_edt(~local_guide)*fine
        domain = (distance<.095*diameter)&half&resize(enclosed[crop],ratio,image.shape)
        optical,smoothed = optical_cavity(image,local_guide,domain,fine,diameter)
        optical_ids[crop][resize(optical,1/ratio,guide[crop].shape)] = code
        atlas_ids[crop][guide[crop]] = code
        # Reject artificial interfaces where the native CSF continues beyond
        # the hemisphere or anatomical search domain. Such a cut is no wall.
        truncated = csf&~local_guide
        match_domain = domain & ~ndimage.binary_dilation(truncated,iterations=2)
        points,normals,offset,weight = surface_pairs(optical,local_guide,match_domain,smoothed,fine,diameter)
        contacts.add("cavity_"+side,points*ratio+lo,normals,offset,weight)
        if coupled:
            section_contacts(contacts,side,sign,local_guide,fine_labels,optical,smoothed,match_domain,
                             fine,lo,diameter)
    return optical_ids,atlas_ids
