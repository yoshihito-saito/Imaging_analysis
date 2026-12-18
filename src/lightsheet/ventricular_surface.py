"""Estimate both walls of an optical ventricular compartment in a unilateral 3D crop."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from skimage.filters import threshold_otsu


def ordered_walls(interior_cost, entry_cost, exit_cost, spacing):
    """Minimize region, oriented edge and AP/DV variation costs with ordered walls.

    Each Z,Y column runs from lateral tissue toward the midline. Its fluid
    compartment occupies (entry, exit]. Equal walls represent an empty column.
    """
    nz, ny, nx = interior_cost.shape
    node = np.arange(2*nz*ny*nx, dtype=np.int32).reshape(2,nz,ny,nx)
    source, sink = node.size, node.size+1
    rows, cols, caps = [], [], []

    def arc(a, b, w):
        a,b,w = np.broadcast_arrays(a,b,w)
        rows.append(a.ravel())
        cols.append(b.ravel())
        caps.append(w.ravel())

    # Every voxel on the source side of wall k is labelled x <= k.
    # Taking a forward difference telescopes to the cost at the selected wall.
    delta = np.stack((np.diff(entry_cost, axis=-1, prepend=entry_cost[..., :1])-interior_cost,
                      np.diff(exit_cost, axis=-1, prepend=exit_cost[..., :1])+interior_cost))
    signed = np.rint(delta*256).astype(np.int32)
    inc, dec = signed > 0, signed < 0
    arc(node[inc],sink,signed[inc])
    arc(source,node[dec],-signed[dec])
    # Any feasible common constant pair bounds the optimum above. Use the
    # sum of all unary capacities so hard constraints can never reduce its cost.
    hard = 1+int(np.abs(signed.astype(np.int64)).sum())
    if hard > np.iinfo(np.int32).max:
        raise ValueError("Crop exceeds integer flow capacity.")
    arc(node[..., 1:],node[..., :-1],hard)
    arc(node[0],node[1],hard)
    arc(source,node[..., 0],hard)
    arc(node[..., -1],sink,hard)
    for axis in (0,1):
        n = np.moveaxis(node,axis+1,0)
        weight = max(1,round(256*.5*spacing[2]/spacing[axis]))
        arc(n[1:],n[:-1],weight)
        arc(n[:-1],n[1:],weight)
    graph = sparse.csr_matrix((np.concatenate(caps),(np.concatenate(rows),np.concatenate(cols))),
                              shape=(sink+1,sink+1),dtype=np.int32)
    result = maximum_flow(graph,source,sink)
    residual = graph-result.flow
    residual.eliminate_zeros()
    connected = breadth_first_order(residual,source,directed=True,return_predecessors=False)
    chosen = np.zeros(sink+1,bool)
    chosen[connected] = True
    return chosen[node].sum(axis=-1)-1


def optical_compartment(raw, spacing_zyx):
    """Return entry/exit X positions (crop voxels), evidence and sampled Z/Y indices.

    The caller supplies a unilateral crop in which X increases from striatum
    towards the septum and brackets the two walls. No atlas or other channel
    enters this estimate. Smoothing can bridge gaps; evidence is measured
    separately so interpolated surfaces need not be treated as observations.
    """
    raw = np.asarray(raw)
    pitch = np.asarray(spacing_zyx,dtype=float)
    if (raw.ndim!=3 or pitch.shape!=(3,) or not np.isfinite(pitch).all() or np.any(pitch<=0)
            or np.min(raw.shape)<3 or not np.isfinite(raw).all() or raw.min()<0):
        raise ValueError("Expected finite nonnegative ZYX fluorescence and physical voxel spacing.")
    if raw.shape[2]*pitch[2] < 1.5:
        raise ValueError("The crop needs reference tissue on both sides of the ventricle.")
    step = np.maximum(1,np.rint(.064/pitch[:2]).astype(int))
    zs,ys = [np.arange(0,n,s) for n,s in zip(raw.shape[:2],step)]
    smooth = ndimage.gaussian_filter(np.log1p(raw.astype('f4')), .032/pitch,mode="nearest")
    image = smooth[::step[0],::step[1]]
    dx = pitch[2]
    span = 2*round(.9/dx)+1
    reference = ndimage.grey_closing(image,size=(1,1,span),mode="nearest")
    darkness = np.maximum(reference-image,0.)
    high = float(np.percentile(darkness,95))
    if high < 1.e-5:
        empty = np.zeros(image.shape[:2],dtype=float)
        return dict(entry=empty,exit=empty.copy(),supported=empty.astype(bool),strength=empty.copy(),
                    exit_supported=empty.astype(bool),exit_strength=empty.copy(),zs=zs,ys=ys)
    # The optical compartment may contain relatively bright inclusions.
    # Limit the influence of individual dark or bright voxels on region cost.
    dark = np.minimum(darkness/high,1.)
    split = threshold_otsu(dark)
    interior_cost = (split-dark)*(dx/.12)
    # Signed local step score at the *face* between x and x+1.
    radius = max(1,round(.096/dx))
    padded = np.pad(image,((0,0),(0,0),(radius-1,radius)),mode="edge")
    cs = np.cumsum(np.pad(padded,((0,0),(0,0),(1,0))),axis=-1,dtype=float)
    averages = (cs[...,radius:]-cs[...,:-radius])/radius
    fall = averages[...,:image.shape[-1]]-averages[...,radius:radius+image.shape[-1]]
    edge = np.clip(fall/high,-1,1)
    entry,exit = ordered_walls(interior_cost,-edge,edge,pitch*[step[0],step[1],1])
    # Require local evidence on the lateral wall itself, a compartment at
    # least three native samples wide, and a complete tissue-side neighbourhood.
    # Noise is estimated from differences measured in the adjacent lateral tissue.
    i = np.arange(-3*radius,-radius)
    ix = np.maximum(0,entry[...,None]+i)
    tissue = np.take_along_axis(fall,ix,axis=-1)
    baseline = np.median(tissue,axis=-1)
    mad = np.median(abs(tissue-baseline[...,None]),axis=-1)
    strength = np.take_along_axis(fall,entry[...,None],axis=-1)[...,0]-baseline
    supported = ((exit-entry>=3)&(entry>=3*radius)&(exit<raw.shape[2]-radius-1)
                 &(strength>np.maximum(3*1.4826*mad,.02)))
    # For the medial wall the tissue reference is on the other side of the
    # compartment. Visible entry and exit need not occur in the same column.
    medial_reference = np.minimum(raw.shape[2]-1,exit[...,None]-i)
    medial_tissue = -np.take_along_axis(fall,medial_reference,axis=-1)
    medial_baseline = np.median(medial_tissue,axis=-1)
    medial_mad = np.median(abs(medial_tissue-medial_baseline[...,None]),axis=-1)
    medial_step = -np.take_along_axis(fall,exit[...,None],axis=-1)[...,0]-medial_baseline
    medial_ok = ((exit-entry>=3)&(entry>=radius)&(exit<raw.shape[2]-3*radius)
                 &(medial_step>np.maximum(3*1.4826*medial_mad,.02)))
    return dict(entry=entry+.5,exit=exit+.5,supported=supported,strength=strength,
                exit_supported=medial_ok,exit_strength=medial_step,zs=zs,ys=ys)


def corroborating_step(profiles, pitch_x, fit_pitch):
    """Check a proposed wall against a second image with a free bidirectional search.

    Input axes are Z, Y and lateral-to-medial distance, centred on the proposed
    wall at every Z,Y. Return an offset in mm only if both AP halves independently
    support a distinct transition. A caller can compare this offset with zero.
    """
    values = np.asarray(profiles, dtype=float)
    if (values.ndim!=3 or values.shape[1]<2 or values.shape[-1]%2!=1
            or not np.isfinite(values).all() or np.any(values<0)
            or not (np.isfinite(pitch_x) and pitch_x>0 and np.isfinite(fit_pitch) and fit_pitch>0)):
        raise ValueError("Expected a finite nonnegative, centred ZYX patch and positive spacings.")
    center = values.shape[-1]//2
    width, gap = max(1,round(.08/pitch_x)),max(1,round(.02/pitch_x))
    limit = int(np.floor(.50/pitch_x))
    if center < limit+gap+width or limit < 2:
        raise ValueError("Patch must cover both tissue flanks and the displacement search.")
    pos = center+np.arange(-limit,limit+1)
    # A fixed gain per optical profile preserves the location of a tissue
    # step. A logarithm applied before differencing moves the steepest
    # point of the same physical edge as the lumen/tissue ratio changes.
    low,high = np.percentile(values,[10,90],axis=-1,keepdims=True)
    norm = (values-low)/np.maximum(high-low,np.finfo(float).eps)
    cs = np.cumsum(np.pad(norm,((0,0),(0,0),(1,0))),axis=-1)
    fall = (cs[...,pos-gap]-cs[...,pos-gap-width]-cs[...,pos+gap+width]+cs[...,pos+gap])/width
    peaks = []
    for half in np.array_split(fall,2,axis=1):
        score = np.median(half,axis=(0,1))
        best = int(np.argmax(score))
        if best in (0,len(score)-1) or score[best]<=.02 or (half[...,best]>0).mean()<.75:
            return dict(status="insufficient local step",offset_mm=None)
        # Only distinct competing peaks count as alternatives; a flank of
        # a broad peak is not a second optical boundary.
        regional = ndimage.maximum_filter1d(score,size=3,mode="nearest")==score
        rival = regional & (abs(pos-pos[best])*pitch_x>2*fit_pitch)
        if np.any(score[rival]>=.9*score[best]):
            return dict(status="competing optical boundary",offset_mm=None)
        peaks.append(float((pos[best]-center)*pitch_x))
    if abs(peaks[0]-peaks[1])>fit_pitch:
        return dict(status="AP halves disagree",offset_mm=None,half_offsets_mm=peaks)
    return dict(status="measured",offset_mm=float(np.mean(peaks)),half_offsets_mm=peaks)


def persistent_wall_patches(optical_x_mm, atlas_x_mm, supported, spacing_zy_mm,
                            *, target_mm=.20, minimum_ap_mm=.16):
    """Identify connected, like-signed discrepancies on a regular DV by AP grid.

    Positive labels mean optical X exceeds atlas X. Missing or held-out sites
    can be removed through supported. A patch needs shared faces, extent in
    AP and observations on at least two DV rows.
    """
    optical = np.asarray(optical_x_mm, dtype=float)
    atlas = np.asarray(atlas_x_mm, dtype=float)
    supported = np.asarray(supported, dtype=bool)
    spacing = np.asarray(spacing_zy_mm, dtype=float)
    if (optical.ndim != 2 or atlas.shape != optical.shape or supported.shape != optical.shape
            or spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not np.isfinite([target_mm, minimum_ap_mm]).all() or min(target_mm, minimum_ap_mm) <= 0):
        raise ValueError("Expected aligned DV by AP surfaces with positive physical spacing and limits.")
    labels = np.zeros(optical.shape, dtype=np.int32)
    valid = supported & np.isfinite(optical) & np.isfinite(atlas)
    residual = optical - atlas
    for direction in (-1, 1):
        groups, _ = ndimage.label(valid & (direction * residual > target_mm))
        for idx, bounds in enumerate(ndimage.find_objects(groups), start=1):
            depth, ap = bounds
            if depth.stop-depth.start < 2 or (ap.stop-ap.start-1)*spacing[1] < minimum_ap_mm:
                continue
            labels[bounds][groups[bounds] == idx] = direction * idx
    return labels
