"""Serial sections of specimen fluorescence with fitted Waxholm region outlines."""

import json
import math
from pathlib import Path
import re
import tempfile

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label
import SimpleITK as sitk

from .atlas_overlay import AtlasOverlay, boundary_pixels
from .atlas_registration import _image, _run
from .channel_display import channel_rgb, display_limits
from .ims import ImsVolume


COLORS = ("#62ff72", "#597cdd")
OUTLINE = (255, 187, 53)
OUTLINE_ALPHA = .60
# WHS v4 annotations used to locate the first frontal cortical tissue in specimen space.
FRONTAL = {10, 77, *range(400, 409), 411, 413}
CAUDAL_FOREBRAIN = {95, 96, 97, 98, 99, 100, 108, 109, 110, 112, 113, 114, 115,
                    427, 430, 442, 443, 444, 448}
CEREBELLUM = (4, 5)  # Molecular layer and remaining cerebellum, WHS v4.


def _main_ap_span(labels, region_ids):
    """Inclusive bounds of the contiguous AP run containing the most target tissue."""
    counts = np.isin(labels, list(region_ids)).sum(axis=(0, 2))
    runs, number = label(counts > 0)
    if not number:
        raise ValueError("Missing fitted frontal or caudal forebrain labels for the requested section range.")
    mass = np.bincount(runs, weights=counts)
    planes = np.flatnonzero(runs == (1 + np.argmax(mass[1:])))
    return planes[0], planes[-1]


def section_extent(labels, anterior_high):
    """Inclusive Y indices from frontal onset to the continuous caudal cerebral endpoint."""
    frontal = _main_ap_span(labels, FRONTAL)
    caudal = _main_ap_span(labels, CAUDAL_FOREBRAIN)
    start, stop = (frontal[1], caudal[0]) if anterior_high else (frontal[0], caudal[1])
    if (stop-start)*(-1 if anterior_high else 1) <= 0:
        raise ValueError("The declared specimen anterior direction disagrees with the fitted region order.")
    return int(start), int(stop)


def specimen_samples(array, source_origin, source_pitch, grid, nearest=False):
    """Sample the native physical axes. Only axis flips, translation and pixel spacing change."""
    origin, spacing, size, signs = grid
    source = _image(array, source_pitch, source_origin)
    result = sitk.Resample(source, list(map(int, size)), sitk.Transform(3, sitk.sitkIdentity),
                           sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                           origin, spacing, np.diag(signs).astype(float).ravel(),
                           0, source.GetPixelID())
    return sitk.GetArrayFromImage(result)


def _focus(raw, observed, ids, hidden_ids, yslice, origin, pitch):
    # A small regular sample suffices for the bright injection-side focus.
    selection = (slice(None, None, 2), slice(yslice.start, yslice.stop, 2), slice(None, None, 2))
    data = raw[selection]
    valid = observed[selection] & ~np.isin(ids[selection], hidden_ids)
    if not valid.any():
        raise ValueError("No observed tissue in the section range.")
    threshold = float(np.percentile(data[valid], 99.8))
    groups, n = label(valid & (data >= threshold) & (data > 0))
    if not n:
        return None, None, threshold
    masses = np.bincount(groups.ravel(), weights=data.ravel())[1:]
    sites = np.array(np.nonzero(groups == masses.argmax()+1))
    center = 2*np.average(sites[::-1], axis=1, weights=data[tuple(sites)])
    center[1] += yslice.start
    bright = np.bincount(np.nonzero(groups)[2], weights=data[groups != 0], minlength=data.shape[2])
    return origin+pitch*center, bright, threshold


def _midline_at_site(run, stage, midline, site, xs, tool, work):
    """Find the native X crossing of the fitted WHS midline at the selected specimen Y,Z."""
    line = np.column_stack((xs, np.full(len(xs), site[1]), np.full(len(xs), site[2])))
    points = work / "points.txt"
    np.savetxt(points, line, header=f"point\n{len(xs)}", comments="", fmt="%.8f")
    _run([tool, "-tp", run/stage/"TransformParameters.0.txt", "-def", points,
          "-out", work, "-threads", "4"], work/"midline.log")
    values = re.findall(r"OutputPoint = \[([^\]]+)\]", (work/"outputpoints.txt").read_text())
    mapped = np.array([float(s.split()[0]) for s in values])
    if len(mapped) != len(xs):
        raise ValueError("Incomplete fitted midline lookup.")
    increasing = mapped[-1] > mapped[0]
    if not increasing:
        mapped, xs = mapped[::-1], xs[::-1]
    if not (np.all(np.diff(mapped) > 0) and mapped[0] < midline < mapped[-1]):
        raise ValueError("No unique fitted midsagittal crossing along specimen X at this site.")
    return float(np.interp(midline, mapped, xs)), bool(increasing)


def sagittal_positions(midline_x, outer_x, step):
    """Start at the outermost in-range stride and end exactly on the chosen native midline plane."""
    count = math.floor(abs(outer_x-midline_x)/step+1e-8)
    return midline_x+np.sign(outer_x-midline_x)*step*np.arange(count, -1, -1)


def section_rgb(planes, ids, observed, hidden_ids, windows):
    """Composite complete channels with region outlines. Older figures can request explicit pixel exclusions."""
    rgb = channel_rgb([(p, w["limits"], w["color"]) for p, w in zip(planes, windows)])
    if len(hidden_ids):
        hidden = np.isin(ids, hidden_ids)
        rgb[hidden] = 0
        observed = observed & ~hidden
    edge = boundary_pixels(ids, observed)
    rgb[edge] = np.rint(rgb[edge]*(1-OUTLINE_ALPHA) + np.array(OUTLINE)*OUTLINE_ALPHA).astype("u1")
    return rgb


def _draw_sheet(path, channels, ids, observed, bulb_ids, windows, coordinates, pitch, axis):
    h, count, w = ids.shape
    cols = math.ceil(math.sqrt(count*2.1*h/w))
    gap, label_h = 4, 18
    sheet = Image.new("RGB", (cols*(w+gap)-gap, math.ceil(count/cols)*(h+gap+label_h)-gap))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    bulb, cerebellum, cortex = [], [], []
    for i, coordinate in enumerate(coordinates):
        x0, z0 = i%cols*(w+gap), i//cols*(h+gap+label_h)
        regions = ids[:, i, :]
        rgb = section_rgb([ch[:, i, :] for ch in channels], regions, observed[:, i, :], (), windows)
        sheet.paste(Image.fromarray(rgb), (x0, z0))
        draw.text((x0+4, z0+h), f"{axis} {coordinate:.3f} mm", fill="#a7afbb", font=font)
        bulb.append(int(np.isin(regions, bulb_ids).sum()))
        cerebellum.append(int(np.isin(regions, CEREBELLUM).sum()))
        cortex.append(int(np.count_nonzero(np.isin(regions, list(FRONTAL)) & observed[:, i, :])))
        if i == count-1:
            length = round(1/pitch)
            end = x0+w-5
            draw.line((end-length, z0+h+7, end, z0+h+7), fill="white", width=2)
            draw.text((end-length-41, z0+h), "1 mm", fill="white", font=font)
    sheet.save(path)
    return dict(sections=count, columns=cols, bulb_pixels=bulb, cerebellum_pixels=cerebellum,
                hidden_bulb_pixels=[0]*count, hidden_cerebellum_pixels=[0]*count,
                observed_frontal_pixels=cortex)


def make_montage(manifest, output, tool, *, step_um=50, ims=None, stage="bspline", sagittal_side="auto",
                 outline_review=None):
    """Write two complete native-plane montages with registered borders."""
    if not np.isfinite(step_um) or step_um <= 0 or sagittal_side not in ("auto", "low-x", "high-x"):
        raise ValueError("Choose a positive spacing and a valid sagittal side.")
    step = step_um/1000
    manifest, output, tool = Path(manifest).resolve(), Path(output).resolve(), Path(tool).resolve()
    run = manifest.parent
    record = json.loads(manifest.read_text(encoding="utf-8"))
    atlas = record["atlas"]
    if atlas.get("orientation") != "RPI" or stage not in record["labels"]:
        raise ValueError("Choose a completed native Waxholm RPI fit and a fitted stage.")
    if output.exists():
        raise FileExistsError(f"Choose a new montage folder: {output}")
    outline_source = run/stage/"label-resample/result.mhd"
    if outline_review is not None:
        outline_review = Path(outline_review).resolve()
        review = json.loads(outline_review.read_text(encoding="utf-8"))
        if (Path(review["fit"]).resolve() != manifest or review["stage"] != stage
                or review["space"] != "specimen physical mm"):
            raise ValueError("Outline review must refer to the same specimen fit, stage and space.")
        outline_source = outline_review.parent/review["labels_mhd"]
    bulb_ids = [int(i) for i, name in record["names"].items() if "olfactory bulb" in name.lower()]
    if not bulb_ids:
        raise ValueError("Missing Waxholm bulb IDs.")
    origin = np.array(record["fixed_origin_mm"])
    pitch = np.array(record["fixed_spacing_mm"])
    ap_sign = record.get("initial_specimen_to_atlas_axis_signs_xyz", [1, 1, 1])[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(ims or record["specimen"]["path"], "r") as f, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        target = work/"figures"
        target.mkdir()
        view = ImsVolume(f, record["specimen"]["level"])
        overlay = AtlasOverlay(manifest, view)
        if len(view.labels) != 2:
            raise ValueError("This montage requires two fluorescence channels.")
        ids = overlay.labels[stage]
        observed = overlay.observed
        if not np.allclose(pitch*1000, view.pitch) or not np.allclose(origin*1000, view.bounds[:, 0]+view.pitch/2):
            raise ValueError("Registration grid differs from the physical IMS sampling.")
        start, stop = section_extent(ids, ap_sign < 0)
        anterior, posterior = origin[1] + pitch[1]*np.array([start, stop])
        yslice = slice(min(start, stop), max(start, stop)+1)
        pixel = float(min(pitch))
        extent = pitch*(view.size_xyz-1)
        nx, _, nz = np.floor(extent/pixel+1e-8).astype(int)+1
        ap_length = abs(posterior-anterior)
        positions = anterior+ap_sign*step*np.arange(math.floor(ap_length/step+1e-8)+1)
        cor = (np.array([origin[0], anterior, origin[2]]), np.array([pixel, step, pixel]),
               [nx, len(positions), nz], [1, ap_sign, 1])
        raw = [view.read_level(c, view.level) for c in view.labels]
        peak, bright_x, threshold = _focus(raw[0], observed, ids, (), yslice, origin, pitch)
        xs = origin[0]+pitch[0]*np.arange(view.size_xyz[0])
        if peak is None and sagittal_side == "auto":
            raise ValueError("No bright Ch1 focus. Specify --sagittal-side.")
        site = peak if peak is not None else [np.median(xs), (anterior+posterior)/2, origin[2]+extent[2]/2]
        mid_x, increasing = _midline_at_site(run, stage, atlas["midsagittal_x_mm"], site, xs, tool, work)
        low_fraction = None if bright_x is None else float(bright_x[xs[::2]<mid_x].sum()/bright_x.sum())
        if sagittal_side == "auto":
            low = peak[0] < mid_x
            if (low_fraction if low else 1-low_fraction) < .75:
                raise ValueError("The bright Ch1 signal is bilateral. Specify --sagittal-side.")
        else:
            low = (sagittal_side == "low-x") == increasing
        occupied_x = np.flatnonzero(observed[:, yslice, :].any(axis=(0, 1)))
        outer_x = xs[occupied_x[0] if low else occupied_x[-1]]
        if (outer_x-mid_x)*(-1 if low else 1) <= 0:
            raise ValueError("Selected side has no observed tissue.")
        sag_x = sagittal_positions(mid_x, outer_x, step)
        sag = (np.array([sag_x[0], anterior, origin[2]]), np.array([step, pixel, pixel]),
               [len(sag_x), math.floor(ap_length/pixel+1e-8)+1, nz], [1 if low else -1, ap_sign, 1])

        # The untrimmed transformix label image also covers bulb pixels outside the fitted
        # observation mask. Use the latter for contour support, never to cut the fluorescence.
        full_image = sitk.ReadImage(str(outline_source))
        full_ids = sitk.GetArrayViewFromImage(full_image)
        if (full_ids.shape != ids.shape or full_ids.dtype != ids.dtype or
                not np.allclose(full_image.GetOrigin(), origin) or
                not np.allclose(full_image.GetSpacing(), pitch) or
                not np.allclose(full_image.GetDirection(), np.eye(3).ravel())):
            raise ValueError("Resampled label image does not match specimen geometry.")
        windows, sheets = [], []
        for name, grid, coords, axis in (("coronal", cor, positions, "Y"), ("sagittal", sag, abs(sag_x-mid_x), "ML")):
            regions = specimen_samples(full_ids, origin, pitch, grid, nearest=True)
            valid = specimen_samples(observed.astype("u1"), origin, pitch, grid, nearest=True).astype(bool)
            signal = [specimen_samples(ch, origin, pitch, grid) for ch in raw]
            if name == "coronal":
                take = np.s_[::4, ::6, ::4]
                use = valid[take]
                for number, (c, data) in enumerate(zip(view.labels, signal), 1):
                    q = (65, 99.8) if number == 1 else (2, 99.5)
                    limits = display_limits(*np.percentile(data[take][use], q), number)
                    windows.append(dict(display_channel=number, ims_id=c, label=view.labels[c], color=COLORS[number-1],
                                        limits=limits, tissue_percentiles=q))
            else:
                signal = [ch.swapaxes(1, 2) for ch in signal]
                regions, valid = regions.swapaxes(1, 2), valid.swapaxes(1, 2)
            sheet = _draw_sheet(target/f"{name}-montage.png", signal, regions, valid, bulb_ids, windows, coords, pixel, axis)
            sheet.update(origin_xyz_mm=grid[0].tolist(), spacing_xyz_mm=grid[1].tolist(),
                         size_xyz=list(map(int, grid[2])), axis_signs_xyz=list(map(int, grid[3])))
            sheets.append(sheet)
            del signal, regions, valid
        coronal, sagittal = sheets
        coronal.update(specimen_y_mm=positions.tolist(), order="anterior to posterior")
        sagittal.update(specimen_x_mm=sag_x.tolist(), distance_from_midline_mm=abs(sag_x-mid_x).tolist(),
                        midline_specimen_x_mm=mid_x, midline_evaluated_at_yz_mm=list(site[1:]),
                        order="injection-side lateral to representative native midline plane; anterior left",
                        side_rpi_x="low-x" if low == increasing else "high-x",
                        side_specimen_x="low-x" if low else "high-x", side_choice=sagittal_side,
                        focus_specimen_xyz_mm=peak.tolist() if peak is not None else None,
                        threshold=threshold, bright_intensity_fraction_low_x=low_fraction)
        meta = dict(fit=str(manifest), stage=stage, specimen=record["specimen"], atlas=atlas["reference"],
                    domain=record.get("hemisphere_domain"), space="specimen physical mm",
                    sections=coronal["sections"], coronal=coronal, sagittal=sagittal, channels=windows,
                    step_um=step_um, bulb_ids=bulb_ids, frontal_onset_ids=sorted(FRONTAL),
                    cerebellum_ids=CEREBELLUM, caudal_forebrain_ids=sorted(CAUDAL_FOREBRAIN),
                    cutoff="first fitted frontal cortex through last caudal cerebral cortex/hippocampus within observed tissue; use the contiguous AP run with the most corresponding label voxels at each end",
                    ap_limits_mm=[float(anterior), float(posterior)],
                    fluorescence="original IMS fit level, linear interpolation, identity physical transform",
                    outlines=dict(source=str(outline_source), interpolation="nearest",
                                  support="adjacent observed pixels", rgb=OUTLINE, opacity=OUTLINE_ALPHA),
                    hidden_ids=[], hidden="no fluorescence pixels hidden by atlas region")
        if outline_review is not None:
            meta["outlines"].update(review=str(outline_review), excluded_display_ids=review["excluded_display_ids"])
        (target/"montage.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        target.rename(output)
    return meta
