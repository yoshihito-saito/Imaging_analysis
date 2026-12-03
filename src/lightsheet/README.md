# LifeCanvas light-sheet imaging

The first deliverable is an interactive viewer for one real acquisition from
SHIELD-cleared tissue. The viewer gives the operator a way to inspect the
volume and its channels before choosing a biological measurement.

## Inputs and scope

Use an existing acquisition directory and its original metadata in place.
Determine from the export whether the input is tiled or stitched, how channels
are identified, and which axes and physical spacings are documented. Select the
reader and supported export type from a representative dataset. Keep unknown
orientation or spacing visible to the operator.

## First implementation handoff

Put the reader and viewer in this directory. Use the project-level `scripts/`
for an entry point if needed and `tests/` for known-answer checks. Reuse a
suitable viewer when it supports the acquisition size and channel navigation.

The operator should be able to open the acquisition, switch channels, navigate
XY, XZ and YZ at the same location, and adjust display contrast while preserving
the source intensities. Show physical units and scale bars when calibration is
known. If the export is tiled, identify the viewed tile or verified mosaic.

Acceptance requires a known-answer axis/channel test and a recorded interactive
check on one actual export. Compare dimensions, channel identities and spacing
to the acquisition metadata. Verify that a recognizable location follows the
crosshair across views and that calibrated scale bars agree with voxel spacing.
Record acquisition identity, software version and any unverified metadata.

## Launch the viewer

From PowerShell on the lab workstation, with the R: drive mapped, run

```powershell
Set-Location E:\Imaging_analysis
conda activate base
$acquisition = 'R:\shared\data\AutoMaze\RF005\20261113_11_22_57_sample_1_ev267_Destripe_DONE'
python scripts\view_lightsheet.py "$acquisition"
```

Pass either the acquisition folder containing one `.ims` or the file itself.
The workstation's base environment already has h5py, NumPy, Matplotlib and Tk.
For a separate Python environment with Tk, the optional dependencies are
available with `python -m pip install -e ".[lightsheet]"`.

The viewer opens one complete XZ slice fitted to the window. Resizing the
window in **Fit** mode keeps the entire slice visible at its physical aspect
ratio. Fit targets half the native sample count along each in-plane
axis, independent of window size. On RF005 this is a 1,001 × 664 XZ image from
the 2,003 × 1,328 native slice. Click a feature,
then use **+**, **−** or **Ctrl+wheel** to zoom around
the crosshair. The viewer reads a finer stored IMS level as you zoom in and
a coarser one as you zoom out. **1:1** shows the native image with one canvas
pixel per voxel on RF005. **Fit** returns to the whole slice.

Use **Orientation** to switch to XY or YZ at the same location, or choose
**All three** for linked panes. The channel menu also preserves the location.
Scroll over XY to step through Z, XZ to step through Y, or YZ to step through
X. Each wheel step advances one slice at the displayed resolution.
Use the bottom slider to jump directly to a native slice index. In XZ it
controls Y, in XY it controls Z, and in YZ it controls X. Click the track or
drag and release. The label follows the drag and the image loads at release.
Left and right arrow keys step by one native index when the slider has focus.
In **All three**, clicking or scrolling a pane selects its axis for the slider.
For adjacent slices the reader keeps one block-aligned neighborhood per
orientation in session RAM, up to 16 MiB each, and reuses its decoded pixels.
Enter black and white intensity limits and click **Apply**,
or click **Auto** to use the 1st and 99.5th percentiles of samples from the
current planes. Contrast is display-only and is remembered per channel.
The readout shows the zero-based **native XYZ** indices, physical location
when calibrated, and the intensity and voxel spacing of the **displayed level**.
Overview intensities can differ from native intensities at the same location.

Level 0 is the original stitched sampling. The viewer reads the visible
rectangle from the selected level and channel on the network drive. To lock
the display to one level across zoom settings, add `--level 0` for native
data or choose another stored level, for example

```powershell
python scripts\view_lightsheet.py "$acquisition" --level 3
```

## 3D volume and display background

Open **3D volume** in the same window. Drag to rotate, use the wheel to zoom,
and adjust **Opacity**, **Black** and **White** to inspect internal signal.
**Reset view** restores the initial camera. **Auto** sets the 3D intensity
range from the 5th and 99th percentiles of a regular subsample of the current
preview. The colored XYZ axes show acquisition directions. The tab renders
the existing stitched voxel data by accumulating emitted light and absorption
along physical, orthographic viewing rays. Dragging uses fewer rays and depth
samples. Releasing the mouse refines the image.

To start directly in the filtered 3D view, run

```powershell
python scripts\view_lightsheet.py "$acquisition" --filtered-3d
```

This preset enables rolling-ball subtraction at 250 µm (25 native voxels for
uncalibrated images) and sets **3D threshold** to `auto`. In this mode the
cutoff is the 95th percentile of the corrected preview sampled every third
voxel in each dimension, including empty space. The status line reports the
applied cutoff. Enter a nonnegative intensity in **3D threshold** and press
Enter or **Apply** to adjust it. A cutoff of zero disables thresholding.
After background subtraction, voxels below the cutoff become transparent.
Voxels at or above it go through the existing contrast and opacity controls.
This 3D viewing setting can also suppress weak labeled structures.

The 3D source is the finest stored level that fits a single decoded channel
in 48 MiB. RF005 sample 1 uses level 3, 250 × 426 × 166 XYZ, approximately
64 µm per voxel. 3D camera zoom magnifies this preview. The **Slices** tab
supports native 8 µm inspection.

**Rolling ball** toggles background subtraction for both tabs. The initial
radius is 500 µm for calibrated data. Edit the radius and press Enter to apply.
The method estimates a 3D background per channel using a physically scaled
ellipsoidal kernel on a linearly sampled overview grid (target three grid
samples per radius, normally limited to two million voxels). If the requested
radius fits the 3D preview but is smaller than the coarse grid spacing, the
filter uses the full preview grid. On sample 1 a 100 µm radius spans about
1.6 preview voxels. Kernel height uses the
grid radius in intensity units scaled from its 1st–99th percentile span to
255 counts. The viewer interpolates the background at voxel centers, subtracts
it and clips negative display values to zero. The same field is sampled in every
orientation and in 3D. The slice readout shows the source intensity and the
corrected value separately. This is an approximate display correction. A radius
comparable to a broad labelled structure can attenuate that structure. The
viewer writes no corrected volume or reconstruction to the acquisition folder.

## RF005 sample 1

`metadata.json` and `metadata.txt` describe two XY tile positions,
each with 2,000 × 1,800 pixels and 1,328 images per channel. The export includes
per-channel TIFF tiles, stitched per-Z/per-channel TIFFs in `All_Channels`,
and the combined `sample_1_ev267.ims`. The viewer reads the stitched IMS.
`IMS_Notes.txt` identifies Ch0 as Ex 488 / filter 488F and Ch1 as Ex 640 /
filter 640F. The IMS channel-name fields are unspecified.

The native mosaic has **2,003 × 3,410 × 1,328 voxels** (XYZ, unsigned 16-bit).
The recorded sampling is **8 × 8 × 8 µm**. The IMS extents are
16,024 × 27,280 × 10,624 µm. Its HDF5 arrays use ZYX order and include
block padding, which the reader crops to each level's logical dimensions.
The level 1 overview used by Fit has 1,001 × 1,705 × 664 voxels.
Overview pitch uses the same physical extents divided by each level's logical
dimensions. Axes are stitched-image coordinates. Anatomical orientation and
fluorophore identities are unknown.

See the [verification record](../../plan_and_log/2026-11-27-lightsheet-setup.md)
for the native TIFF comparison and live viewer checks. The layout of the
multiresolution container is documented in the
[Imaris file format description](https://imaris.oxinst.com/support/imaris-file-format).

## Atlas registration and review

### Native Waxholm Space for RF005

The current reference is the original WHS SD rat T2-star v1.01 MRI and v4
annotation. Put `WHS_SD_rat_T2star_v1.01.nii.gz`, `WHS_SD_rat_atlas_v4.nii.gz`
and `WHS_SD_rat_atlas_v4.label` in the same directory. The local verified
copies are under `outputs/atlases/WHS-native-v4`.
[WHS distribution](https://www.nitrc.org/frs/?group_id=1081) ·
[WHS v4 publication](https://www.nature.com/articles/s41592-023-02034-3)

Run these PowerShell commands from the repository root. Open the completed
screen-right fit with

```powershell
$s = "outputs/RF005/sample_1"
$ims = "$s/source/sample_1_ev267.ims"
& .\outputs\registration-env\Scripts\python.exe scripts/view_lightsheet.py $ims --atlas-fit "$s/atlas_fit/WHS-v4-screen-right-01/registration.json"
```

For a new screen-right fit with manual editing, run

```powershell
$out = "$s/atlas_fit/WHS-right-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\outputs\registration-env\Scripts\python.exe scripts/register_lightsheet.py $ims $out --waxholm outputs/atlases/WHS-native-v4 --elastix outputs/elastix-5.3.1/elastix.exe --channel 1 --draw-screen-right --screen-right "$s/whs_review/sample1-midline.json"
```

1. In XZ, click the midline near its dorsal and ventral ends on the same slice.
   The pink line follows those two points. The selected side is the side with
   increasing image X (screen right). Anatomical specimen laterality is unknown.
2. Move the Y slider to add sections. The editor interpolates the midline
   between marked slices and extends the end lines outside their Y range.
   One marked slice defines a plane for the full volume. Click twice again on
   the same section to replace its line. **Marked Y** returns to a saved slice.
3. **Save and fit right side…** saves a specimen-specific JSON, runs the fit
   in the new output folder and opens the result. In an ordinary slice viewer
   **Edit midline → Save as…** saves marks for a later fit.

Omit `--draw-screen-right` to fit directly from a saved midline. Omit both
right-side flags for a whole-volume fit. For another acquisition, start with
`--draw-screen-right` and no input marks. The atlas half follows the WHS
midsagittal plane at native world X = 0 mm. The edited specimen line changes
the fitting mask and exported labels on the next run.

Registration uses physical millimeters and each input's own voxel centers.
RF005 is acquired at 8 µm, the level-2 specimen grid is approximately 32 µm,
and the T2-star MRI and v4 labels share a 39.0625 µm grid. The multiresolution
optimizer interpolates MRI intensities linearly. Label export uses nearest
neighbors on the specimen registration grid. Native zoom in the viewer
preserves this overlay sampling. The manifest includes the rigid change of
coordinate basis from oriented atlas mm to native WHS RAS mm. The registration
MRI is restricted to the filled annotation envelope. Metric sampling includes
a surrounding 0.5 mm band rounded up along each axis; in screen-right mode
the sampler still excludes the opposite hemisphere. The collar is excluded
from the exported specimen support.

### Previous Princeton RAtlas pilot

RF005 sample 1 has a verified local IMS copy under `outputs/RF005/sample_1/source`.
The archived Princeton RAtlas fits were rejected for regional quantification.
To inspect the previous whole-volume fit from the repository root, run

```powershell
python scripts/view_lightsheet.py outputs/RF005/sample_1/source/sample_1_ev267.ims --atlas-fit outputs/RF005/sample_1/atlas_fit/v02/registration.json
```

The viewer opens the 640 nm channel in XZ. Use **Atlas** to switch between
`affine` (whole-brain alignment), `bspline` (smooth local adjustment), and
`Off`. Click a location to read the candidate WHS region at the crosshair.
Changing channel preserves the overlay. Images can reach native sampling when
zooming; boundaries have the approximately 32 µm sampling of the registration.
The overlay clips boundaries to an automatic tissue mask. Internal damage or
an imaging artifact can still be included in that mask. A blank location
may be outside the estimated tissue or have no atlas annotation.

For a new fit install `python -m pip install -e ".[lightsheet-registration]"`
and obtain the elastix and transformix executables from the same
[elastix release](https://github.com/SuperElastix/elastix/releases/tag/5.3.1).
Use the template `PRA.tif` and `PRA_WHS_v4_anns.tif` from
[Princeton RAtlas dataset version 6](https://figshare.com/articles/dataset/Princeton_RAtlas_PRA_/24207429/6)
with the [Waxholm v4 region ID table](https://www.nitrc.org/frs/download.php/12261/WHS_SD_rat_atlas_v4.label).
The following commands use the local registration environment and downloaded files.
Choose a new output directory for each run.

```powershell
$sample = "outputs/RF005/sample_1"
$atlas = "outputs/atlases/PRA-v6"
$fit = "$sample/atlas_fit/new-run"
& .\outputs\registration-env\Scripts\python.exe scripts/register_lightsheet.py "$sample/source/sample_1_ev267.ims" $fit --template "$atlas/PRA.tif" --annotation "$atlas/PRA_WHS_v4_anns.tif" --table "$atlas/WHS_SD_rat_atlas_v4.label" --elastix outputs/elastix-5.3.1/elastix.exe --channel 1 --level 2 --atlas-axes 3 2 1 --threads 10
& .\outputs\registration-env\Scripts\python.exe scripts/check_lightsheet_fit.py "$fit/registration.json" "$sample/landmarks-mm.csv" --transformix outputs/elastix-5.3.1/transformix.exe --output "$fit/qc"
```

The specimen is fixed. Its logical IMS grid and physical voxel centers define
the output coordinates. The three signed, one-based `--atlas-axes` entries
select the TIFF array axes for specimen Z, Y, X; a negative sign reverses that
axis. Both atlas files receive the same orientation. The first oriented atlas
voxel center is (0, 0, 0) mm. Confirm orientation per acquisition. RF005 has
no confirmed specimen left/right marker. The code initializes center and scale
from foreground moments, then fits rigid, affine and optional B-spline stages
by mutual information. The fixed tissue mask restricts metric sampling.
`--valid-mask` intersects it with an optional curated Boolean ZYX NPY on the
registration grid. `--affine-only` omits the refinement. Viewer contrast,
rolling-ball subtraction and projection thresholding do not enter this fit.

For a retained-hemisphere fit, add `--hemisphere PATH.json` and choose a new
output directory. The JSON contains `side` (`high-x` or `low-x`),
`specimen_midline_yx_mm` and `atlas_midline_yx_mm`. Each midline is a list
of at least two ascending [Y, X] points in that volume's oriented physical
millimeters. X varies linearly between coronal sections, stays constant beyond
the end points and is held fixed in depth. Inspect the midline in both volumes
before fitting. For RF005 the reviewed input is
`outputs/RF005/sample_1/hemisphere_review/high-x.json`. Moments and metric
sampling use the selected tissue in each volume; native intensity context is
retained across the midline. In this mode `observed.npy` denotes the fitted
part of observed tissue, and exported `labels.npy` values are zero outside
that domain. Zero there does not indicate absent tissue. Use the same landmarks
on the retained side to compare candidate and whole-volume transforms.

The run stores the specimen-to-oriented-atlas transform chain, linearly
resampled intensity previews and nearest-neighbor region IDs on the specimen
grid. Keep the run in place when reusing elastix transforms with absolute
references. For regional use, intersect `labels.npy` with `observed.npy`.
The region table uses the original integer IDs. The manifest records provenance,
geometry and input hashes. The QC command takes preselected landmark pairs in
specimen and oriented-atlas mm, reports distances in atlas mm, samples the
local Jacobian determinant on a roughly 0.5 mm grid inside estimated tissue,
and saves a boundary-overlay montage. See the
[sample 1 registration record](../../plan_and_log/2026-11-28-rf005-atlas-quantification.md).
