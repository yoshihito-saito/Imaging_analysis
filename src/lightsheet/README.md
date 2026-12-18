# LifeCanvas light-sheet imaging

Open a stitched LifeCanvas Imaris volume, compare channels and inspect
Waxholm Space (WHS) rat atlas boundaries in specimen coordinates.

| Task | Start here | Result |
| --- | --- | --- |
| Browse a stitched volume | [Viewer](#launch-the-viewer) | Calibrated slices, channel comparison and playback |
| Inspect fluorescence in 3D | [Volume display](#3d-volume-and-display-background) | Rotatable preview with display-only filtering |
| Fit the atlas and inspect an overlay | [Fit atlas](#atlas-registration-and-review) | Viewer manifest and specimen-grid label arrays |
| Export paired channel figures | [Serial montages](#serial-fluorescence-montages) | Coronal and injection-side sagittal PNGs with sampling metadata |

## Inputs and scope

Open a single-time-point `.ims` file or its acquisition directory. The reader
uses the stored pyramid, logical dimensions and physical bounds. Confirm
channel IDs and anatomical directions for each acquisition. In particular,
the December 1 RF005 rescan has 4 µm isotropic sampling and anterior at
higher Y. The [earlier sample](#rf005-sample-1) has 8 µm sampling.
Keep microscopy files, atlas downloads, caches and run directories on lab
storage. The examples use local paths relative to the repository root.

## Launch the viewer

From PowerShell on the lab workstation, with the R: drive mapped, run

```powershell
Set-Location E:\Imaging_analysis
conda activate base
$acquisition = 'R:\shared\data\AutoMaze\RF005\20261201_11_22_35_RF005_1625x_ys2375_Destripe_DONE'
python scripts\view_lightsheet.py "$acquisition"
```

Pass either the acquisition folder containing one `.ims` or the file itself.
The workstation's base environment already has h5py, NumPy, Matplotlib and Tk.
For a separate Python environment with Tk, the optional dependencies are
available with `python -m pip install -e ".[lightsheet]"`.

The viewer opens one complete XZ slice fitted to the window. Resizing the
window in **Fit** mode keeps the entire slice visible at its physical aspect
ratio. Fit targets half the native samples on each in-plane axis. Navigation
uses the same stored resolution while moving and at rest. For a pending read,
the status shows the requested location and identifies the last displayed
image. Click a feature to center it. **Ctrl+wheel** zooms at the mouse pointer
in any pane, keeping the underlying physical point at the same screen
position. The crosshair and slice index stay fixed until you click or browse.
The **+** and **−** buttons zoom around the view center. The viewer reads a finer stored IMS level as you zoom in and
a coarser one as you zoom out. **1:1** shows the native image with one canvas
pixel per voxel on RF005. **Fit** returns to the whole slice.

Use **Orientation** to switch to XY or YZ at the same location, or choose
**All three** for linked panes. The channel menu also preserves the location.
The dark viewer's **Slice** menu shows each individual channel in grayscale.
On the December 1 RF005 export **Ch1 · 488 nm** and **Ch2 · 640 nm** correspond
to stored IMS channel IDs 0 and 1. Command-line registration uses the stored ID.
**Merge** adds the independently windowed channels in their chosen colors;
**Side by side** shows one colored pane per channel at the same position,
orientation and zoom. Click a channel's color swatch to change it. Select
**Contrast / 3D channel** to adjust that channel's black and white limits. The slice
readout reports the original channel values. The 3D tab uses the active
channel. To open directly in either comparison mode use
`--channel-view merge` or `--channel-view side-by-side`.
For Ch2 the initial and Auto white-to-black span is 1.5 times the estimated
span in both slices and 3D. Manual Black and White values take precedence.

Clear **Crosshair** to hide both cyan lines in all panes. Left-drag a rectangle
in an image to crop the display to that physical region. The crop applies to
both channels and uses finer IMS levels as needed. Double-click to return to
the view before the first rectangle. **Fit** resets to the entire slice.

Scroll over XY to step through Z, XZ to step through Y, or YZ to step through
X. Each wheel step advances one slice at the requested viewing resolution.
Use the bottom slider to jump directly to a native slice index. In XZ it
controls Y, in XY it controls Z, and in YZ it controls X. Click the track or
drag and release. Large volumes request slices during the drag. Small volumes
load the requested slice on release.
Left and right arrow keys step by one native index when the slider has focus.
In **All three**, clicking or scrolling a pane selects its axis for the slider.
Use **◀** or **▶** beside the slider to play toward lower or higher slice
indices. **■** pauses. Select a target of **10, 30 or 60 FPS** (default 30).
**Step** selects a fixed stride of 1, 2 or 4 slices at the displayed level.
The default is 2 (every other slice) in either direction. Playback stops at
the first or last slice, including an endpoint between stride positions. The achieved rate
depends on the source, current viewport and channel layout.
For zooms the viewer reuses exact rectangles from recently displayed slices
(up to 96 MiB). The background reader reuses decompressed native chunks
across overlapping views (up to 256 MiB). New native regions still require
a read from the source. Other levels use the reader's slab cache.

For a large network IMS, prepare the optional local Fit cache once, then open
the viewer normally.

```powershell
python scripts/view_lightsheet.py "$acquisition" --prepare-slice-cache
python scripts/view_lightsheet.py "$acquisition"
```

The cache holds the unchanged stored Fit-level pixels for each channel, in
small local 3D blocks indexed by the source path, byte size and modification
time. The December 1 RF005 cache uses about 56 GB under
`outputs/lightsheet-cache`. Native zoom reads the original IMS. The window
title includes **Local slice cache** when the prepared files are in use.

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

Use `python -m pip install -e ".[lightsheet-registration]"` and matching
elastix and transformix executables from the [elastix release](https://github.com/SuperElastix/elastix/releases/tag/5.3.1).
The viewer can launch the project-local `outputs/registration-env/Scripts/python.exe`
or use the current interpreter. The examples below use the project-local environment.

### Native Waxholm Space for RF005

The current reference is the original WHS SD rat T2-star v1.01 MRI and v4
annotation. Put `WHS_SD_rat_T2star_v1.01.nii.gz`, `WHS_SD_rat_atlas_v4.nii.gz`
and `WHS_SD_rat_atlas_v4.label` in the same directory. The local verified
copies are under `outputs/atlases/WHS-native-v4`.
[WHS distribution](https://www.nitrc.org/frs/?group_id=1081) ·
[WHS v4 publication](https://www.nature.com/articles/s41592-023-02034-3)

In the slice viewer, **Fit atlas…** opens registration settings for the
currently open IMS. Check the anatomical channel (640 nm when available),
registration grid (closest to 32 µm by default), atlas folder and results
folder. Choose **Whole volume → Start fit**, or **Screen right · manual
midline → Mark midline…** to draw on XZ sections as described below.
Each run gets its own directory and log. When registration finishes, the
viewer displays the new boundaries. **Overlay** selects the registration
stage or hides the boundaries.

Check a sagittal specimen section before fitting. **Olfactory bulbs at**
selects the Y direction. On the December 1 RF005 re-scan the bulbs are at
higher specimen Y and the cerebellum is at lower Y. Select **Higher specimen
Y** in the fit dialog, or pass `--anterior-at-high-y` to the registration
CLI. The earlier whole-volume fit for this re-scan placed these ends in
reverse order. Its atlas coordinates are unsuitable for section figures.

### Serial fluorescence montages

After a two-channel Waxholm fit, choose **Export 50 µm…** and a destination
folder. The export uses the displayed atlas stage (the finest fitted stage
when the overlay is off). It writes one full PNG per orientation with a
1 mm scale bar. The JSON records the specimen coordinates, fit identity,
channel windows, and pixel counts for frontal cortex, bulb and cerebellum for every panel.

- **Coronal** panels are ordered anterior to posterior, across each row.
  Each panel gives its physical specimen Y coordinate in mm. Sampling starts
  at the first observed fitted frontal cortex and continues through the
  last observed fitted posterior cerebral cortex or hippocampus. Both
  views retain the full fluorescence and region boundaries in mixed
  sections containing olfactory bulb or cerebellum. Blocks anterior to
  frontal onset and posterior to the caudal cerebral endpoint are omitted.
  Regularly spaced samples start at frontal onset and stay within those
  inclusive limits. The physical limits are recorded in the manifest.
  For each endpoint, the exporter uses the contiguous run of AP planes
  containing the most corresponding label voxels. This prevents isolated
  labels across an empty gap from extending the series.
  Accuracy at the displayed cut edges depends on the local fit.
- **Sagittal** panels use the same AP limits and display windows. They run
  from the outer injection side to a native YZ plane at the midline, in
  50 µm steps. The endpoint is the specimen X where the fit crosses the
  WHS midline at the injection focus's Y and Z. A curved anatomical midline
  may depart from this flat section elsewhere. ML gives the physical distance
  to this plane. Anterior is on the left.
  Ch1 is green and Ch2 is subdued blue in both figures.
- The default side follows the largest contiguous bright Ch1 focus measured
  above the within-tissue 99.8th percentile on a twofold subsample. At
  least 75% of the sampled bright intensity must be on the same side.
  Inspect the focus visually. The CLI accepts `--sagittal-side low-x` or
  `high-x` to specify the fitted RPI side explicitly.
- To render a reviewed label volume in both orientations, pass
  `--outline-review path/to/review.json` to the export CLI. The record
  identifies its parent fit, stage, specimen-space label image and excluded
  display IDs. The export checks the label grid against the original fit.
  Both channels still sample the original IMS.

From the project root, pass a completed registration and a new result folder:

```powershell
$fit = "outputs/RF005_1625x_ys2375/atlas_fit/WHS-v4-whole-anterior-high-y-01/registration.json"
& .\outputs\registration-env\Scripts\python.exe scripts/export_lightsheet_montage.py $fit outputs/RF005_1625x_ys2375/montages/new-run
```

Native XZ/YZ fluorescence is sampled directly from the IMS registration
level by linear interpolation at physical specimen coordinates. The fitted
WHS region IDs are already in specimen space. Nearest-neighbor sampling
preserves these IDs, and thin amber lines mark region boundaries within the
observed fit. Fluorescence extends beyond those lines wherever the specimen
has signal. Check local anatomy against the lines to assess the fit.

### Waxholm registration commands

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
   in the new output folder and opens the result. Use **Save as…** within
   the midline editor to save marks for a later fit.

Omit `--draw-screen-right` to fit directly from a saved midline. Omit both
right-side flags for a whole-volume fit. For another acquisition, start with
`--draw-screen-right` and no input marks. The atlas half follows the WHS
midsagittal plane at native world X = 0 mm. The edited specimen line changes
the fitting mask and exported labels on the next run.

Registration uses physical millimeters and each input's own voxel centers.
For the earlier 8 µm RF005 sample, level 2 is approximately 32 µm,
and the T2-star MRI and v4 labels share a 39.0625 µm grid. The multiresolution
optimizer interpolates MRI intensities linearly. Label export uses nearest
neighbors on the specimen registration grid. Native zoom in the viewer
preserves this overlay sampling. The manifest includes the rigid change of
coordinate basis from oriented atlas mm to native WHS RAS mm. The registration
MRI is restricted to the filled annotation envelope. Metric sampling includes
a surrounding 0.5 mm band rounded up along each axis; in screen-right mode
the sampler still excludes the opposite hemisphere. The collar is excluded
from the exported specimen support.

The viewer and montage exporter read the registration manifest produced by
`scripts/register_lightsheet.py`. The manifest identifies the specimen and its
label arrays. Intersect the chosen label array with `observed.npy` when
checking tissue coverage. Use `scripts/check_lightsheet_fit.py` with known
landmark pairs to assess a fit. The orientation-aware Jacobian check accounts
for the Y-axis reflection when anterior is at high Y.
