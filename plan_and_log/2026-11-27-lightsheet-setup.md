# Imaging workspace and LifeCanvas viewer scope

2026-11-27. The independent checkout at `E:/Imaging_analysis` is the active Orca
project. `E:/NeuroAnalysis/Projects/Imaging_analysis` is a junction to it.
The clean main branch advanced two commits by fast-forward to `b172336`.
All 184 files, including Git history and working documents, matched by SHA-256
immediately after copying the checkout to E:. The original D-drive folder is
a separate pre-move copy. Windows denied its rename, and its Orca entry is
hidden. Continue work in the E-drive project.

The light-sheet workflow has a separate [viewer brief](../src/lightsheet/README.md).
Yoshi selected loading and interactive visualization as the first milestone.
The existing Nikon section workflow remains the entry point for slide data.

The project adopts the central NeuroAnalysis policies and its focused test rule.
The locally maintained `D:/AsterSort/AGENTS.md` informed the scientific decision,
scope and evidence guidance; its working copy included unpublished edits.
Project-specific spike sorting and delegation settings apply to AsterSort.
The central feature registry records the local imaging policy reference.
At workspace setup, viewer implementation and real-export verification were pending.

## RF005 viewer implementation

Goal: open one stitched SHIELD acquisition directly on lab storage, switch
channels, and follow one voxel across three calibrated orthogonal planes.
Use the earlier of the two acquisitions, `20261113_11_22_57_sample_1_ev267`.

1. Compare the tile metadata, channel conversion notes and stitched IMS headers.
2. Read the logical volume from the IMS pyramid and display linked planes with
   independent display contrast. Keep the acquisition read-only.
3. Test channel identity, axis order, storage padding and calibration with an
   asymmetric known-answer volume.
4. Exercise channel switching, click/scroll navigation, contrast and scale bars
   on the real sample, then record the launch command and verification limits.

### Acquisition and design

Read `R:/shared/data/AutoMaze/RF005/20261113_11_22_57_sample_1_ev267_Destripe_DONE`
in place. RF005 contains two acquisitions. Sample 1 is the first by acquisition
time. SHIELD preparation comes from the operator. The acquisition software
reports version 6.0.0.185 and the conversion script names ImarisConvertBioformats
11.0.1. The viewer reads `sample_1_ev267.ims` (13,906,392,966 bytes).

- Storage: per-channel TIFF tile trees, stitched per-channel TIFF planes in
  `All_Channels`, and a gzip-compressed, chunked HDF5 IMS with levels 0–5
  and one time point. The acquisition JSON has two XY tile positions per
  channel and 1,328 planes at each position.
- Channel identity: the IMS labels and excitation attributes are unspecified.
  The conversion notes map Ch0 to `Ex_488_Em_488F_Standard_stitched` and
  Ch1 to `Ex_640_Em_640F_Standard_stitched`. The JSON independently identifies
  lasers 488/640 and filters 488F/640F. Fluorophore identities are unknown.
- Native XYZ is 2,003 × 3,410 × 1,328, uint16. Each channel's padded level-0
  dataset is 1,344 × 3,456 × 2,048 in ZYX. Dividing the IMS XYZ extents
  (16,024 × 27,280 × 10,624 µm) by the logical size gives 8 × 8 × 8 µm,
  matching the acquisition JSON and conversion settings. Anatomical orientation
  is unknown. No registration, reorientation or additional resampling was applied.
- The 48 MiB per-channel threshold selects the finest stored level that can be
  browsed from a small in-memory array on this network drive. For sample 1 it
  selects level 3, 250 × 426 × 166 XYZ, 35,358,000 decoded bytes per channel.
  Finer levels read planes from HDF5. Black/white settings affect display only.

### Checks on the lab workstation

- Three focused pytest cases passed for exact XY/XZ/YZ arrays, channel switching,
  anisotropic spacing, unknown units, odd pyramid dimensions, logical bounds and
  padding. They exercised both in-memory and direct HDF5 reads.
- At native Z index 664, the 20 × 20 patches at X=1540:1560 and Y=1470:1490
  matched exactly between the IMS and `All_Channels/Z006640_Ch{0,1}.tif` for
  both channels. This is a sampled conversion check.
- In the Tk window, mouse clicks and wheel events in each pane updated the
  shared location and the three crossed values agreed with direct IMS reads.
  At a bright curved rim on the right of the displayed XY overview, the
  crosshair was at level-3 XYZ (195, 183, 83). The three values were 922 in
  Ch0, 55 after switching to Ch1, and 922 after switching back.
  Manual and automatic contrast changed the rendered range and preserved the
  voxel value. Rendered bars spanned 31.2032 overview voxels for 2,000 µm in
  XY/XZ, and 78.0792 for 5,000 µm in YZ, matching the respective pitches.
- Opened the native three-plane view at XYZ (1001, 1705, 664). All three planes
  read 49 at the intersection, in agreement with the IMS. The first three views
  on this network connection took 29.8 s in this single observation. Sustained
  native browsing speed, anatomical orientation and stitching accuracy were
  not assessed. Sample 2 was outside this verification.
- Runtime: Windows, Miniforge base Python 3.12.12, h5py 3.15.1 / HDF5 1.14.6,
  NumPy 2.3.5, Matplotlib 3.10.8, Tk 8.6 and pytest 9.0.3.
  [Launch and controls](../src/lightsheet/README.md#launch-the-viewer).

### Native single-plane viewing

1. Start the viewer on the native XY slice and use an orientation dropdown
   for XY, XZ, YZ or the existing three-plane layout.
2. Preserve the selected XYZ voxel, channel, contrast and physical calibration
   across orientation changes. Read only the visible slices at native resolution.
3. Check the single-plane controls and pixel values on an asymmetric test volume
   and RF005 sample 1, then open the new window on the workstation.

The launcher now opens level 0, XY, with 1:1 pixels enabled. Clear the
checkbox to fit the slice. The native RF005 display transform mapped 8 µm to
one canvas pixel in both directions for each orientation. The dropdown reads
only the selected plane in single-plane mode and retains the XYZ location.

All four focused tests passed using the desktop Tk runtime. On RF005, native
XYZ (1561, 1466, 664) read 899 in Ch0 in XY, XZ and YZ, and 67 after
switching to Ch1 in YZ. Each matched a direct IMS read. The observed XZ and
YZ changes took 8.6 and 13.9 s, respectively, over R:. The window shows the
channel and slice being read. A synthetic wheel event missed the image in
the first desktop check. Repeating with explicit screen coordinates over the
foreground canvas confirmed a one-slice step in Z for XY and in X after
selecting YZ. The production launcher opened the native XY window on the desktop.

### Fit and zoom-dependent resolution

1. Fit the complete slice to the available canvas at startup and on resize.
2. Select the IMS level using its recorded logical dimensions and the visible
   field per canvas pixel. Read only the visible rectangle from each plane.
3. Keep the crosshair in native XYZ coordinates across zoom, level and orientation
   changes. Retain a fixed level when explicitly requested on the command line.
4. Check cropped reads and physical alignment on an asymmetric pyramid and
   exercise fit, zoom and resize on RF005 before opening the updated viewer.

The default now fits the complete XY slice. Auto resolution uses the coarsest
stored IMS level with enough samples for the visible panes at their current
canvas sizes. The comparison uses whole sample counts because IMS rounds odd
pyramid dimensions down. Linked panes share one level. The native XYZ cursor
stays fixed during zoom. Intensities are reported at the displayed level.
The 1:1 button selects native data in adaptive mode. An explicit `--level`
locks the source level. Each read requests only the visible rectangle, rounded
outward to include boundary voxels. A short resize delay combines drag events.

Six focused tests passed on the desktop runtime, including asymmetric padded
regions in all three orientations, non-divisible level sizes, the fixed-level
override, 1:1 aspect and a labelled voxel across zoom transitions.
In the RF005 window at 990 × 730, Fit used level 2, the + button selected level
1 and Ctrl+wheel selected native level 0. Native XYZ (1558, 1467, 664) gave
Ch0 intensity 895 in both XY and YZ and Ch1 intensity 69 in YZ. The 1:1 XY
read was 877 × 509 pixels of the 2,003 × 3,410 slice. Zoom Out, Fit, channel
switching and three linked views retained the selected native voxel. Resizing
the fitted window to 760 × 450 selected level 3, and 1,050 × 850 selected level
2, both showing the full calibrated extents. Crosshair and sampled crop corners
matched direct reads of the displayed IMS level.

The operator subsequently set the Fit target to one eighth of the **native**
width and height, with XY as the startup orientation. In adaptive mode RF005
now opens the 250 × 426 XY overview (level 3). This was confirmed at 760 × 450
and 1,050 × 850 window sizes, with the full calibrated field visible in both.
Zoom selected level 1 and 1:1 selected native level 0 at the same XYZ voxel.
Returning to Fit restored level 3. All six focused tests passed.

The operator corrected the startup plane to XZ and found the one-eighth
overview too coarse. Fit now uses half of each native in-plane dimension.
On RF005 the full XZ field opened at 1,001 × 664 pixels (about 16 µm per
pixel), up from 250 × 166. At native XYZ (1001, 1705, 664), Ch0 read 81
in Fit and 49 after zooming to native 8 µm. Both agreed with their respective
IMS levels. Fit restored the full half-resolution XZ slice. All six focused
tests passed.

### Slice navigation performance

1. Time the existing XZ Fit viewer on RF005 sample 1, including drawing, for
   neighboring slices and a distant jump. Keep the same channel, indices and
   resolution for the comparison.
2. Reuse neighboring slices from the same compressed IMS blocks in bounded
   session memory. Add a bottom slider that jumps directly to a native index.
3. Check axis mapping, channel and crop changes, slider interaction and pixel
   equality. Repeat the timing and open sample 1 in the updated viewer.

The operator also requested a rotatable, zoomable 3D volume inside the viewer
and optional rolling-ball background subtraction. Use the stitched IMS pyramid
for a bounded 3D preview, preserve physical aspect, and apply one display-only
background estimate consistently to slices and volume rendering. Keep the
original intensity available. Verify the renderer, correction and controls on
known inputs and sample 1. The operator selected interactive viewing only.

RF005 Ch0, single XZ Fit (1,001 × 664), same 990 × 730 window, run on the lab
workstation with R: mapped. From center, native Y indices 1711, 1713, 1715,
1717 and 1719 took a median 1.055 s before and 0.061 s after (end-to-end per
slice including redraw, five consecutive moves). The new reads reused the same
decoded block neighborhood. The jump to Y=2701 took 1.893 s before and
1.669 s after in these two runs. Displayed values agreed at all seven sampled
positions, including the following neighbor at Y=2703. File-server caches were
not controlled. These timings apply to the tested slice path.

The native-index slider follows the visible plane normal. In the real XZ
window, dragging through intermediate positions issued zero calls to the
plane reader and releasing at Y=2468 issued one. The preview is shared by a
rotatable ray-cast 3D tab and an optional 3D rolling-ball background field.
Render rays use XYZ physical extents and calibrated sampling. Both tabs use
the same background estimate; original voxels are retained. The default
500 µm field was 64 × 164 × 97 ZYX in this acquisition. The current-level
slice readout at (1001, 2468, 664) showed raw 40 and corrected 32.8.

Verified real desktop slider events, Ch0/Ch1 switching, 3D rotation and zoom
including changed rendered pixels, 3D contrast controls, correction on/off and
return to slices. Ten focused tests passed, covering cache reuse/invalidation,
axis and crop correctness, slider release, background consistency and
translucent 3D depth ordering. No native-resolution 3D render, quantitative
background validation or persistent volume export was performed.

### Thresholded volume display

1. Compare the previous 488 nm rendering with stronger rolling-ball subtraction
   and an intensity cutoff, using the same camera, opacity and contrast limits.
2. Apply the cutoff to corrected preview intensities before rendering. Expose
   a numeric cutoff and a reproducible starting setting in the 3D tab.
3. Test boundary values and source preservation, check the sample 1 controls
   and open the filtered volume. Verify the separate Qi STA method from the
   paper and its published implementation.

RF005 sample 1 Ch0 displayed at 250 µm with an automatic cutoff of 44.854
corrected intensity units. Ch1 gave 24.38. Both used the 95th percentile of
a three-voxel-stride sample from the full logical level 3 preview. At fixed
45° / −25° camera, opacity 12 and intensity window 0–200.43, the mean rendered
level over pixels at least 8/255 in the previous rendering fell from 76.32 at
500 µm to 53.90 at 250 µm, then to 48.19 after thresholding. This measures
appearance. The native XZ plane at Y=1705 had median 34, 99th percentile 272
and maximum 7146 counts. These values cannot distinguish tissue fluorescence
from background or establish detector saturation.

Three focused display tests passed, including corrected-count boundaries and
source preservation. Real-data GUI checks exercised the preset, a cutoff that
removed all signal, automatic and invalid entries and switching both channels.
The filtered production window opened and responded. A separate seedless STA
feasibility check on a native central crop is recorded in the
[Qi method review](../paperflow/qi-fluosta-rf005/reviews/review.md).

### Trial of a 100 µm background radius

1. Use the existing 3D preview grid if the usual coarse grid cannot sample
   the requested radius. Check the small-radius estimate against a direct filter.
2. Compare 100 and 250 µm on Ch0 with matched camera, contrast, opacity and
   threshold. Also check how the automatic cutoff changes with the radius.
3. Open the 100 µm view on RF005 sample 1 and retain the comparison.

The 100 µm filter used the 166 × 426 × 250 ZYX preview at about 64 µm per
voxel. The usual coarse field has insufficient spatial sampling at this
radius. The 250 µm comparison retains its previous 80 × 205 × 121 field.
With matched intensity range 0–200.4314, opacity 12, yaw 45°, elevation −25°
and threshold 44.8541, 901,117 of 17,679,000 preview voxels contributed
nonzero texture at 250 µm and 510,320 at 100 µm. Recomputing the automatic
cutoff at 100 µm gave 24.0276 and 904,543 nonzero texture voxels. These
are display-support counts, including empty space in the denominator.
Four focused display tests passed, including a direct anisotropic-kernel
comparison. The desktop viewer opened at 100 µm with the matched cutoff.

### December RF005 viewer and montage

The December 1 acquisition `RF005_1625x_ys2375.ims` is a separate stitched
4 µm acquisition. Its GUI Ch1/Ch2 correspond to IMS IDs 0/1 at 488/640 nm.
The earlier 8 µm acquisition has its own physical bounds and registration.
On the rescan, the bulbs are at high Y. Discard the earlier reversed-axis
fit for anatomical interpretation. Anatomical left/right remains provisional.

1. Keep Fit pixels lossless in optional local blocks and read native tiles
   asynchronously. Reject stale results after zoom, crop or channel changes.
2. Support linked color comparison, cursor zoom, ROI restore, bidirectional
   playback with fixed stride, and fitting from the dark slice viewer.
3. Export coronal and sagittal fluorescence on physical specimen axes. Use
   fitted anatomy to bound the cerebral series and keep the full signal in
   mixed sections. Use linear intensity interpolation and nearest-neighbor IDs.

Interactive checks on the December IMS included XZ Fit, native crops,
channel comparison and warm-cache playback. A short 16-frame check at
stride 2 measured 27.3 FPS for Ch1 and 27.2 for Merge at a target of 30.
The 60 FPS target gave 36.0 FPS for Merge. Network and native zoom speeds
depend on uncached reads. Synthetic checks covered the playback endpoints,
pointer zoom, ROI restore, channel colors, asynchronous reads, cache
identity, physical section order and the injection-side midline.

### Publish the light-sheet workflow (2026-12-18)

1. Group the viewer and montage changes, registration methods and
   supporting literature by purpose. Keep run products on lab storage.
2. Retain the native-WHS registration chain and its controls. Remove unused
   experimental solvers and capture the resulting scope in the guide.
3. Run focused tests in their respective environments, check the staged
   paths and links, and verify the remote main revision after publication.

The 16 IMS and Tk viewer tests passed on the workstation desktop. A
sandboxed run failed to initialize Tcl. The registration environment
also exercised the atlas, display and montage tests on synthetic inputs.

### Native Waxholm registration and anatomical checks

The December 1 RF005 review asked whether an automatic 3D fit could
align the brain surface and internal structures while retaining the
striatal boundary and protecting the caudal tear. Readout was the
distance between corresponding anatomical boundaries in the specimen.
Selection required improvement at comparable sites with preserved
coverage, external alignment and independent landmarks.

| Stage | Recorded input or output under `outputs/RF005_1625x_ys2375/` |
| --- | --- |
| Native WHS v4 with ID 76 excluded | `brainreg-no76-spl-review-01`, brainreg 1.0.17, 640 nm IMS channel ID 1, 39.0625 µm grid |
| Affine plus intensity and surface B-spline | `surface-affine-v03`, elastix 5.3.1, 78.125 µm working pitch |
| Bilateral anterior commissure and optical callosal tip | `optical-tip-surface-v05`, with saved sagittal guides and a calibrated Ch2 slab |
| Striatal interface | `ventricular-wall-v06`, 152 corroborated constraints, selected reference |
| Coupled 3D cavity walls | `ventricular-cavity-paired-v12`, local validity mask and three reserved slabs |
| Medial correction from the paired parent | `medial-wall-fixed-striatum-v14` for held planes and `medial-wall-all-planes` for display |

Each fit composes a specimen-to-atlas pull and samples the original
annotation by nearest neighbour. The medial correction uses only lateral
displacements. It fixes the striatal interface and interpolates supported
optical observations across planes. On RF005, 2,108 direct observations
contributed to the all-plane fit. All 22,158 striatal interface face centres
and 561,225 protected voxels were preserved. The saved transform and
label volume agreed at 16,875 sampled grid positions.

Of 19 optically observable bilateral locations, 13 could be measured in
both the paired parent and the medial correction. Median absolute error
in the tissue width between the lateral ventricles was 215 µm before
correction, 116 µm with the four evaluation slabs held out of that
correction, and 94 µm with all eligible planes. Earlier stages shared
information from the same specimen. Six difficult sites retained a 416 µm
median, including a 505 µm section median at Y 14.89 mm. Roof measurement
coverage dropped from 11 to 9 on image left and from 9 to 7 on image right.
The minimum incremental Jacobian of 0.049 indicates strong local compression.

External distances passed the prespecified median ≤200 µm and 95th
percentile ≤400 µm limits on 61 of 78 coronal sections. Thirteen of the
17 failures were in the caudal range at Y 6.72–9.11 mm. The central
commissure and callosal tip readings were 62 and 57 µm. Label extent
near the anterior slits remains ambiguous. Use the all-plane fit for
inspection. Fine regional attribution and performance on other animals
remain unverified.

Intensity alone, isolated ventral adjustment, phase/tract patches, serial
warping and moving detached components did not establish a consistent
whole-brain improvement. Their experimental solvers were removed. Keep
the measurement functions used by the damage and optical wall checks.
The detailed historical record is local under
`atlas_review/joint-anatomy-01/registration-study-history.md`. The same
directory holds the acquisition-specific inputs, QC images, manifests,
removal receipt and `december-only/selection.json`.

After cleanup, 60 focused registration, display and montage tests passed
with SimpleITK and elastix, including the synthetic warp and composed
transform checks. Three brainreg tests passed in its dedicated environment
with unrelated pytest plugins disabled after napari attempted to write
to its cache. Together with the 16 viewer tests this gives 79 passing
cases. This publication check used the prior RF005 measurements and
did not rerun a specimen fit or the repository-wide suite.

The [registration literature review](../paperflow/rf005-internal-anatomy-registration/reviews/review.md)
links the 13 study notes and public issue discussions. Acquisition-specific
measurements and decisions are recorded here. All seven refinement and QC
command-line entry points loaded successfully with `--help`.
