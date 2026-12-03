# Feasibility of fluorescence STA on RF005

Local orientation analysis is feasible on native 8 µm isotropic crops where
elongated features are resolved. Evidence for labeled axon bundles depends
on channel identity and tracing a recognizable structure across adjacent raw
sections. The 64 µm display pyramid and the thresholded 3D rendering can hide
weak bundles or emphasize boundaries. They do not supply the intensity input
used in the paper. A biological tractography comparison also requires a brain
mask and an operator-defined anatomical seed.

| Quantity | Qi and colleagues | RF005 sample 1 |
|---|---|---|
| Acquisition sampling | 1.8 × 1.8 × 2 µm | 8 × 8 × 8 µm in the stitched IMS |
| Intensity source | Fluorescently traced axons | 488/640 nm mapped to channels, target identities unverified |
| Requested 3D display | Paper reports seeded streamlines | Direct volume rendering with background correction and optional intensity cutoff |

## Native crop pilot

Both RF005 channels were checked in a preselected crop around the geometric
center of the stitched image. Native XYZ slices were [953,1049), [1657,1753),
and [632,696), or 96 × 96 × 64 voxels at 8 µm. After transposing stored ZYX to
XYZ, apply a 3 × 3 × 1 XY median, and the authors' gradCompute and gradBlur
with derivative and integration Gaussian sigmas of 0.5 and 2 voxels (4 and
16 µm). These are example code settings. The paper did not specify the median
width. Skip further downsampling for this coarser acquisition. Both channels
use their source counts before the display transfer. The middle XY section
shows the inner 78 × 78 voxels after removing the kernel margins.

RGB displays the absolute XYZ components of the unit eigenvector with lowest
eigenvalue. Color is unmasked, including pixels with weak or ambiguous
direction. This calculation produced finite results on both channels. On a
synthetic oblique Gaussian cylinder along (1,2,1), the central sign-invariant
angular error was 0.27°. No seeds, tracking, anatomical assignments, or
sensitivity estimates were evaluated.

The public implementation resolves the Methods' ambiguous use of “Hessian”:
it integrates first-gradient outer products to compute orientation. Applying
the authors' pixel-scale settings to coarser voxels changes the physical
measurement scale. Exact thresholds and RF005 biological validation are open.
[Paper and implementation notes](../summaries/2026-qi-ingestive-fragmentation.md)

The search covered the named author and task in the connected Drive library,
public full text and the authors' linked code. Verified the flow implementation
at Git blob `044e53a9da05ce6b0b7786e6e03032dd4cd8e136`. RF005 sampling and
channel assignments are documented in the [viewer README](../../../src/lightsheet/README.md).
[Request](../request.md)
