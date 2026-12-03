# Top-down regulation of ingestive behavior fragmentation

Tianbo Qi and colleagues, bioRxiv preprint, 2026. DOI
10.64898/2026.03.31.715709. The named PDF was found in the Drive library.
Read the public Results section on dorsal subiculum projections, the imaging
methods and code availability. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060137/)

## What the experiment measured

The authors traced fluorescently labeled projections from dorsal subiculum
using rCOMET. They report one route through the fornix and another through
the alveus/angular bundle (Results and Fig. S3). Their input was HYBRiD-cleared
mouse brain imaged at 1.8 × 1.8 × 2 µm. The workflow included destriping,
stitching, twofold downsampling and XY median filtering. The operator defined
seeds in Imaris. Angle, length, intensity and coherence constrained the
displayed trajectories. Exact study-specific thresholds and seed masks were
not established in the Methods passage.

## Computation

The Methods and repository overview use the term Hessian. The published
flow routine computes Gaussian-smoothed products of first intensity gradients,
the structure tensor. Its smallest-eigenvalue eigenvector represents the local
axis with the least intensity variation. With ascending eigenvalues a, b, c,
the code's coherence is (c − b)/(a + b + c + 1e−8). A scalar offset has no
interior gradient, whereas tissue edges and acquisition stripes can produce
strong gradients. Neither local orientation nor a streamline establishes
signal identity. [Flow implementation](https://github.com/The-Ye-Lab/FluoSTA/blob/main/sta_flow.py)

Tracking follows that field from a seed mask inside a brain mask. The
separate filter can prune on intensity, coherence and bends.
[Tracking](https://github.com/The-Ye-Lab/FluoSTA/blob/main/sta_track.py)
and [filtering](https://github.com/The-Ye-Lab/FluoSTA/blob/main/sta_filter.py)
