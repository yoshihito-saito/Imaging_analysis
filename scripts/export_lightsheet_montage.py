"""Export specimen coronal and injection-side sagittal fluorescence with WHS region outlines."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightsheet.coronal_montage import make_montage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Completed Waxholm registration.json")
    parser.add_argument("output", type=Path, help="New result directory")
    parser.add_argument("--ims", type=Path, help="Override the recorded path to the same acquisition")
    parser.add_argument("--transformix", type=Path, default=Path("outputs/elastix-5.3.1/transformix.exe"))
    parser.add_argument("--step-um", type=float, default=50)
    parser.add_argument("--stage", choices=("affine", "bspline"), default="bspline")
    parser.add_argument("--outline-review", type=Path,
                        help="Use reviewed specimen-space outlines for this fit and stage (review.json).")
    parser.add_argument("--sagittal-side", choices=("auto", "low-x", "high-x"), default="auto",
                        help="Injection side in fitted atlas RPI X, inferred from the bright Ch1 focus by default.")
    args = parser.parse_args()
    result = make_montage(args.manifest, args.output, args.transformix, ims=args.ims,
                          stage=args.stage, step_um=args.step_um, sagittal_side=args.sagittal_side,
                          outline_review=args.outline_review)
    print(f"{result['sections']} sections: {args.output/'coronal-montage.png'}")
    print(f"{result['sagittal']['sections']} sections: {args.output/'sagittal-montage.png'}")
    print("Midsagittal specimen X (mm):", result["sagittal"]["midline_specimen_x_mm"])
