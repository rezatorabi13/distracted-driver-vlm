"""Build the driver-disjoint evaluation subset from the full Kaggle download.

    python scripts/prepare_data.py --src /path/to/state-farm-distracted-driver-detection
"""
import argparse
from pathlib import Path

from ddvlm.config import DATA_DIR
from ddvlm.data import build_subset

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True, help="folder containing imgs/train and driver_imgs_list.csv")
ap.add_argument("--out", type=Path, default=DATA_DIR)
ap.add_argument("--per-class", type=int, default=50)
args = ap.parse_args()

subset = build_subset(args.src, args.out, per_class=args.per_class)
print(f"{len(subset)} images -> {args.out}")
print(subset.groupby("split").subject.unique().apply(sorted).to_string())
print(subset.pivot_table(index="split", columns="classname", values="img", aggfunc="count").to_string())
