"""Dataset subset construction (driver-disjoint splits) and loading."""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .config import CLASSES, DATA_DIR, SAFE, SEED


def _round_robin(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Take n images cycling over drivers in random order, so every driver contributes."""
    pool = pool.sample(frac=1, random_state=seed)
    order = {s: i for i, s in enumerate(np.random.default_rng(seed).permutation(pool.subject.unique()))}
    pool = pool.assign(rank=pool.groupby("subject").cumcount(), order=pool.subject.map(order))
    return pool.sort_values(["rank", "order"]).head(n).drop(columns=["rank", "order"])


def build_subset(src: Path, out: Path = DATA_DIR, per_class: int = 50, test_per_class: int = 10,
                 val_per_class: int = 5, anchor_per_class: int = 15, n_test_drivers: int = 4,
                 n_val_drivers: int = 4, seed: int = SEED) -> pd.DataFrame:
    """Copy a small, driver-disjoint subset of the State Farm training set.

    Photos of one driver are near-duplicates, so splits are assigned per driver to avoid leakage.
    One "anchor" training driver (the one with the most images in its smallest class) receives
    `anchor_per_class` images per class so a single-person video clip can be synthesised.
    """
    rng = np.random.default_rng(seed)
    meta = pd.read_csv(src / "driver_imgs_list.csv")
    counts = meta.groupby(["subject", "classname"]).size().unstack(fill_value=0)
    anchor = counts.min(axis=1).idxmax()

    others = rng.permutation([s for s in counts.index if s != anchor]).tolist()
    split = {s: "train" for s in counts.index}
    split.update({s: "test" for s in others[:n_test_drivers]})
    split.update({s: "val" for s in others[n_test_drivers:n_test_drivers + n_val_drivers]})
    meta["split"] = meta.subject.map(split)

    n_train = per_class - test_per_class - val_per_class - anchor_per_class
    picks = []
    for cls in CLASSES:
        pool = meta[meta.classname == cls]
        picks += [pool[pool.subject == anchor].sample(anchor_per_class, random_state=seed),
                  _round_robin(pool[(pool.split == "train") & (pool.subject != anchor)], n_train, seed),
                  _round_robin(pool[pool.split == "val"], val_per_class, seed),
                  _round_robin(pool[pool.split == "test"], test_per_class, seed)]
    subset = pd.concat(picks, ignore_index=True)
    subset["anchor"] = subset.subject == anchor

    for row in subset.itertuples():
        dst = out / "imgs" / row.classname
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "imgs" / "train" / row.classname / row.img, dst / row.img)
    subset.to_csv(out / "index.csv", index=False)
    return subset


def load_index(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per image: path, class code, activity, driver, split, distracted flag."""
    index_csv = data_dir / "index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(f"{index_csv} not found - run scripts/prepare_data.py first")
    df = pd.read_csv(index_csv)
    df["path"] = [str(data_dir / "imgs" / c / i) for c, i in zip(df.classname, df.img)]
    df["activity"] = df.classname.map(CLASSES)
    df["distracted"] = df.activity != SAFE
    return df


def evaluation_set(index: pd.DataFrame, per_class: int, n_safe: int, seed: int = SEED) -> pd.DataFrame:
    """Test-driver images: `per_class` per distraction class plus `n_safe` safe-driving images.

    Safe driving is over-sampled because it is the only negative class of the binary task;
    with equal counts the binary metrics would rest on a handful of negatives.
    """
    test = index[index.split == "test"]
    n = {cls: (n_safe if act == SAFE else per_class) for cls, act in CLASSES.items()}
    parts = [g.sample(min(n[cls], len(g)), random_state=seed) for cls, g in test.groupby("classname")]
    return pd.concat(parts, ignore_index=True)
