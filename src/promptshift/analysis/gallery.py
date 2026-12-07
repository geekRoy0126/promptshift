"""Failure-case gallery by image category (spec P3): small objects, low contrast, blurry boundary.

Three image properties are measured from the image and the ground-truth mask only (never from a
model output), so the categories are the same for every model:
  min_object_frac  area of the smallest object / image area                    -> "small object"
  contrast         CIELAB distance (Delta E 1976) between the mean color inside the mask and
                   the mean color of a ring just outside it                    -> "low contrast"
  edge_strength    mean gradient magnitude of the Lab L channel on the mask
                   boundary (Sobel, L in 0-100)                                -> "blurry boundary"
An image is in a category when its value is in the lowest third of the split (thresholds are
recorded). Categories can overlap; "none" = in no category. All comparisons are descriptive:
categories are defined after looking at this split, and groups are not randomized.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from promptshift.analysis.stats import bootstrap_ci

FEATURES = {
    "min_object_frac": "small_object",
    "contrast": "low_contrast",
    "edge_strength": "blurry_boundary",
}
CATEGORIES = list(FEATURES.values())


def _lab(image: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float Lab with L in 0-100 and a, b in about -128..127."""
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2LAB).astype(np.float64)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def image_features(image: np.ndarray, mask: np.ndarray, objects: list[np.ndarray],
                   ring_px: int = 15) -> dict:  # fmt: skip
    """Mask-only properties of one image (see module docstring)."""
    import cv2

    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    lab = _lab(image)
    ring = ndimage.binary_dilation(mask, iterations=ring_px) & ~mask
    inside = lab[mask].mean(axis=0)
    outside = lab[ring].mean(axis=0) if ring.any() else inside
    gx = cv2.Sobel(lab[..., 0], cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab[..., 0], cv2.CV_64F, 0, 1, ksize=3)
    boundary = mask & ~ndimage.binary_erosion(mask)
    return {
        "area_frac": float(mask.mean()),
        "min_object_frac": float(min(o.sum() for o in objects) / (h * w)),
        "n_objects": len(objects),
        "contrast": float(np.linalg.norm(inside - outside)),
        "edge_strength": float(np.hypot(gx, gy)[boundary].mean()),
    }


def categorize(features: pd.DataFrame, quantile: float = 1 / 3) -> tuple[pd.DataFrame, dict]:
    """Add one boolean column per category (lowest `quantile` of its feature) and "none"."""
    out = features.copy()
    thresholds = {}
    for feat, cat in FEATURES.items():
        thresholds[feat] = float(out[feat].quantile(quantile))
        out[cat] = out[feat] <= thresholds[feat]
    out["none"] = ~out[CATEGORIES].any(axis=1)
    return out, thresholds


def category_table(cats: pd.DataFrame, dice: dict[str, pd.DataFrame], levels, boot: dict
                   ) -> pd.DataFrame:  # fmt: skip
    """Mean Dice inside vs outside each category, per model and jitter level.

    dice: model -> level x image_id table (seed-averaged). p: two-sided Mann-Whitney U
    (unpaired groups), descriptive only.
    """
    rows = []
    for model, table in dice.items():
        for level in levels:
            v = table.loc[level].reindex(cats.index)
            for cat in [*CATEGORIES, "none"]:
                a, b = v[cats[cat]].dropna(), v[~cats[cat]].dropna()
                lo, hi = bootstrap_ci(a, **boot)
                p = stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
                rows.append({"model": model, "level": level, "category": cat, "n": len(a),
                             "mean": a.mean(), "lo": lo, "hi": hi, "n_rest": len(b),
                             "mean_rest": b.mean(), "diff": a.mean() - b.mean(),
                             "p_mannwhitney": p})  # fmt: skip
    return pd.DataFrame(rows)


def feature_correlations(features: pd.DataFrame, dice: dict[str, pd.DataFrame], a=0.0, b=0.2
                         ) -> pd.DataFrame:  # fmt: skip
    """Spearman correlation of each feature with Dice at `a` and with the drop a -> b."""
    rows = []
    for model, table in dice.items():
        targets = {f"dice@{a:g}": table.loc[a], f"drop {a:g}->{b:g}": table.loc[a] - table.loc[b]}
        for feat in FEATURES:
            for target, values in targets.items():
                v = values.reindex(features.index)
                ok = v.notna()
                r = stats.spearmanr(features.loc[ok, feat], v[ok])
                rows.append({"model": model, "feature": feat, "target": target,
                             "spearman_r": r.statistic, "p": r.pvalue,
                             "n": int(ok.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def select_gallery(cats: pd.DataFrame, dice: dict[str, pd.DataFrame], level: float,
                   per_category: int = 2) -> list[tuple[str, str]]:  # fmt: skip
    """Worst images of each category: lowest Dice at `level`, averaged over models.

    Each image is shown once (in the first category that picks it)."""
    score = pd.concat([t.loc[level] for t in dice.values()], axis=1).mean(axis=1)
    chosen: list[tuple[str, str]] = []
    used: set[str] = set()
    for cat in CATEGORIES:
        ids = cats.index[cats[cat]]
        ranked = score.reindex(ids).dropna().sort_values()
        picks = [i for i in ranked.index if i not in used][:per_category]
        used.update(picks)
        chosen += [(cat, i) for i in picks]
    return chosen
