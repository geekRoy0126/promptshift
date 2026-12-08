"""Statistics for P1-12 (spec 6.8). The statistical unit is the image: seeds are averaged
within each image first, then images are resampled (bootstrap) or paired (Wilcoxon)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def per_image(df: pd.DataFrame, perturb: str, metric: str = "dice") -> pd.DataFrame:
    """level x image_id table of seed-averaged metric (ok rows only)."""
    ok = df[(df["perturb"] == perturb) & (df["flag"] == "ok")]
    return ok.groupby(["level", "image_id"])[metric].mean().unstack("image_id")


def baseline_per_image(df: pd.DataFrame, metric: str = "dice") -> pd.Series:
    """Prompt-free method (perturb == "none"): one value per image."""
    ok = df[(df["perturb"] == "none") & (df["flag"] == "ok")]
    return ok.groupby("image_id")[metric].mean()


def bootstrap_ci(
    values, n: int = 2000, seed: int = 42, ci: float = 0.95, clusters=None
) -> tuple[float, float]:
    """Percentile CI; optional source-image cluster resampling preserves sample weights.

    With clusters, whole images are sampled with replacement and all their instance
    scores are retained. Each bootstrap mean is sum(scores) / number of instances.
    The point estimand remains instance-weighted, not the mean of image means.
    """
    v = np.asarray(values, dtype=float)
    valid = np.isfinite(v)
    if clusters is not None:
        clusters = np.asarray(clusters)
        if clusters.shape != v.shape or pd.isna(clusters).any():
            raise ValueError("Clusters must align with scores and have no missing IDs")
        clusters = clusters[valid]
    v = v[valid]
    if v.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    if clusters is None or len(set(clusters)) == len(v):
        means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    else:
        codes, labels = pd.factorize(clusters, sort=True)
        sums = np.bincount(codes, weights=v)
        counts = np.bincount(codes)
        draws = rng.integers(0, len(labels), size=(n, len(labels)))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    a = (1 - ci) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def source_image_groups(df: pd.DataFrame, ids) -> list[str] | None:
    """COCO sample IDs encode <12-digit image id>_<annotation id>."""
    if "dataset" not in df or not df.dataset.eq("coco_val2017").all():
        return None
    ids = pd.Index(ids).astype(str)
    if not ids.str.fullmatch(r"\d{12}_\d+").all():
        raise ValueError("Unexpected COCO instance ID encoding")
    return [i.split("_", 1)[0] for i in ids]


def curve(df: pd.DataFrame, perturb: str, n=2000, seed=42, ci=0.95) -> pd.DataFrame:
    """Per level: mean Dice over images and bootstrap CI."""
    t = per_image(df, perturb)
    rows = []
    for level, vals in t.iterrows():
        groups = source_image_groups(df, vals.index)
        lo, hi = bootstrap_ci(vals.to_numpy(), n, seed, ci, clusters=groups)
        rows.append({"level": float(level), "mean": float(vals.mean()), "lo": lo, "hi": hi,
                     "n_images": int(vals.notna().sum())})  # fmt: skip
        if groups is not None:
            rows[-1].update(
                n_instances=int(vals.notna().sum()),
                n_images=len({g for g, ok in zip(groups, vals.notna(), strict=True) if ok}),
            )
    columns = ["level", "mean", "lo", "hi", "n_images"]
    if "dataset" in df and df.dataset.eq("coco_val2017").all():
        columns.append("n_instances")
    return pd.DataFrame(rows, columns=columns)


def baseline_summary(df: pd.DataFrame, n=2000, seed=42, ci=0.95) -> dict:
    v = baseline_per_image(df)
    lo, hi = bootstrap_ci(v.to_numpy(), n, seed, ci)
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "n_images": int(v.size)}


def delta_dice(df: pd.DataFrame, a: float = 0.0, b: float = 0.2, n=2000, seed=42, ci=0.95):
    """Paired per-image Dice drop from jitter a to b, with bootstrap CI."""
    t = per_image(df, "box_jitter")
    levels = {round(float(x), 9): x for x in t.index}
    if round(a, 9) not in levels or round(b, 9) not in levels:
        return {"d0": math.nan, "d1": math.nan, "delta": math.nan, "lo": math.nan, "hi": math.nan}
    paired = t.loc[[levels[round(a, 9)], levels[round(b, 9)]]].dropna(axis=1)
    d = paired.iloc[0] - paired.iloc[1]
    lo, hi = bootstrap_ci(d.to_numpy(), n, seed, ci, clusters=source_image_groups(df, d.index))
    return {"d0": float(paired.iloc[0].mean()),
            "d1": float(paired.iloc[1].mean()),
            "delta": float(d.mean()), "lo": lo, "hi": hi}  # fmt: skip


def crossover(levels, means, reference: float) -> dict:
    """First level where the curve falls below the reference, plus linear interpolation.

    Returns {"first_level", "interp", "label"}; label is e.g. "20%", "> 50%" or "below at 0%".
    """
    lv = np.asarray(levels, dtype=float)
    mv = np.asarray(means, dtype=float)
    order = np.argsort(lv)
    lv, mv = lv[order], mv[order]
    below = np.nonzero(mv < reference)[0]
    if below.size == 0:
        return {"first_level": math.nan, "interp": math.nan, "label": f"> {lv[-1]:.0%}"}
    i = int(below[0])
    if i == 0:
        return {"first_level": float(lv[0]), "interp": float(lv[0]),
                "label": f"below at {lv[0]:.0%}"}  # fmt: skip
    x0, x1, y0, y1 = lv[i - 1], lv[i], mv[i - 1], mv[i]
    interp = x0 + (y0 - reference) * (x1 - x0) / (y0 - y1)
    return {"first_level": float(lv[i]), "interp": float(interp), "label": f"{lv[i]:.0%}"}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input; NaN kept)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.nonzero(~np.isnan(p))[0]
    m = ok.size
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


def wilcoxon_by_level(
    a: pd.DataFrame, b: pd.DataFrame | pd.Series, clusters: pd.Series | None = None
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank per level (a vs b), Holm-corrected across levels.

    a: level x image table; b: same shape, or a per-image Series (prompt-free baseline).
    """
    rows = []
    for level in a.index:
        x = a.loc[level]
        y = b if isinstance(b, pd.Series) else b.loc[level]
        pair = pd.concat([x, y], axis=1, join="inner").dropna()
        d = pair.iloc[:, 0] - pair.iloc[:, 1]
        n_samples = len(pair)
        if clusters is not None:
            groups = clusters.reindex(pair.index)
            if groups.isna().any():
                raise ValueError("Missing source-image cluster")
            pair = pair.groupby(groups.to_numpy()).mean()
        test_difference = pair.iloc[:, 0] - pair.iloc[:, 1]
        if len(pair) < 2 or np.allclose(test_difference, 0):
            p = math.nan if len(pair) < 2 else 1.0
        else:
            p = float(stats.wilcoxon(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue)
        rows.append({"level": float(level), "n": len(pair), "mean_diff": float(d.mean()),
                     "p": p})  # fmt: skip
        if clusters is not None:
            rows[-1].update(n_instances=n_samples, p_unit="mean score per source image")
    out = pd.DataFrame(rows, columns=["level", "n", "mean_diff", "p"])
    out["p_holm"] = holm(out["p"].to_numpy())
    if clusters is not None:
        out["n_instances"] = [r["n_instances"] for r in rows]
        out["p_unit"] = [r["p_unit"] for r in rows]
    return out
