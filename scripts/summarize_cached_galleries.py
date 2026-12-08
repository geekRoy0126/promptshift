"""Expand Kvasir category statistics and numerical galleries from cached features.

No images, weights, inference or reconstructed prediction masks are used. The
existing mask-overlay gallery remains a separate artifact requiring P3_02.
"""

from __future__ import annotations

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from promptshift.analysis.gallery import (
    CATEGORIES,
    category_table,
    feature_correlations,
    select_gallery,
)
from promptshift.analysis.stats import per_image
from promptshift.paths import REPO_ROOT

LABELS = {
    "sam_vit_b": "SAM B",
    "sam_vit_h": "SAM H",
    "medsam": "MedSAM",
    "medsam_ft_out20": "out20",
    "medsam_ft_out50": "out50",
    "medsam_ft_sym50": "sym50",
}


def heatmap(dice, selection, models, path):
    levels = [0.0, 0.2, 0.5]
    values = np.array(
        [[dice[m].loc[lv, image_id] for m in models for lv in levels] for _, image_id in selection]
    )
    fig, ax = plt.subplots(figsize=(12, 6.5))
    im = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(
        range(values.shape[1]),
        [f"{LABELS[m]}\n{lv:.0%}" for m in models for lv in levels],
        fontsize=9,
    )
    ax.set_yticks(
        range(len(selection)), [f"{c.replace('_', ' ')}\n{i}" for c, i in selection], fontsize=9
    )
    for y in range(len(selection)):
        for x in range(values.shape[1]):
            ax.text(
                x,
                y,
                f"{values[y, x]:.2f}",
                ha="center",
                va="center",
                color="black" if values[y, x] > 0.65 else "white",
                fontsize=9,
            )
    ax.set_title("Kvasir selected-case Dice at 0%, 20% and 50% box jitter", pad=16)
    fig.colorbar(im, ax=ax, label="Mean Dice over prompt seeds", shrink=0.7)
    fig.text(
        0.5,
        0.015,
        "Numerical case gallery from CSVs; selected extremes, not mask overlays "
        "or failure-rate estimates.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ["png", "pdf"]:
        fig.savefig(path.with_suffix("." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    root = REPO_ROOT
    feature_path = root / "results/summary/p1_kvasir_pilot/gallery/features.csv"
    features = pd.read_csv(feature_path).set_index("image_id")
    ids = set(json.loads((root / "splits/kvasir_seg.json").read_text())["test"])
    if set(features.index) != ids or not features.index.is_unique:
        raise ValueError("Cached features do not match the complete Kvasir test split")
    for c in [*CATEGORIES, "none"]:
        if not pd.api.types.is_bool_dtype(features[c]):
            raise ValueError(f"Expected cached Boolean category {c}")
    dice, hashes = (
        {},
        {
            str(feature_path.relative_to(root)): hashlib.sha256(
                feature_path.read_bytes()
            ).hexdigest()
        },
    )
    for model in LABELS:
        exp = "p3_kvasir_ft" if model.startswith("medsam_ft_") else "p1_kvasir_pilot"
        path = root / f"results/raw/{exp}/{model}.csv"
        df = pd.read_csv(path)
        if (
            not df.flag.eq("ok").all()
            or set(df.image_id) != ids
            or df.duplicated(["image_id", "perturb", "level", "seed"]).any()
            or len(df) != 200 * 24
        ):
            raise ValueError(f"Incomplete or mixed input for {model}")
        dice[model] = per_image(df, "box_jitter").reindex(columns=features.index)
        if dice[model].isna().any().any():
            raise ValueError(f"Missing per-image jitter levels for {model}")
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = root / "results/summary/p3_kvasir_cached_gallery"
    out.mkdir(parents=True, exist_ok=True)
    boot = dict(n=2000, seed=42, ci=0.95)
    category_table(features, dice, [0.0, 0.2], boot).to_csv(out / "categories.csv", index=False)
    feature_correlations(features, dice).to_csv(out / "correlations.csv", index=False)
    selected = select_gallery(features, dice, 0.2, per_category=2)
    selection = pd.DataFrame(selected, columns=["category", "image_id"])
    for model in dice:
        for level in [0.0, 0.2, 0.5]:
            selection[f"{model}@{level:g}"] = [
                dice[model].loc[level, i] for i in selection.image_id
            ]
    selection.to_csv(out / "selection.csv", index=False)
    heatmap(dice, selected, ["sam_vit_b", "sam_vit_h", "medsam"], out / "original_models")
    heatmap(
        dice,
        selected,
        ["medsam", "medsam_ft_out20", "medsam_ft_out50", "medsam_ft_sym50"],
        out / "decoder_variants",
    )
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                method="Reuses cached features; no new inference, images or prediction masks",
                categories="Original lowest-third categories, unchanged; categories may overlap",
                selection="Two lowest mean Dice cases per category at 20% jitter, averaged across "
                "all six models; duplicate images excluded",
                n_images=len(ids),
                models=list(dice),
                raw_sha256=hashes,
                overlay_gallery_status="New mask overlays need the separate P3_02 real-weight run",
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote tables and numerical galleries for {len(dice)} models to {out}")


if __name__ == "__main__":
    main()
