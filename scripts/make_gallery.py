"""Failure-case gallery by category: small objects, low contrast, blurry boundary (spec P3).

Usage:
    python scripts/make_gallery.py [--config configs/p1_kvasir_pilot.yaml] [--exp-id ID]
        [--models sam_vit_b medsam] [--per-category 2] [--no-figure] [--root PATH]

Reads the runner CSVs of an existing experiment (no new experiment). The category tables need
only the dataset; the gallery figure re-runs the models on the selected images (needs weights)
with exactly the experiment's prompts (seed 0).

Writes results/summary/<exp_id>/gallery/:
    features.csv       per-image properties and categories
    categories.csv     Dice inside vs outside each category, per model, jitter 0% and 20%
    correlations.csv   Spearman correlation of each property with Dice and with the Dice drop
    selection.csv      the images in the figure and their Dice
    gallery.png        rows = worst images per category; columns = image, GT, jitter levels
    thresholds.json    category thresholds (lowest third of this split)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from promptshift.analysis import plots
from promptshift.analysis.gallery import (
    CATEGORIES,
    categorize,
    category_table,
    feature_correlations,
    image_features,
    select_gallery,
)  # fmt: skip
from promptshift.analysis.stats import per_image
from promptshift.config import load_config
from promptshift.data import get_dataset
from promptshift.models import load_model, select_device
from promptshift.paths import get_paths
from promptshift.prompts import make_prompt

TABLE_LEVELS = [0.0, 0.2]
FIGURE_LEVELS = [0.0, 0.2, 0.5]
LABELS = {"small_object": "small object", "low_contrast": "low contrast",
          "blurry_boundary": "blurry boundary"}  # fmt: skip


def figure(cfg, paths, ds, selection, models, out_stem: Path) -> None:
    panels = []
    for cat, image_id in selection:
        s = ds.get(image_id)
        boxes = {lv: [make_prompt("box_jitter", lv, obj, global_seed=cfg["global_seed"],
                                  dataset=s.dataset, image_id=s.image_id, object_idx=k, seed=0,
                                  params=cfg["prompts"]["box_jitter"]).box
                      for k, obj in enumerate(s.objects)]
                 for lv in FIGURE_LEVELS}  # fmt: skip
        panels.append({"image_id": image_id, "label": f"{LABELS[cat]}\n{image_id[:12]}",
                       "image": s.image, "gt": s.mask, "boxes": boxes, "preds": {}})  # fmt: skip
    for m in models:
        model = load_model(m, paths.weights, select_device("auto"))
        for p in tqdm(panels, desc=m):
            model.set_image(p["image"])
            for lv in FIGURE_LEVELS:
                p["preds"][(m, lv)] = np.logical_or.reduce(
                    [model.predict_box(np.asarray(b)) for b in p["boxes"][lv]]
                )
        del model
    fig = plots.examples_figure(panels, FIGURE_LEVELS, models)
    # PNG only, moderate resolution: photo panels make PDFs and 200-dpi PNGs several MB.
    fig.savefig(out_stem.with_suffix(".png"), dpi=110, bbox_inches="tight")
    plots.plt.close(fig)
    print(f"wrote {out_stem}.png")


def main() -> int:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=paths.configs / "p1_kvasir_pilot.yaml")
    parser.add_argument("--exp-id", default=None)
    parser.add_argument("--models", nargs="+", default=None, help="default: all with results")
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--no-figure", action="store_true", help="tables only (no weights)")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    paths = get_paths(args.root)
    cfg = load_config(args.config)
    exp_id = args.exp_id or cfg["exp_id"]
    raw_dir = paths.raw_results / exp_id
    models = [m for m in (args.models or cfg["models"]) if (raw_dir / f"{m}.csv").is_file()]
    if not models:
        raise SystemExit(f"no result CSVs for {args.models or cfg['models']} in {raw_dir}")
    out = paths.summary_results / exp_id / "gallery"
    out.mkdir(parents=True, exist_ok=True)

    name = cfg["dataset"]
    ds = get_dataset(name, paths.data, cfg["data"], paths.splits / f"{name}.json")
    dice = {m: per_image(pd.read_csv(raw_dir / f"{m}.csv", dtype={"image_id": str}),
                         "box_jitter") for m in models}  # fmt: skip
    ids = sorted(set.intersection(*(set(t.columns) for t in dice.values())))
    feats = []
    for image_id in tqdm(ids, desc="features"):
        s = ds.get(image_id)
        feats.append({"image_id": image_id, **image_features(s.image, s.mask, s.objects)})
    features = pd.DataFrame(feats).set_index("image_id")
    cats, thresholds = categorize(features)
    a = cfg["analysis"]
    boot = dict(n=a["bootstrap_n"], seed=a["bootstrap_seed"], ci=a["ci"])
    table = category_table(cats, dice, TABLE_LEVELS, boot)
    corr = feature_correlations(features, dice, *TABLE_LEVELS)
    cats.to_csv(out / "features.csv")
    table.to_csv(out / "categories.csv", index=False)
    corr.to_csv(out / "correlations.csv", index=False)
    (out / "thresholds.json").write_text(json.dumps(
        {"rule": "lowest third of the split", "n_images": len(ids), "models": models,
         "thresholds": thresholds,
         "counts": {c: int(cats[c].sum()) for c in [*CATEGORIES, "none"]}}, indent=1))  # fmt: skip

    selection = select_gallery(cats, dice, 0.2, args.per_category)
    sel = pd.DataFrame(selection, columns=["category", "image_id"])
    for m in models:
        for lv in FIGURE_LEVELS:
            sel[f"{m}@{lv:g}"] = [dice[m].loc[lv, i] for i in sel.image_id]
    sel.to_csv(out / "selection.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(table[table.category != "none"].round(3).to_string(index=False))
        print(corr.round(3).to_string(index=False))
    if not args.no_figure:
        figure(cfg, paths, ds, selection, models, out / "gallery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
