"""Audit complete committed result cohorts and summary means without GPU inference."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from promptshift.paths import REPO_ROOT

BOX = [("box_jitter", v, s) for v in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5] for s in range(3)] + [
    ("box_scale", v, 0) for v in [0.8, 0.9, 1.0, 1.1, 1.25, 1.5]
]
POINT = [("point_offset", v, s) for v in [0.0, 0.25, 0.5, 0.75, 1.0] for s in range(3)] + [
    ("corrective_clicks", float(v), s) for v in range(6) for s in range(3)
]
ORIGINAL = ["sam_vit_b", "sam_vit_h", "medsam"]
FT = ["medsam", "medsam_ft_out20", "medsam_ft_out50", "medsam_ft_sym50"]
KEY = ["image_id", "perturb", "level", "seed"]
RUNS = [
    ("p1_kvasir_pilot", "p3_kvasir_box", "kvasir_seg", ORIGINAL + ["unet", "classical"]),
    ("c_busi_box", "c_busi_box", "busi", ORIGINAL + ["unet", "classical"]),
    ("p2_isic_box", "p2_isic_box", "isic2018", ORIGINAL + ["unet", "classical"]),
    ("p2_coco_box", "p2_coco_box", "coco_val2017", ORIGINAL),
    ("c_busi_clicks", "c_busi_clicks", "busi", ["sam_vit_b", "sam_vit_h"]),
    ("p3_kvasir_ft", "p3_kvasir_ft", "kvasir_seg", FT),
    ("p3_busi_ft", "p3_busi_ft", "busi", FT),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    root = REPO_ROOT
    records, hashes, errors = [], {}, []
    for exp, summary, dataset, models in RUNS:
        ids = set(json.loads((root / f"splits/{dataset}.json").read_text())["test"])
        metrics = None
        metric_path = root / f"results/summary/{summary}/metrics.csv"
        if metric_path.exists():
            metrics = pd.read_csv(metric_path)
        for model in models:
            path = root / f"results/raw/{exp}/{model}.csv"
            df = pd.read_csv(path, dtype={"image_id": str})
            baseline = model in ["unet", "classical"]
            grid = [("none", 0.0, 0)] if baseline else POINT if exp == "c_busi_clicks" else BOX
            df["level"] = df.level.fillna(0.0).round(9)
            expected = {(i, p, round(v, 9), s) for i in ids for p, v, s in grid}
            actual = set(df[KEY].itertuples(index=False, name=None))
            require(actual == expected and len(df) == len(expected), f"{exp}/{model}: grid")
            require(not df.duplicated(KEY).any(), f"{exp}/{model}: duplicate keys")
            for col, target in [
                ("dataset", dataset),
                ("split", "test"),
                ("model", model),
                ("exp_id", exp),
                ("flag", "ok"),
            ]:
                require(df[col].eq(target).all(), f"{exp}/{model}: wrong {col}")
            for metric in ["dice", "iou", "nsd"]:
                require(df[metric].between(0, 1).all(), f"{exp}/{model}: invalid {metric}")
            if exp == "c_busi_clicks":
                click_summary = pd.read_csv(root / f"results/summary/{summary}/dice_curves.csv")
                for row in click_summary[click_summary.model.eq(model)].itertuples():
                    values = df[df.perturb.eq(row.perturb) & np.isclose(df.level, row.level)]
                    difference = abs(values.groupby("image_id").dice.mean().mean() - row.mean)
                    require(difference < 1e-10, f"{exp}/{model}: point summary")
                    errors.append(float(difference))
            if metrics is not None:
                selected = metrics[metrics.model.eq(model)]
                if selected.empty and baseline and dataset == "busi":
                    base = pd.read_csv(root / "results/summary/c_busi_clicks/baselines.csv")
                    mean = base.set_index("model").loc[model, "mean"]
                    difference = abs(df.dice.mean() - mean)
                    require(difference < 1e-10, f"{exp}/{model}: baseline summary")
                    errors.append(float(difference))
                for row in selected.itertuples():
                    group = df[df.perturb.eq(row.perturb)]
                    if not baseline:
                        group = group[np.isclose(group.level, row.level)]
                    values = group.groupby("image_id")[row.metric].mean()
                    values = values[np.isfinite(values)]
                    difference = abs(float(values.mean()) - row.mean)
                    require(difference < 1e-10, f"{exp}/{model}: summary {row.metric}")
                    errors.append(difference)
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            records.append(
                dict(experiment=exp, model=model, rows=len(df), samples=len(ids), complete=True)
            )
        if dataset == "coco_val2017":
            require(len({i.split("_")[0] for i in ids}) == 872, "COCO source-image count")
    review = pd.read_csv(root / "results/summary/c_busi_box/failure_cases/review.csv")
    require(
        len(review) == 6 and review.review_status.eq("human_confirmed").all(),
        "Missing six recorded description confirmations",
    )
    for model in FT[1:]:
        metadata = json.loads((root / f"results/raw/p3_medsam_ft/{model}.json").read_text())
        require(
            metadata["smoke"] is False
            and metadata["n_train_images"] == 700
            and metadata["n_val_images"] == 100,
            "Unexpected fine-tuning metadata",
        )
    report = dict(
        base_revision="537c4066691a589312a1dba8878f7d17fd1caf3c",
        date="2026-12-08",
        scope="Committed result grid and independent summary-mean audit; no new GPU run",
        runs=records,
        total_evaluation_rows=sum(x["rows"] for x in records),
        count_note="Includes repeated reference runs in fine-tuning folders; not unique images",
        maximum_checked_mean_difference=max(errors),
        raw_sha256=hashes,
        human_description_confirmations=6,
        coco_instances=1000,
        coco_source_images=872,
        pending=[
            "Team checkpoint download links",
            "Final report/presentation integration",
            "New mask-overlay gallery requires image/weight access; numerical expansion exists",
        ],
    )
    out = root / "results/validation/final_submission"
    out.mkdir(parents=True, exist_ok=True)
    (out / "evidence_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "raw_sha256"}, indent=2))


if __name__ == "__main__":
    main()
