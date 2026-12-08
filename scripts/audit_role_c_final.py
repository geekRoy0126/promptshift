"""Recheck committed Role C evidence without model weights or new inference."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from promptshift.analysis.stats import baseline_summary, curve
from promptshift.config import load_config
from promptshift.paths import REPO_ROOT


def check_grid(df, ids, configs):
    keys = ["image_id", "perturb", "level", "seed"]
    if df.duplicated(keys).any():
        raise ValueError("Duplicate image/prompt records")
    actual = set(df[keys].itertuples(index=False, name=None))
    expected = {(i, p, v, s) for i in ids for p, v, s in configs}
    if actual != expected:
        raise ValueError(
            f"Grid mismatch: {len(expected - actual)} missing, {len(actual - expected)} unexpected"
        )
    if not df.flag.eq("ok").all() or not df.dice.between(0, 1).all():
        raise ValueError("Invalid status or Dice")
    if not df.split.eq("test").all():
        raise ValueError("Non-test records in test evidence")


def main():
    root = REPO_ROOT
    ids = set(json.loads((root / "splits/busi.json").read_text())["test"])
    out = root / "results/summary/role_c_final"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(root / "configs/c_busi_clicks.yaml")
    boot = dict(
        n=cfg["analysis"]["bootstrap_n"],
        seed=cfg["analysis"]["bootstrap_seed"],
        ci=cfg["analysis"]["ci"],
    )
    box_configs = [
        ("box_jitter", v, s) for v in [0, 0.05, 0.1, 0.2, 0.3, 0.5] for s in range(3)
    ] + [("box_scale", v, 0) for v in [0.8, 0.9, 1, 1.1, 1.25, 1.5]]
    click_configs = [("point_offset", v, s) for v in [0, 0.25, 0.5, 0.75, 1] for s in range(3)] + [
        ("corrective_clicks", v, s) for v in range(6) for s in range(3)
    ]
    checks, sources, endpoint_rows = [], {}, []
    for experiment, names, configs in [
        ("c_busi_box", ["sam_vit_b", "sam_vit_h", "medsam"], box_configs),
        ("c_busi_clicks", ["sam_vit_b", "sam_vit_h"], click_configs),
    ]:
        for name in names:
            path = root / f"results/raw/{experiment}/{name}.csv"
            df = pd.read_csv(path)
            check_grid(df, ids, configs)
            if not df.model.eq(name).all() or not df.exp_id.eq(experiment).all():
                raise ValueError("Model/experiment identity mismatch")
            sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            checks.append(
                dict(
                    experiment=experiment,
                    model=name,
                    rows=len(df),
                    images=len(ids),
                    configurations=len(configs),
                    complete=True,
                )
            )
            for perturb in sorted(df.perturb.unique()):
                result = curve(df, perturb, **boot)
                result.insert(0, "model", name)
                result.insert(0, "experiment", experiment)
                result.insert(2, "perturb", perturb)
                endpoint_rows.extend(result.to_dict("records"))
                if experiment == "c_busi_box":
                    old = pd.read_csv(root / f"results/summary/{experiment}/metrics.csv")
                    old = old[
                        (old.model == name) & (old.perturb == perturb) & (old.metric == "dice")
                    ].sort_values("level")
                    for key in ["mean", "lo", "hi"]:
                        np.testing.assert_allclose(result[key], old[key], atol=1e-12, rtol=0)
                else:
                    old = pd.read_csv(root / f"results/summary/{experiment}/dice_curves.csv")
                    old = old[(old.model == name) & (old.perturb == perturb)].sort_values("level")
                    for key in ["mean", "lo", "hi"]:
                        np.testing.assert_allclose(result[key], old[key], atol=1e-12, rtol=0)
    baselines = {}
    for name in ["unet", "classical"]:
        path = root / f"results/raw/c_busi_box/{name}.csv"
        df = pd.read_csv(path)
        if (
            len(df) != len(ids)
            or set(df.image_id) != ids
            or not df.image_id.is_unique
            or not df.flag.eq("ok").all()
            or not df.dice.between(0, 1).all()
            or not df.split.eq("test").all()
        ):
            raise ValueError(f"Incomplete baseline: {name}")
        baselines[name] = baseline_summary(df, **boot)
        sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        old = pd.read_csv(root / "results/summary/c_busi_clicks/baselines.csv")
        for key in ["mean", "lo", "hi"]:
            np.testing.assert_allclose(
                baselines[name][key], old.set_index("model").loc[name, key], atol=1e-12, rtol=0
            )
    reviews = pd.read_csv(root / "results/summary/c_busi_box/failure_cases/review.csv")
    observations = pd.read_csv(root / "results/summary/c_busi_box/failure_cases/review_ai.csv")
    for row in reviews.itertuples():
        raw = pd.read_csv(root / f"results/raw/c_busi_box/{row.model}.csv")
        selected = raw[
            (raw.image_id == row.image_id)
            & (raw.perturb == row.perturb)
            & (raw.level == row.level)
            & (raw.seed == row.seed)
        ]
        if len(selected) != 1:
            raise ValueError("Failure panel is not uniquely linked to a raw record")
        record = selected.iloc[0]
        np.testing.assert_allclose(row.perturbed_dice, record.dice, atol=1e-12)
        reference_level = 1.0 if row.perturb == "box_scale" else 0.0
        reference = raw[
            (raw.image_id == row.image_id)
            & (raw.perturb == row.perturb)
            & (raw.level == reference_level)
            & (raw.seed == row.seed)
        ]
        if len(reference) != 1:
            raise ValueError("Missing unique reference record for failure panel")
        np.testing.assert_allclose(row.reference_dice, reference.iloc[0].dice, atol=1e-12)
        observation = observations[observations.image_id == row.image_id].iloc[0]
        intersection = record.dice * (record.pred_area_frac + record.gt_area_frac) / 2
        np.testing.assert_allclose(
            observation.target_recall, intersection / record.gt_area_frac, atol=1e-12
        )
        np.testing.assert_allclose(
            observation.mask_precision, intersection / record.pred_area_frac, atol=1e-12
        )
    for path in (root / "results/validation/real_demo").glob("*.png"):
        with Image.open(path) as im:
            if im.format != "PNG":
                raise ValueError(f"Mislabeled image: {path.name}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(reviews))
    ax.hlines(y, reviews.perturbed_dice, reviews.reference_dice, color="0.7", linewidth=2)
    ax.scatter(reviews.reference_dice, y, label="Reference prompt", color="#317cb5", zorder=3)
    ax.scatter(reviews.perturbed_dice, y, label="Perturbed prompt", color="#e76542", zorder=3)
    ax.set_yticks(
        y,
        [
            f"{r.image_id} ({r.model.replace('sam_vit_', 'ViT-').upper()})"
            for r in reviews.itertuples()
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Displayed seed-0 Dice")
    ax.set_title("Selected BUSI failure examples", loc="left", weight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.37), ncol=2, frameon=False)
    fig.text(
        0.5,
        0.015,
        "Six ranked extreme cases; not a comparative failure-rate estimate.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for extension in ["png", "pdf"]:
        fig.savefig(out / f"selected_failures.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    report = dict(
        scope="Reanalysis of committed evidence; no new GPU inference. "
        "Description confirmation is separately recorded in review.csv.",
        statistical_unit="image, seeds averaged first",
        bootstrap=boot,
        prompted_rows=sum(x["rows"] for x in checks),
        grids=checks,
        baselines=baselines,
        failure_records_checked=len(reviews),
        human_failure_reviews_completed=int(
            (
                reviews.get("review_status", pd.Series("", index=reviews.index)).eq(
                    "human_confirmed"
                )
                & reviews.reviewer_reason.notna()
            ).sum()
        ),
        assisted_failure_reviews_recorded=int(
            reviews.get("review_status", pd.Series("", index=reviews.index)).eq("ai_assisted").sum()
        ),
        phase3_finetuning_results="available in p3_kvasir_ft and p3_busi_ft; audited separately",
        raw_sha256=sources,
    )
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(endpoint_rows).to_csv(out / "busi_dice_curves.csv", index=False)
    print(json.dumps({k: v for k, v in report.items() if k != "raw_sha256"}, indent=2))


if __name__ == "__main__":
    main()
