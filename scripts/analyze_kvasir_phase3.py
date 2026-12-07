"""Reproduce Phase 3 Kvasir statistics and figures from committed CSVs (CPU only).

From the repository root: python scripts/analyze_kvasir_phase3.py
Requires numpy, pandas, scipy, matplotlib, pyyaml; no images or model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from promptshift.analysis import plots, stats
from promptshift.analysis.failures import rank_failures
from promptshift.analysis.leakage import leakage_label

PROMPTED = ("sam_vit_b", "sam_vit_h", "medsam")
BASELINES = ("unet", "classical")
METHODS = PROMPTED + BASELINES
KEY = ["image_id", "perturb", "level", "seed"]
METRICS = ("dice", "iou", "nsd", "hd95")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(root):
    config = root / "configs/default.yaml"
    experiment = root / "configs/p1_kvasir_pilot.yaml"
    split_file = root / "splits/kvasir_seg.json"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    exp = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    require(exp["dataset"] == "kvasir_seg" and exp["split"] == "test"
            and exp["exp_id"] == "p1_kvasir_pilot" and exp.get("max_images") is None,
            "Expected full Kvasir test experiment")
    source = root / "results/raw" / exp["exp_id"]
    split = json.loads(split_file.read_text(encoding="utf-8"))
    ids = set(split["test"])
    require(len(ids) == len(split["test"]) == 200, "Expected 200 unique test IDs")
    require(not (set(split["train"]) & ids or set(split["val"]) & ids
                 or set(split["train"]) & set(split["val"])), "Split overlap")
    grid = {(p, round(float(lv), 9), int(sd)) for p in exp["perturbations"]
            for lv in cfg["prompts"][p]["levels"] for sd in cfg["prompts"][p]["seeds"]}
    require(len(grid) == 24 and set(exp["perturbations"]) == {"box_jitter", "box_scale"},
            "Unexpected perturbation grid")
    raw, integrity, provenance = {}, [], {}
    inputs = [config, experiment, split_file]
    for model in METHODS:
        path = source / f"{model}.csv"
        inputs.append(path)
        df = pd.read_csv(path, dtype={"image_id": str, "git_sha": str})
        required = set(KEY + list(METRICS) + ["exp_id", "dataset", "split", "model", "flag",
                                              "box_iou_mean", "git_sha"])
        require(required <= set(df), f"{model}: missing columns {required - set(df)}")
        for col, value in [("exp_id", exp["exp_id"]), ("dataset", exp["dataset"]),
                           ("split", exp["split"]), ("model", model)]:
            require(df[col].eq(value).all(), f"{model}: wrong {col}")
        require(set(df.image_id) == ids and not df.duplicated(KEY).any(),
                f"{model}: image mismatch or duplicate keys")
        require(df.flag.eq("ok").all(), f"{model}: invalid rows; inspect before analysis")
        require(df.seed.notna().all() and (df.seed % 1 == 0).all(), f"{model}: invalid seeds")
        for metric in ("dice", "iou", "nsd"):
            require(df[metric].between(0, 1).all(), f"{model}: invalid {metric}")
        require((df.hd95.dropna() >= 0).all(), f"{model}: negative HD95")
        if model in BASELINES:
            require(len(df) == len(ids) and df.perturb.eq("none").all()
                    and df.seed.eq(0).all() and (df.level.isna() | df.level.eq(0)).all(),
                    f"{model}: expected one prompt-free result per test image")
        else:
            require(df.level.notna().all() and df.box_iou_mean.between(0, 1).all(),
                    f"{model}: missing prompt data")
            df["level"] = df.level.round(9)
            observed = set(df[KEY].itertuples(index=False, name=None))
            expected = {(i, p, lv, sd) for i in ids for p, lv, sd in grid}
            require(observed == expected and len(df) == len(expected), f"{model}: incomplete grid")
        integrity.append(dict(model=model, rows=len(df), images=df.image_id.nunique(),
                              expected_images=len(ids), complete=True, invalid_rows=0,
                              valid_rows=len(df), nonfinite_hd95_rows=int((~np.isfinite(df.hd95)).sum())))
        provenance[model] = sorted(df.git_sha.dropna().unique().tolist())
        raw[model] = df
    # Match the same image/configuration across models; compare actual prompt-box overlap.
    reference = raw[PROMPTED[0]].set_index(KEY).sort_index().box_iou_mean
    for model in PROMPTED[1:]:
        other = raw[model].set_index(KEY).sort_index().box_iou_mean
        require(reference.index.equals(other.index) and np.allclose(reference, other, atol=1e-12, rtol=0),
                f"{model}: prompt overlap does not match reference")
    history_path, train_path = source / "unet_history.csv", source / "unet_train.json"
    inputs.extend([history_path, train_path])
    history = pd.read_csv(history_path).sort_values("epoch")
    train = json.loads(train_path.read_text(encoding="utf-8"))
    epochs = cfg["baselines"]["unet"]["epochs"]
    require(history.epoch.tolist() == list(range(1, epochs + 1)), "Incomplete U-Net history")
    require(np.isfinite(history.train_loss).all() and (history.train_loss >= 0).all()
            and history.val_dice.between(0, 1).all(), "Invalid U-Net history")
    best = history.loc[history.val_dice.idxmax()]
    require(int(best.epoch) == train["best_epoch"] and np.isclose(best.val_dice, train["best_val_dice"], atol=1e-12, rtol=0),
            "U-Net best epoch/validation Dice mismatch")
    require(np.isclose(raw["unet"].dice.mean(), train["test_dice"], atol=1e-12, rtol=0),
            "U-Net test Dice mismatch")
    require(all(train[f"n_{part}"] == len(split[part]) for part in ("train", "val", "test")),
            "U-Net split counts mismatch")
    require(train["config"] == cfg["baselines"]["unet"], "U-Net training config mismatch")
    return cfg, exp, raw, integrity, provenance, history, train, inputs


def training_figure(history, train):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    axes[0].plot(history.epoch, history.train_loss, lw=1.8)
    plots._style(axes[0], "Epoch", "Training loss", "U-Net training loss")
    axes[1].plot(history.epoch, history.val_dice, lw=1.8)
    axes[1].axvline(train["best_epoch"], color=plots.MUTED, ls="--", lw=1)
    axes[1].scatter([train["best_epoch"]], [train["best_val_dice"]], zorder=4)
    axes[1].legend(["Validation Dice", f"Best epoch {train['best_epoch']}"], loc="lower right", frameon=False, fontsize=8)
    plots._style(axes[1], "Epoch", "Validation Dice", "U-Net validation (held out)")
    fig.suptitle("Kvasir-SEG | ResNet-34 U-Net | 60 epochs", fontsize=12)
    fig.tight_layout()
    return fig


def analyze(root, out):
    cfg, exp, raw, integrity, provenance, history, train, inputs = load_inputs(root)
    require(out.resolve() != (root / "results/summary/p2_kvasir_box").resolve(),
            "Refusing to overwrite Phase 2 results")
    a = cfg["analysis"]
    boot = dict(n=a["bootstrap_n"], seed=a["bootstrap_seed"], ci=a["ci"])
    out.mkdir(parents=True, exist_ok=True)
    summaries, drops, tests, crossings, failures = [], [], [], [], []
    for model, df in raw.items():
        # dropna=False is essential: prompt-free baselines have blank level values.
        for (perturb, level), group in df.groupby(["perturb", "level"], dropna=False):
            for metric in METRICS:
                values = group.groupby("image_id")[metric].mean()
                values = values[np.isfinite(values)]
                lo, hi = stats.bootstrap_ci(values, **boot)
                summaries.append(dict(model=model, perturb=perturb, level=level, metric=metric,
                                      mean=values.mean(), lo=lo, hi=hi, n_images=len(values)))
        if model in PROMPTED:
            drops.append(dict(model=model, **stats.delta_dice(df, **boot)))
            for perturb, ref in (("box_jitter", 0.0), ("box_scale", 1.0)):
                failures.append(rank_failures(df, perturb, ref))
    bases = {m: stats.baseline_summary(raw[m], **boot) for m in BASELINES}
    for perturb in exp["perturbations"]:
        curves = {m: stats.curve(raw[m], perturb, **boot) for m in PROMPTED}
        fig = plots.curve_figure(curves, bases,
                                xlabel="Box jitter" if perturb == "box_jitter" else "Box scale factor",
                                title=f"Kvasir-SEG test (MedSAM: {leakage_label(root / 'docs', 'Kvasir')})",
                                percent_x=perturb == "box_jitter",
                                ref_x=1.0 if perturb == "box_scale" else None)
        plots.save(fig, out / perturb)
        tables = {m: stats.per_image(raw[m], perturb) for m in PROMPTED}
        for left, right in itertools.combinations(PROMPTED, 2):
            w = stats.wilcoxon_by_level(tables[left], tables[right])
            tests.extend(w.assign(left=left, right=right, perturb=perturb).to_dict("records"))
        for model, table in tables.items():
            for baseline in BASELINES:
                series = stats.baseline_per_image(raw[baseline])
                w = stats.wilcoxon_by_level(table, series)
                tests.extend(w.assign(left=model, right=baseline, perturb=perturb).to_dict("records"))
                if perturb == "box_jitter":
                    ids = table.dropna(axis=1).columns.intersection(series.dropna().index)
                    c = stats.crossover(table.index, table[ids].mean(axis=1), series[ids].mean())
                    crossings.append(dict(model=model, baseline=baseline, n_images=len(ids), **c))
    for name, rows in (("metrics", summaries), ("integrity", integrity), ("dice_drop", drops),
                       ("paired_tests", tests), ("crossover", crossings)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, float_format="%.15g")
    pd.concat(failures, ignore_index=True).sort_values("dice_drop", ascending=False).to_csv(
        out / "failures.csv", index=False, float_format="%.15g")
    plots.save(training_figure(history, train), out / "unet_training")
    status = dict(dataset=exp["dataset"], experiment=exp["exp_id"], complete=True,
                  missing_methods=[], missing_baselines=[], prompted_rows=sum(len(raw[m]) for m in PROMPTED),
                  baseline_rows=sum(len(raw[m]) for m in BASELINES), training_epochs=len(history),
                  best_epoch=train["best_epoch"], best_val_dice=train["best_val_dice"],
                  unet_test_dice=float(raw["unet"].dice.mean()), unet_test_iou=float(raw["unet"].iou.mean()),
                  source_model_commits=provenance, input_sha256={str(p.relative_to(root)): sha256(p) for p in inputs},
                  versions={"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "pyyaml": yaml.__version__},
                  notes=["Seeds averaged within images; 2,000 image bootstrap draws (95% CI, seed 42).",
                         "Holm correction across levels within each model pair and perturbation.",
                         "HD95 omits non-finite image averages; sample counts are exported.",
                         "Blank baseline level means no prompt; baseline rows are included in metrics.csv.",
                         "Crossover interpolation is descriptive, not a significance threshold.",
                         "Failure rankings are numerical, not manually verified causal explanations.",
                         "Matching box IoU supports pairing; original model inference was not rerun.",
                         "U-Net trained with one seed; different source commits retained."])
    (out / "analysis_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Completed: {status['prompted_rows']} prompted rows, {status['baseline_rows']} baseline rows, "
          f"{status['training_epochs']} training epochs.\nResults: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    analyze(root, args.out_dir or root / "results/summary/p3_kvasir_box")


if __name__ == "__main__":
    main()
