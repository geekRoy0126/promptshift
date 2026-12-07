# Phase 3 Kvasir analysis

This CPU-only analysis integrates the five existing model outputs for the fixed 200-image Kvasir-SEG test split. It does not train or run segmentation models, modify raw results, or overwrite Phase 2 figures. It reuses the repository's analysis utilities.

## Reproduce

From the repository root, with Python 3.10 or newer:

```bash
python -m pip install numpy pandas scipy matplotlib pyyaml
python scripts/analyze_kvasir_phase3.py
```

No GPU, dataset images, model checkpoints, or full project installation are needed. The script reads `results/raw/p1_kvasir_pilot/`, `configs/default.yaml`, `configs/p1_kvasir_pilot.yaml`, `splits/kvasir_seg.json`, and the MedSAM leakage label in `docs/leakage.md`. The original repository's `src/promptshift/analysis/` modules must remain available. To reproduce in a different output folder, pass `--out-dir PATH`. The default output is `results/summary/p3_kvasir_box/`.

## Outputs

- `metrics.csv`: mean Dice, IoU, NSD, HD95 and image-bootstrap 95% confidence intervals (2,000 draws, seed 42). Baselines have a blank level because they use no prompt.
- `integrity.csv`: coverage and non-finite HD95 counts for all five models.
- `dice_drop.csv`: paired mean Dice drop from 0% to 20% box jitter.
- `paired_tests.csv`: paired Wilcoxon signed-rank tests, Holm correction across levels within each model pair and perturbation.
- `crossover.csv`: first sampled box-jitter level below each baseline, plus descriptive linear interpolation where applicable.
- `failures.csv`: per-image numerical failure rankings for jitter and scaling; not human-confirmed failure explanations.
- `box_jitter`, `box_scale`, `unet_training` (PNG and PDF): final figures.
- `analysis_status.json`: input hashes, source commits, environment versions and validation status.

## Results and validation

All three prompted models have 4,800 records each (200 images x 24 configurations); both baselines have 200 records each. All 14,800 rows are marked `ok`. Prompted models match the same image/configuration grid and box IoU to numerical tolerance. U-Net has 60 epochs, best validation Dice 0.889265 at epoch 56, test Dice 0.895790 and test IoU 0.845099. Classical test Dice is 0.363957 (approximately 0.364). At the first tested jitter level below U-Net, SAM ViT-B crosses at 10%; SAM ViT-H and MedSAM cross at 20%. These are descriptive sampled-level crossovers, not statistically established thresholds.

The script was run twice against the supplied repository snapshot (archive comment commit `9275e67f795dd3d836ee47e02a36200ddf72b334`). All six CSV outputs and three PNG files were byte-identical between runs in the tested environment. Independent direct CSV aggregation verified the Dice means. The analysis contains 152 metric rows, 108 paired-test rows, 6 crossover rows and 6,000 numerical failure rankings. Six raw HD95 values are non-finite and are handled by excluding non-finite image averages from HD95 summaries; other metrics retain their valid observations. The original model inference and U-Net training were not rerun. Source model commits differ and are recorded in the status JSON. U-Net was trained with one seed. The Kvasir MedSAM unseen label follows the repository's leakage audit, which notes that cross-dataset image overlap has not been checked. Different dependency versions can introduce small statistical or rendering differences.
