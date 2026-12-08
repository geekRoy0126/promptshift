# Role C final evidence and remaining dependencies

Updated December 8, 2026 (earlier checks are dated below). This page organizes completed work for final submission.
It does not reclassify old experiments as newly run Phase 3 results.

## Responsibilities and attribution

Jiani He (Role C) owns BUSI evaluation, statistical analysis/plots, failure review
and Gradio demo integration. Existing team loaders, prompt simulators, model
wrappers, metrics and baseline trainers are reused. Kvasir inference was supplied
by a teammate; Role C validated, integrated and analyzed those outputs.

Role C additions include the corrective-click runner and trajectories, completeness
checks, paired statistical summaries, plots, BUSI baseline execution, and real demo
validation. The original work is merged in PRs #3 and #4. This finalization adds a
repeatable evidence audit, detailed review handoff, final documentation, interface
checks and genuine PNG demo exports. It does not claim authorship of Role A's
fine-tuning implementation. Jiani He subsequently confirmed the six written failure descriptions on December 7.

## Completed evidence

| Objective | Evidence | Interpretation |
|---|---|---|
| Measure box prompt sensitivity | BUSI 129 images, 3 models, 24 settings, 9,288 records | Exact-box Dice B .8229 / H .8573 / MedSAM .9315; all decline under large jitter |
| Assess click location and correction | BUSI 2 models, 33 settings, 8,514 records | Five corrections yield B .8984 / H .8974 under GT oracle feedback |
| Compare prompt-free methods | BUSI U-Net and classical on identical 129-image test set | U-Net .8251, classical .1582; checkpoint chosen on validation at epoch 50 |
| Analyze uncertainty | Image bootstrap and paired tests; committed CSVs | Seed means within images, image resampling, within-family Holm adjustment |
| Identify failure behavior | Six ranked panels linked to raw records | Visible clipping, wrong-region selection and undersegmentation; descriptions confirmed by Jiani He on December 7 |
| Provide an interactive prototype | Real SAM/MedSAM HTTP validation on two boxes; outputs committed | Local interface, no GT Dice, no permanent public deployment |

First sampled box-jitter crossover below U-Net is 20% for ViT-H and MedSAM.
ViT-B is already slightly lower at exact boxes (.8229 versus .8251). These are
mean-curve descriptions, not statistical or clinical thresholds. Five corrections
mean one initial point plus five additional points per object, not per image.

## Fresh evidence audit

`results/summary/role_c_final/audit.json` is generated from committed raw records.
It checks each BUSI image/prompt key and recomputes per-image means and 95% bootstrap
intervals against the earlier box, click and baseline tables (tolerance 1e-12).
The statistical unit is the image. Empty predictions remain in scoring if their
record is valid; missing/invalid records must not be silently removed.

`busi_dice_curves.csv` provides the recomputed curves. The original GPU data are
unchanged. Genuine PNG demo conversions have their own provenance record because
the historical export manifest describes the original transport bytes.

## Reproduction

From the repository root after the README environment setup:

```bash
python scripts/audit_role_c_final.py
python scripts/analyze_results.py --config configs/c_busi_box.yaml
python scripts/analyze_click_results.py --config configs/c_busi_clicks.yaml
python scripts/summarize_busi_phase2.py
python scripts/compare_busi_kvasir.py
```

The audit reads the committed repository results and needs no dataset images or
weights. The other commands use the configured storage root; set `PROMPTSHIFT_ROOT`
if it differs from the repository. Analysis regenerates summaries, not model
predictions. Rerun inference with `C_01`, `C_02` and `C_03` notebooks only when
needed and record the source revision. See `docs/demo_reproduction.md` for the demo.

## Finalization checks

December 4 CPU suite: **193 passed, 6 skipped, 3 slow tests deselected**. Skips are
optional dependencies, including the U-Net implementation test module; this run
is not a fresh U-Net training or real-weight inference check. Five additional
mock HTTP input scenarios passed. Changed Python files pass Ruff and the diff
passes whitespace checks. Package versions and scope are recorded in
`results/validation/phase3_demo/local_checks.json`.

## Phase 3 integration status

The previously missing outputs are now in main: COCO and ISIC original-model box
runs, Kvasir ViT-H and U-Net, and all three decoder variants on Kvasir and BUSI.
The cross-dataset table uses the latest canonical summaries, not the early Kvasir
pilot subset. `scripts/audit_final_submission.py` checks the committed grids and
summary means across these runs without rerunning training or inference.

COCO is now analyzed as 1,000 instances nested in 872 source images. Its bootstrap
resamples source-image clusters and its paired tests use source-image mean scores.
The arithmetic point means are unchanged. Medical image inference statistics are
unchanged. New cached-feature numerical galleries expand category analysis to
ViT-H and the tuned decoders; they are not new predicted-mask overlays.

Full model training/inference is credited to the respective dataset/model owners.
This final integration reuses the supplied outputs. See `final_submission.md` for
remaining access and submission tasks, and `data_and_checkpoint_access.md` for
public dataset sources versus unpublished team checkpoint download links.

## Final submission checklist

- [x] BUSI box, click and prompt-free baseline outputs committed.
- [x] Repeatable raw-grid/statistics audit prepared and executed.
- [x] Six panels visually rechecked and linked to a team review guide.
- [x] Demo startup, limitations and historical real-weight evidence documented.
- [x] Exported demo images corrected to actual PNG without changing RGB pixels.
- [x] Jiani He confirmed the six case descriptions in chat on December 7; reviewer name and date are recorded in the table.
- [x] Full fine-tuning results are committed with Kvasir and BUSI summaries.
- [x] COCO/ISIC and Kvasir ViT-H/U-Net outputs are integrated; COCO baselines are outside this test-only evaluation.
- [x] BUSI best U-Net download link shared read-only; size and SHA-256 match the historical export manifest.
- [ ] Team confirms instructor access to public data sources or supplies any required mirror, provides remaining Kvasir/ISIC U-Net and tuned-decoder download links, and records the final source revision.
- [ ] Team finalizes its objectives-versus-results discussion and each member's contribution record.

The assignment requires a functional implementation, comprehensive documentation,
final evaluation, data access and identifiable contributions. This checklist covers
Role C evidence and shared dependencies; it does not certify the entire project complete.
