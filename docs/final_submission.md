# Final submission checklist

Updated December 9, 2026 for the Phase 3 assignment (due December 8, 600 points).
The assignment requires functional implementation, final evaluation, source code,
comprehensive documentation, accessible datasets and identifiable contributions.
It does not specify a required Word-report format or slide count in this handout.
Any separate report/presentation instructions still apply.

## Requirements and repository evidence

| Requirement | Evidence | Status |
|---|---|---|
| Complete major implementation components | Modular data, prompt, model, training, metrics, analysis and local demo code | Implemented |
| Improve after Phase 2 testing | Additional datasets, prompt-free references, noisy-box decoder training, failure categorization and export fix | Results/code committed |
| Evaluate varied inputs with relevant metrics | Four original-model box datasets, BUSI point tests, Kvasir/BUSI tuned-decoder evaluations | Complete grids; see evidence audit |
| Appropriate software tests | Unit/integration tests, model-path checks, separate real/mock demo evidence | Run results and optional skips must be reported |
| Analyze final outcomes against original objectives | Cross-dataset table, fine-tuning findings, statistical limits and crossover descriptions | Available for final narrative integration |
| Public or instructor-accessible GitHub source | Public repository, meaningful commits/feature PRs | Source available |
| README setup, dependencies, module map, reproduction and known issues | Updated README and dedicated reproduction/access documents | Documented |
| Dataset contents, preprocessing and access links | Public source URLs, download scripts, committed split IDs, data statistics | Original sources documented; confirm any required team mirror |
| Individual contribution records | README attribution, Role A/C docs, Hao's ISIC notes, commits and PRs | Documented; team confirms final wording |

## Completed evaluation inventory

The seven distinct result folders audited by `scripts/audit_final_submission.py`
are Kvasir original models/baselines, BUSI boxes/baselines, ISIC boxes/baselines,
COCO boxes, BUSI points, Kvasir tuned decoders and BUSI tuned-decoder transfer.
Their test grids and summary means are checked against committed splits and raw
records. This totals 174,850 evaluation rows **including** repeated unchanged-MedSAM
reference evaluations in the tuned-decoder folders. It is not a unique-image count
and should not be presented as independent sample size.

COCO is 1,000 instances from 872 original images. Its confidence intervals now use
source-image cluster bootstrap, keeping the instance-weighted point mean. Paired
tests average scores inside each image before Wilcoxon/Holm inference. Medical
datasets retain image-level statistics. No GPU inference is performed by this audit.

## Remaining handoff items

1. **Team checkpoint access — complete:** all six team checkpoint links were
   anonymously opened and binary-download tested on December 9. The current ISIC
   link is synchronized with the README. BUSI also matches its historical checksum.
2. **Dataset access:** public source URLs, fixed splits and reconstruction details
   are documented in the README. Use those sources under their provider terms.
3. **Gallery scope:** the delivered Kvasir B/MedSAM mask panels and expanded cached
   numerical category galleries are final scope, as agreed in PR #13. Additional
   predicted-mask overlays are not a remaining submission task.
4. **Final submission materials:** integrate the latest findings into the team's
   report/presentation, explicitly identify unresolved scope, and submit the final
   repository revision. Do not reuse the Phase 2 27,402-record total as the final
   full-project total.

## Interpretation limits to retain

- BUSI/ISIC were seen by MedSAM; patient-level split independence is unavailable
  for BUSI. Kvasir and COCO labels follow the documented training-overlap audit.
- One trained seed per U-Net and decoder variant. Bootstrap CIs condition on
  those checkpoints and do not measure variation between retraining runs.
- BUSI corrective clicks use ground-truth oracle feedback; no human annotation
  time or clinical performance is established.
- Cross-dataset differences are descriptive. Lowest 20%-jitter drop does not mean
  the best absolute Dice or the best model for every scale/jitter condition.
- Category galleries select extreme cases and cannot estimate overall failure
  frequencies or prove image appearance causes a specific error.
- Numerical summary regeneration is different from rerunning GPU experiments.

## Suggested final check commands

```bash
python scripts/audit_final_submission.py
python scripts/analyze_results.py --config configs/p2_coco_box.yaml
python scripts/summarize_cached_galleries.py
python scripts/make_cross_dataset_table.py
ruff check .
pytest -q
```

Run in the documented environment, inspect changed plots, and retain versions,
optional skip counts and the final commit hash with the submission. Do not mark
pending file access or unexecuted predicted-mask galleries as complete.

## December 8 checks

The CPU test suite completed with **237 passed, 4 optional MONAI checks skipped,
and 3 real-weight slow tests deselected**. New/modified Python modules pass Ruff;
`git diff --check` passes. Whole-repository Ruff still reports 211 pre-existing
style findings in the three imported ISIC notebooks and the legacy Kvasir analysis
script. Those original source snapshots are not rewritten by this change. This is
recorded separately from test failures.

The evidence audit checked 174,850 raw evaluation rows across the documented
folders. The largest independently recomputed summary-mean difference was below
5e-13. All 144 COCO metric point means match the earlier table to numerical
tolerance; only uncertainty, inference units and descriptive count fields changed.
Source versions, raw hashes, counts and scope are in
`results/validation/final_submission/`.

## December 9 documentation and notebook synchronization

The three saved ISIC notebooks are consolidated under `notebooks/`; root duplicates
are removed and the README links to the canonical files. Execution outputs are
preserved, including the box notebook download diagnostic and checksum-verified
MedSAM fallback. All code cells compile; the saved GPU experiments were not rerun.
All six team checkpoint downloads return binary files without account sign-in.
