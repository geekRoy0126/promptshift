# BUSI failure case review

The six panels were re-inspected against their linked raw records. Jiani He
confirmed the six written case descriptions in chat on December 7, 2026. The table
records her name, date and `review_status=human_confirmed`. This records approval
of the visual descriptions, not a clinical diagnosis, independently measured cause,
or a new segmentation experiment. Earlier drafts remain available in Git history.
The audit verifies panel Dice and derived overlap measures against raw CSV rows.
Green is the annotated target, magenta the prediction, yellow the prompt.

## Selection and interpretation

Panels are selected extreme drops, not a representative sample. Rankings average
seeds, whereas the displayed panels use seed 0. Five SAM ViT-B cases and one
ViT-H case do not establish comparative failure rates. No MedSAM panel is in this
selection. Low contrast, small objects or image annotations may be worth testing,
but their causal role cannot be established from these panels alone.

| Panel | Observed behavior | Displayed Dice before / after | Target recall after | Mask precision after |
|---|---|---:|---:|---:|
| 1 benign_0330 | Upper-right tissue selected after the box cuts off the left target | .9554 / .0022 | .12% | 1.03% |
| 2 benign_0387 | Tissue above the target selected within an upward, shallow box | .9464 / .0085 | .74% | 1.01% |
| 3 malignant_0195 | Left-side tissue selected; box cuts off lower target | .8834 / .0065 | .51% | .90% |
| 4 benign_0123 | A very narrow box produces severe undersegmentation | .9139 / .0309 | 1.57% | 93.58% |
| 5 malignant_0119 | Upper tissue selected; most lower target lies outside prompt | .8553 / .0020 | .13% | .44% |
| 6 benign_0370 | Expanded box surrounds target, but prediction largely selects surroundings | .8921 / .0600 | 6.53% | 5.55% |

Case 4 has high precision but very low recall: its small prediction is mostly
inside the target while missing almost all of the target. It is not a completely
empty prediction. Case 6 shows that enclosing the target does not guarantee
selecting it; clipping alone cannot explain every observed failure.

![Selected seed-0 failures](../results/summary/role_c_final/selected_failures.png)

## Panels for team confirmation

### Case 1 benign 0330

![Case 1](../results/summary/c_busi_box/failure_cases/case_01.png)

### Case 2 benign 0387

![Case 2](../results/summary/c_busi_box/failure_cases/case_02.png)

### Case 3 malignant 0195

![Case 3](../results/summary/c_busi_box/failure_cases/case_03.png)

### Case 4 benign 0123

![Case 4](../results/summary/c_busi_box/failure_cases/case_04.png)

### Case 5 malignant 0119

![Case 5](../results/summary/c_busi_box/failure_cases/case_05.png)

### Case 6 benign 0370

![Case 6](../results/summary/c_busi_box/failure_cases/case_06.png)

## Human review procedure

For each row of `results/summary/c_busi_box/failure_cases/review.csv`, inspect the
linked panel and enter an accepted or corrected description in `reviewer_reason`.
Record reviewer name, date and any disagreement in `reviewer_notes`. Describe
visible selection, clipping or undersegmentation rather than diagnosing tissue or
claiming a causal mechanism. Do not mark the review complete without a person's
actual inspection. After a person confirms a row, set `review_status` to
`human_confirmed`. The audit counts only that explicit status with a nonempty
reason as completed human review.
