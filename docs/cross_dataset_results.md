# Box-prompt robustness across all four datasets

Inputs:
- Kvasir-SEG: 200 test images; summary in `results/summary/p3_kvasir_box/`.
- BUSI: 129 test images; summary in `results/summary/c_busi_box/`.
- ISIC 2018: 519 test images; summary in `results/summary/p2_isic_box/`, see `docs/isic_phase3_results.md`.
- COCO val2017: 1000 sampled instances; summary in `results/summary/p2_coco_box/`.

Every dataset uses the same prompt grid: box jitter 0–50 % with 3 seeds, and box scale 0.8–1.5. Each model gets 24 prompts per image.

The full table is in [`reports/tables/cross_dataset.md`](../reports/tables/cross_dataset.md). Rebuild it with `python scripts/make_cross_dataset_table.py`.

MedSAM was trained on BUSI and ISIC 2018 (*seen*, `docs/leakage.md`). Its scores there are in-distribution numbers, not evidence of generalization.

## Dice drop at 20 % jitter

| Dataset | SAM ViT-B | SAM ViT-H | MedSAM |
|---|---|---|---|
| Kvasir-SEG (unseen) | 0.107 | **0.066** | 0.137 |
| BUSI (seen) | 0.077 | **0.045** | 0.118 |
| ISIC 2018 (seen) | 0.077 | **0.040** | 0.172 |
| COCO val2017 (unseen) | 0.181 | **0.123** | 0.141 |

The values are the drop in mean Dice from the exact box to 20 % jitter. The 95 % bootstrap CIs are in the full table.

## Findings

1. **SAM ViT-H is the most robust model on every dataset.** It has the smallest drop at 20 % jitter on all four datasets. Its CI does not overlap MedSAM's on any of them.
2. **MedSAM has the best exact-box Dice on medical images but the largest drop under jitter.**
   - Exact-box Dice: 0.969 on Kvasir, 0.932 on BUSI, 0.926 on ISIC.
   - Drop at 20 % jitter: 0.118–0.172, about 2–4× the drop of ViT-H.
   - By 20 % jitter, MedSAM falls below ViT-H on Kvasir (0.832 vs 0.872) and on ISIC (0.754 vs 0.794). On BUSI the two only tie (0.814 vs 0.812).
   - This holds on the unseen Kvasir, so it is not only an effect of training-set overlap.
3. **The failure direction depends on the model.**
   - MedSAM is hurt most by boxes that are too tight. At scale 0.8 its Dice is 0.69–0.71 on the three medical datasets, against 0.77–0.85 for ViT-H.
   - MedSAM copes best with loose boxes. At scale 1.5 it has the highest Dice of the three models on all three medical datasets.
   - SAM is the reverse: loose boxes cost it more than tight ones on Kvasir, BUSI and ISIC. On COCO, ViT-B loses more to tight boxes.
   - This fits MedSAM's training, where boxes were only ever enlarged (0–20 px).
4. **Natural images (COCO) are the hardest case for prompt noise.**
   - SAM ViT-B loses 0.181 Dice at 20 % jitter, its largest drop on any dataset.
   - MedSAM's exact-box Dice on COCO (0.795) is below both SAM models.
   - The medical specialization does not transfer to natural objects.
5. **The advantage over a supervised U-Net disappears at small prompt errors.** The crossover is the first jitter level where the prompted model is worse than U-Net:
   - Kvasir: SAM ViT-B 10 %; ViT-H and MedSAM 20 %.
   - BUSI: SAM ViT-B is already below U-Net with the exact box; ViT-H and MedSAM 20 %.
   - ISIC: both SAM models are below U-Net even with the exact box; MedSAM 10 %.
   - These levels are descriptive, not significance thresholds.
6. **Fine-tuning fixes most of MedSAM's sensitivity (RQ5).** Fine-tuning the MedSAM decoder with symmetric box noise (`medsam_ft_sym50`) gives these drops at 20 % jitter (`docs/phase3_role_a.md`):
   - Kvasir: 0.016, against 0.137 for the original MedSAM.
   - BUSI: 0.014, against 0.118. On BUSI this costs 0.019 exact-box Dice.

## Limits

- **COCO**
  - One instance per sampled image.
  - No baselines, because there is no training split.
- **Baselines**
  - U-Net is trained once, with one seed, per dataset.
  - The classical baseline is weak on Kvasir and BUSI.
- **Test sets**
  - Test sets differ in size: 129 to 1000 images.
  - CIs are per dataset, so differences between datasets are descriptive.
- **Failure-case galleries**
  - Galleries exist so far for the Kvasir pilot only (SAM ViT-B, MedSAM).
  - The ViT-H and fine-tuned galleries need the P3_02 Colab run.
  - The BUSI failure explanations were reviewed by Jiani He (`docs/role_c_failure_review.md`); the others are not human-verified.
