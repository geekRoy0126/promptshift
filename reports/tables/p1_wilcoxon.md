| comparison | jitter r | n | mean ΔDice | p (Holm) |
|---|---|---|---|---|
| sam_vit_b − sam_vit_h | 0 | 200 | -0.0189 | 3.57e-21 |
| sam_vit_b − sam_vit_h | 0.05 | 200 | -0.0241 | 4.65e-26 |
| sam_vit_b − sam_vit_h | 0.1 | 200 | -0.0317 | 1.63e-23 |
| sam_vit_b − sam_vit_h | 0.2 | 200 | -0.0596 | 3.57e-21 |
| sam_vit_b − sam_vit_h | 0.3 | 200 | -0.101 | 1.63e-23 |
| sam_vit_b − sam_vit_h | 0.5 | 200 | -0.0919 | 3.31e-17 |
| sam_vit_b − medsam | 0 | 200 | -0.0502 | 9.34e-32 |
| sam_vit_b − medsam | 0.05 | 200 | -0.0339 | 9.66e-19 |
| sam_vit_b − medsam | 0.1 | 200 | -0.0249 | 0.0863 |
| sam_vit_b − medsam | 0.2 | 200 | -0.0197 | 0.525 |
| sam_vit_b − medsam | 0.3 | 200 | -0.0521 | 0.0863 |
| sam_vit_b − medsam | 0.5 | 200 | -0.108 | 1.78e-11 |
| sam_vit_h − medsam | 0 | 200 | -0.0313 | 1.53e-28 |
| sam_vit_h − medsam | 0.05 | 200 | -0.00982 | 0.00894 |
| sam_vit_h − medsam | 0.1 | 200 | 0.00677 | 7.43e-05 |
| sam_vit_h − medsam | 0.2 | 200 | 0.0399 | 3.79e-11 |
| sam_vit_h − medsam | 0.3 | 200 | 0.049 | 1.1e-07 |
| sam_vit_h − medsam | 0.5 | 200 | -0.0157 | 0.311 |
| sam_vit_b − unet | 0 | 200 | 0.0232 | 0.00185 |
| sam_vit_b − unet | 0.05 | 200 | 0.0222 | 0.000206 |
| sam_vit_b − unet | 0.1 | 200 | -0.00175 | 1.32e-08 |
| sam_vit_b − unet | 0.2 | 200 | -0.0833 | 4.83e-17 |
| sam_vit_b − unet | 0.3 | 200 | -0.222 | 3.79e-23 |
| sam_vit_b − unet | 0.5 | 200 | -0.504 | 1.52e-30 |
| sam_vit_h − unet | 0 | 200 | 0.0421 | 1 |
| sam_vit_h − unet | 0.05 | 200 | 0.0463 | 1 |
| sam_vit_h − unet | 0.1 | 200 | 0.03 | 0.0111 |
| sam_vit_h − unet | 0.2 | 200 | -0.0237 | 6.54e-11 |
| sam_vit_h − unet | 0.3 | 200 | -0.121 | 6.28e-18 |
| sam_vit_h − unet | 0.5 | 200 | -0.412 | 1.07e-28 |
| medsam − unet | 0 | 200 | 0.0734 | 7.6e-17 |
| medsam − unet | 0.05 | 200 | 0.0562 | 0.0696 |
| medsam − unet | 0.1 | 200 | 0.0232 | 7.17e-05 |
| medsam − unet | 0.2 | 200 | -0.0636 | 1.78e-14 |
| medsam − unet | 0.3 | 200 | -0.17 | 1.48e-21 |
| medsam − unet | 0.5 | 200 | -0.396 | 1.08e-28 |

Two-sided paired Wilcoxon signed-rank test per level on per-image Dice (seeds averaged); Holm correction across the levels of each comparison. Preliminary.
