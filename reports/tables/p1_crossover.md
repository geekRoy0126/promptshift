| model | first jitter level below U-Net | interpolated crossover |
|---|---|---|
| sam_vit_b | 10% | 9.6% |
| sam_vit_h | 20% | 15.6% |
| medsam | 20% | 12.7% |

U-Net test Dice = 0.896. Crossover = first box-jitter level whose mean Dice is below the U-Net mean, interpolated linearly between the two neighbouring levels. Preliminary (one U-Net seed; see the Wilcoxon table for significance).
