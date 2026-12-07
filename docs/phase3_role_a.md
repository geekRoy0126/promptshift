# Phase 3 (Role A): MedSAM decoder fine-tuning and failure-case gallery

Two of the four Phase 3 items in the plan. The Gradio demo (`scripts/demo.py`) is already in the
repo from Role C; the final report and presentation come last.

## 1. RQ5: fine-tune only MedSAM's mask decoder with wider box noise

**Question.** If MedSAM's decoder is trained on noisier boxes, does its Dice fall less when the
test box is wrong?

**Design** (`configs/p3_medsam_ft.yaml`, `scripts/finetune_medsam.py`).

- Frozen: image encoder and prompt encoder. Trained: mask decoder only (~4 M parameters).
  Each training image is encoded once and cached, so training takes minutes on a T4.
- Data: Kvasir-SEG train split (700 images). Kvasir is not in MedSAM's training data
  (`docs/leakage.md`). Checkpoint selection uses the val split (100 images). Each variant is
  then evaluated **once** on the same 200 test images, with the same prompts as the P1 pilot.
- Box noise per edge, in MedSAM's 1024 px input space:

  | model | noise | role |
  |---|---|---|
  | `medsam_ft_out20` | edges move outward 0–20 px | control: the official MedSAM recipe. It separates "more training on Kvasir" from "wider noise" |
  | `medsam_ft_out50` | outward 0–50 px | the plan's widened noise |
  | `medsam_ft_sym50` | inward or outward up to 50 px | boxes can also shrink and shift, like the `box_jitter` test perturbation |
  | `medsam` | (unchanged weights) | reference, run again on the same grid |

- Training: AdamW lr 1e-4, weight decay 0.01 (the MedSAM values), batch 8 objects, 30 epochs,
  cosine schedule, BCE + soft Dice on the 256 × 256 low-resolution logits, seed 0. Each epoch has
  its own noise stream, so a resumed run continues identically.
- Selection: highest mean val Dice over box jitter 0, 10, 20 and 30 % (seed 0, val images).
  Epoch 0 (unchanged MedSAM) is logged as a reference and is not a candidate.
- Evaluation: the fine-tuned decoders load through `load_model("medsam_ft_<variant>")`. All other
  steps are the parity-tested MedSAM wrapper, so the runner, analysis script and figures are
  unchanged. Analysis (`scripts/analyze_results.py`) gives per-level bootstrap CIs,
  ΔDice(0 → 20 %) with CI, and paired Wilcoxon + Holm for every model pair.
- Transfer check (`configs/p3_busi_ft.yaml`): the same decoders on the BUSI test split. BUSI is
  in MedSAM's training data, so this only shows whether Kvasir fine-tuning helps or hurts another
  modality.

**How to run.** Colab notebook `notebooks/P3_01_medsam_decoder_ft.ipynb` (*Run all*, T4,
resumable; about 1–1.5 h with BUSI), then unzip the exported zip into `results/`.

**Status.** Code, tests and a CPU smoke run with the real MedSAM weights are done: 4 training
and 2 val images, 2–3 epochs, resume, runner and analysis all checked. The full Colab run is
pending; there are **no RQ5 results yet**.

**Limits (to state in the report).** One training seed per variant. Kvasir only for training.
Selection uses jittered val boxes, which slightly favours the noisier variants; the control
variant uses the same criterion.

## 2. Failure-case gallery by category

`scripts/make_gallery.py` → `results/summary/p1_kvasir_pilot/gallery/`.

Three image properties come from the image and the ground-truth mask only, so the categories are
the same for every model:

- **small object**: area of the smallest object / image area
- **low contrast**: CIELAB ΔE between the mean color inside the mask and a 15 px ring outside it
- **blurry boundary**: mean gradient magnitude of Lab L on the mask boundary

An image is in a category when its value is in the lowest third of the test split. Categories
can overlap; 85 of 200 images are in none. The figure shows the two worst images per category
(lowest Dice at 20 % jitter, averaged over models) at jitter 0, 20 and 50 %, prompt seed 0.

**Kvasir test, SAM ViT-B and MedSAM** (the models with full Kvasir results; ViT-H and the
fine-tuned models can be added with `--models` once their CSVs exist). Mean Dice, seeds
averaged per image; the "rest" group is the other 133 images:

| model | jitter | small object | low contrast | blurry boundary | rest of split (small-object comparison) |
|---|---|---|---|---|---|
| SAM ViT-B | 0 % | 0.919 | 0.911 | 0.917 | 0.919 |
| SAM ViT-B | 20 % | **0.882** | 0.834 | 0.822 | 0.778 |
| MedSAM | 0 % | 0.956 | 0.959 | 0.961 | 0.976 |
| MedSAM | 20 % | 0.849 | 0.831 | 0.829 | 0.824 |

Observations (descriptive: categories were defined on this split; tables in `categories.csv`
and `correlations.csv`):

1. **Box error hurts large polyps more than small ones.** The Dice drop from 0 to 20 % jitter
   grows with object size: Spearman r = 0.62 for SAM ViT-B, 0.32 for MedSAM, n = 200. Jitter
   is relative to box size, so a large box moves many pixels and can cut off much of the polyp
   or take in a lot of background.
2. **With a perfect box, small, low-contrast and blurry polyps are harder for MedSAM.** It loses
   about 0.01–0.02 Dice in each category (Mann–Whitney p < 0.001). For SAM ViT-B, only low
   contrast shows a gap (−0.012).
3. **Contrast and boundary sharpness hardly change the drop under jitter.** For MedSAM,
   r ≈ 0.12 and p ≈ 0.1; for SAM ViT-B, r ≈ 0.2. Box error is the main cause of failures
   under jitter, regardless of these properties.
4. The panels show the failure modes: a shifted box makes both models segment the part of the
   polyp still inside the box, or nearby background (the blurry-boundary and low-contrast rows
   at 50 %). Some images have a black corner patch and text overlays, which can attract the
   mask.

Explanations of single panels are the team's visual reading, not proven causes.
