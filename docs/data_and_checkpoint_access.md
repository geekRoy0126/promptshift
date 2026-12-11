# Dataset and checkpoint access

## Public data and exact reconstruction

The datasets are public inputs, not newly collected private data. The README
links the Kvasir-SEG source/ZIP, BUSI source, ISIC training image/mask archives,
and COCO validation images/annotations. Commit `splits/*.json` with the submission:
these files specify exactly which images or instances were evaluated. The
download and preprocessing instructions reconstruct the project layout without
requiring the team's personal Drive path.

Provider authentication or terms may apply, especially Kaggle. Public source
availability is distinct from permission to redistribute a team mirror. If course
staff require a cloud-hosted copy under the assignment wording, the team should
provide an approved mirror or ask whether original public source links plus exact
reconstruction satisfy the requirement. No dataset has been made public or had
its sharing permissions changed by this finalization.

## Dataset inventory

| Dataset | Source contents | Retained project samples and preprocessing |
|---|---|---|
| Kvasir-SEG | 1,000 RGB images and segmentation masks | 700 train / 100 validation / 200 test; mask binarization, small-component cleaning |
| BUSI | Ultrasound images, benign/malignant/normal classes and masks | Drop 133 normals, union multiple masks, remove one duplicate: 646 lesion images, 452/65/129 split |
| ISIC 2018 Task 1 | 2,594 official training images/masks | Project seed-42 split of 1,816/259/519, not the official hidden test cohort |
| COCO val2017 | 5,000 images and instance annotations | Sample 1,000 non-crowd instances of >=1% annotation area from 872 images, seed 42; test-only |

See `docs/data_stats.md` for the exact mask cleaning, sizes and object counts.
COCO `image_id` strings encode both the original image and annotation IDs. They
must not be interpreted as 1,000 independent original images.

## Official pretrained weights versus team-trained checkpoints

Official SAM/MedSAM checkpoint download URLs and checksum verification are in
`scripts/download_weights.py`. These enable the original-model demo and original
box/point inference. They do not reproduce a dataset-trained U-Net or tuned decoder.

| Team artifact | Expected location under storage root | Available in Git | Download handoff |
|---|---|---|---|
| BUSI best U-Net | `checkpoints/c_busi_box/unet_best.pt` | Training history, metadata, test CSV and historical export hash | [Download best checkpoint](https://drive.google.com/file/d/1rjD_kWkNRnQEB3SiI1NFRx6OgDoGxdTI/view) (anyone with link, viewer) |
| Kvasir best U-Net | `checkpoints/p1_kvasir_pilot/unet_best.pt` | Training history, metadata, test CSV | [Download best checkpoint](https://drive.google.com/file/d/1nyzU_50RiSgntzhWz088CYVc9kac4Wfi/view) |
| ISIC best U-Net | `checkpoints/p2_isic_box/unet_best.pt` | Training history, provenance, metadata and test CSV | [Download best checkpoint](https://drive.google.com/file/d/1ByhaY3C5qfx0SLAVXSmLDnpyxWjo-JRM/view) |
| Three tuned MedSAM decoders | `weights/finetuned/medsam_ft_out20.pt`, `medsam_ft_out50.pt`, `medsam_ft_sym50.pt` | Histories, selection metadata, test CSVs | [out20](https://drive.google.com/file/d/15PYixmZ3VwA3XGz2kRAEpg2No4b_HjNZ/view), [out50](https://drive.google.com/file/d/11YQKZ-A3nRd0ekh6u9kWWFLAIAq1Q83D/view), [sym50](https://drive.google.com/file/d/10jWYFlITmEv9aDbFqQJ0_8ICzo_RCT7D/view) |

All six team checkpoint links above were checked without Google authentication on
2026-12-09. Each viewer page opened, and each download returned binary checkpoint
bytes after any Drive large-file confirmation. This checks link access and file
availability; full checkpoint checksums were not recomputed during this check.
See `results/validation/final_submission/checkpoint_link_access.json`.

The BUSI best checkpoint was located and its file-level link access verified on
2026-12-08. Only this file is shared; the parent Drive folder remains private.
Its 97,920,011-byte size and SHA-256
`1ce1a75156b22f37b78bd5e1953146fd5bfc466012a8e695f4057aded8cfdfc9`
match the historical entry in `results/phase2_export_manifest.json`. It was selected
at epoch 50 by validation Dice (approximately .8106); test Dice is .8251.
Permission and checksum evidence is recorded in
`results/validation/final_submission/busi_checkpoint_access.json`.

Download through the link above, then place the file at the expected path.
For Colab or another command-line environment, after installing `gdown`:

```bash
mkdir -p /path/to/storage/checkpoints/c_busi_box
gdown --fuzzy 'https://drive.google.com/file/d/1rjD_kWkNRnQEB3SiI1NFRx6OgDoGxdTI/view' -O /path/to/storage/checkpoints/c_busi_box/unet_best.pt
```

Replace `/path/to/storage` with the notebook's configured storage root. A Drive
preview error is expected for PyTorch checkpoints; use **Download**. The other
checkpoints download the same way; their links are in the table above.

When providing files, record their SHA-256, checkpoint-selection criterion, source
revision and expected path. Share only the required project files, not unrelated
Drive content. Instructor-specific viewer access or an approved downloadable link
is sufficient; making an entire Drive publicly writable is unnecessary.

## What can be reproduced now

- **Statistics and plots:** committed raw CSVs plus the documented Python analysis
  dependencies. No images, GPU or checkpoints are required for numerical reanalysis.
- **Original-model demo/inference:** public dataset images or a user image, official
  pretrained weights and the full environment.
- **Trained U-Net/tuned decoder inference:** the corresponding team checkpoint or
  a rerun of training with the recorded split/configuration.
- **New predicted-mask galleries:** images, official weights and tuned decoder
  checkpoints. CSV Dice scores cannot reconstruct prediction masks. The expanded
  cached numerical galleries are explicitly labeled as numerical rather than masks.
