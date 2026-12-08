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
| BUSI best U-Net | `checkpoints/c_busi_box/unet_best.pt` | Training history, metadata, test CSV and historical export hash | Owner must supply a live file link or retrain with C_03 |
| Kvasir best U-Net | `checkpoints/p1_kvasir_pilot/unet_best.pt` | Training history, metadata, test CSV | Owner must supply a live file link or retrain with P1_04 |
| ISIC best U-Net | Check source notebook's checkpoint path | Training history, provenance, metadata and test CSV | Owner must supply the original best checkpoint and path |
| Three tuned MedSAM decoders | `weights/finetuned/medsam_ft_out20.pt`, `medsam_ft_out50.pt`, `medsam_ft_sym50.pt` | Histories, selection metadata, test CSVs | Owner must supply the three best-decoder state dictionaries or retrain with P3_01 |

No verified instructor-accessible download links for these team checkpoints were
provided at this snapshot. A folder name, an old checkpoint hash or a training
metadata JSON does not provide the checkpoint bytes. The accessible connected
project Drive folder was private; its URL is not published as a working download.
This is a handoff item, not a claim that the checkpoints no longer exist elsewhere.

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
