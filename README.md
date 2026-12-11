# PromptShift

**How robust are SAM and MedSAM to imperfect prompts?** CS5330 Team 04: Ruoyu Wang, Hao Wang and Jiani He.

Users provide imperfect boxes and points. We measure the resulting segmentation
changes, compare against prompt-free baselines, and test whether training MedSAM's
mask decoder with noisy boxes improves robustness. The project includes reusable
loaders, prompt simulation, model wrappers, fixed splits, evaluation, statistical
analysis and a local Gradio comparison prototype.

## Final status

As of December 8, 2026, the repository contains original-model box experiments on
**all four datasets**, BUSI click experiments, three medical-dataset baselines,
and three MedSAM decoder fine-tuning variants evaluated on Kvasir and BUSI.
Raw predictions, training logs, provenance, statistics and figures are committed.
This is an experimental implementation; no clinical validation or human click study
is claimed. Final report and presentation integration remains a team deliverable.

| Dataset | Test samples | Original prompted models | Prompted records | Prompt-free baselines |
|---|---|---|---:|---|
| Kvasir-SEG | 200 images | SAM ViT-B, SAM ViT-H, MedSAM | 14,400 | U-Net .8958; classical .3640 |
| BUSI | 129 images | SAM ViT-B, SAM ViT-H, MedSAM | 9,288 | U-Net .8251; classical .1582 |
| ISIC 2018 | 519 images | SAM ViT-B, SAM ViT-H, MedSAM | 37,368 | U-Net .9044; classical .6728 |
| COCO val2017 | 1,000 instances from 872 source images | SAM ViT-B, SAM ViT-H, MedSAM | 72,000 | Not evaluated on this test-only subset |

Each original model receives 24 box configurations per sample: six jitter levels
with three seeds, plus six scaling factors with one seed. These are repeated
sample/model/prompt records, not that many independent images.

Additional completed experiments:

- **BUSI points:** 8,514 records for SAM B/H. Five point offsets and correction
  rounds 0–5 are separate tests, each with three seeds. Five corrections mean one
  initial point plus five additional clicks per object. Ground truth selects the
  simulated feedback. Final Dice is .8984 / .8974 after five corrections.
- **MedSAM decoder fine-tuning:** outward-20 control, outward-50 and symmetric-50
  variants, trained on Kvasir train with validation-only checkpoint selection.
  Kvasir evaluations contain 19,200 rows; BUSI transfer evaluations contain 12,384,
  each including a rerun of unchanged MedSAM. These reference reruns overlap the
  original-model evaluation and are not additional independent cohorts.
- **Failure analysis:** six BUSI descriptions confirmed by Jiani He; a Kvasir
  mask-overlay gallery for SAM B/MedSAM; cached-feature category statistics and
  numerical case galleries expanded to SAM H and all decoder variants.
- **Gradio demo:** historical real SAM/MedSAM HTTP validation on two BUSI boxes,
  plus separate mock HTTP input checks. Genuine PNG outputs and export provenance
  are retained. The interface is local, not a permanent public service.

See [cross-dataset findings](docs/cross_dataset_results.md),
[full comparison table](reports/tables/cross_dataset.md),
[fine-tuning results](docs/phase3_role_a.md),
[ISIC results](docs/isic_phase3_results.md), and
[final submission checklist](docs/final_submission.md).

## Main findings and limits

SAM ViT-H has the smallest **mean Dice decline from exact boxes to 20% jitter**
among the original models on these four cohorts. This particular robustness
measure is not a claim that it wins every prompt condition or absolute Dice score.
MedSAM has the highest exact-box Dice on the three medical datasets, but tight
boxes cause large losses. Symmetric-noise decoder fine-tuning reduces its Kvasir
20%-jitter drop from .137 to .016 and BUSI drop from .118 to .014. On BUSI this
comes with about .019 lower exact-box Dice. See the result tables for intervals.

BUSI and ISIC are seen by MedSAM; Kvasir is listed as external in its training
paper, with cross-dataset image overlap not checked. COCO is absent from MedSAM's
medical training list; SAM's own pretraining overlap was not audited. Comparisons
between natural and medical cohorts are descriptive, not causal domain effects.
U-Net and decoder variants each use one training seed. Crossovers with U-Net are
sampled mean-curve crossings, not clinical or statistical thresholds.

For **COCO**, point estimates weight instances equally after averaging prompt
seeds. Confidence intervals resample **872 whole source-image clusters**, retaining
all instances within a sampled image. Paired Wilcoxon tests use source-image mean
scores; Holm adjustment is across levels within each model pair/perturbation.
`n_images` and `n_instances` are separate output fields. No image-independence claim
is made for instances from the same image. Other datasets use image bootstrap.

## Environment setup

GPU inference/training is easiest in Colab with its supplied PyTorch/CUDA build.
Keep the runtime's torch/torchvision pair, install the repository dependencies,
and select T4 or another compatible GPU. In a fresh local Python 3.10+ environment:

```bash
git clone https://github.com/geekRoy0126/promptshift.git
cd promptshift
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision
python -m pip install -e ".[dev,demo]"
```

Use the appropriate PyTorch build for the machine. `pyproject.toml` lists the Python
packages; torch/torchvision are installed separately. Optional packages such as
MONAI are only used by extra checks. Dependencies include NumPy, SciPy, pandas,
PyYAML, Pillow, matplotlib, OpenCV, scikit-image, pycocotools,
segmentation-models-pytorch, segment-anything, gdown and kagglehub. Gradio is an
optional demo dependency. Dataset downloads or dependency installation need network.

For statistics only, no GPU, dataset images or weights are needed:

```bash
python -m pip install numpy pandas scipy matplotlib pyyaml pillow
export PYTHONPATH="$PWD/src"
export MPLCONFIGDIR=/tmp/promptshift-matplotlib
python scripts/analyze_kvasir_phase3.py
python scripts/analyze_results.py --config configs/p2_coco_box.yaml
python scripts/summarize_cached_galleries.py
python scripts/make_cross_dataset_table.py
```

The COCO command regenerates cluster-aware CSVs and plots. Do not replace it with
an older source snapshot that treated every annotation as an independent image.
Dataset/model runs below require the full installation.

## Experiment notebooks and reproduction

Colab links:

- [P1_run_all (Kvasir: setup, data check, parity, box experiment, U-Net)](https://colab.research.google.com/drive/1L1JT6Ilmj2-RT3loRcDgdNbrIRbA8CC7?usp=sharing)
- [P2_run_all (COCO and ISIC box experiments, ISIC U-Net)](https://colab.research.google.com/github/geekRoy0126/promptshift/blob/main/notebooks/P2_run_all.ipynb)

Open notebooks from this repository in Colab. Set the notebook's source reference
to the final submitted revision when reproducing, and record its value in outputs.
Run setup before model experiments. Data/checkpoints/results are not embedded in
notebooks. Saved result CSVs permit CPU analysis without rerunning GPU work.

| Workflow | Notebook or command |
|---|---|
| Data, model weights and parity checks | `P1_00_setup_colab`, `P1_01_data_check`, `P1_02_medsam_parity` |
| Kvasir original models and U-Net | `P1_03_kvasir_box_pilot`, `P1_04_unet_kvasir`; combined `P1_run_all` |
| COCO original models | `P2_run_all` with COCO selected; retain the fixed 1,000-instance test split |
| BUSI boxes, points, baselines/demo | `C_01_busi_analysis`, `C_02_busi_clicks`, `C_03_busi_baselines_demo` |
| ISIC original models and U-Net | [Box experiments](notebooks/P3_01_isic_box.ipynb), [U-Net](notebooks/P3_02_isic_unet.ipynb), [Analysis](notebooks/P3_03_isic_analysis.ipynb); saved execution outputs retained |
| MedSAM decoder training and Kvasir/BUSI evaluation | `P3_01_medsam_decoder_ft` |
| Real-image Kvasir mask-overlay galleries | `P3_02_kvasir_stats_and_galleries`; needs images, SAM weights and tuned decoder checkpoints |
| CSV-only Kvasir statistics | `python scripts/analyze_kvasir_phase3.py` |
| CSV-only ISIC statistics | `P3_03_isic_analysis.ipynb` in a CPU runtime, using the supplied box/baseline archives |
| CSV-only COCO statistics | `python scripts/analyze_results.py --config configs/p2_coco_box.yaml` |
| CSV-only fine-tuning statistics | `python scripts/analyze_results.py --config configs/p3_medsam_ft.yaml` and `--config configs/p3_busi_ft.yaml` |
| BUSI evidence audit | `python scripts/audit_role_c_final.py` |
| Cached-feature category tables and numerical galleries | `python scripts/summarize_cached_galleries.py` |
| Final cross-dataset table | `python scripts/make_cross_dataset_table.py` |
| Demo | `python scripts/demo.py`; see [demo instructions](docs/demo_reproduction.md) |

Generated shared notebooks come from `scripts/build_notebooks.py`. ISIC notebooks in `notebooks/` retain the supplied embedded source snapshot and
saved local execution outputs, including the box-download diagnostic/fallback. They
have separate reproduction notes in
`docs/isic_phase3_results.md`. Training checkpoints are selected using validation
results, never test scores. No missing results should be filled with mock scores.

## Public dataset access

The inputs are public research datasets. The links below identify the data used;
fixed subsets and preprocessing are in this repository. A private Drive path is
not a public download link. No new public redistribution or change of sharing
permissions is performed by the code.

| Dataset | Source and contents | Project split and structure |
|---|---|---|
| Kvasir-SEG | [Official dataset](https://datasets.simula.no/kvasir-seg/), [image/mask ZIP](https://datasets.simula.no/downloads/kvasir-seg.zip) | 1,000 image/mask pairs; 700/100/200; `data/kvasir_seg/Kvasir-SEG/{images,masks}` |
| BUSI | [Public dataset source](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) | 646 retained lesion images; 452/65/129; `data/busi/Dataset_BUSI_with_GT/{benign,malignant,normal}` |
| ISIC 2018 Task 1 | [Official access page](https://challenge.isic-archive.com/data/), [training masks](https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip), [training images](https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip) | Official training data re-split 1,816/259/519; `data/isic2018/ISIC2018_Task1*` |
| COCO val2017 | [Official downloads](https://cocodataset.org/#download), [annotations](https://images.cocodataset.org/annotations/annotations_trainval2017.zip), [images](https://images.cocodataset.org/zips/val2017.zip) | Evaluation-only 1,000 non-crowd instances from 872 images; `data/coco_val2017/{annotations,val2017}` |

Download with `python scripts/download_data.py --dataset DATASET` (dataset names
are `kvasir_seg`, `busi`, `isic2018`, `coco_val2017`). Providers may require account
access or acceptance of terms. The script prints archive hashes. Never commit
provider credentials. `splits/*.json` supplies the exact train/validation/test IDs.

Preprocessing: masks are binarized at gray >127 and tiny components below 0.001
of image area are removed. BUSI excludes the normal class, unions multiple masks
and removes one byte-identical duplicate. COCO retains non-crowd instances with
annotation area at least 1% of the image, sampled with seed 42; disconnected mask
fragments stay one instance. Model-specific resizing follows the shared wrappers.
See [data statistics](docs/data_stats.md), [leakage audit](docs/leakage.md), and
[dataset/checkpoint handoff](docs/data_and_checkpoint_access.md) for details.

The assignment requests accessible datasets and cloud storage for large files.
Public source links and exact reconstruction instructions are provided here.
If the instructor requires a team-hosted mirror rather than original sources,
the team must supply that approved link and confirm access. This repository does
not claim a private Drive folder has already been shared with the instructor.

## Weights and checkpoints

Official SAM/MedSAM weights: run
`python scripts/download_weights.py --model sam_vit_b --model sam_vit_h --model medsam`.
The script verifies recorded checksums. The [SAM](https://github.com/facebookresearch/segment-anything)
and [MedSAM](https://github.com/bowang-lab/MedSAM) repositories are the sources.

Dataset-specific U-Net checkpoints and three fine-tuned MedSAM decoders are
team-generated artifacts, not these official pretrained weights. Their training
metadata/hashes and result CSVs are committed, but the large checkpoint bytes are
not. Team checkpoint download links are listed below (Google Drive; use **Download**).

| Checkpoint | Save as (under the storage root) | Size (bytes) |
|---|---|---:|
| [BUSI best U-Net](https://drive.google.com/file/d/1rjD_kWkNRnQEB3SiI1NFRx6OgDoGxdTI/view) | `checkpoints/c_busi_box/unet_best.pt` | 97,920,011 |
| [Kvasir best U-Net](https://drive.google.com/file/d/1nyzU_50RiSgntzhWz088CYVc9kac4Wfi/view) | `checkpoints/p1_kvasir_pilot/unet_best.pt` | 97,920,011 |
| [ISIC best U-Net](https://drive.google.com/file/d/1ByhaY3C5qfx0SLAVXSmLDnpyxWjo-JRM/view) | `checkpoints/p2_isic_box/unet_best.pt` | 97,920,011 |
| [MedSAM decoder `out20`](https://drive.google.com/file/d/15PYixmZ3VwA3XGz2kRAEpg2No4b_HjNZ/view) | `weights/finetuned/medsam_ft_out20.pt` | 16,280,127 |
| [MedSAM decoder `out50`](https://drive.google.com/file/d/11YQKZ-A3nRd0ekh6u9kWWFLAIAq1Q83D/view) | `weights/finetuned/medsam_ft_out50.pt` | 16,280,127 |
| [MedSAM decoder `sym50`](https://drive.google.com/file/d/10jWYFlITmEv9aDbFqQJ0_8ICzo_RCT7D/view) | `weights/finetuned/medsam_ft_sym50.pt` | 16,280,127 |

BUSI best U-Net SHA-256: `1ce1a75156b22f37b78bd5e1953146fd5bfc466012a8e695f4057aded8cfdfc9`.

Command line: `gdown --fuzzy '<link>' -O <storage root>/<path>`.
CSV-only reproduction works without checkpoints. See the handoff document for
expected paths and the distinction between sources, results and model weights.

## Code organization and tests

| Module or script family | Responsibility |
|---|---|
| `src/promptshift/data/`, `scripts/download_data.py`, `scripts/check_data.py` | Dataset access, masks, preprocessing and split validation |
| `src/promptshift/prompts/`, `scripts/make_debug_prompts.py` | Reproducible box/point perturbations |
| `src/promptshift/models/`, `scripts/model_parity.py`, `scripts/download_weights.py` | SAM/MedSAM wrappers, embedding handling and official-path checks |
| `src/promptshift/baselines/`, `scripts/train_unet.py`, `scripts/run_classical.py` | Prompt-free training and evaluation |
| `src/promptshift/finetune/`, `scripts/finetune_medsam.py` | Frozen-encoder MedSAM decoder training |
| `scripts/run_experiment.py`, `scripts/run_click_experiment.py` | Inference grids, resume and point traces |
| `src/promptshift/analysis/`, `scripts/analyze_results.py`, `scripts/analyze_click_results.py`, `scripts/summarize_busi_phase2.py`, `scripts/compare_busi_kvasir.py` | Metrics, uncertainty, paired comparisons and plots |
| `scripts/make_gallery.py`, `scripts/summarize_cached_galleries.py`, `scripts/make_failure_cases.py` | Image-based or cached numerical failure analysis |
| `scripts/demo.py`, `scripts/validate_real_demo.py`, `scripts/validate_demo_ui.py` | Local interface and real/mock validation |
| `scripts/make_cross_dataset_table.py`, `scripts/audit_role_c_final.py`, `scripts/audit_final_submission.py` | Final tables and evidence audits |

```bash
ruff check .
pytest -q
pytest -q -m slow  # requires real weights/data; inspect skipped tests
```

December 8 CPU checks: **237 passed, 4 optional MONAI checks skipped, 3 real-weight
slow tests deselected**. Modified Python modules pass Ruff. Whole-repository Ruff
still reports pre-existing style findings in imported ISIC notebooks and the legacy
Kvasir analysis script; see `docs/final_submission.md`.

Mock tests validate software behavior, not model accuracy. Record optional skips,
versions and source revision with final checks. Model inference is not rerun by
CPU analysis scripts. COCO has no trained baseline in this evaluation; it is a
scope choice, not proof a baseline cannot be trained on the full COCO dataset.

## Team contributions

| Member | Recorded work and source |
|---|---|
| Ruoyu Wang | Shared framework, Kvasir/COCO experiments, decoder fine-tuning and category gallery. See [Phase 3 work](docs/phase3_role_a.md) and PRs #5, #7, #8, #10, #11. |
| Hao Wang | ISIC box experiments, U-Net/classical baseline and exported analysis, credited in [ISIC results](docs/isic_phase3_results.md). Shared training implementations are reused by dataset owners. |
| Jiani He | BUSI box/click experiments, baseline execution using shared trainers, statistical analysis, failure descriptions and Gradio validation. See [Role C record](docs/role_c_final.md) and PRs #2, #3, #4, #6, #9. |

The final documentation distinguishes shared implementations from experiment
execution. Git commits and PRs preserve integration history; the individual
contributors should confirm the final attribution before submission.

## AI use

AI assistance was used and is disclosed to the course staff. The team maintains
its usage and contribution record. Final scientific conclusions and submitted
materials remain the team's responsibility.
