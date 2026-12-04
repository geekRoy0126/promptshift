# Gradio demo reproduction

The prototype compares SAM ViT-B and MedSAM on one uploaded image and the same
bounding box. It runs locally and does not create a public sharing link. It is an
experimental interface, not a deployed or clinically validated service.

## Setup and startup

Use Python 3.10 or later in a fresh environment. Install a PyTorch/torchvision
pair appropriate for the machine, then install the project from the repository
root. For a local CPU environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision
python -m pip install -e ".[demo,dev]"
python scripts/download_weights.py --model sam_vit_b --model medsam --root /path/to/storage
python scripts/demo.py --root /path/to/storage --device auto --port 7860
```

Open `http://127.0.0.1:7860` on the machine hosting the server. On Colab, use the
Colab notebook display/proxy for the local port; another computer's localhost URL
does not connect to Colab. The real demo needs `weights/sam_vit_b_01ec64.pth` and
`weights/medsam_vit_b.pth` under the chosen storage root. The download script
checks the recorded hashes. Colab already provides PyTorch; avoid replacing its
CUDA build. First requests are slower because models load lazily. CPU inference
is possible but slower than the original Tesla T4 validation.

For an interface-only check that needs no model weights:

```bash
python scripts/demo.py --mock --port 7860
```

Mock mode displays synthetic masks and must not be presented as model accuracy.
For CPU-only mock dependencies without downloading SAM or PyTorch, use a fresh
environment with `numpy`, `pillow`, and `gradio>=5,<6`, and set `PYTHONPATH=src`.

## User steps

Upload an image, adjust Left/Top/Right/Bottom sliders (percentages), then press
Compare. Yellow marks the prompt and magenta the predicted mask. Left must be
less than Right and Top less than Bottom. The interface rejects an absent image
or reversed box. Gradio converts supported uploaded images to RGB. Both models
receive the same box. No ground-truth mask is uploaded, so no Dice is displayed.

## Evidence and limits

Historical real-weight HTTP validation: `results/validation/real_demo/validation.json`
and its four output images. It covers BUSI benign_0330 with two box settings,
not a user study or general demo reliability claim. The two recorded request
times include model loading in the first request and are not a speed benchmark.

December 4 local checks are separately recorded in
`results/validation/phase3_demo/mock_http_check.json`. They exercise RGB, grayscale
and RGBA uploads, plus missing images and reversed boxes, using **mock masks**.
This is an additional interface test, not a new real-weight GPU experiment.

Reproduce those interface checks with `python scripts/validate_demo_ui.py`.
It starts and closes a loopback-only mock server on port 7867.

The original Gradio transport returned WebP bytes under `.png` filenames. The
exporter now explicitly writes genuine PNG. The committed four demo outputs were
transcoded without changing decoded RGB pixels; source and destination hashes are
recorded in `png_transcode.json`. The original Phase 2 export manifest remains a
record of the original archive bytes, not a checksum list for these revised PNGs.

To rerun real-weight validation after installing dependencies and downloading BUSI:

```bash
python scripts/validate_real_demo.py --root /path/to/storage --device auto
```

No public deployment is required by this workflow. Use test images that may be
shared in class. A runtime must remain active for the interface to operate.
