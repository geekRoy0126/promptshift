"""MedSAM with a fine-tuned mask decoder (Phase 3, RQ5).

Everything except the mask decoder weights is the parity-tested MedSamSegmenter: same
preprocessing, same frozen encoders, same prediction steps. The decoder comes from
<weights>/finetuned/<name>.pt, written by scripts/finetune_medsam.py.
"""

from __future__ import annotations

from pathlib import Path

from promptshift.models.base import load_state_dict
from promptshift.models.medsam import MedSamSegmenter

PREFIX = "medsam_ft_"
FINETUNED_DIR = "finetuned"


def decoder_path(weights_dir: Path, name: str) -> Path:
    return Path(weights_dir) / FINETUNED_DIR / f"{name}.pt"


class MedSamFinetunedSegmenter(MedSamSegmenter):
    supports_points = False

    def __init__(self, name: str, weights_dir: Path, device: str = "auto") -> None:
        if not name.startswith(PREFIX):
            raise KeyError(f"fine-tuned MedSAM names start with {PREFIX!r}, got {name!r}")
        ckpt = decoder_path(weights_dir, name)
        if not ckpt.is_file():
            msg = f"{ckpt} missing; run scripts/finetune_medsam.py --variant {name}"
            raise FileNotFoundError(msg)
        super().__init__(weights_dir, device)
        self.name = name
        self.model.mask_decoder.load_state_dict(load_state_dict(ckpt))
        self.model.eval()
