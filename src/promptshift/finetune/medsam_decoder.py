"""Fine-tune only MedSAM's mask decoder with noisy training boxes (RQ5, spec P3).

The image encoder and the prompt encoder stay frozen, so every training image is encoded
once and its 256 x 64 x 64 embedding is cached (float16). Training then touches only the
mask decoder (about 4 M parameters) and is cheap.

Box noise is applied in MedSAM's 1024 x 1024 input space, per box edge:
  outward:   each edge moves outward by U{0, ..., max_px} (the official MedSAM recipe uses
             max_px = 20; spec P3 widens it to 50)
  symmetric: each edge moves by U{-max_px, ..., max_px} (boxes can also shrink or shift,
             like the box_jitter test perturbation)
Loss: BCE + soft Dice on the 256 x 256 low-resolution logits against the object mask
resized to 256 x 256 (area interpolation, > 0.5).

Prediction (predict_mask) repeats MedSamSegmenter.predict_box step for step: box / [W, H, W, H]
* 1024 -> prompt encoder -> mask decoder (single mask) -> sigmoid -> bilinear to (H, W) -> > 0.5.
tests/test_finetune.py checks the two give identical masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from promptshift.prompts import box_from_mask

INPUT_SIZE = 1024
LOW_RES = 256
NOISE_MODES = ("outward", "symmetric")


# ---------------------------------------------------------------- box noise
def box_to_1024(box_xyxy: np.ndarray, h: int, w: int) -> np.ndarray:
    """Original-image box -> MedSAM 1024 space (same formula as the inference wrapper)."""
    return np.asarray(box_xyxy, dtype=np.float64) / np.array([w, h, w, h]) * INPUT_SIZE


def noisy_box(
    box_1024: np.ndarray,
    mode: str,
    max_px: int,
    rng: np.random.Generator,
    min_side: float = 2.0,
    max_tries: int = 10,
) -> np.ndarray:
    """One noisy copy of a 1024-space box, clipped to the image; the GT box if no valid draw."""
    if mode not in NOISE_MODES:
        raise ValueError(f"unknown noise mode {mode!r}; known: {NOISE_MODES}")
    box = np.asarray(box_1024, dtype=np.float64)
    if max_px <= 0:
        return box.copy()
    sign = np.array([-1.0, -1.0, 1.0, 1.0])  # outward direction of x0, y0, x1, y1
    for _ in range(max_tries):
        if mode == "outward":
            d = sign * rng.integers(0, max_px + 1, size=4)
        else:
            d = rng.integers(-max_px, max_px + 1, size=4).astype(np.float64)
        out = np.clip(box + d, 0, INPUT_SIZE - 1)
        if out[2] - out[0] >= min_side and out[3] - out[1] >= min_side:
            return out
    return box.copy()


# ---------------------------------------------------------------- data
def resize_mask_256(mask: np.ndarray) -> np.ndarray:
    import cv2

    m = cv2.resize(mask.astype(np.float32), (LOW_RES, LOW_RES), interpolation=cv2.INTER_AREA)
    return m > 0.5


@dataclass
class EncodedSplit:
    """Frozen-encoder cache for one split: embeddings plus one entry per object."""

    ids: list[str]
    embeddings: torch.Tensor  # N x 256 x 64 x 64, float16, CPU
    hw: list[tuple[int, int]]  # original (H, W) per image
    obj_image: list[int] = field(default_factory=list)  # image index of each object
    obj_box: list[np.ndarray] = field(default_factory=list)  # GT box, 1024 space
    obj_mask: list[np.ndarray] = field(default_factory=list)  # 256 x 256 bool

    def state(self) -> dict:
        return {"ids": self.ids, "embeddings": self.embeddings, "hw": self.hw,
                "obj_image": self.obj_image, "obj_box": np.stack(self.obj_box),
                "obj_mask": np.stack(self.obj_mask)}  # fmt: skip

    @classmethod
    def from_state(cls, s: dict) -> EncodedSplit:
        return cls(ids=list(s["ids"]), embeddings=s["embeddings"], hw=[tuple(x) for x in s["hw"]],
                   obj_image=list(s["obj_image"]), obj_box=list(s["obj_box"]),
                   obj_mask=list(s["obj_mask"]))  # fmt: skip


@torch.no_grad()
def encode_image(model, image: np.ndarray, device) -> torch.Tensor:
    """MedSAM preprocessing + frozen image encoder -> 1 x 256 x 64 x 64 (float32)."""
    from promptshift.models.medsam import preprocess

    x = torch.tensor(preprocess(image)).float().permute(2, 0, 1).unsqueeze(0).to(device)
    return model.image_encoder(x)


def encode_split(model, ds, ids, device, progress: bool = True) -> EncodedSplit:
    from tqdm import tqdm

    embs, hws = [], []
    enc = EncodedSplit(ids=list(ids), embeddings=torch.empty(0), hw=[])
    for k, image_id in enumerate(tqdm(ids, desc="encode", disable=not progress)):
        s = ds.get(image_id)
        h, w = s.mask.shape
        embs.append(encode_image(model, s.image, device).half().cpu())
        hws.append((h, w))
        for obj in s.objects:
            enc.obj_image.append(k)
            enc.obj_box.append(box_to_1024(box_from_mask(obj), h, w))
            enc.obj_mask.append(resize_mask_256(obj))
    enc.embeddings = torch.cat(embs) if embs else torch.empty(0, 256, 64, 64, dtype=torch.half)
    enc.hw = hws
    return enc


# ---------------------------------------------------------------- model
def freeze_all_but_decoder(model) -> list[torch.nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.mask_decoder.parameters():
        p.requires_grad_(True)
    return [p for p in model.mask_decoder.parameters() if p.requires_grad]


def decode_logits(model, embedding: torch.Tensor, boxes_1024: torch.Tensor) -> torch.Tensor:
    """One image embedding (1 x 256 x 64 x 64) + k boxes (k x 4) -> k x 1 x 256 x 256 logits.

    The stock SAM decoder repeats the embedding once per prompt, so it takes one image at a time.
    """
    sparse, dense = model.prompt_encoder(points=None, boxes=boxes_1024[:, None, :], masks=None)
    logits, _ = model.mask_decoder(
        image_embeddings=embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return logits


@torch.no_grad()
def predict_mask(model, embedding: torch.Tensor, box_xyxy: np.ndarray, hw) -> np.ndarray:
    """Same steps as MedSamSegmenter.predict_box, for an already-encoded image."""
    h, w = hw
    box = torch.as_tensor(box_to_1024(box_xyxy, h, w)[None], dtype=torch.float,
                          device=embedding.device)  # fmt: skip
    prob = F.interpolate(torch.sigmoid(decode_logits(model, embedding, box)), size=(h, w),
                         mode="bilinear", align_corners=False)  # fmt: skip
    return prob.squeeze().cpu().numpy() > 0.5


def train_step(model, enc: EncodedSplit, obj_idx: np.ndarray, boxes_1024: np.ndarray, device,
               loss_fn) -> torch.Tensor:  # fmt: skip
    """Loss of one batch of objects (grouped by image so each image is decoded once)."""
    logits, targets = [], []
    by_image: dict[int, list[int]] = {}
    for j, o in enumerate(obj_idx):
        by_image.setdefault(enc.obj_image[o], []).append(j)
    for img, js in by_image.items():
        emb = enc.embeddings[img : img + 1].to(device).float()
        b = torch.as_tensor(boxes_1024[js], dtype=torch.float, device=device)
        logits.append(decode_logits(model, emb, b))
        t = np.stack([enc.obj_mask[obj_idx[j]] for j in js])
        targets.append(torch.as_tensor(t, dtype=torch.float, device=device)[:, None])
    return loss_fn(torch.cat(logits), torch.cat(targets))
