"""Phase 3: MedSAM mask-decoder fine-tuning (offline; random-init decoder, no weights)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from promptshift.baselines.unet import bce_dice_loss
from promptshift.config import load_config
from promptshift.finetune.medsam_decoder import (
    INPUT_SIZE,
    NOISE_MODES,
    EncodedSplit,
    box_to_1024,
    freeze_all_but_decoder,
    noisy_box,
    predict_mask,
    resize_mask_256,
    train_step,
)  # fmt: skip
from promptshift.models import load_model
from promptshift.models.medsam import MedSamSegmenter
from promptshift.paths import REPO_ROOT

BOX = np.array([300.0, 200.0, 600.0, 520.0])


class TinyMedSam(nn.Module):
    """SAM ViT-B prompt encoder and mask decoder (random init) plus a stand-in image encoder."""

    def __init__(self) -> None:
        super().__init__()
        from segment_anything.modeling import MaskDecoder, PromptEncoder, TwoWayTransformer

        torch.manual_seed(0)
        self.image_encoder = nn.Conv2d(3, 256, 16, stride=16)
        self.prompt_encoder = PromptEncoder(
            embed_dim=256, image_embedding_size=(64, 64),
            input_image_size=(INPUT_SIZE, INPUT_SIZE), mask_in_chans=16,
        )  # fmt: skip
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
            transformer_dim=256, iou_head_depth=3, iou_head_hidden_dim=256,
        )  # fmt: skip


@pytest.fixture(scope="module")
def tiny():
    return TinyMedSam().eval()


@pytest.mark.parametrize("mode", NOISE_MODES)
def test_noisy_box_bounds_and_determinism(mode):
    for max_px in (0, 20, 50):
        a = [noisy_box(BOX, mode, max_px, np.random.default_rng(7)) for _ in range(2)]
        assert np.array_equal(a[0], a[1])  # same rng state -> same box
        rng = np.random.default_rng(1)
        for _ in range(200):
            b = noisy_box(BOX, mode, max_px, rng)
            d = b - BOX
            assert np.all(np.abs(d) <= max_px)
            assert np.all((b >= 0) & (b <= INPUT_SIZE - 1))
            assert b[2] - b[0] >= 2 and b[3] - b[1] >= 2
            if mode == "outward":  # never shrinks: x0, y0 down, x1, y1 up
                assert np.all(d[:2] <= 0) and np.all(d[2:] >= 0)
        if max_px == 0:
            assert np.array_equal(noisy_box(BOX, mode, 0, rng), BOX)


def test_symmetric_noise_can_shrink_and_clips():
    rng = np.random.default_rng(0)
    boxes = np.stack([noisy_box(BOX, "symmetric", 50, rng) for _ in range(200)])
    assert (boxes[:, 0] > BOX[0]).any()  # some boxes shrink from the left
    edge = np.array([0.0, 0.0, 10.0, 10.0])
    out = np.stack([noisy_box(edge, "outward", 50, rng) for _ in range(50)])
    assert out[:, :2].min() == 0  # clipped at the image border


def test_noisy_box_rejects_unknown_mode():
    with pytest.raises(ValueError):
        noisy_box(BOX, "random", 10, np.random.default_rng(0))


def test_predict_mask_matches_inference_wrapper(tiny):
    """Fine-tuning validation must score exactly what the evaluated wrapper would predict."""
    torch.manual_seed(1)
    emb = torch.randn(1, 256, 64, 64)
    h, w = 300, 420
    seg = MedSamSegmenter.__new__(MedSamSegmenter)
    seg.model, seg.device, seg._torch = tiny, "cpu", torch
    seg._embedding, seg._hw = emb, (h, w)
    for box in ([10, 20, 200, 250], [100.5, 30.2, 400.9, 290.0]):
        expected = seg.predict_box(np.array(box, dtype=float))
        got = predict_mask(tiny, emb, np.array(box, dtype=float), (h, w))
        assert got.shape == (h, w)
        assert np.array_equal(got, expected)


def test_box_to_1024_matches_wrapper_formula():
    assert np.allclose(box_to_1024([0, 0, 512, 256], 256, 512), [0, 0, 1024, 1024])


def _toy_split(n_images=2) -> EncodedSplit:
    rng = np.random.default_rng(0)
    enc = EncodedSplit(ids=[f"img{i}" for i in range(n_images)],
                       embeddings=torch.randn(n_images, 256, 64, 64).half(),
                       hw=[(128, 128)] * n_images)  # fmt: skip
    for k in range(n_images):
        for _ in range(2):  # two objects per image
            m = np.zeros((128, 128), dtype=bool)
            y, x = rng.integers(10, 70, size=2)
            m[y : y + 40, x : x + 40] = True
            rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
            enc.obj_image.append(k)
            enc.obj_box.append(box_to_1024([cols[0], rows[0], cols[-1], rows[-1]], 128, 128))
            enc.obj_mask.append(resize_mask_256(m))
    return enc


def test_only_the_decoder_trains_and_loss_drops():
    model = TinyMedSam()
    params = freeze_all_but_decoder(model)
    assert params and all(p.requires_grad for p in model.mask_decoder.parameters())
    assert not any(p.requires_grad for p in model.image_encoder.parameters())
    assert not any(p.requires_grad for p in model.prompt_encoder.parameters())
    before = {k: v.clone() for k, v in model.prompt_encoder.state_dict().items()}
    enc = _toy_split()
    idx = np.arange(len(enc.obj_image))
    boxes = np.stack(enc.obj_box)
    opt = torch.optim.AdamW(params, lr=1e-3)
    losses = []
    for _ in range(15):
        loss = train_step(model, enc, idx, boxes, "cpu", bce_dice_loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    after = model.prompt_encoder.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_encoded_split_roundtrip():
    enc = _toy_split()
    back = EncodedSplit.from_state(enc.state())
    assert back.ids == enc.ids and back.hw == enc.hw and back.obj_image == enc.obj_image
    assert all(np.array_equal(a, b) for a, b in zip(back.obj_mask, enc.obj_mask, strict=True))


def test_registry_needs_the_finetuned_decoder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model("medsam_ft_sym50", tmp_path, "cpu")


def test_p3_config_variants_are_consistent():
    cfg = load_config(REPO_ROOT / "configs" / "p3_medsam_ft.yaml")
    variants = cfg["finetune"]["variants"]
    assert cfg["models"] == ["medsam", *variants]
    assert all(v["noise"] in NOISE_MODES and v["max_px"] > 0 for v in variants.values())
    assert cfg["dataset"] == "kvasir_seg" and cfg["finetune"]["train_split"] == "train"
    busi = load_config(REPO_ROOT / "configs" / "p3_busi_ft.yaml")
    assert busi["models"] == cfg["models"]
