"""Fine-tune only MedSAM's mask decoder with noisy boxes (Phase 3, RQ5).

Usage:
    python scripts/finetune_medsam.py [--config configs/p3_medsam_ft.yaml]
        [--variant medsam_ft_sym50 ...] [--epochs N] [--max-train N] [--max-val N]
        [--cache-dir PATH] [--device auto] [--root PATH]
Without --variant, every variant in cfg["finetune"]["variants"] is trained in turn.
Resumable: the last checkpoint is saved after every epoch; rerunning continues from it.
Frozen-encoder embeddings are cached in --cache-dir (default <root>/cache/medsam_emb; on Colab
a local folder such as /content/cache is faster and is rebuilt in a few minutes if lost).

Writes (under the storage root; on Colab = Drive):
    weights/finetuned/<variant>.pt            best mask-decoder state dict (loaded by the
                                              medsam_ft_<variant> model wrapper)
    weights/finetuned/<variant>.json          training record
    checkpoints/<ft_exp>/<variant>_last.pt    resume state
    results/raw/<ft_exp>/<variant>_history.csv  per-epoch loss, val Dice, lr, time
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from promptshift.baselines.unet import bce_dice_loss
from promptshift.config import load_config
from promptshift.data import get_dataset
from promptshift.finetune.medsam_decoder import (
    EncodedSplit,
    encode_split,
    freeze_all_but_decoder,
    noisy_box,
    predict_mask,
    train_step,
)  # fmt: skip
from promptshift.metrics import dice
from promptshift.models.medsam import MedSamSegmenter
from promptshift.models.medsam_ft import FINETUNED_DIR
from promptshift.paths import get_paths
from promptshift.prompts import make_prompt
from promptshift.runner import git_sha


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def cached_encode(model, ds, ids, device, cache_dir: Path, tag: str) -> EncodedSplit:
    """Encode once; the file name carries a hash of the image IDs so a changed split re-encodes."""
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()[:12]
    path = cache_dir / f"{ds.name}_{tag}_{len(ids)}_{digest}.pt"
    if path.is_file():
        print(f"embeddings: {path}")
        return EncodedSplit.from_state(torch.load(path, map_location="cpu", weights_only=False))
    enc = encode_split(model, ds, ids, device)
    cache_dir.mkdir(parents=True, exist_ok=True)
    atomic_save(enc.state(), path)
    return enc


def val_prompts(cfg, ds, enc: EncodedSplit, levels) -> list[dict]:
    """Fixed validation prompts: box_jitter at each level, seed 0, every object of every image."""
    out = []
    pcfg = cfg["prompts"]["box_jitter"]
    for k, image_id in enumerate(enc.ids):
        s = ds.get(image_id)
        per_level = []
        for level in levels:
            boxes = []
            for j, obj in enumerate(s.objects):
                p = make_prompt("box_jitter", level, obj, global_seed=cfg["global_seed"],
                                dataset=cfg["dataset"], image_id=image_id, object_idx=j, seed=0,
                                params=pcfg)  # fmt: skip
                if p.valid:
                    boxes.append(p.box)
            per_level.append(boxes)
        out.append({"k": k, "mask": s.mask, "boxes": per_level})
    return out


@torch.no_grad()
def validate(model, enc: EncodedSplit, prompts: list[dict], device) -> float:
    """Mean over images of the mean over levels of image-level Dice (union of objects)."""
    model.eval()
    scores = []
    for item in prompts:
        emb = enc.embeddings[item["k"] : item["k"] + 1].to(device).float()
        hw = enc.hw[item["k"]]
        per_level = []
        for boxes in item["boxes"]:
            pred = np.zeros(hw, dtype=bool)
            for box in boxes:
                pred |= predict_mask(model, emb, box, hw)
            per_level.append(dice(pred, item["mask"]))
        scores.append(float(np.mean(per_level)))
    return float(np.mean(scores))


def train_variant(name, v, f, model, base_decoder, enc_train, enc_val, prompts, device, dirs,
                  meta) -> dict:  # fmt: skip
    ckpt_dir, weights_dir, log_dir = dirs
    last = ckpt_dir / f"{name}_last.pt"
    best_path = weights_dir / f"{name}.pt"
    epochs, bs, seed = f["epochs"], f["batch_size"], f["seed"]

    model.mask_decoder.load_state_dict(base_decoder)  # every variant starts from MedSAM
    params = freeze_all_but_decoder(model)
    opt = torch.optim.AdamW(params, lr=f["lr"], weight_decay=f["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    state = {"epoch": 0, "best_val_dice": -math.inf, "best_epoch": -1, "val_dice_medsam": None}
    history: list[dict] = []
    if last.is_file():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.mask_decoder.load_state_dict(ck["decoder"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state, history = ck["state"], ck["history"]
        print(f"{name}: resumed after epoch {state['epoch']} "
              f"(best val Dice {state['best_val_dice']:.4f})")  # fmt: skip
    if state["val_dice_medsam"] is None:
        state["val_dice_medsam"] = validate(model, enc_val, prompts, device)
        print(f"{name}: epoch 0 (unchanged MedSAM) val Dice {state['val_dice_medsam']:.4f}")

    n_obj = len(enc_train.obj_image)
    bs = min(bs, n_obj)
    for epoch in range(state["epoch"], epochs):
        t0 = time.time()
        model.mask_decoder.train()
        rng = np.random.default_rng([seed, epoch])  # per-epoch stream: identical after resume
        perm = rng.permutation(n_obj)
        losses = []
        for k in range(0, n_obj - bs + 1, bs):  # drop the last partial batch
            idx = np.sort(perm[k : k + bs])
            boxes = np.stack([noisy_box(enc_train.obj_box[o], v["noise"], v["max_px"], rng)
                              for o in idx])  # fmt: skip
            loss = train_step(model, enc_train, idx, boxes, device, bce_dice_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        lr = opt.param_groups[0]["lr"]
        sched.step()
        vd = validate(model, enc_val, prompts, device)
        if vd > state["best_val_dice"]:
            state["best_val_dice"], state["best_epoch"] = vd, epoch + 1
            atomic_save(model.mask_decoder.state_dict(), best_path)
        state["epoch"] = epoch + 1
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                        "val_dice": vd, "lr": lr, "seconds": time.time() - t0})  # fmt: skip
        atomic_save({"decoder": model.mask_decoder.state_dict(), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "state": state, "history": history},
                    last)  # fmt: skip
        pd.DataFrame(history).to_csv(log_dir / f"{name}_history.csv", index=False)
        print(f"{name} epoch {epoch + 1}/{epochs}: loss {np.mean(losses):.4f}, val Dice {vd:.4f}"
              f"{' *' if state['best_epoch'] == epoch + 1 else ''} ({time.time() - t0:.0f} s)",
              flush=True)  # fmt: skip

    record = {
        "variant": name, **v, "epochs": epochs, "batch_size": f["batch_size"], "lr": f["lr"],
        "weight_decay": f["weight_decay"], "seed": seed, "val_levels": f["val_levels"],
        "best_epoch": state["best_epoch"], "best_val_dice": state["best_val_dice"],
        "val_dice_medsam": state["val_dice_medsam"], "n_train_objects": n_obj,
        "trainable": "mask_decoder only (image and prompt encoders frozen)",
        "selection": "highest mean val Dice over val_levels (box_jitter, seed 0); epoch 0 "
                     "(unchanged MedSAM) not a candidate",
        **meta,
    }  # fmt: skip
    (weights_dir / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    (log_dir / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def main() -> int:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=paths.configs / "p3_medsam_ft.yaml")
    parser.add_argument("--variant", action="append", default=None, help="repeatable")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None, help="smoke runs only")
    parser.add_argument("--max-val", type=int, default=None, help="smoke runs only")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    paths = get_paths(args.root).ensure()
    cfg = load_config(args.config)
    f = dict(cfg["finetune"])
    if args.epochs is not None:
        f["epochs"] = args.epochs
    names = args.variant or list(f["variants"])
    unknown = [n for n in names if n not in f["variants"]]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; known: {list(f['variants'])}")

    name = cfg["dataset"]
    ds = get_dataset(name, paths.data, cfg["data"], paths.splits / f"{name}.json")
    train_ids = ds.ids(f["train_split"])[: args.max_train]
    val_ids = ds.ids(f["val_split"])[: args.max_val]
    seg = MedSamSegmenter(paths.weights, args.device)  # the parity-tested loading path
    model, device = seg.model, seg.device
    sha = git_sha(paths.repo)
    print(f"{name}: train {len(train_ids)}, val {len(val_ids)}; device {device}; git {sha}")

    torch.manual_seed(f["seed"])
    cache_dir = args.cache_dir or paths.root / "cache" / "medsam_emb"
    enc_train = cached_encode(model, ds, train_ids, device, cache_dir, f["train_split"])
    enc_val = cached_encode(model, ds, val_ids, device, cache_dir, f["val_split"])
    prompts = val_prompts(cfg, ds, enc_val, f["val_levels"])
    # The encoder is never used again; free its memory before training the decoder.
    model.image_encoder.to("cpu")
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    base_decoder = copy.deepcopy(model.mask_decoder.state_dict())

    dirs = (paths.root / "checkpoints" / f["exp_id"], paths.weights / FINETUNED_DIR,
            paths.raw_results / f["exp_id"])  # fmt: skip
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": name, "n_train_images": len(train_ids), "n_val_images": len(val_ids),
            "device": str(device), "torch": torch.__version__, "git_sha": sha,
            "smoke": args.max_train is not None or args.max_val is not None}  # fmt: skip
    records = [train_variant(n, f["variants"][n], f, model, base_decoder, enc_train, enc_val,
                             prompts, device, dirs, meta) for n in names]  # fmt: skip
    print(json.dumps(records, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
